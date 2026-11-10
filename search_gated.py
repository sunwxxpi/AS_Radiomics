"""Gated fusion-MLP 의 stage 1 설정 7개를 development 5-fold 로 재고, 고른 설정 위에서 제안 모델의 stage 2 `C` 를 고른다.

설정은 기본값 하나에 축을 하나씩만 바꾼 것이고, stage 1 헤드의 fold held-out macro-AUROC 평균으로 고른다. 동률이면 앞선 후보다.
fold 하나가 job 하나이고 `--gpus` 의 GPU 마다 job 을 하나씩 꺼낸다. 기록과 가중치가 다 있는 fold 는 다시 부를 때 건너뛴다.
test 는 열지 않는다. 고른 설정의 refit 까지만 하고, test 추론은 `train_gated_end_to_end.py --stage test` 가 따로 한다.
"""

import argparse
import datetime
import os
import queue
import subprocess
import sys
import threading
import traceback

import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from evaluate_end_to_end_stage2 import STAGE1_HEAD_NAME, anchor_name, candidate_name
from evaluate_end_to_end_stage2 import FOLD_METRICS_CSV_NAME as STAGE2_FOLD_METRICS_CSV_NAME
from evaluate_end_to_end_stage2 import RUN_SETTINGS_CSV_NAME as STAGE2_RUN_SETTINGS_CSV_NAME
from gated_models.end_to_end import (END_TO_END_MODEL_CONFIG, END_TO_END_RANDOM_SEED, END_TO_END_TRAIN_CONFIG,
                                     FOLD_EPOCHS_CSV_NAME, REFIT_CHECKPOINT_NAME)
from gated_models.stage2_banks import STAGE2_BANKS_NPZ_NAME
from predict_end_to_end_stage2 import STAGE2_INPUT
from search_classifiers import selection_row
from DL_Classification.dl_cls_rules import refit_end_epoch
from train_gated_end_to_end import (FOLD_METRICS_CSV_NAME, check_refit_checkpoint, complete_fold_records)
from trainer.branches import default_features_path
from trainer.development_cv import paired_delta_rows, select_classifier, summarize
from utils.logger import close_logging, setup_logging

# 첫 설정이 기본값이고 동률이면 앞선 설정을 고르므로, 이 순서가 선택 규칙의 일부다.
SETTINGS = (
    ('default', {}),
    ('lr5e-5', {'learning_rate': 5e-5}),
    ('lr2e-4', {'learning_rate': 2e-4}),
    ('ratio0.01', {'backbone_lr_ratio': 0.01}),
    ('ratio1', {'backbone_lr_ratio': 1.0}),
    ('dropout0.5', {'dropout': 0.5}),
    ('wd0.1', {'weight_decay': 0.1}),
)
CLI_FLAGS = {'learning_rate': '--learning-rate', 'backbone_lr_ratio': '--backbone-lr-ratio',
             'dropout': '--dropout', 'weight_decay': '--weight-decay'}
# 이전 실험의 값 1e-3 이 첫 후보다.
ANCHOR_C_ORDER = (1e-3, 1e-4, 1e-2, 1e-1, 1.0)
FOLDS = tuple(range(1, Config.DL_NUM_FOLDS + 1))
STEPS = ('folds', 'select', 'refit', 'banks', 'stage2')

STAGE1_SELECTION_CSV_NAME = 'stage1_selection.csv'
STAGE2_SELECTION_CSV_NAME = 'stage2_selection.csv'
SELECTION_CSV_NAME = 'selection.csv'
STAGE2_EVAL_DIR_NAME = 'stage2_eval'


def parse_args():
    parser = argparse.ArgumentParser(description='Gated fusion stage 1 설정과 stage 2 C 탐색 (development 5-fold)')
    parser.add_argument('--gpus', nargs='+', required=True,
                        help='nvidia-smi 번호. job 을 꺼내는 순서이고 refit 과 bank 추출은 첫 GPU 에서 돈다')
    parser.add_argument('--steps', nargs='+', default=list(STEPS), choices=STEPS)
    parser.add_argument('--output-dir', default=None,
                        help=f'기본: {Config.BASE_OUTPUT_DIR}/<데이터셋 이름>/gated_search. 다시 부를 때 같은 자리를 준다')
    return parser.parse_args()


def setting_overrides(name):
    return dict(SETTINGS)[name]


def setting_args(name):
    return [part for key, value in setting_overrides(name).items() for part in (CLI_FLAGS[key], f'{value:g}')]


def expected_settings(name):
    """그 설정의 fold 기록에 적혀 있어야 하는 학습 설정."""
    train = {**END_TO_END_TRAIN_CONFIG, **setting_overrides(name)}
    model = {**END_TO_END_MODEL_CONFIG, **setting_overrides(name)}
    return {'encoder_init': 'dl', 'epochs': train['epochs'], 'batch_size': train['batch_size'],
            'learning_rate': train['learning_rate'], 'backbone_lr_ratio': train['backbone_lr_ratio'],
            'weight_decay': train['weight_decay'], 'patience': train['patience'], 'dropout': model['dropout'],
            'random_seed': END_TO_END_RANDOM_SEED}


def recorded_folds(directory):
    """기록과 가중치가 둘 다 있는 fold. 기록만 있으면 refit 과 bank 가 없는 가중치 위에서 돈다."""
    path = os.path.join(directory, FOLD_EPOCHS_CSV_NAME)
    if not os.path.exists(path):
        return set()
    return {int(fold) for fold in pd.read_csv(path)['fold']
            if os.path.exists(os.path.join(directory, f'fold_{int(fold)}_best_model.pth'))}


def pending_jobs(root):
    """아직 안 끝난 `(설정, fold)` 를 설정 순서대로."""
    return [(name, fold) for name, _ in SETTINGS for fold in FOLDS
            if fold not in recorded_folds(os.path.join(root, name))]


def run_jobs(jobs, gpus, runner):
    """GPU 마다 job 을 하나씩 꺼내 `runner(job, gpu)` 로 돌린다. 실패한 job 이 있으면 다 돈 뒤에 멈춘다."""
    pending = queue.Queue()
    for job in jobs:
        pending.put(job)
    failed, lock = [], threading.Lock()

    def worker(gpu):
        while True:
            try:
                job = pending.get_nowait()
            except queue.Empty:
                return
            if runner(job, gpu) != 0:
                with lock:
                    failed.append(job)

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if failed:
        raise RuntimeError(f"실패한 fold job: {sorted(failed)}")


def log(message):
    print(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {message}", flush=True)


def run_command(command, gpu, log_path):
    env = {**os.environ, 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'}
    if gpu is not None:
        # 한 장만 보여야 DataParallel 이 안 걸린다.
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    with open(log_path, 'w') as output:
        return subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL).returncode


def script(name):
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


def fold_runner(root, log_dir):
    def runner(job, gpu):
        name, fold = job
        log(f"start {name} fold {fold} gpu {gpu}")
        code = run_command([sys.executable, script('train_gated_end_to_end.py'), '--stage', 'folds',
                            '--folds', str(fold), '--output-dir', os.path.join(root, name), *setting_args(name)],
                           gpu, os.path.join(log_dir, f'{name}_fold{fold}.log'))
        log(f"end {name} fold {fold} gpu {gpu} exit {code}")
        return code
    return runner


def select_setting(root):
    """설정마다 fold 기록을 확인하고 stage 1 헤드의 5-fold 평균 macro-AUROC 로 고른다. `(표, 고른 설정)` 을 돌려준다.

    모든 설정이 같은 특징 CSV · 같은 fold 배정으로 돌았어야 fold 별 값을 짝지어 견줄 수 있다.
    """
    rows, epochs, inputs = [], {}, set()
    for name, _ in SETTINGS:
        directory = os.path.join(root, name)
        records = complete_fold_records(os.path.join(directory, FOLD_EPOCHS_CSV_NAME), expected_settings(name))
        metrics = pd.read_csv(os.path.join(directory, FOLD_METRICS_CSV_NAME))
        if sorted(metrics['fold']) != list(FOLDS):
            raise RuntimeError(f"{name}: fold_metrics 의 fold 가 {sorted(metrics['fold'])} 다")
        rows += metrics.assign(model=name).to_dict('records')
        epochs[name] = [int(epoch) for epoch in records.sort_values('fold')['best_epoch']]
        inputs |= set(zip(records['features_sha256'], records['fold_assignment_sha256']))
    if len(inputs) != 1:
        raise RuntimeError(f"설정마다 특징 CSV 나 fold 배정이 다르다: {sorted(inputs)}")

    names = [name for name, _ in SETTINGS]
    chosen = select_classifier(rows, names)
    deltas = pd.DataFrame(paired_delta_rows(rows))[['model', 'macro_auroc_delta_mean', 'folds_ahead_of_best']]
    table = summarize(rows).merge(deltas, on='model').set_index('model').loc[names].reset_index()
    settings = pd.DataFrame([{key: expected_settings(name)[key] for key in CLI_FLAGS} for name in names])
    table = pd.concat([table[['model']].rename(columns={'model': 'setting'}), settings,
                       table.drop(columns=['model'])], axis=1)
    table['best_epochs'] = [' / '.join(map(str, epochs[name])) for name in names]
    table['refit_end_epoch'] = [refit_end_epoch(epochs[name]) for name in names]
    table['selected'] = table['setting'] == chosen
    return table, chosen


def select_anchor_c(directory):
    """stage 2 계측 표에서 헤드로 수축시키는 후보 5개만 견줘 `C` 를 고른다. `(표, 고른 C)` 를 돌려준다."""
    frame = pd.read_csv(os.path.join(directory, STAGE2_FOLD_METRICS_CSV_NAME))
    names = {regularization: candidate_name('within', STAGE2_INPUT, 'none', anchor_name(regularization))
             for regularization in ANCHOR_C_ORDER}
    rows = frame[frame['model'].isin(names.values())]
    counts = rows.groupby('model')['fold'].nunique().to_dict()
    incomplete = [name for name in names.values() if counts.get(name) != len(FOLDS)]
    if incomplete:
        raise RuntimeError(f"{directory}: fold {len(FOLDS)}개가 다 없는 후보 {incomplete}")

    records = rows.to_dict('records')
    chosen_name = select_classifier(records, list(names.values()))
    deltas = pd.DataFrame(paired_delta_rows(records))[['model', 'macro_auroc_delta_mean', 'folds_ahead_of_best']]
    table = summarize(records).merge(deltas, on='model').set_index('model').loc[list(names.values())].reset_index()
    table.insert(0, 'C', list(names))
    table['selected'] = table['model'] == chosen_name
    return table, next(regularization for regularization, name in names.items() if name == chosen_name)


def stage1_head_score(directory):
    frame = pd.read_csv(os.path.join(directory, STAGE2_FOLD_METRICS_CSV_NAME))
    return float(frame.loc[frame['model'] == STAGE1_HEAD_NAME, 'macro_auroc'].mean())


def refit(root, chosen, end_epoch, gpu, log_dir):
    directory = os.path.join(root, chosen)
    path = os.path.join(directory, REFIT_CHECKPOINT_NAME)
    try:
        check_refit_checkpoint(path, end_epoch)
        log(f"refit 이 이미 있다 ({chosen}, 종료 epoch {end_epoch})")
        return
    except (FileNotFoundError, RuntimeError):
        pass
    log(f"start refit {chosen} (종료 epoch {end_epoch}) gpu {gpu}")
    code = run_command([sys.executable, script('train_gated_end_to_end.py'), '--stage', 'refit',
                        '--output-dir', directory, *setting_args(chosen)], gpu, os.path.join(log_dir, f'{chosen}_refit.log'))
    log(f"end refit {chosen} exit {code}")
    if code != 0:
        raise RuntimeError(f"refit 이 실패했다 — {log_dir}/{chosen}_refit.log")
    check_refit_checkpoint(path, end_epoch)


def extract_banks(root, chosen, gpu, log_dir):
    directory = os.path.join(root, chosen)
    path = os.path.join(directory, 'stage2_banks', STAGE2_BANKS_NPZ_NAME)
    if os.path.exists(path):
        log(f"stage 2 bank 가 이미 있다: {path}")
        return path
    log(f"start bank 추출 {chosen} gpu {gpu}")
    code = run_command([sys.executable, script('extract_stage2_banks.py'), '--fold-checkpoints', directory],
                       gpu, os.path.join(log_dir, f'{chosen}_banks.log'))
    log(f"end bank 추출 exit {code}")
    if code != 0 or not os.path.exists(path):
        raise RuntimeError(f"bank 추출이 실패했다 — {log_dir}/{chosen}_banks.log")
    return path


def evaluate_stage2(root, chosen, banks, log_dir):
    """고른 설정의 bank 위에서 stage 2 후보를 잰다. 앞선 계측이 다른 설정의 것이면 멈춘다."""
    output_dir = os.path.join(root, STAGE2_EVAL_DIR_NAME)
    settings_path = os.path.join(output_dir, STAGE2_RUN_SETTINGS_CSV_NAME)
    if os.path.exists(os.path.join(output_dir, STAGE2_FOLD_METRICS_CSV_NAME)):
        measured = pd.read_csv(settings_path)['fold_checkpoints'].item()
        if os.path.abspath(measured) != os.path.abspath(os.path.join(root, chosen)):
            raise RuntimeError(f"{output_dir} 는 {measured} 의 계측이다 — 지우고 다시 부른다")
        log(f"stage 2 계측이 이미 있다: {output_dir}")
        return output_dir
    log("start stage 2 계측")
    code = run_command([sys.executable, script('evaluate_end_to_end_stage2.py'), '--banks', banks,
                        '--representation-modes', 'within', '--sources', STAGE2_INPUT, '--selections', 'none',
                        '--output-dir', output_dir], None, os.path.join(log_dir, 'stage2_eval.log'))
    log(f"end stage 2 계측 exit {code}")
    if code != 0:
        raise RuntimeError(f"stage 2 계측이 실패했다 — {log_dir}/stage2_eval.log")
    return output_dir


def run(args, root, log_dir):
    log(f"--- gated 탐색 시작: {root} · 단계 {' '.join(args.steps)} · GPU {' '.join(args.gpus)} ---")
    if 'folds' in args.steps:
        jobs = pending_jobs(root)
        log(f"남은 fold job {len(jobs)}개")
        run_jobs(jobs, args.gpus, fold_runner(root, log_dir))

    if not set(args.steps) & {'select', 'refit', 'banks', 'stage2'}:
        return
    stage1, chosen = select_setting(root)
    stage1.to_csv(os.path.join(root, STAGE1_SELECTION_CSV_NAME), index=False)
    print("\n--- stage 1 설정 (fold held-out macro-AUROC) ---")
    print(stage1.to_string(index=False, float_format=lambda value: f'{value:.4f}'))
    end_epoch = int(stage1.loc[stage1['selected'], 'refit_end_epoch'].item())
    log(f"고른 stage 1 설정: {chosen} (refit 종료 epoch {end_epoch})")
    selections = [selection_row('Gated fusion-MLP (stage 1)', stage1.rename(columns={'setting': 'model'}))]

    if 'refit' in args.steps:
        refit(root, chosen, end_epoch, args.gpus[0], log_dir)

    if set(args.steps) & {'banks', 'stage2'}:
        banks = extract_banks(root, chosen, args.gpus[0], log_dir)
        stage2_dir = evaluate_stage2(root, chosen, banks, log_dir) if 'stage2' in args.steps else None
        if stage2_dir is not None:
            stage2, anchor_c = select_anchor_c(stage2_dir)
            stage2.to_csv(os.path.join(root, STAGE2_SELECTION_CSV_NAME), index=False)
            print("\n--- stage 2 C (HeadAnchored, fold held-out macro-AUROC) ---")
            print(stage2.to_string(index=False, float_format=lambda value: f'{value:.4f}'))
            print(f"  같은 fold 의 stage 1 헤드: {stage1_head_score(stage2_dir):.4f}")
            log(f"고른 stage 2 C: {anchor_c:g}")
            selections.append(selection_row('Proposed (stage 2 C)', stage2))

    selection = pd.DataFrame(selections)
    selection.to_csv(os.path.join(root, SELECTION_CSV_NAME), index=False)
    print("\n--- 선택 ---")
    print(selection.to_string(index=False, float_format=lambda value: f'{value:.4f}'))


def main():
    args = parse_args()
    dataset_name = os.path.basename(os.path.dirname(default_features_path(Config.CLASSIFICATION_MODE)))
    root = os.path.abspath(args.output_dir or os.path.join(Config.BASE_OUTPUT_DIR, dataset_name, 'gated_search'))
    # 다시 부르는 자리라, setup_logging 이 잘라 여는 log.txt 를 실행마다 새 디렉토리에 둔다.
    log_dir = os.path.join(root, 'logs', f'search_{datetime.datetime.now():%Y%m%d_%H%M%S}')
    os.makedirs(log_dir, exist_ok=True)
    setup_logging(log_dir)

    try:
        run(args, root, log_dir)
        log("--- gated 탐색 완료 ---")
    except Exception as error:
        print(f"오류 발생: {error}")
        traceback.print_exc(file=sys.stdout)
        raise
    finally:
        close_logging()


if __name__ == '__main__':
    main()
