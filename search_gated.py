"""Gated fusion-MLP 의 stage 1 설정 7개를 development 5-fold 로 재고, 고른 설정과 그 gate-off 대조를 refit 하고 stage 2 를 고른다.

설정은 기본값 하나에 축을 하나씩만 바꾼 것이고, 그 설정 위에서 고른 stage 2 의 세 지표(accuracy · macro-F1 · macro-AUROC)의 평균 순위로 고른다.
동률이면 앞선 후보다. 제안 모델의 출력은 stage 2 라, stage 1 헤드 성적으로 고르면 제안 모델이 가장 좋은 설정을 놓친다.
gate-off 는 같은 설정에서 gate 만 0.5 로 고정한 실행이고 `<설정>_gateoff` 자리에 놓인다. 고르는 대상이 아니다.
`gatefrozen` 단계는 고른 설정에서 gate 층만 초기값에 얼린 대조를 `<설정>_gatefrozen` 에 fold 5개와 refit 으로 돌려 G3 을 판정하고, 그 stage 2 를 gate-off 와 같은 절차로 `stage2_gatefrozen` 에 낸다.
`pilot` 단계는 기본값과 그 gate-off 만 돌려 G1 을 판정하고, 못 넘으면 뒤 단계로 가지 않는다.
fold 하나가 job 하나이고 `--gpus` 의 GPU 마다 job 을 하나씩 꺼낸다. 기록과 가중치가 다 있는 fold 는 다시 부를 때 건너뛴다.
stage 2 는 `evaluate_gated_stacking.py` 가 설정마다 held-out 출력 위에서 고르고, 고른 설정에서는 gate-off 도 같은 절차로 맞춘다.
test 는 열지 않는다. test 추론은 `train_gated_end_to_end.py --stage test` 가 따로 한다.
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
from evaluate_gated_stacking import SELECTION_CSV_NAME as STAGE2_SELECTION_CSV_NAME
from gated_models.end_to_end import (END_TO_END_MODEL_CONFIG, END_TO_END_RANDOM_SEED, END_TO_END_TRAIN_CONFIG,
                                     FOLD_EPOCHS_CSV_NAME, REFIT_CHECKPOINT_NAME)
from search_classifiers import selection_row
from DL_Classification.dl_cls_rules import refit_end_epoch
from train_gated_end_to_end import (FOLD_METRICS_CSV_NAME, GATE_DIAGNOSTICS_CSV_NAME, check_refit_checkpoint,
                                    complete_fold_records)
from trainer.branches import default_features_path
from trainer.development_cv import summarize
from utils.logger import close_logging, setup_logging

# 첫 설정이 기본값이고 동률이면 앞선 설정을 고르므로, 이 순서가 선택 규칙의 일부다.
SETTINGS = (
    ('default', {}),
    ('lr5e-5', {'learning_rate': 5e-5}),
    ('lr2e-4', {'learning_rate': 2e-4}),
    ('md0', {'modality_dropout': 0.0}),
    ('md0.4', {'modality_dropout': 0.4}),
    ('aux0.25', {'aux_weight': 0.25}),
    ('aux1', {'aux_weight': 1.0}),
)
CLI_FLAGS = {'learning_rate': '--learning-rate', 'modality_dropout': '--modality-dropout',
             'aux_weight': '--aux-weight'}
PILOT_SETTING = SETTINGS[0][0]
# 대조 이름 → (실행 이름에 붙는 접미사, 그 실행의 gate)
CONTROLS = {'gate_off': ('_gateoff', 'fixed'), 'gate_frozen': ('_gatefrozen', 'frozen')}
FOLDS = tuple(range(1, Config.DL_NUM_FOLDS + 1))
STEPS = ('pilot', 'folds', 'select', 'gateoff', 'refit', 'stage2', 'gatefrozen')

PILOT_CSV_NAME = 'pilot.csv'
STAGE1_SELECTION_CSV_NAME = 'stage1_selection.csv'
GATE_ABLATION_CSV_NAME = 'gate_ablation.csv'
GATE_FROZEN_CSV_NAME = 'gate_frozen.csv'
SELECTION_CSV_NAME = 'selection.csv'
STAGE2_DIR_NAME = 'stage2'
SELECTION_METRICS = ('accuracy', 'macro_f1', 'macro_auroc')


def parse_args():
    parser = argparse.ArgumentParser(description='Gated fusion stage 1 설정 탐색과 gate-off 대조 (development 5-fold)')
    parser.add_argument('--gpus', nargs='+', required=True,
                        help='nvidia-smi 번호. fold 와 refit job 을 이 순서로 하나씩 꺼낸다')
    parser.add_argument('--steps', nargs='+', default=list(STEPS), choices=STEPS)
    parser.add_argument('--output-dir', default=None,
                        help=f'기본: {Config.BASE_OUTPUT_DIR}/<데이터셋 이름>/gated_search_modal. 다시 부를 때 같은 자리를 준다')
    parser.add_argument('--baseline-dir', default=None,
                        help='G1 이 넘어야 하는 처음 구조 기본값의 fold_metrics.csv 가 있는 자리 '
                             f'(기본: {Config.BASE_OUTPUT_DIR}/<데이터셋 이름>/gated_search/default)')
    return parser.parse_args()


def gate_off(setting):
    """그 설정의 gate-off 대조가 놓이는 실행 이름."""
    return setting + CONTROLS['gate_off'][0]


def gate_frozen(setting):
    """그 설정에서 gate 층을 초기값에 얼린 대조가 놓이는 실행 이름."""
    return setting + CONTROLS['gate_frozen'][0]


def control_of(run):
    """그 실행이 대조면 대조 이름, 아니면 None."""
    return next((control for control, (suffix, _) in CONTROLS.items() if run.endswith(suffix)), None)


def setting_of(run):
    control = control_of(run)
    return run[:-len(CONTROLS[control][0])] if control else run


def setting_overrides(run):
    overrides = dict(dict(SETTINGS)[setting_of(run)])
    control = control_of(run)
    if control:
        overrides['gate'] = CONTROLS[control][1]
    return overrides


def run_args(run):
    flags = {**CLI_FLAGS, 'gate': '--gate'}
    return [part for key, value in setting_overrides(run).items()
            for part in (flags[key], value if isinstance(value, str) else f'{value:g}')]


def expected_settings(run):
    """그 실행의 fold 기록에 적혀 있어야 하는 학습 설정."""
    train = {**END_TO_END_TRAIN_CONFIG, **setting_overrides(run)}
    model = {**END_TO_END_MODEL_CONFIG, **setting_overrides(run)}
    return {'encoder_init': 'coca', 'epochs': train['epochs'], 'batch_size': train['batch_size'],
            'learning_rate': train['learning_rate'], 'backbone_lr_ratio': train['backbone_lr_ratio'],
            'weight_decay': train['weight_decay'], 'patience': train['patience'],
            'warmup_epochs': train['warmup_epochs'], 'dropout': model['dropout'], 'fusion_dim': model['fusion_dim'],
            'gate': model['gate'], 'modality_dropout': model['modality_dropout'], 'aux_weight': model['aux_weight'],
            'random_seed': END_TO_END_RANDOM_SEED}


def recorded_folds(directory):
    """기록과 가중치가 둘 다 있는 fold. 기록만 있으면 refit 뒤의 단계가 없는 가중치 위에서 돈다."""
    path = os.path.join(directory, FOLD_EPOCHS_CSV_NAME)
    if not os.path.exists(path):
        return set()
    return {int(fold) for fold in pd.read_csv(path)['fold']
            if os.path.exists(os.path.join(directory, f'fold_{int(fold)}_best_model.pth'))}


def pending_jobs(root, runs):
    """아직 안 끝난 `(실행, fold)`. fold 를 바깥에 두어 여러 실행이 같은 fold 를 나란히 마치게 한다."""
    return [(run, fold) for fold in FOLDS for run in runs if fold not in recorded_folds(os.path.join(root, run))]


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
        raise RuntimeError(f"실패한 job: {sorted(failed)}")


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
        run, fold = job
        log(f"start {run} fold {fold} gpu {gpu}")
        code = run_command([sys.executable, script('train_gated_end_to_end.py'), '--stage', 'folds',
                            '--folds', str(fold), '--output-dir', os.path.join(root, run), *run_args(run)],
                           gpu, os.path.join(log_dir, f'{run}_fold{fold}.log'))
        log(f"end {run} fold {fold} gpu {gpu} exit {code}")
        return code
    return runner


def fold_scores(root, run):
    """그 실행의 fold 기록을 확인하고 `(fold 별 지표 행, fold 기록)` 을 돌려준다."""
    directory = os.path.join(root, run)
    records = complete_fold_records(os.path.join(directory, FOLD_EPOCHS_CSV_NAME), expected_settings(run))
    metrics = pd.read_csv(os.path.join(directory, FOLD_METRICS_CSV_NAME))
    if sorted(metrics['fold']) != list(FOLDS):
        raise RuntimeError(f"{run}: fold_metrics 의 fold 가 {sorted(metrics['fold'])} 다")
    return metrics.assign(model=run).to_dict('records'), records


def check_same_inputs(records_of_run):
    """실행들이 같은 특징 CSV · 같은 fold 배정으로 돌았어야 fold 별 값을 짝지어 견줄 수 있다."""
    inputs = {pair for records in records_of_run.values()
              for pair in zip(records['features_sha256'], records['fold_assignment_sha256'])}
    if len(inputs) != 1:
        raise RuntimeError(f"실행마다 특징 CSV 나 fold 배정이 다르다: {sorted(inputs)}")


def gate_comparison(root, setting, control='gate_off'):
    """한 설정과 그 대조의 fold 별 macro-AUROC 을 짝지은 표. 대조의 열 이름이 `control` 이고 마지막 행이 fold 평균이다."""
    control_run = setting + CONTROLS[control][0]
    rows, records = {}, {}
    for run in (setting, control_run):
        rows[run], records[run] = fold_scores(root, run)
    check_same_inputs(records)

    def by_fold(run):
        return pd.DataFrame(rows[run]).set_index('fold')['macro_auroc']

    table = pd.DataFrame({'gated': by_fold(setting), control: by_fold(control_run)}).loc[list(FOLDS)]
    table['delta'] = table['gated'] - table[control]
    table.loc['mean'] = table.mean()
    return table.rename_axis('fold').reset_index()


def baseline_score(directory):
    """처음 구조 기본값의 fold 평균 macro-AUROC."""
    path = os.path.join(directory, FOLD_METRICS_CSV_NAME)
    if not os.path.exists(path):
        raise FileNotFoundError(f"처음 구조 기본값의 fold 성적을 찾을 수 없다: {path} — --baseline-dir 로 준다")
    metrics = pd.read_csv(path)
    if sorted(metrics['fold']) != list(FOLDS):
        raise RuntimeError(f"{path}: fold 가 {sorted(metrics['fold'])} 다")
    return float(metrics['macro_auroc'].mean())


def judge_pilot(comparison, baseline):
    """G1 — 새 구조 기본값의 fold 평균 macro-AUROC 이 gate-off 와 처음 구조 기본값을 둘 다 넘는가. 동률은 미달이다."""
    mean = comparison.set_index('fold').loc['mean']
    return bool(mean['gated'] > mean['gate_off'] and mean['gated'] > baseline)


def judge_gate_learning(comparison):
    """G3 — 학습한 gate 의 fold 평균 macro-AUROC 이 초기값에 얼린 gate 를 넘는가. 동률은 미달이다."""
    mean = comparison.set_index('fold').loc['mean']
    return bool(mean['gated'] > mean['gate_frozen'])


def stage1_table(root):
    """설정마다 fold 기록을 확인하고 stage 1 헤드의 5-fold 지표와 refit 종료 epoch 을 표로 낸다."""
    names = [name for name, _ in SETTINGS]
    rows, epochs, records = [], {}, {}
    for name in names:
        setting_rows, records[name] = fold_scores(root, name)
        rows += setting_rows
        epochs[name] = [int(epoch) for epoch in records[name].sort_values('fold')['best_epoch']]
    check_same_inputs(records)

    table = summarize(rows).set_index('model').loc[names].reset_index()
    settings = pd.DataFrame([{key: expected_settings(name)[key] for key in CLI_FLAGS} for name in names])
    table = pd.concat([table[['model']].rename(columns={'model': 'setting'}), settings,
                       table.drop(columns=['model'])], axis=1)
    table['best_epochs'] = [' / '.join(map(str, epochs[name])) for name in names]
    table['refit_end_epoch'] = [refit_end_epoch(epochs[name]) for name in names]
    return table


def select_setting(stage1, stage2_of_setting):
    """설정마다 고른 stage 2 후보의 5-fold 평균 지표로 설정을 고른다. `(표, 고른 설정)` 을 돌려준다.

    accuracy · macro-F1 · macro-AUROC 각각의 설정 간 순위를 평균해 가장 앞선 설정이다. macro-AUROC 하나로는 0.001 안에서 갈리는 설정이 여럿이다.
    `stage2_of_setting` 은 설정마다 `evaluate_gated_stacking.py` 가 남긴 stage 2 선택 표다.
    """
    absent = [name for name in stage1['setting'] if name not in stage2_of_setting]
    if absent:
        raise RuntimeError(f"stage 2 를 재지 않은 설정이 있다: {absent}")

    chosen_rows = [stage2_of_setting[name].loc[stage2_of_setting[name]['selected']].iloc[0] for name in stage1['setting']]
    table = stage1.copy()
    table['stage2_model'] = [row['model'] for row in chosen_rows]
    for metric in ('accuracy_mean', 'macro_f1_mean', 'macro_auroc_mean', 'macro_auroc_sd'):
        table[f'stage2_{metric}'] = [row[metric] for row in chosen_rows]
    ranked = [f'stage2_{metric}_mean' for metric in SELECTION_METRICS]
    table['stage2_mean_rank'] = table[ranked].rank(ascending=False).mean(axis=1)
    # idxmin 은 최솟값이 여럿이면 앞선 행을 준다.
    chosen = table.loc[table['stage2_mean_rank'].idxmin(), 'setting']
    table['selected'] = table['setting'] == chosen
    return table, chosen


def refit(root, run, gpu, log_dir):
    """그 실행의 fold best epoch 중앙값까지 development 전체로 refit 한다. 맞는 refit 이 이미 있으면 건너뛴다."""
    directory = os.path.join(root, run)
    records = complete_fold_records(os.path.join(directory, FOLD_EPOCHS_CSV_NAME), expected_settings(run))
    end_epoch = refit_end_epoch(list(records['best_epoch']))
    path = os.path.join(directory, REFIT_CHECKPOINT_NAME)
    try:
        check_refit_checkpoint(path, end_epoch)
        log(f"refit 이 이미 있다 ({run}, 종료 epoch {end_epoch})")
        return end_epoch
    except (FileNotFoundError, RuntimeError):
        pass
    log(f"start refit {run} (종료 epoch {end_epoch}) gpu {gpu}")
    code = run_command([sys.executable, script('train_gated_end_to_end.py'), '--stage', 'refit',
                        '--output-dir', directory, *run_args(run)], gpu, os.path.join(log_dir, f'{run}_refit.log'))
    log(f"end refit {run} exit {code}")
    if code != 0:
        raise RuntimeError(f"refit 이 실패했다 — {log_dir}/{run}_refit.log")
    check_refit_checkpoint(path, end_epoch)
    return end_epoch


def evaluate_stage2(root, setting, log_dir, control=None):
    """한 설정 위에서 stage 2 후보를 재고 그 선택 표를 돌려준다.

    설정을 고르기 전에는 설정마다 `<설정>/stage2` 에 gated 만 잰다.
    고른 설정은 `control` 의 대조까지 같은 절차로 맞춰 gate-off 는 `stage2`, 얼린 gate 는 `stage2_gatefrozen` 에 낸다.
    `evaluate_gated_stacking.py` 는 대조를 종류와 무관하게 `gate_off` 자리에 적으므로, 얼린 gate 의 표에서도 대조 열 이름은 `gate_off` 다.
    """
    command = [sys.executable, script('evaluate_gated_stacking.py'), '--stage1-dir', os.path.join(root, setting)]
    if control:
        name = STAGE2_DIR_NAME if control == 'gate_off' else STAGE2_DIR_NAME + CONTROLS[control][0]
        output_dir, log_name = os.path.join(root, name), f'{name}.log'
        command += ['--gate-off-dir', os.path.join(root, setting + CONTROLS[control][0])]
    else:
        output_dir, log_name = os.path.join(root, setting, STAGE2_DIR_NAME), f'stage2_{setting}.log'
    code = run_command([*command, '--output-dir', output_dir], None, os.path.join(log_dir, log_name))
    if code != 0:
        raise RuntimeError(f"stage 2 선택이 실패했다 — {log_dir}/{log_name}")
    return pd.read_csv(os.path.join(output_dir, STAGE2_SELECTION_CSV_NAME))


def proposed_selection_row(stage2_of_setting, chosen):
    """제안 모델의 선택 결과. 후보는 설정 × stage 2 후보 전부다."""
    candidates = pd.concat([table.assign(model=f'{name} · ' + table['model'], selected=table['selected'] & (name == chosen))
                            for name, table in stage2_of_setting.items()], ignore_index=True)
    return selection_row('Proposed (stage 2)', candidates)


def print_table(title, table):
    print(f"\n--- {title} ---")
    print(table.to_string(index=False, float_format=lambda value: f'{value:.4f}'))


def run(args, root, log_dir):
    log(f"--- gated 탐색 시작: {root} · 단계 {' '.join(args.steps)} · GPU {' '.join(args.gpus)} ---")
    runner = fold_runner(root, log_dir)

    if 'pilot' in args.steps:
        baseline = baseline_score(args.baseline_dir or os.path.join(os.path.dirname(root), 'gated_search', 'default'))
        jobs = pending_jobs(root, [PILOT_SETTING, gate_off(PILOT_SETTING)])
        log(f"pilot: 남은 fold job {len(jobs)}개")
        run_jobs(jobs, args.gpus, runner)
        comparison = gate_comparison(root, PILOT_SETTING)
        comparison.to_csv(os.path.join(root, PILOT_CSV_NAME), index=False)
        print_table("pilot: 기본값 대 gate-off (fold held-out macro-AUROC)", comparison)
        print_table("pilot: 기본값의 gate 진단",
                    pd.read_csv(os.path.join(root, PILOT_SETTING, GATE_DIAGNOSTICS_CSV_NAME)))
        passed = judge_pilot(comparison, baseline)
        log(f"G1 {'통과' if passed else '미달'}: 처음 구조 기본값 {baseline:.4f}")
        if not passed:
            log("G1 을 못 넘어 뒤 단계를 돌지 않는다")
            return

    if 'folds' in args.steps:
        jobs = pending_jobs(root, [name for name, _ in SETTINGS])
        log(f"남은 fold job {len(jobs)}개")
        run_jobs(jobs, args.gpus, runner)

    if not set(args.steps) & {'select', 'gateoff', 'refit', 'stage2', 'gatefrozen'}:
        return
    log("설정마다 stage 2 를 잰다")
    stage2_of_setting = {name: evaluate_stage2(root, name, log_dir) for name, _ in SETTINGS}
    stage1, chosen = select_setting(stage1_table(root), stage2_of_setting)
    stage1.to_csv(os.path.join(root, STAGE1_SELECTION_CSV_NAME), index=False)
    print_table("stage 1 설정 (fold held-out 지표, 그 위에서 고른 stage 2)", stage1)
    log(f"고른 stage 1 설정: {chosen}")
    selections = [selection_row('Gated fusion-MLP (stage 1)', stage1.rename(columns={'setting': 'model'})),
                  proposed_selection_row(stage2_of_setting, chosen)]

    if 'gateoff' in args.steps:
        jobs = pending_jobs(root, [gate_off(chosen)])
        log(f"gate-off: 남은 fold job {len(jobs)}개")
        run_jobs(jobs, args.gpus, runner)
        ablation = gate_comparison(root, chosen)
        ablation.to_csv(os.path.join(root, GATE_ABLATION_CSV_NAME), index=False)
        print_table(f"{chosen} 대 gate-off (fold held-out macro-AUROC)", ablation)

    def refit_runner(name, gpu):
        try:
            log(f"{name} 의 refit 종료 epoch: {refit(root, name, gpu, log_dir)}")
        except RuntimeError as error:
            log(str(error))
            return 1
        return 0

    if 'refit' in args.steps:
        run_jobs([chosen, gate_off(chosen)], args.gpus, refit_runner)

    if 'stage2' in args.steps:
        print_table("stage 2 후보 (fold held-out macro-AUROC)", evaluate_stage2(root, chosen, log_dir, control='gate_off'))

    if 'gatefrozen' in args.steps:
        jobs = pending_jobs(root, [gate_frozen(chosen)])
        log(f"얼린 gate: 남은 fold job {len(jobs)}개")
        run_jobs(jobs, args.gpus, runner)
        frozen = gate_comparison(root, chosen, 'gate_frozen')
        frozen.to_csv(os.path.join(root, GATE_FROZEN_CSV_NAME), index=False)
        print_table(f"{chosen} 대 얼린 gate (fold held-out macro-AUROC)", frozen)
        log(f"G3 {'통과' if judge_gate_learning(frozen) else '미달'}")
        run_jobs([gate_frozen(chosen)], args.gpus, refit_runner)
        print_table("얼린 gate 를 대조로 둔 stage 2 후보 (fold held-out macro-AUROC)",
                    evaluate_stage2(root, chosen, log_dir, control='gate_frozen'))

    selection = pd.DataFrame(selections)
    selection.to_csv(os.path.join(root, SELECTION_CSV_NAME), index=False)
    print_table("선택", selection)


def main():
    args = parse_args()
    dataset_name = os.path.basename(os.path.dirname(default_features_path(Config.CLASSIFICATION_MODE)))
    root = os.path.abspath(args.output_dir or os.path.join(Config.BASE_OUTPUT_DIR, dataset_name, 'gated_search_modal'))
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
