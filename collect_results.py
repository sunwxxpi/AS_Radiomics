"""manifest 가 가리키는 정본 run 들에서 test · development 결과를 읽어 실험마다 한 디렉토리로 모은다.

원본 run 디렉토리는 읽기만 한다. 실험 디렉토리 아래 `test/` · `development/` · `sources.csv` 는 돌릴 때마다 지우고 다시 만드니 손으로 고친 파일을 거기 두지 않는다.
통계는 `comparison` 이 false 가 아닌 갈래로만 내서, 짝비교용 팔을 표에 같이 실어도 Δ 검정의 비교 대상 수가 안 늘어난다.
"""

import argparse
import datetime
import json
import os
import shutil
import sys

import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from analyze_statistics import analyze, parse_manifest
from evaluate_end_to_end_stage2 import STAGE1_HEAD_NAME
from stats.metrics import CLASS_LABELS, metrics_from_predictions, predicted_indices
from stats.probability_loader import load_sources
from trainer.branches import file_sha256

DEFAULT_MANIFEST = os.path.join('results', 'manifest.json')
DEFAULT_OUTPUT_ROOT = 'results'

TEST_DIR_NAME = 'test'
DEVELOPMENT_DIR_NAME = 'development'
STATS_DIR_NAME = 'stats'
SOURCES_CSV_NAME = 'sources.csv'

# stage 1 sweep 표에 싣는 설정 열. fold 기록 CSV 에 fold 마다 같은 값으로 적혀 있다.
STAGE1_SETTING_COLUMNS = ('learning_rate', 'backbone_lr_ratio', 'weight_decay', 'dropout', 'random_seed')
STAGE2_METRIC_COLUMNS = ('accuracy_mean', 'macro_f1_mean', 'macro_auroc_mean')


class SourceLog:
    """읽은 파일마다 어느 절의 무엇이었는지와 sha256 을 남긴다."""

    def __init__(self):
        self.rows = []

    def note(self, section, name, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{section} · {name}: 파일이 없다: {path}")
        self.rows.append({'section': section, 'name': name, 'path': path, 'sha256': file_sha256(path)})

    def read_csv(self, section, name, path):
        self.note(section, name, path)
        return pd.read_csv(path)

    def frame(self, collected_at):
        frame = pd.DataFrame(self.rows)
        frame['collected_at'] = collected_at
        return frame


def write_csv(frame, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frame.to_csv(path, index=False)
    print(f"  저장: {path} ({len(frame)} 행)")


def collect_test(test, output_dir, log):
    """갈래별 test 확률을 읽어 예측 · 확률 · 지표 표와 통계 다섯 표를 쓴다."""
    everything = parse_manifest(test)
    comparison = parse_manifest({**test, 'sources': [s for s in test['sources'] if s.get('comparison', True)]})
    comparison_names = {spec.name for spec in comparison['specs']}

    tables = load_sources(everything['specs'])
    for spec in everything['specs']:
        log.note('test', spec.name, spec.path)

    reference = tables[0]
    predictions = pd.DataFrame({'case_id': reference.case_ids,
                                'true_label': [CLASS_LABELS[i] for i in reference.y_true]})
    probability_rows = []
    metric_rows = []
    for table in tables:
        predicted = predicted_indices(table.y_proba)
        predictions[table.name] = [CLASS_LABELS[i] for i in predicted]
        for case_id, label, probabilities in zip(table.case_ids, table.y_true, table.y_proba):
            probability_rows.append({'case_id': case_id, 'true_label': CLASS_LABELS[label], 'model': table.name,
                                     **dict(zip(CLASS_LABELS, probabilities))})
        overall = metrics_from_predictions(table.y_true, table.y_proba)['overall']
        metric_rows.append({'model': table.name, 'n_cases': len(table.case_ids), **overall,
                            'in_comparison': table.name in comparison_names})

    write_csv(predictions, os.path.join(output_dir, 'predictions.csv'))
    write_csv(pd.DataFrame(probability_rows), os.path.join(output_dir, 'probabilities.csv'))
    write_csv(pd.DataFrame(metric_rows), os.path.join(output_dir, 'metrics.csv'))

    comparison_tables = [table for table in tables if table.name in comparison_names]
    for filename, frame in analyze(comparison, comparison_tables).items():
        write_csv(frame, os.path.join(output_dir, STATS_DIR_NAME, filename))

    return comparison_names


def rename_models(frame, rename, what):
    unknown = sorted(set(rename) - set(frame['model']))
    if unknown:
        raise ValueError(f"{what}: rename 의 이름이 표에 없다: {', '.join(unknown)}")
    return frame.assign(model=frame['model'].map(lambda name: rename.get(name, name)))


def collect_development(development, comparison_names, output_dir, log):
    """계측기의 여섯 갈래 표, stage 2 격자, stage 1 sweep 을 한 자리에 쓴다."""
    rename = development.get('rename', {})
    evaluation = development['evaluation']

    summary = rename_models(log.read_csv('development', 'summary', os.path.join(evaluation, 'summary.csv')), rename, 'summary')
    if set(summary['model']) != comparison_names:
        raise ValueError(f"development 의 갈래 {sorted(summary['model'])} 와 test 의 비교 갈래 {sorted(comparison_names)} 가 다르다")
    write_csv(summary, os.path.join(output_dir, 'metrics.csv'))

    fold_metrics = rename_models(log.read_csv('development', 'fold_metrics', os.path.join(evaluation, 'fold_metrics.csv')),
                                 rename, 'fold_metrics')
    write_csv(fold_metrics, os.path.join(output_dir, 'fold_metrics.csv'))

    grid_dir = development['stage2_grid']
    proposed = development['proposed_candidate']
    grid = log.read_csv('stage2_grid', 'summary', os.path.join(grid_dir, 'stage2_summary.csv'))
    if proposed not in set(grid['model']):
        raise ValueError(f"stage 2 격자에 제안 후보가 없다: {proposed}")
    grid = grid.sort_values('macro_auroc_mean', ascending=False, kind='stable').reset_index(drop=True)
    grid.insert(0, 'rank', range(1, len(grid) + 1))
    grid.insert(1, 'proposed', grid['model'] == proposed)
    write_csv(grid, os.path.join(output_dir, 'stage2_grid.csv'))
    write_csv(log.read_csv('stage2_grid', 'optimism', os.path.join(grid_dir, 'stage2_optimism.csv')),
              os.path.join(output_dir, 'stage2_optimism.csv'))

    sweep_rows = [stage1_sweep_row(entry, proposed, log) for entry in development['stage1_sweeps']]
    write_csv(pd.DataFrame(sweep_rows), os.path.join(output_dir, 'stage1_sweep.csv'))


def stage1_sweep_row(entry, proposed, log):
    """sweep 한 벌의 설정과, 그 위에서 잰 stage 1 헤드 · 제안 후보의 development 평균."""
    tag = entry['tag']
    run = entry['run']
    stage2_eval = entry.get('stage2_eval', os.path.join(run, 'stage2_eval'))

    epochs = log.read_csv('stage1_sweep', f'{tag} folds', os.path.join(run, 'gated_fold_best_epochs.csv'))
    settings = epochs[list(STAGE1_SETTING_COLUMNS)].drop_duplicates()
    if len(settings) != 1:
        raise ValueError(f"{tag}: fold 마다 설정이 다르다:\n{settings}")

    summary = log.read_csv('stage1_sweep', f'{tag} stage2', os.path.join(stage2_eval, 'stage2_summary.csv'))
    by_model = summary.set_index('model')
    missing = [name for name in (STAGE1_HEAD_NAME, proposed) if name not in by_model.index]
    if missing:
        raise ValueError(f"{tag}: stage2_summary 에 없는 행: {missing}")

    row = {'tag': tag, **settings.to_dict('records')[0]}
    for prefix, name in (('head', STAGE1_HEAD_NAME), ('proposed', proposed)):
        for column in STAGE2_METRIC_COLUMNS:
            row[f'{prefix}_{column.removesuffix("_mean")}'] = by_model.at[name, column]
    row['delta_macro_auroc'] = row['proposed_macro_auroc'] - row['head_macro_auroc']
    row['n_candidates'] = len(summary) - 1
    return row


def collect_experiment(name, spec, output_root):
    output_dir = os.path.join(output_root, name)
    print(f"[{name}] → {output_dir}")
    for stale in (TEST_DIR_NAME, DEVELOPMENT_DIR_NAME):
        shutil.rmtree(os.path.join(output_dir, stale), ignore_errors=True)

    log = SourceLog()
    comparison_names = collect_test(spec['test'], os.path.join(output_dir, TEST_DIR_NAME), log)
    if 'development' in spec:
        collect_development(spec['development'], comparison_names, os.path.join(output_dir, DEVELOPMENT_DIR_NAME), log)

    collected_at = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    write_csv(log.frame(collected_at), os.path.join(output_dir, SOURCES_CSV_NAME))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default=DEFAULT_MANIFEST, help='실험 이름마다 정본 run 경로를 적은 JSON')
    parser.add_argument('--output-root', default=DEFAULT_OUTPUT_ROOT, help='실험 디렉토리를 만들 자리')
    args = parser.parse_args()

    with open(args.manifest, encoding='utf-8') as handle:
        manifest = json.load(handle)
    if not manifest:
        raise ValueError(f"{args.manifest} 에 실험이 하나도 없다")

    for name, spec in manifest.items():
        collect_experiment(name, spec, args.output_root)


if __name__ == '__main__':
    main()
