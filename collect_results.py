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

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from analyze_statistics import analyze, paired_rows, parse_manifest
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
# 이미 남아 있는 stage2_summary.csv 에 적힌 stage 1 헤드 행 이름이라, 바꾸면 그 sweep 을 못 읽는다.
STAGE1_HEAD_NAME = 'stage 1 head'
MASK_FILE_SUFFIX = '.nii.gz'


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


def subset_cases(name, entry, case_ids, log):
    """`keep_column` 이 참인 test 케이스. `case_column` 은 마스크 파일명이고 확장자를 뗀 것이 `case_id` 다.

    test 케이스가 표에 하나라도 없으면 멈춘다. 이름이 어긋난 표는 조용히 빈 부분집합을 낸다.
    """
    frame = log.read_csv('test', f'subset {name}', entry['path'])
    keep = frame.set_index(frame[entry['case_column']].str.removesuffix(MASK_FILE_SUFFIX))[entry['keep_column']]
    missing = sorted(set(case_ids) - set(keep.index))
    if missing or keep.index.duplicated().any():
        raise ValueError(f"부분집합 {name}: {entry['path']} 에 test 케이스 {len(missing)}건이 없거나 케이스가 중복된다")
    kept = keep.loc[list(case_ids)].astype(bool)
    return kept.index[kept.to_numpy()].to_numpy()


def collect_test(test, output_dir, log):
    """갈래별 test 확률을 읽어 예측 · 확률 · 지표 표와 통계 표를 쓴다.

    `pairs` 가 있으면 짝마다 세 지표의 차이를 따로 낸다. 짝은 `comparison` 이 false 인 갈래도 쓸 수 있고 Holm 조정에 들어가지 않는다.
    """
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

    if test.get('pairs'):
        subsets = {name: subset_cases(name, entry, reference.case_ids, log)
                   for name, entry in test.get('subsets', {}).items()}
        pairs = [{**pair, 'cases': subsets[pair['subset']] if 'subset' in pair else None} for pair in test['pairs']]
        write_csv(paired_rows(tables, pairs, comparison['n_bootstrap'], comparison['random_state'],
                              comparison['confidence']),
                  os.path.join(output_dir, STATS_DIR_NAME, 'paired_differences.csv'))

    return comparison_names


def rename_models(frame, rename, what):
    unknown = sorted(set(rename) - set(frame['model']))
    if unknown:
        raise ValueError(f"{what}: rename 의 이름이 표에 없다: {', '.join(unknown)}")
    return frame.assign(model=frame['model'].map(lambda name: rename.get(name, name)))


def replace_stage2_models(summary, folds, grid, grid_folds, replacements):
    """최종 모델은 이름뿐 아니라 요약과 모든 fold 행을 같은 실행에서 가져온다."""
    summary, folds = summary.copy(), folds.copy()
    for target, source in replacements.items():
        old = summary['model'] == target
        selected = grid.loc[grid['model'] == source]
        old_folds = folds.loc[folds['model'] == target].set_index('fold').sort_index()
        new_folds = grid_folds.loc[grid_folds['model'] == source].set_index('fold').sort_index()
        if old.sum() != 1 or len(selected) != 1:
            raise ValueError(f"stage 2 교체 행이 없거나 중복이다: {target} / {source}")
        if (old_folds.empty or not old_folds.index.is_unique or not new_folds.index.is_unique
                or not old_folds.index.equals(new_folds.index)
                or not old_folds['n'].equals(new_folds['n'])):
            raise ValueError(f"stage 2 교체 전후 fold 배정 또는 표본 수가 다르다: {target}")
        summary.loc[old, :] = selected.assign(model=target)[summary.columns].to_numpy()
        folds = pd.concat([folds.loc[folds['model'] != target],
                           new_folds.reset_index().assign(model=target)[folds.columns]], ignore_index=True)
    return summary, folds


def validate_development(summary, folds, comparison_names):
    if not summary['model'].is_unique or set(summary['model']) != comparison_names:
        raise ValueError('development 요약과 test 비교 모델이 다르거나 중복이다')
    if set(folds['model']) != comparison_names or folds.duplicated(['model', 'fold']).any():
        raise ValueError('development fold 모델이 다르거나 중복이다')
    counts = folds.pivot(index='fold', columns='model', values='n')
    if counts.empty or counts.isna().any().any() or not counts.eq(counts.iloc[:, 0], axis=0).all().all():
        raise ValueError('development 모델별 fold 또는 표본 수가 다르다')
    metrics = [column.removesuffix('_mean') for column in STAGE2_METRIC_COLUMNS]
    if not np.isfinite(folds[metrics].to_numpy()).all():
        raise ValueError('development fold 지표에 유한하지 않은 값이 있다')
    grouped = folds.groupby('model')[metrics]
    expected = grouped.mean().add_suffix('_mean').join(grouped.std(ddof=1).add_suffix('_sd'))
    actual = summary.set_index('model').loc[expected.index, expected.columns]
    if not np.allclose(actual, expected, rtol=0, atol=1e-12):
        raise ValueError('development 요약이 fold 평균 또는 표준편차와 다르다')


def criteria_margins(summary, proposed):
    """C1 세 차이와 C2 차이를 기록한다. 동률은 통과가 아니다."""
    single = ['Radiomics-only', 'Deep-learning-only']
    values = summary.set_index('model')
    if (len(values) != 6 or not values.index.is_unique or proposed in single
            or proposed not in values.index or not set(single) <= set(values.index)
            or not np.isfinite(values[list(STAGE2_METRIC_COLUMNS)].to_numpy()).all()):
        raise ValueError('C1/C2 판정에는 유한한 지표를 가진 여섯 비교 모델이 필요하다')
    rows = []
    for column in STAGE2_METRIC_COLUMNS:
        comparator = values.drop(index=proposed)[column].idxmax()
        delta = float(values.at[proposed, column] - values.at[comparator, column])
        rows.append({'criterion': 'C1', 'metric': column.removesuffix('_mean'),
                     'model': proposed, 'comparator': comparator, 'margin': delta, 'passed': delta > 0})
    column = 'macro_auroc_mean'
    weakest = values.drop(index=single)[column].idxmin()
    strongest = values.loc[single, column].idxmax()
    delta = float(values.at[weakest, column] - values.at[strongest, column])
    rows.append({'criterion': 'C2', 'metric': 'macro_auroc', 'model': weakest,
                 'comparator': strongest, 'margin': delta, 'passed': delta > 0})
    return pd.DataFrame(rows)


def collect_development(development, comparison_names, output_dir, log):
    """계측기의 여섯 갈래 표와 `tables` 의 표를 한 자리에 쓴다. `stage2_grid` 가 있는 실험은 그 격자와 stage 1 sweep 도 쓴다."""
    evaluation = development['evaluation']
    for name, path in development.get('tables', {}).items():
        write_csv(log.read_csv('development', name, path), os.path.join(output_dir, f'{name}.csv'))
    if 'stage2_grid' not in development:
        summary = log.read_csv('development', 'summary', os.path.join(evaluation, 'summary.csv'))
        fold_metrics = log.read_csv('development', 'fold_metrics', os.path.join(evaluation, 'fold_metrics.csv'))
        validate_development(summary, fold_metrics, comparison_names)
        write_csv(summary, os.path.join(output_dir, 'metrics.csv'))
        write_csv(fold_metrics, os.path.join(output_dir, 'fold_metrics.csv'))
        write_csv(criteria_margins(summary, development['proposed_model']), os.path.join(output_dir, 'criteria.csv'))
        return

    rename = development.get('rename', {})

    original_summary = log.read_csv('development', 'summary', os.path.join(evaluation, 'summary.csv'))
    original_folds = log.read_csv('development', 'fold_metrics', os.path.join(evaluation, 'fold_metrics.csv'))
    summary = rename_models(original_summary, rename, 'summary')
    fold_metrics = rename_models(original_folds, rename, 'fold_metrics')

    grid_dir = development['stage2_grid']
    proposed = development['proposed_candidate']
    grid = log.read_csv('stage2_grid', 'summary', os.path.join(grid_dir, 'stage2_summary.csv'))
    if proposed not in set(grid['model']):
        raise ValueError(f"stage 2 격자에 제안 후보가 없다: {proposed}")
    replacements = development.get('stage2_models', {})
    if replacements:
        grid_folds = log.read_csv('stage2_grid', 'fold_metrics', os.path.join(grid_dir, 'stage2_fold_metrics.csv'))
        summary, fold_metrics = replace_stage2_models(summary, fold_metrics, grid, grid_folds, replacements)
    validate_development(summary, fold_metrics, comparison_names)
    if replacements:
        write_csv(original_summary, os.path.join(output_dir, 'legacy_metrics.csv'))
        write_csv(original_folds, os.path.join(output_dir, 'legacy_fold_metrics.csv'))
    write_csv(summary, os.path.join(output_dir, 'metrics.csv'))
    write_csv(fold_metrics, os.path.join(output_dir, 'fold_metrics.csv'))
    if development.get('proposed_model'):
        write_csv(criteria_margins(summary, development['proposed_model']), os.path.join(output_dir, 'criteria.csv'))
    source_rows = []
    for name in summary['model']:
        is_stage2 = name in replacements
        original_name = next((old for old, new in rename.items() if new == name), name)
        source_rows.append({'model': name, 'source_model': replacements.get(name, original_name),
                            'summary_path': os.path.join(grid_dir if is_stage2 else evaluation,
                                                         'stage2_summary.csv' if is_stage2 else 'summary.csv'),
                            'fold_metrics_path': os.path.join(grid_dir if is_stage2 else evaluation,
                                                              'stage2_fold_metrics.csv' if is_stage2 else 'fold_metrics.csv')})
    write_csv(pd.DataFrame(source_rows), os.path.join(output_dir, 'model_sources.csv'))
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
    parser.add_argument('--experiment', default=None, help='이 이름의 실험만 모은다 (기본: manifest 의 전부)')
    args = parser.parse_args()

    with open(args.manifest, encoding='utf-8') as handle:
        manifest = json.load(handle)
    if not manifest:
        raise ValueError(f"{args.manifest} 에 실험이 하나도 없다")

    if args.experiment and args.experiment not in manifest:
        raise ValueError(f"{args.manifest} 에 없는 실험이다: {args.experiment}")
    for name, spec in manifest.items():
        if args.experiment in (None, name):
            collect_experiment(name, spec, args.output_root)


if __name__ == '__main__':
    main()
