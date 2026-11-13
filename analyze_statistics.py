"""저장된 test 확률만 읽어 표에 들어갈 95% CI 와 제안 모델 대비 Δ macro-AUROC 검정을 낸다.

manifest 가 갈래마다 어느 CSV 의 어느 열을 읽을지 적고, 이 스크립트는 그 확률만 본다 — test 영상도 모델도 다시 열지 않는다.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from stats.metrics import CLASS_LABELS, N_CLASSES, metrics_from_predictions
from stats.probability_loader import SourceSpec, load_sources
from stats.resampling import (
    holm_bonferroni,
    percentile_ci,
    stratified_resample_indices,
    two_sided_p_value,
)

OVERALL_METRICS = ('accuracy', 'macro_f1', 'macro_auroc')
CLASSWISE_METRICS = ('sensitivity', 'specificity', 'precision', 'f1', 'auroc')
AGREEMENT_METRICS = ('exact_agreement', 'cohen_kappa', 'quadratic_weighted_kappa')


def read_manifest(path):
    """갈래별 확률 CSV 위치와 부트스트랩 설정이 적힌 manifest 파일."""
    with open(path, encoding='utf-8') as handle:
        return parse_manifest(json.load(handle))


def parse_manifest(manifest):
    """manifest 의 dict 를 갈래 명세와 부트스트랩 설정으로 푼다.

    `proposed` 는 Δ 와 p 값의 기준이 되는 갈래 이름이고 `sources` 의 이름 중 하나여야 한다.
    `confidence` 는 구간의 신뢰수준, `alpha` 는 유의 판정의 경계다 — 둘은 서로 다른 값을 가질 수 있다.
    """
    specs = [SourceSpec(name=entry['name'], layout=entry['layout'], path=entry['path'],
                        model=entry.get('model'), features=entry.get('features'))
             for entry in manifest['sources']]

    names = [spec.name for spec in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"manifest 의 갈래 이름이 중복된다: {names}")

    proposed = manifest['proposed']
    if proposed not in names:
        raise ValueError(f"proposed '{proposed}' 가 sources 에 없다: {names}")

    return {
        'specs': specs,
        'proposed': proposed,
        'n_bootstrap': int(manifest.get('n_bootstrap', 2000)),
        'random_state': int(manifest.get('random_state', 42)),
        'confidence': _fraction(manifest, 'confidence', 0.95),
        'alpha': _fraction(manifest, 'alpha', 0.05),
    }


def _fraction(manifest, key, default):
    """0 과 1 사이여야 하는 설정값. alpha 가 1 이면 모든 비교가 유의로 찍힌다."""
    value = float(manifest.get(key, default))
    if not 0.0 < value < 1.0:
        raise ValueError(f"{key} 는 0 과 1 사이여야 한다: {value}")
    return value


def bootstrap_distributions(table, indices):
    """재표본마다의 지표 분포. 세 묶음 모두 같은 재표본 위에서 나온다."""
    n_bootstrap = len(indices)
    overall = {metric: np.empty(n_bootstrap) for metric in OVERALL_METRICS}
    classwise = {metric: np.empty((n_bootstrap, N_CLASSES)) for metric in CLASSWISE_METRICS}
    agreement = {metric: np.empty(n_bootstrap) for metric in AGREEMENT_METRICS}

    for draw, rows in enumerate(indices):
        computed = metrics_from_predictions(table.y_true[rows], table.y_proba[rows])
        for metric in OVERALL_METRICS:
            overall[metric][draw] = computed['overall'][metric]
        for metric in CLASSWISE_METRICS:
            classwise[metric][draw] = computed['classwise'][metric]
        for metric in AGREEMENT_METRICS:
            agreement[metric][draw] = computed['agreement'][metric]

    return {'overall': overall, 'classwise': classwise, 'agreement': agreement}


def overall_rows(tables, point, draws, confidence):
    rows = []
    for table in tables:
        for metric in OVERALL_METRICS:
            low, high = percentile_ci(draws[table.name]['overall'][metric], confidence)
            rows.append({'model': table.name, 'metric': metric,
                         'value': point[table.name]['overall'][metric], 'ci_low': low, 'ci_high': high})
    return pd.DataFrame(rows)


def classwise_rows(tables, point, draws, confidence):
    rows = []
    for table in tables:
        for metric in CLASSWISE_METRICS:
            values = point[table.name]['classwise'][metric]
            samples = draws[table.name]['classwise'][metric]
            for index, label in enumerate(CLASS_LABELS):
                low, high = percentile_ci(samples[:, index], confidence)
                rows.append({'model': table.name, 'severity': label, 'metric': metric,
                             'value': float(values[index]), 'ci_low': low, 'ci_high': high})
            low, high = percentile_ci(samples.mean(axis=1), confidence)
            rows.append({'model': table.name, 'severity': 'macro', 'metric': metric,
                         'value': float(values.mean()), 'ci_low': low, 'ci_high': high})
    return pd.DataFrame(rows)


def agreement_rows(tables, point, draws, confidence):
    rows = []
    for table in tables:
        for metric in AGREEMENT_METRICS:
            low, high = percentile_ci(draws[table.name]['agreement'][metric], confidence)
            rows.append({'model': table.name, 'measure': metric,
                         'value': point[table.name]['agreement'][metric], 'ci_low': low, 'ci_high': high})
    return pd.DataFrame(rows)


def comparison_rows(tables, point, draws, proposed, alpha, confidence):
    """제안 모델 대비 Δ macro-AUROC 와 Holm–Bonferroni 조정 p 값.

    Δ 는 동일 재표본에서 뺀 값이고, 조정은 제안 모델을 뺀 비교 대상 수만큼 걸린다.
    쓴 `alpha` 를 행마다 같이 적는다 — `significant` 만으로는 어느 경계로 판정했는지 표에서 알 수 없다.
    """
    reference = draws[proposed]['overall']['macro_auroc']
    comparators = [table.name for table in tables if table.name != proposed]

    deltas = {name: point[proposed]['overall']['macro_auroc'] - point[name]['overall']['macro_auroc']
              for name in comparators}
    differences = {name: reference - draws[name]['overall']['macro_auroc'] for name in comparators}
    p_values = [two_sided_p_value(differences[name]) for name in comparators]
    adjusted = holm_bonferroni(p_values) if comparators else np.empty(0)

    rows = []
    for table in tables:
        if table.name == proposed:
            rows.append({'model': table.name, 'macro_auroc': point[table.name]['overall']['macro_auroc'],
                         'delta_macro_auroc': np.nan, 'delta_ci_low': np.nan, 'delta_ci_high': np.nan,
                         'p_value': np.nan, 'p_adjusted': np.nan, 'alpha': alpha, 'significant': 'reference'})
            continue
        position = comparators.index(table.name)
        low, high = percentile_ci(differences[table.name], confidence)
        rows.append({'model': table.name, 'macro_auroc': point[table.name]['overall']['macro_auroc'],
                     'delta_macro_auroc': deltas[table.name], 'delta_ci_low': low, 'delta_ci_high': high,
                     'p_value': p_values[position],
                     'p_adjusted': float(adjusted[position]), 'alpha': alpha,
                     'significant': 'Y' if adjusted[position] <= alpha else 'N'})
    return pd.DataFrame(rows)


def paired_rows(tables, pairs, n_bootstrap, random_state, confidence):
    """짝마다 두 갈래의 세 지표와 구간, `model − reference` 의 차이와 그 구간 · 양측 p 값.

    `pairs` 의 항목은 `name` · `model` · `reference` 와, 있으면 그 케이스만 남기는 `cases` 다.
    전체 케이스의 짝은 `analyze` 와 같은 재표본을 쓰고, 부분집합은 남긴 케이스 위에서 클래스별로 다시 뽑는다.
    """
    by_name = {table.name: table for table in tables}
    computed = {}

    def overall(table, keep, indices):
        key = (table.name, keep.tobytes())
        if key not in computed:
            y_true, proba = table.y_true[keep], table.y_proba[keep]
            draws = np.array([[metrics_from_predictions(y_true[drawn], proba[drawn])['overall'][metric]
                               for metric in OVERALL_METRICS] for drawn in indices])
            computed[key] = metrics_from_predictions(y_true, proba)['overall'], draws
        return computed[key]

    rows = []
    for pair in pairs:
        unknown = [pair[role] for role in ('model', 'reference') if pair[role] not in by_name]
        if unknown:
            raise ValueError(f"{pair['name']}: 읽은 갈래에 없는 이름: {', '.join(unknown)}")
        model, reference = by_name[pair['model']], by_name[pair['reference']]
        keep = np.ones(len(model.case_ids), dtype=bool)
        if pair.get('cases') is not None:
            keep = np.isin(model.case_ids, np.asarray(list(pair['cases']), dtype=object))
            if not keep.any():
                raise ValueError(f"{pair['name']}: 부분집합에 남는 케이스가 없다")
        indices = stratified_resample_indices(model.y_true[keep], n_bootstrap, random_state)
        (model_point, model_draws), (reference_point, reference_draws) = (overall(table, keep, indices)
                                                                          for table in (model, reference))
        differences = model_draws - reference_draws
        for position, metric in enumerate(OVERALL_METRICS):
            low, high = percentile_ci(differences[:, position], confidence)
            model_low, model_high = percentile_ci(model_draws[:, position], confidence)
            reference_low, reference_high = percentile_ci(reference_draws[:, position], confidence)
            rows.append({'pair': pair['name'], 'model': model.name, 'reference': reference.name,
                         'n_cases': int(keep.sum()), 'metric': metric, 'model_value': model_point[metric],
                         'model_ci_low': model_low, 'model_ci_high': model_high,
                         'reference_value': reference_point[metric], 'reference_ci_low': reference_low,
                         'reference_ci_high': reference_high,
                         'delta': model_point[metric] - reference_point[metric], 'ci_low': low, 'ci_high': high,
                         'p_value': two_sided_p_value(differences[:, position])})
    return pd.DataFrame(rows)


def source_rows(specs, tables):
    return pd.DataFrame([{'model': spec.name, 'layout': spec.layout, 'path': spec.path,
                          'model_column': spec.model or '', 'features': spec.features or '',
                          'n_cases': len(table.case_ids)}
                         for spec, table in zip(specs, tables)])


def analyze(manifest, tables):
    """읽어 둔 갈래 표들 위에서 다섯 결과표를 만든다. 키가 저장할 파일명이다."""
    reference = tables[0]
    indices = stratified_resample_indices(reference.y_true, manifest['n_bootstrap'], manifest['random_state'])

    point = {table.name: metrics_from_predictions(table.y_true, table.y_proba) for table in tables}
    draws = {table.name: bootstrap_distributions(table, indices) for table in tables}

    return {
        'overall_metrics.csv': overall_rows(tables, point, draws, manifest['confidence']),
        'classwise_metrics.csv': classwise_rows(tables, point, draws, manifest['confidence']),
        'agreement.csv': agreement_rows(tables, point, draws, manifest['confidence']),
        'auroc_comparison.csv': comparison_rows(tables, point, draws, manifest['proposed'], manifest['alpha'],
                                                manifest['confidence']),
        'sources.csv': source_rows(manifest['specs'], tables),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, help='갈래별 확률 CSV 위치를 적은 JSON')
    parser.add_argument('--output-dir', required=True, help='결과 CSV 를 쓸 디렉토리')
    args = parser.parse_args()

    manifest = read_manifest(args.manifest)
    tables = load_sources(manifest['specs'])
    reference = tables[0]

    print(f"갈래 {len(tables)}개 · test {len(reference.case_ids)}건 · "
          f"부트스트랩 {manifest['n_bootstrap']}회 (seed {manifest['random_state']})")
    print(f"제안 모델: {manifest['proposed']}")
    distribution = np.bincount(reference.y_true, minlength=N_CLASSES)
    print("  정답 분포: " + ", ".join(f"{label}={count}" for label, count in zip(CLASS_LABELS, distribution)))

    outputs = analyze(manifest, tables)

    os.makedirs(args.output_dir, exist_ok=True)
    for filename, frame in outputs.items():
        frame.to_csv(os.path.join(args.output_dir, filename), index=False)
        print(f"  저장: {os.path.join(args.output_dir, filename)} ({len(frame)} 행)")

    print()
    print(outputs['auroc_comparison.csv'].to_string(index=False))


if __name__ == '__main__':
    main()
