"""stats 계층 자체 점검. 저장소 루트에서 `python stats/self_check.py` 로 돌리고, 실패가 하나라도 있으면 종료코드 1 이다.

합성 확률 CSV 를 네 레이아웃으로 만들어 지표를 sklearn 과 대조하고, 짝이 어긋난 입력이 조용히 통과하지 않는지 확인한다.
실제 산출물이 없어도 돌아가므로 계층을 고친 자리에서 바로 확인할 수 있다.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from stats.metrics import CLASS_LABELS, metrics_from_predictions, predicted_indices
from stats.probability_loader import SourceSpec, load_source, load_sources
from stats.resampling import (
    holm_bonferroni,
    percentile_ci,
    stratified_resample_indices,
    two_sided_p_value,
)

# test 83 의 실제 클래스 분포. 계층 부트스트랩이 이 수를 유지하는지 보는 기준이 된다.
TEST_CLASS_COUNTS = {0: 18, 1: 23, 2: 42}

# 진입점 end-to-end 는 재현성과 배선만 보므로 2,000회를 다 돌 필요가 없다.
CHECK_BOOTSTRAP = 500

FAILURES = []


def check(name, passed, detail=''):
    print(('  PASS  ' if passed else '  FAIL  ') + name + (f' :: {detail}' if detail and not passed else ''))
    if not passed:
        FAILURES.append(name)


def expect_raises(name, call, needle):
    """`call` 이 `needle` 을 담은 예외로 멈춰야 통과."""
    try:
        call()
    except Exception as error:
        check(name, needle in str(error), f'실제 메시지: {error}')
        return
    check(name, False, '예외가 나지 않았다')


def make_cohort(seed=7):
    """case_id 순서와 클래스 순서가 어긋난 합성 코호트."""
    generator = np.random.default_rng(seed)
    y_true = np.concatenate([np.full(count, label) for label, count in TEST_CLASS_COUNTS.items()])
    case_ids = np.array([f'KUDH{i:04d}_{i:04d}' for i in range(1, y_true.size + 1)])
    shuffle = generator.permutation(y_true.size)
    return generator, y_true[shuffle], case_ids[shuffle]


def make_probabilities(generator, y_true, strength):
    """정답 쪽으로 `strength` 만큼 기울인 확률. 값이 클수록 잘 맞히는 갈래가 된다."""
    logits = generator.normal(0.0, 1.0, size=(y_true.size, len(CLASS_LABELS)))
    logits[np.arange(y_true.size), y_true] += strength
    exponent = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exponent / exponent.sum(axis=1, keepdims=True)


def check_metrics(y_true, probabilities):
    print('\n[1] 지표가 sklearn 과 일치하는가')
    all_labels = list(range(len(CLASS_LABELS)))
    check('클래스 순서가 서열 그대로', CLASS_LABELS == ('normal', 'nonsevere', 'severe'), str(CLASS_LABELS))

    for name, proba in probabilities.items():
        computed = metrics_from_predictions(y_true, proba)
        y_pred = predicted_indices(proba)
        confusion = confusion_matrix(y_true, y_pred, labels=all_labels)
        specificity = [(confusion.sum() - confusion[c].sum() - confusion[:, c].sum() + confusion[c, c])
                       / (confusion.sum() - confusion[c].sum()) for c in all_labels]

        check(f'{name} accuracy', np.isclose(computed['overall']['accuracy'], accuracy_score(y_true, y_pred)))
        check(f'{name} macro-F1', np.isclose(computed['overall']['macro_f1'],
                                             f1_score(y_true, y_pred, average='macro', zero_division=0)))
        check(f'{name} macro-AUROC', np.isclose(computed['overall']['macro_auroc'],
                                                roc_auc_score(y_true, proba, multi_class='ovr', average='macro')))
        check(f'{name} sensitivity', np.allclose(computed['classwise']['sensitivity'],
                                                 recall_score(y_true, y_pred, average=None, labels=all_labels, zero_division=0)))
        check(f'{name} precision', np.allclose(computed['classwise']['precision'],
                                               precision_score(y_true, y_pred, average=None, labels=all_labels, zero_division=0)))
        check(f'{name} F1', np.allclose(computed['classwise']['f1'],
                                        f1_score(y_true, y_pred, average=None, labels=all_labels, zero_division=0)))
        check(f'{name} specificity', np.allclose(computed['classwise']['specificity'], specificity))
        check(f'{name} AUROC(ovr)', np.allclose(computed['classwise']['auroc'],
                                                [roc_auc_score((y_true == c).astype(int), proba[:, c]) for c in all_labels]))
        check(f'{name} Cohen kappa', np.isclose(computed['agreement']['cohen_kappa'],
                                                cohen_kappa_score(y_true, y_pred)))
        check(f'{name} quadratic weighted kappa', np.isclose(computed['agreement']['quadratic_weighted_kappa'],
                                                             cohen_kappa_score(y_true, y_pred, weights='quadratic')))
        check(f'{name} exact agreement == accuracy',
              np.isclose(computed['agreement']['exact_agreement'], computed['overall']['accuracy']))


def check_resampling(y_true):
    print('\n[2] 계층 부트스트랩')
    indices = stratified_resample_indices(y_true, 2000, 42)
    expected_counts = np.array([TEST_CLASS_COUNTS[label] for label in sorted(TEST_CLASS_COUNTS)])
    per_draw = np.array([[np.count_nonzero(y_true[row] == label) for label in sorted(TEST_CLASS_COUNTS)]
                         for row in indices])

    check('모양이 (재표본 수, 케이스 수)', indices.shape == (2000, y_true.size), str(indices.shape))
    check('재표본마다 클래스별 표본 수 유지', bool(np.all(per_draw == expected_counts)),
          str(np.unique(per_draw, axis=0)))
    check('복원추출이라 같은 케이스가 겹친다',
          any(len(set(row.tolist())) < row.size for row in indices[:50]))
    check('같은 seed 는 같은 재표본', np.array_equal(indices, stratified_resample_indices(y_true, 2000, 42)))
    check('다른 seed 는 다른 재표본', not np.array_equal(indices, stratified_resample_indices(y_true, 2000, 43)))


def check_statistics():
    print('\n[3] p 값과 Holm–Bonferroni')
    check('차이가 전부 양수면 p 가 하한값', np.isclose(two_sided_p_value(np.full(2000, 0.05)), 2 / 2001))
    check('0 을 가운데 둔 대칭 분포는 p=1', two_sided_p_value(np.linspace(-1.0, 1.0, 2001)) == 1.0)
    check('차이가 전부 0 이면 p=1', two_sided_p_value(np.zeros(2000)) == 1.0)
    expect_raises('차이에 NaN 이 있으면 멈춘다', lambda: two_sided_p_value(np.full(500, np.nan)), 'NaN')
    expect_raises('p 값에 NaN 이 있으면 멈춘다', lambda: holm_bonferroni([np.nan, 0.01]), 'NaN')

    # 손으로 푼 기대값: 오름차순 rank 마다 (m - rank) 를 곱하고 누적 최댓값으로 단조를 세운 뒤 1 로 자른다.
    expectations = [
        ([0.001, 0.012, 0.031, 0.09, 0.4], [0.005, 0.048, 0.093, 0.18, 0.4]),
        ([0.4, 0.001, 0.09, 0.031, 0.012], [0.4, 0.005, 0.18, 0.093, 0.048]),
        ([0.02, 0.021, 0.9], [0.06, 0.06, 0.9]),
        ([0.6, 0.7], [1.0, 1.0]),
    ]
    for raw, expected in expectations:
        check(f'Holm {raw}', np.allclose(holm_bonferroni(raw), expected), f'{holm_bonferroni(raw)} != {expected}')

    check('percentile_ci 가 2.5·97.5 분위', np.allclose(percentile_ci(np.arange(0, 1001) / 1000.0), (0.025, 0.975)))


def write_fixtures(work, y_true, case_ids, probabilities):
    """네 레이아웃의 확률 CSV 를 실제 산출물과 같은 컬럼 규약으로 쓴다."""
    labels_str = np.array([CLASS_LABELS[index] for index in y_true])

    def write_dl(path, proba):
        pd.DataFrame({'case_id': case_ids, 'true_label': y_true, 'true_label_str': labels_str,
                      **{f'proba_{label}': proba[:, i] for i, label in enumerate(CLASS_LABELS)}}
                     ).to_csv(path, index=False)

    def write_radiomics(path, model, proba):
        frame = pd.DataFrame({'case_id': case_ids, 'actual_label': labels_str})
        frame[f'{model}_predicted'] = [CLASS_LABELS[i] for i in predicted_indices(proba)]
        for i, label in enumerate(CLASS_LABELS):
            frame[f'{model}_{label}_probability'] = proba[:, i]
        frame.to_csv(path, index=False)

    def write_ensemble(path, model, proba):
        frame = pd.DataFrame({'case_id': case_ids, 'true_label_str': labels_str})
        frame[f'{model}_predicted'] = [CLASS_LABELS[i] for i in predicted_indices(proba)]
        for i, label in enumerate(CLASS_LABELS):
            frame[f'{model}_proba_{label}'] = proba[:, i]
        frame.to_csv(path, index=False)

    def write_gated(pred_path, feature_path, proba, row_order=None, break_label=False):
        pd.DataFrame({'case_id': case_ids, 'severity': labels_str,
                      'original_shape_Volume': np.arange(case_ids.size)}).to_csv(feature_path, index=False)
        row_order = np.arange(case_ids.size) if row_order is None else row_order
        stored_labels = labels_str[row_order].copy()
        if break_label:
            # 앞 몇 행만 대조해도 통과하는 축약을 잡으려고 뒤쪽 두 건을 맞바꾼다.
            last = stored_labels.size - 1
            other = int(np.flatnonzero(stored_labels != stored_labels[last])[-1])
            stored_labels[[last, other]] = stored_labels[[other, last]]
        pd.DataFrame({'true_label': stored_labels,
                      'predicted_label': [CLASS_LABELS[i] for i in predicted_indices(proba[row_order])],
                      **{f'prob_{label}': proba[row_order][:, i] for i, label in enumerate(CLASS_LABELS)}}
                     ).to_csv(pred_path, index=False)

    write_dl(f'{work}/dl_refit.csv', probabilities['Deep-learning-only'])
    write_radiomics(f'{work}/radiomics_only.csv', 'LR', probabilities['Radiomics-only'])
    write_radiomics(f'{work}/concat.csv', 'LR', probabilities['Concatenation fusion'])
    write_radiomics(f'{work}/gated_lr.csv', 'LR', probabilities['Gated fusion-Lasso-LR'])
    write_ensemble(f'{work}/ensemble.csv', 'DL+LR', probabilities['Ensemble'])
    write_gated(f'{work}/gated_mlp.csv', f'{work}/gated_features_test.csv', probabilities['Gated fusion-MLP'])
    return write_gated


def build_specs(work):
    return [
        SourceSpec('Radiomics-only', 'radiomics', f'{work}/radiomics_only.csv', model='LR'),
        SourceSpec('Deep-learning-only', 'dl', f'{work}/dl_refit.csv'),
        SourceSpec('Ensemble', 'ensemble', f'{work}/ensemble.csv', model='DL+LR'),
        SourceSpec('Concatenation fusion', 'radiomics', f'{work}/concat.csv', model='LR'),
        SourceSpec('Gated fusion-MLP', 'gated_mlp', f'{work}/gated_mlp.csv',
                   features=f'{work}/gated_features_test.csv'),
        SourceSpec('Gated fusion-Lasso-LR', 'radiomics', f'{work}/gated_lr.csv', model='LR'),
    ]


def check_loader(work, y_true, case_ids, probabilities, specs, write_gated):
    print('\n[4] 네 레이아웃 로더')
    sorted_position = np.argsort(case_ids)
    tables = load_sources(specs)
    check('여섯 갈래를 다 읽는다', len(tables) == 6)
    for table in tables:
        check(f'{table.name} case_id 오름차순', np.array_equal(table.case_ids, case_ids[sorted_position]))
        check(f'{table.name} 정답 복원', np.array_equal(table.y_true, y_true[sorted_position]))
        check(f'{table.name} 확률 복원', np.allclose(table.y_proba, probabilities[table.name][sorted_position]))

    write_gated(f'{work}/gated_bad_label.csv', f'{work}/features_bad.csv',
                probabilities['Gated fusion-MLP'], break_label=True)
    expect_raises('정답이 한 건만 어긋나도 멈춘다',
                  lambda: load_source(SourceSpec('G', 'gated_mlp', f'{work}/gated_bad_label.csv',
                                                 features=f'{work}/features_bad.csv')), '어긋난다')

    write_gated(f'{work}/gated_shuffled.csv', f'{work}/features_shuffled.csv', probabilities['Gated fusion-MLP'],
                row_order=np.random.default_rng(3).permutation(case_ids.size))
    expect_raises('행 순서가 어긋나면 멈춘다',
                  lambda: load_source(SourceSpec('G', 'gated_mlp', f'{work}/gated_shuffled.csv',
                                                 features=f'{work}/features_shuffled.csv')), '어긋난다')

    expect_raises('gated_mlp 에 features 가 없으면 멈춘다',
                  lambda: load_source(SourceSpec('G', 'gated_mlp', f'{work}/gated_mlp.csv')), 'features')

    tampered = pd.read_csv(f'{work}/gated_lr.csv')
    tampered.loc[0, 'LR_predicted'] = next(label for label in CLASS_LABELS if label != tampered.loc[0, 'LR_predicted'])
    tampered.to_csv(f'{work}/gated_lr_badpred.csv', index=False)
    expect_raises('저장된 예측이 argmax 와 다르면 멈춘다',
                  lambda: load_source(SourceSpec('G', 'radiomics', f'{work}/gated_lr_badpred.csv', model='LR')), 'argmax')

    pd.read_csv(f'{work}/dl_refit.csv').iloc[:-1].to_csv(f'{work}/dl_short.csv', index=False)
    expect_raises('갈래끼리 case_id 집합이 다르면 멈춘다',
                  lambda: load_sources([specs[0], SourceSpec('DL', 'dl', f'{work}/dl_short.csv')]), 'case_id 가 다르다')

    flipped = pd.read_csv(f'{work}/dl_refit.csv')
    flipped.loc[0, 'true_label_str'] = next(label for label in CLASS_LABELS if label != flipped.loc[0, 'true_label_str'])
    flipped.to_csv(f'{work}/dl_flipped.csv', index=False)
    expect_raises('갈래끼리 정답이 다르면 멈춘다',
                  lambda: load_sources([specs[0], SourceSpec('DL', 'dl', f'{work}/dl_flipped.csv')]), '정답 라벨이')

    def tampered_dl(name, edit):
        frame = pd.read_csv(f'{work}/dl_refit.csv')
        edit(frame)
        frame.to_csv(f'{work}/{name}.csv', index=False)
        return SourceSpec('X', 'dl', f'{work}/{name}.csv')

    def set_case_id(frame):
        frame.loc[1, 'case_id'] = frame.loc[0, 'case_id']

    def blank_probability(frame):
        frame.loc[2, 'proba_severe'] = np.nan

    def shrink_probabilities(frame):
        # 값은 [0, 1] 안에 남으므로 합 검사만 걸린다. 허용오차를 1e-2 위로 넓히면 통과해 버린다.
        frame[[f'proba_{label}' for label in CLASS_LABELS]] *= 0.99

    def negate_probability(frame):
        frame.loc[3, 'proba_normal'] = -0.2

    def drop_one_class(frame):
        frame.drop(frame.index[frame.true_label_str == CLASS_LABELS[0]], inplace=True)

    expect_raises('case_id 가 중복되면 멈춘다',
                  lambda: load_source(tampered_dl('dl_duplicate', set_case_id)), '중복')
    expect_raises('확률이 비어 있으면 멈춘다',
                  lambda: load_source(tampered_dl('dl_nan', blank_probability)), '결측')
    expect_raises('행별 확률 합이 1 이 아니면 멈춘다',
                  lambda: load_source(tampered_dl('dl_unnormalized', shrink_probabilities)), '합이 1 이 아니다')
    expect_raises('확률이 [0, 1] 밖이면 멈춘다',
                  lambda: load_source(tampered_dl('dl_negative', negate_probability)), '[0, 1] 밖')
    expect_raises('정답에 없는 클래스가 있으면 멈춘다',
                  lambda: load_source(tampered_dl('dl_one_class_short', drop_one_class)), '한 건도 없는 클래스')

    rounded = pd.read_csv(f'{work}/dl_refit.csv')
    rounded.to_csv(f'{work}/dl_rounded.csv', index=False, float_format='%.4f')
    check('소수점 4자리로 반올림해 저장한 CSV 는 그대로 읽힌다',
          load_source(SourceSpec('X', 'dl', f'{work}/dl_rounded.csv')).case_ids.size == case_ids.size)

    expect_raises('없는 파일은 멈춘다', lambda: load_source(SourceSpec('X', 'dl', f'{work}/absent.csv')), '찾을 수 없다')
    expect_raises('모르는 레이아웃은 멈춘다',
                  lambda: load_source(SourceSpec('X', 'svm', f'{work}/dl_refit.csv')), '알 수 없는 레이아웃')


def run_entry_point(work, specs, proposed, run_name):
    manifest = {'proposed': proposed, 'n_bootstrap': CHECK_BOOTSTRAP, 'random_state': 42, 'alpha': 0.05,
                'sources': [{'name': spec.name, 'layout': spec.layout, 'path': spec.path,
                             **({'model': spec.model} if spec.model else {}),
                             **({'features': spec.features} if spec.features else {})} for spec in specs]}
    manifest_path = f'{work}/manifest.json'
    with open(manifest_path, 'w', encoding='utf-8') as handle:
        json.dump(manifest, handle)

    completed = subprocess.run([sys.executable, 'analyze_statistics.py', '--manifest', manifest_path,
                                '--output-dir', f'{work}/{run_name}'],
                               cwd=REPO_ROOT, capture_output=True, text=True)
    check(f'{run_name} 종료코드 0', completed.returncode == 0,
          (completed.stdout + completed.stderr)[-2000:])
    return {name: pd.read_csv(f'{work}/{run_name}/{name}') for name in os.listdir(f'{work}/{run_name}')}


def check_entry_point(work, y_true, case_ids, probabilities, specs, proposed):
    print('\n[5] 진입점 end-to-end')
    first = run_entry_point(work, specs, proposed, 'run_a')
    second = run_entry_point(work, specs, proposed, 'run_b')
    check('두 번 돌려 결과가 같다', all(first[name].equals(second[name]) for name in first))

    overall, classwise = first['overall_metrics.csv'], first['classwise_metrics.csv']
    agreement, comparison = first['agreement.csv'], first['auroc_comparison.csv']

    check('overall 행 수 = 갈래 6 × 지표 3', len(overall) == 18, str(len(overall)))
    check('classwise 행 수 = 갈래 6 × 지표 5 × (클래스 3 + macro)', len(classwise) == 120, str(len(classwise)))
    check('comparison 행 수 = 갈래 6', len(comparison) == 6, str(len(comparison)))
    check('CI 가 점추정을 감싼다',
          bool(((overall.ci_low <= overall.value + 1e-12) & (overall.value <= overall.ci_high + 1e-12)).all()))
    check('클래스별 CI 가 점추정을 감싼다',
          bool(((classwise.ci_low <= classwise.value + 1e-12) & (classwise.value <= classwise.ci_high + 1e-12)).all()))

    accuracy = overall[overall.metric == 'accuracy'].set_index('model')[['value', 'ci_low', 'ci_high']]
    exact = agreement[agreement.measure == 'exact_agreement'].set_index('model')[['value', 'ci_low', 'ci_high']]
    check('accuracy 와 exact agreement 가 구간까지 같다', np.allclose(accuracy.values, exact.loc[accuracy.index].values))

    macro_auroc = overall[overall.metric == 'macro_auroc'].set_index('model')['value']
    classwise_macro = classwise[(classwise.metric == 'auroc') & (classwise.severity == 'macro')].set_index('model')['value']
    check('macro-AUROC 가 클래스별 표의 macro 행과 같다', np.allclose(classwise_macro.loc[macro_auroc.index], macro_auroc))
    macro_f1 = overall[overall.metric == 'macro_f1'].set_index('model')['value']
    classwise_f1 = classwise[(classwise.metric == 'f1') & (classwise.severity == 'macro')].set_index('model')['value']
    check('macro-F1 이 클래스별 표의 macro 행과 같다', np.allclose(classwise_f1.loc[macro_f1.index], macro_f1))

    reference_row = comparison[comparison.model == proposed]
    check('제안 모델 행은 reference',
          reference_row.significant.iat[0] == 'reference' and bool(reference_row.p_value.isna().all()))
    others = comparison[comparison.model != proposed].set_index('model')
    check('Δ 가 점추정 차이와 같다',
          np.allclose(others.delta_macro_auroc, macro_auroc[proposed] - macro_auroc[others.index]))
    check('조정 p 가 원래 p 이상', bool((others.p_adjusted >= others.p_value - 1e-12).all()))
    check('진입점의 조정 p 가 Holm 출력과 같다',
          np.allclose(others.p_adjusted.to_numpy(), holm_bonferroni(others.p_value.to_numpy())))

    check('유의 판정이 양쪽으로 다 나온다', set(others.significant) == {'Y', 'N'},
          str(sorted(set(others.significant))))
    check('유의 판정이 조정 p 와 alpha 로만 정해진다',
          bool((others.significant == np.where(others.p_adjusted <= others.alpha, 'Y', 'N')).all()),
          others[['p_adjusted', 'alpha', 'significant']].to_string())

    print('\n[6] 짝비교가 동일 재표본 위에서 도는가')
    sorted_position = np.argsort(case_ids)
    sorted_true = y_true[sorted_position]
    shared = stratified_resample_indices(sorted_true, CHECK_BOOTSTRAP, 42)

    def auroc_draws(proba):
        ordered = proba[sorted_position]
        return np.array([metrics_from_predictions(sorted_true[row], ordered[row])['overall']['macro_auroc']
                         for row in shared])

    branch_draws = {name: auroc_draws(proba) for name, proba in probabilities.items()}
    for name in others.index:
        reproduced = two_sided_p_value(branch_draws[proposed] - branch_draws[name])
        check(f'{name} p 값이 동일 재표본에서 뺀 Δ 로 재현된다',
              np.isclose(others.p_value[name], reproduced),
              f'진입점={others.p_value[name]} vs 재현={reproduced}')

    # 실제 갈래끼리는 같은 83건을 보므로 재표본 간 AUROC 가 강하게 상관한다. 그 상황을 흉내낸 두 팔로 짝짓기 효과를 본다.
    nudged = probabilities[proposed] + np.random.default_rng(11).normal(0.0, 0.02, probabilities[proposed].shape)
    nudged = np.clip(nudged, 1e-6, None)
    nudged /= nudged.sum(axis=1, keepdims=True)
    other_draw = stratified_resample_indices(sorted_true, CHECK_BOOTSTRAP, 99)
    nudged_ordered = nudged[sorted_position]
    nudged_other = np.array([metrics_from_predictions(sorted_true[row], nudged_ordered[row])['overall']['macro_auroc']
                             for row in other_draw])
    paired = float(np.var(branch_draws[proposed] - auroc_draws(nudged)))
    unpaired = float(np.var(branch_draws[proposed] - nudged_other))
    check('상관 있는 두 팔에서 짝지은 Δ 의 분산이 훨씬 작다', paired < unpaired / 5.0,
          f'paired={paired:.3e} unpaired={unpaired:.3e}')


def main():
    generator, y_true, case_ids = make_cohort()
    strengths = {'Radiomics-only': 1.2, 'Deep-learning-only': 1.4, 'Ensemble': 1.7,
                 'Concatenation fusion': 1.6, 'Gated fusion-MLP': 1.9, 'Gated fusion-Lasso-LR': 2.2}
    probabilities = {name: make_probabilities(generator, y_true, strength) for name, strength in strengths.items()}

    # 한 클래스만 예측하는 팔이 있어야 precision 의 분모 0 경로가 실제로 돈다.
    constant = np.tile([0.6, 0.3, 0.1], (y_true.size, 1))
    check_metrics(y_true, {**probabilities, '상수 분류기': constant})
    check_resampling(y_true)
    check_statistics()

    work = tempfile.mkdtemp(prefix='stats_self_check_')
    try:
        write_gated = write_fixtures(work, y_true, case_ids, probabilities)
        specs = build_specs(work)
        check_loader(work, y_true, case_ids, probabilities, specs, write_gated)
        check_entry_point(work, y_true, case_ids, probabilities, specs, 'Gated fusion-Lasso-LR')
    finally:
        shutil.rmtree(work, ignore_errors=True)

    print('\n' + '=' * 60)
    print(f'실패 {len(FAILURES)}건' + (': ' + ', '.join(FAILURES) if FAILURES else ' — 전부 통과'))
    return 1 if FAILURES else 0


if __name__ == '__main__':
    sys.exit(main())
