"""AS 환자의 severe 판별을 CRF 의 대동맥판 calcium score(AV_CAC)와 Proposed 사이에서 같은 환자로 짝지어 견준다.

AV_CAC 는 정상군 대부분에 기록이 없어 3클래스 비교는 서지 않는다. 그래서 Agatston 이 임상에서 쓰이는 자리인 'AS 환자 중 severe 인가' 만 본다.
Proposed 확률은 development 는 cross-fit held-out, test 는 refit 의 것이고, 두 분할 모두 AV_CAC 가 있는 nonsevere · severe 환자로 좁힌다.
성별 기준은 남 2000 · 여 1200 AU(severe 가능성 높음)이고, 같은 기준으로 나눈 값을 성별 보정 점수로 쓴다.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from evaluate_gated_stacking import PROPOSED_NAME
from gated_models.stacking import LOG_FLOOR
from stats.metrics import CLASS_LABELS
from stats.resampling import percentile_ci, stratified_resample_indices, two_sided_p_value

COHORT_CSV = 'data/datasets/Dataset005_gt/cohort.csv'
CRF_CSV = 'data/AS_CRF.csv'
STAGE2_DIR = 'classification_runs/Dataset005_pred_cropped_refit/gated_search_modal/stage2'
OUTPUT_DIR = 'classification_runs/Dataset005_pred_cropped_refit/calcium_score'
DEVELOPMENT_PROBS = 'development_probabilities.csv'
TEST_PROBS = os.path.join('test', 'gated', 'test_cases_prediction_results.csv')
SEVERE_THRESHOLD_AU = {'M': 2000.0, 'F': 1200.0}
# CRF 에서 열이 밀린 행이라 성별과 AV_CAC 를 믿을 수 없다.
UNRELIABLE_CRF_ROWS = ('KUDH0910',)
N_BOOTSTRAP = 2000
RANDOM_STATE = 42
SEVERE = CLASS_LABELS.index('severe')
NONSEVERE = CLASS_LABELS.index('nonsevere')
PROBABILITY_COLUMNS = ('p_normal', 'p_nonsevere', 'p_severe')
CAC_MODEL = 'AV_CAC sex-indexed'
COMBINED = 'AV_CAC sex-indexed + Proposed'
COMBINATION_MODELS = (CAC_MODEL, 'Proposed', COMBINED)


def parse_args():
    parser = argparse.ArgumentParser(description='AS 환자의 severe 판별: AV_CAC 대 Proposed')
    parser.add_argument('--cohort', default=COHORT_CSV)
    parser.add_argument('--crf', default=CRF_CSV)
    parser.add_argument('--stage2-dir', default=STAGE2_DIR, help='evaluate_gated_stacking.py 의 출력 디렉토리')
    parser.add_argument('--output-dir', default=OUTPUT_DIR)
    parser.add_argument('--n-bootstrap', type=int, default=N_BOOTSTRAP)
    parser.add_argument('--random-state', type=int, default=RANDOM_STATE)
    return parser.parse_args()


def indexed_threshold(sex):
    """환자마다 성별 severe 기준(AU)."""
    sex = np.asarray(sex, dtype=object)
    unknown = sorted(set(sex.tolist()) - set(SEVERE_THRESHOLD_AU))
    if unknown:
        raise ValueError(f"기준이 없는 성별 {unknown}")
    return np.array([SEVERE_THRESHOLD_AU[value] for value in sex])


def indexed_cac(cac, sex):
    """AV_CAC 를 성별 severe 기준으로 나눈 값. 1 이상이면 기준을 넘는다."""
    return np.asarray(cac, dtype=float) / indexed_threshold(sex)


def load_cac(cohort_csv, crf_csv):
    """케이스(nnU-Net 식별자)마다 분할 · 등급 · 성별 · AV_CAC. CRF 는 연구번호로 1:1 조인한다."""
    cohort = pd.read_csv(cohort_csv)
    cohort['case_id'] = cohort['new_img_file'].str.removesuffix('_0000.nii.gz')
    crf = pd.read_csv(crf_csv)
    crf = crf.rename(columns={crf.columns[0]: 'patient_id'})
    crf = crf[crf['patient_id'].notna()]
    merged = cohort.merge(crf[['patient_id', '성별', 'AV_CAC']], on='patient_id', how='left', validate='one_to_one')
    merged['sex'] = merged['성별'].astype(str).str.strip()
    merged['cac'] = pd.to_numeric(merged['AV_CAC'], errors='coerce')
    unreliable = merged['patient_id'].isin(UNRELIABLE_CRF_ROWS)
    merged.loc[unreliable, 'cac'] = np.nan
    return merged[['case_id', 'split', 'severity', 'sex', 'cac']]


def load_proposed(path, label_column, probability_column):
    frame = pd.read_csv(path)
    columns = {probability_column.format(label=label): name for label, name in zip(CLASS_LABELS, PROBABILITY_COLUMNS)}
    frame = frame.rename(columns=columns)
    keep = ['case_id', label_column, *PROBABILITY_COLUMNS] + (['fold'] if 'fold' in frame.columns else [])
    return frame[keep].rename(columns={label_column: 'label'})


def assemble(cases, proposed):
    """Proposed 확률에 AV_CAC 를 붙인다. 두 출처의 등급이 다르면 멈춘다."""
    frame = proposed.merge(cases, on='case_id', how='left', validate='one_to_one')
    if frame['severity'].isna().any() or not frame['label'].equals(frame['severity']):
        raise RuntimeError("Proposed 확률의 라벨이 코호트 등급과 다르거나 코호트에 없는 케이스가 있다")
    frame['y'] = frame['label'].map({label: index for index, label in enumerate(CLASS_LABELS)})
    return frame.drop(columns=['case_id', 'label', 'severity'])


def coverage_rows(frame, split):
    return [{'split': split, 'class': label, 'n': int((frame['y'] == index).sum()),
             'n_with_cac': int(frame.loc[frame['y'] == index, 'cac'].notna().sum())}
            for index, label in enumerate(CLASS_LABELS)]


def as_with_cac(frame):
    return frame[frame['y'].isin([NONSEVERE, SEVERE]) & frame['cac'].notna()].reset_index(drop=True)


def binary_auroc_rows(frame, split, n_bootstrap=N_BOOTSTRAP, random_state=RANDOM_STATE):
    """severe 대 nonsevere 의 AUROC 와, AV_CAC 점수마다 Proposed 와의 짝 Δ."""
    target = (frame['y'].to_numpy() == SEVERE).astype(int)
    scores = {'Proposed P(severe)': frame['p_severe'].to_numpy(),
              'AV_CAC': frame['cac'].to_numpy(),
              'AV_CAC sex-indexed': indexed_cac(frame['cac'], frame['sex'])}
    indices = stratified_resample_indices(target, n_bootstrap, random_state)
    draws = {name: np.array([roc_auc_score(target[draw], score[draw]) for draw in indices])
             for name, score in scores.items()}
    proposed = 'Proposed P(severe)'
    rows = []
    for name, score in scores.items():
        point = roc_auc_score(target, score)
        low, high = percentile_ci(draws[name])
        row = {'split': split, 'score': name, 'n': len(target), 'n_severe': int(target.sum()),
               'auroc': point, 'ci_low': low, 'ci_high': high}
        if name != proposed:
            delta = draws[proposed] - draws[name]
            delta_low, delta_high = percentile_ci(delta)
            row.update({'proposed_minus_score': roc_auc_score(target, scores[proposed]) - point,
                        'proposed_minus_score_ci_low': delta_low, 'proposed_minus_score_ci_high': delta_high,
                        'p_value': two_sided_p_value(delta)})
        rows.append(row)
    return rows


def _rates(target, called):
    return {'sensitivity': called[target == 1].mean(), 'specificity': 1 - called[target == 0].mean(),
            'accuracy': (called == target).mean()}


def threshold_rows(frame, split, n_bootstrap=N_BOOTSTRAP, random_state=RANDOM_STATE):
    """성별 기준과 Proposed 의 severe 판정(argmax)을 같은 환자에서 견준다."""
    target = (frame['y'].to_numpy() == SEVERE).astype(int)
    calls = {'Proposed argmax': (frame[list(PROBABILITY_COLUMNS)].to_numpy().argmax(axis=1) == SEVERE).astype(int),
             'AV_CAC sex threshold': (indexed_cac(frame['cac'], frame['sex']) >= 1.0).astype(int)}
    indices = stratified_resample_indices(target, n_bootstrap, random_state)
    draws = {name: [_rates(target[draw], called[draw]) for draw in indices] for name, called in calls.items()}
    rows = []
    for name, called in calls.items():
        row = {'split': split, 'method': name, 'n': len(target), 'n_severe': int(target.sum())}
        for metric, value in _rates(target, called).items():
            low, high = percentile_ci([draw[metric] for draw in draws[name]])
            row.update({metric: value, f'{metric}_ci_low': low, f'{metric}_ci_high': high})
            if name != 'Proposed argmax':
                delta = np.array([a[metric] - b[metric] for a, b in zip(draws['Proposed argmax'], draws[name])])
                row[f'{metric}_proposed_minus'] = _rates(target, calls['Proposed argmax'])[metric] - value
                row[f'{metric}_proposed_minus_p'] = two_sided_p_value(delta)
        rows.append(row)
    return rows


def combination_features(frame, model):
    """로지스틱 회귀의 입력. AV_CAC 는 성별 기준으로 나눈 값의 log 로, Proposed 는 P(severe) 의 logit 으로 넣는다.

    성별을 따로 된 계수로 두면 fold 마다 그 계수가 흔들려 held-out 점수를 이어 붙였을 때 CAC 쪽만 손해를 본다.
    """
    columns = {CAC_MODEL: [np.log1p(frame['cac']) - np.log(indexed_threshold(frame['sex']))],
               'Proposed': [logit(np.clip(frame['p_severe'], LOG_FLOOR, 1 - LOG_FLOOR))]}
    columns[COMBINED] = columns[CAC_MODEL] + columns['Proposed']
    return np.column_stack(columns[model])


def fit_combination(frame, model):
    target = (frame['y'].to_numpy() == SEVERE).astype(int)
    return LogisticRegression(penalty=None, max_iter=1000).fit(combination_features(frame, model), target)


def log_likelihood(fitted, frame, model):
    target = (frame['y'].to_numpy() == SEVERE).astype(int)
    proba = fitted.predict_proba(combination_features(frame, model))[:, 1]
    return float(np.sum(target * np.log(proba) + (1 - target) * np.log(1 - proba)))


def combination_rows(development, test, n_bootstrap=N_BOOTSTRAP, random_state=RANDOM_STATE):
    """성별 보정 AV_CAC, Proposed, 둘을 합친 로지스틱 회귀의 severe AUROC 와 합친 모형과의 짝 Δ.

    development 는 fold 마다 나머지 fold 로 맞춘 held-out 점수이고, test 는 development 전부로 맞춘 모형의 점수다.
    development 행의 LR 검정은 development 전부로 맞춘 내포 모형끼리의 우도비 검정이다.
    """
    scores = {'development': {}, 'test': {}}
    for model in COMBINATION_MODELS:
        held_out = np.empty(len(development))
        for fold in sorted(development['fold'].unique()):
            rows = (development['fold'] == fold).to_numpy()
            fitted = fit_combination(development[~rows], model)
            held_out[rows] = fitted.predict_proba(combination_features(development[rows], model))[:, 1]
        scores['development'][model] = held_out
        scores['test'][model] = fit_combination(development, model).predict_proba(combination_features(test, model))[:, 1]

    combined_fit = fit_combination(development, COMBINED)
    combined_likelihood = log_likelihood(combined_fit, development, COMBINED)
    rows = []
    for split, frame in (('development', development), ('test', test)):
        target = (frame['y'].to_numpy() == SEVERE).astype(int)
        indices = stratified_resample_indices(target, n_bootstrap, random_state)
        draws = {model: np.array([roc_auc_score(target[draw], score[draw]) for draw in indices])
                 for model, score in scores[split].items()}
        for model, score in scores[split].items():
            low, high = percentile_ci(draws[model])
            row = {'split': split, 'model': model, 'n': len(target), 'n_severe': int(target.sum()),
                   'auroc': roc_auc_score(target, score), 'ci_low': low, 'ci_high': high}
            if model != COMBINED:
                delta = draws[COMBINED] - draws[model]
                delta_low, delta_high = percentile_ci(delta)
                row.update({'combined_minus_model': roc_auc_score(target, scores[split][COMBINED]) - row['auroc'],
                            'combined_minus_model_ci_low': delta_low, 'combined_minus_model_ci_high': delta_high,
                            'p_value': two_sided_p_value(delta)})
                if split == 'development':
                    reduced = log_likelihood(fit_combination(development, model), development, model)
                    df = combination_features(development, COMBINED).shape[1] - combination_features(development, model).shape[1]
                    statistic = 2.0 * (combined_likelihood - reduced)
                    row.update({'lr_test_chi2': statistic, 'lr_test_df': df, 'lr_test_p': float(chi2.sf(statistic, df))})
            rows.append(row)
    return rows


def run(args):
    cases = load_cac(args.cohort, args.crf)
    splits = {
        'development': load_proposed(os.path.join(args.stage2_dir, DEVELOPMENT_PROBS), 'true_label',
                                     f'{PROPOSED_NAME}_proba_{{label}}'),
        'test': load_proposed(os.path.join(args.stage2_dir, TEST_PROBS), 'actual_label',
                              f'{PROPOSED_NAME}_{{label}}_probability'),
    }
    coverage, auroc, threshold, subsets = [], [], [], {}
    for split, proposed in splits.items():
        frame = assemble(cases, proposed)
        coverage += coverage_rows(frame, split)
        subsets[split] = as_with_cac(frame)
        auroc += binary_auroc_rows(subsets[split], split, args.n_bootstrap, args.random_state)
        threshold += threshold_rows(subsets[split], split, args.n_bootstrap, args.random_state)
    combination = combination_rows(subsets['development'], subsets['test'], args.n_bootstrap, args.random_state)

    os.makedirs(args.output_dir, exist_ok=True)
    tables = {'coverage.csv': coverage, 'severe_auroc.csv': auroc, 'severe_threshold.csv': threshold,
              'severe_combination.csv': combination}
    for name, rows in tables.items():
        table = pd.DataFrame(rows)
        table.to_csv(os.path.join(args.output_dir, name), index=False)
        print(f"\n{name}\n{table.to_string(index=False, float_format='%.3f')}")


if __name__ == '__main__':
    run(parse_args())
