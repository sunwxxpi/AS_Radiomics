"""DL 팔 탐색 후보마다 development OOF 확률의 macro-AUROC 를 재고 가장 높은 후보를 고른다. 동률이면 앞선 후보다.

후보의 확률은 `dl_cls_test.py --stage development` 가 남긴 `probs/development.csv` 다.
고른 값의 성적은 선택에 쓴 자료 위의 값이라 낙관적이므로, 후보 수와 '최댓값 − 후보 평균' 을 같이 남긴다.
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from dl_cls_config import DL_RESULTS_DIR, dl_probs_dir
from config import Config, dl_search_tag

LABELS = ['normal', 'nonsevere', 'severe']


def check_against_cohort(frame, cohort, candidate):
    """확률 CSV 가 cohort 의 development 전원을 자기 fold · 라벨로 한 번씩 담았는지 본다."""
    development = cohort[cohort['split'] == 'train']
    case_ids = development['new_img_file'].str.replace('_0000.nii.gz', '', regex=False)
    expected = pd.DataFrame({'case_id': case_ids.to_numpy(),
                             'fold': development['fold'].astype(int).to_numpy(),
                             'true_label': development['severity'].map(LABELS.index).to_numpy()})

    if frame['case_id'].duplicated().any() or set(frame['case_id']) != set(expected['case_id']):
        raise ValueError(f"{candidate}: 확률 CSV 의 케이스가 cohort development {len(expected)}건과 다르다 ({len(frame)}행)")

    joined = expected.merge(frame[['case_id', 'fold', 'true_label']], on='case_id', suffixes=('', '_probs'))
    for column in ('fold', 'true_label'):
        mismatched = joined.loc[joined[column] != joined[f'{column}_probs'].astype(int), 'case_id'].tolist()
        if mismatched:
            raise ValueError(f"{candidate}: cohort 와 {column} 이 다른 케이스 {len(mismatched)}건 {mismatched[:5]}")


def summarize_candidates(candidates, frames, cohort):
    """후보 순서대로 OOF macro-AUROC 를 재 `(표, 고른 후보)` 를 돌려준다."""
    rows = []
    for candidate, frame in zip(candidates, frames):
        check_against_cohort(frame, cohort, candidate)
        proba = frame[[f'proba_{name}' for name in LABELS]].to_numpy()
        auroc = roc_auc_score(frame['true_label'].to_numpy(), proba, multi_class='ovr', average='macro',
                              labels=list(range(len(LABELS))))
        rows.append({'candidate': candidate, 'n': len(frame), 'macro_auroc': auroc})

    table = pd.DataFrame(rows)
    # idxmax 는 첫 최댓값을 고르므로 동률이면 앞선 후보다.
    chosen = table.loc[table['macro_auroc'].idxmax(), 'candidate']
    table['selected'] = table['candidate'] == chosen
    return table, chosen


def parse_candidate(text):
    """'lr:backbone_lr_ratio' 를 (lr, ratio) 로 읽는다."""
    lr, ratio = text.split(':')
    return float(lr), float(ratio)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--candidates', nargs='+', required=True,
                        help="탐색 순서대로 'lr:backbone_lr_ratio'. 동률이면 앞선 후보를 고른다")
    parser.add_argument('--name', required=True, help="결과 CSV 이름 (예: lr, backbone)")
    args = parser.parse_args()

    settings = [parse_candidate(text) for text in args.candidates]
    tags = [dl_search_tag(lr, ratio) for lr, ratio in settings]
    frames = []
    for tag in tags:
        path = os.path.join(dl_probs_dir(f'{Config.DL_COMMENT_WRITER_BASE}_{tag}'), 'development.csv')
        if not os.path.exists(path):
            raise FileNotFoundError(f"{tag}: development 확률이 없다: {path} — dl_cls_test.py --stage development 를 먼저 돌린다")
        frames.append(pd.read_csv(path))

    cohort = pd.read_csv(Config.COHORT_CSV, dtype={'patient_id': str})
    table, chosen = summarize_candidates(tags, frames, cohort)
    table.insert(1, 'lr', [lr for lr, _ in settings])
    table.insert(2, 'backbone_lr_ratio', [ratio for _, ratio in settings])

    out_dir = os.path.join(DL_RESULTS_DIR, f'{Config.DL_COMMENT_WRITER_BASE}_search')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'{args.name}.csv')
    table.to_csv(out_path, index=False)

    print(table.to_string(index=False, formatters={'lr': '{:g}'.format, 'backbone_lr_ratio': '{:g}'.format,
                                                   'macro_auroc': '{:.4f}'.format}))
    gap = table['macro_auroc'].max() - table['macro_auroc'].mean()
    print(f"후보 {len(table)}개, 고른 후보 {chosen}, 최댓값 − 후보 평균 {gap:.4f}")
    print(f"✓ 저장: {out_path}")


if __name__ == '__main__':
    main()
