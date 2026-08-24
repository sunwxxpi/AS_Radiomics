"""갈래 하나가 정하는 설정과, 갈래가 입력으로 받는 특징 CSV 의 검증.

`FEATURE_SELECTION_METHOD` 는 전역 값 하나인데 갈래마다 달라야 한다 — Radiomics-only 와 Concatenation fusion 은 `'none'`,
Gated fusion 의 stage 2 만 `'lasso'` 다.
실행 사이에 손으로 고치면 107·427 이 조용히 줄어든 채 표에 오르므로, 갈래 이름 하나가 그 설정을 다 정하게 여기 모은다.
"""

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import Config

META_COLUMNS = ['case_id', 'severity', 'data_source']
SEVERITY_LABELS = ('normal', 'nonsevere', 'severe')
DL_COLUMN_PREFIX = 'dl_embedding_feature_'
DATA_SOURCES = ('train', 'val')


@dataclass(frozen=True)
class BranchSpec:
    """갈래 하나의 설정.

    `classifiers` 는 후보군이고 `select_classifier` 가 켜진 갈래만 development CV 로 그중 하나를 고른다.
    꺼진 갈래는 분류기가 구조로 정해져 있어 고를 것이 없다.
    `input_feature_count` 는 특징 선택을 걸지 않는 갈래에서 분류기가 실제로 받아야 하는 차원이다.
    """

    name: str
    label: str
    use_dl_embedding: bool
    feature_selection: str
    use_gated_fusion: bool = False
    use_ensemble: bool = False
    select_classifier: bool = True
    classifiers: tuple = ('LR', 'MLP1', 'MLP2')
    input_feature_count: int = field(default=None)


def _radiomics_count():
    return Config.RADIOMICS_FEATURE_COUNT


def _concat_count():
    return Config.RADIOMICS_FEATURE_COUNT + Config.DL_EMBEDDING_DIM


BRANCHES = {
    'radiomics': BranchSpec(
        name='radiomics',
        label='Radiomics-only',
        use_dl_embedding=False,
        feature_selection='none',
        input_feature_count=None,
    ),
    'concat': BranchSpec(
        name='concat',
        label='Concatenation fusion',
        use_dl_embedding=True,
        feature_selection='none',
        input_feature_count=None,
    ),
    'gated': BranchSpec(
        name='gated',
        label='Gated fusion',
        use_dl_embedding=True,
        feature_selection='lasso',
        use_gated_fusion=True,
        select_classifier=False,
        classifiers=('LR',),
    ),
    'ensemble': BranchSpec(
        name='ensemble',
        label='Ensemble',
        use_dl_embedding=False,
        feature_selection='none',
        use_ensemble=True,
        input_feature_count=None,
    ),
}


def branch_names():
    return list(BRANCHES)


def get_branch(name):
    if name not in BRANCHES:
        raise ValueError(f"모르는 갈래 {name} (가능: {', '.join(BRANCHES)})")

    spec = BRANCHES[name]
    if spec.input_feature_count is not None or spec.feature_selection != 'none':
        return spec
    # 개수 기준이 Config 에 있어 클래스 정의 시점에 박아 두면 Config 를 고쳐도 안 따라온다.
    count = _concat_count() if spec.use_dl_embedding else _radiomics_count()
    return BranchSpec(**{**vars(spec), 'input_feature_count': count})


def apply_branch_settings(spec, mode):
    """갈래가 정하는 값을 `Config` 에 반영한다.

    설정 요약과 출력 디렉토리 이름이 이 값들에서 나오므로, 반영하기 전에 요약을 찍으면 실행을 잘못 설명한 기록이 남는다.
    """
    Config.CLASSIFICATION_MODE = mode
    Config.FEATURE_SELECTION_METHOD = spec.feature_selection
    Config.ENABLE_DL_EMBEDDING = spec.use_dl_embedding
    Config.USE_GATED_FUSION = spec.use_gated_fusion
    Config.USE_ENSEMBLE = spec.use_ensemble
    Config.CLASSIFICATION_MODELS = list(spec.classifiers)


def dl_columns(features_df):
    """`dl_embedding_feature_{n}` 을 번호순으로."""
    return sorted((column for column in features_df.columns if column.startswith(DL_COLUMN_PREFIX)),
                  key=lambda column: int(column[len(DL_COLUMN_PREFIX):]))


def radiomics_columns(features_df):
    return sorted(column for column in features_df.columns
                  if column not in META_COLUMNS and not column.startswith(DL_COLUMN_PREFIX))


def load_features(path, spec):
    """특징 CSV 를 읽어 이 갈래가 쓸 컬럼만 남긴다.

    embedding 을 안 쓰는 갈래는 `dl_embedding_*` 을 떨어내고, 쓰는 갈래인데 CSV 에 없으면 예외를 낸다 —
    떨어낸 채로 이어가면 Radiomics-only 와 같은 입력으로 융합 갈래의 결과가 저장된다.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"특징 CSV 를 찾을 수 없다: {path}")

    features_df = pd.read_csv(path)

    absent = [column for column in META_COLUMNS if column not in features_df.columns]
    if absent:
        raise ValueError(f"{path}: 필수 컬럼이 없다: {absent}")

    radiomics = radiomics_columns(features_df)
    embedding = dl_columns(features_df)

    problems = []
    if len(radiomics) != Config.RADIOMICS_FEATURE_COUNT:
        problems.append(f"radiomics 특징이 {len(radiomics)}개다 (기대 {Config.RADIOMICS_FEATURE_COUNT})")
    if spec.use_dl_embedding and len(embedding) != Config.DL_EMBEDDING_DIM:
        problems.append(f"{spec.label} 은 DL embedding 이 필요한데 CSV 에 {len(embedding)}개뿐이다 "
                        f"(기대 {Config.DL_EMBEDDING_DIM})")

    duplicated = features_df.loc[features_df['case_id'].duplicated(), 'case_id'].tolist()
    if duplicated:
        problems.append(f"case_id 중복 {len(duplicated)}건 {duplicated[:5]}")

    unknown_source = sorted(set(features_df['data_source']) - set(DATA_SOURCES))
    if unknown_source:
        problems.append(f"모르는 data_source {unknown_source}")

    # test 행에만 있는 값이면 라벨 인코딩이 test 를 통째로 비우고, 그 뒤 평가는 건너뛴 채 실행이 정상 종료한다.
    unknown_severity = sorted(set(features_df['severity']) - set(SEVERITY_LABELS))
    if unknown_severity:
        problems.append(f"모르는 severity {unknown_severity}")

    na_columns = features_df.columns[features_df.isna().any()].tolist()
    if na_columns:
        problems.append(f"결측이 있는 컬럼 {len(na_columns)}개 {na_columns[:5]}")

    if problems:
        raise ValueError(f"{path} 를 쓸 수 없다: " + " / ".join(problems))

    kept = META_COLUMNS + radiomics + (embedding if spec.use_dl_embedding else [])
    counts = features_df['data_source'].value_counts().to_dict()
    print(f"  특징 CSV: {path}")
    print(f"    development {counts.get('train', 0)}행 · test {counts.get('val', 0)}행 · "
          f"radiomics {len(radiomics)}개" + (f" + DL embedding {len(embedding)}개" if spec.use_dl_embedding
                                             else f" (DL embedding {len(embedding)}개는 이 갈래에서 뗀다)"))
    return features_df[kept].copy()


def load_fold_assignment(path=None):
    """development 케이스가 어느 fold 의 검증이었는지 `case_id → fold` 로 읽는다.

    DL 팔이 남긴 이 배정이 갈래끼리 fold 별 성적을 견줄 수 있는 유일한 근거다 — 갈래마다 자기 분할을 돌면 fold 번호가 다른 것을 가리킨다.
    """
    path = path or Config.get_dl_fold_assignment_path()
    if not os.path.exists(path):
        raise FileNotFoundError(f"fold 배정을 찾을 수 없다: {path} — DL 5-fold 를 먼저 돌린다")

    assignment = pd.read_csv(path)
    absent = [column for column in ('case_id', 'fold') if column not in assignment.columns]
    if absent:
        raise ValueError(f"{path}: {absent} 컬럼이 없다")

    duplicated = assignment.loc[assignment['case_id'].duplicated(), 'case_id'].tolist()
    if duplicated:
        raise ValueError(f"{path}: case_id 중복 {len(duplicated)}건 {duplicated[:5]}")

    folds = assignment['fold'].astype(int)
    expected = set(range(1, Config.DL_NUM_FOLDS + 1))
    if set(folds) != expected:
        raise ValueError(f"{path}: fold 가 {sorted(set(folds))} 다 (기대 {sorted(expected)})")

    return dict(zip(assignment['case_id'], folds))


def build_fold_splits(development_df, fold_of_case):
    """DL 팔의 배정 그대로 `(fold, (train 위치, val 위치))` 목록을 만든다.

    위치는 넘긴 프레임의 행 순서 기준이라 `.values` 로 뽑은 배열에 그대로 걸린다.
    배정과 프레임의 케이스 집합이 어긋나면 fold 하나가 통째로 비거나 남는 케이스가 어느 fold 에도 안 들어가므로 멈춘다.
    """
    case_ids = list(development_df['case_id'])

    unassigned = [case_id for case_id in case_ids if case_id not in fold_of_case]
    if unassigned:
        raise ValueError(f"fold 배정에 없는 케이스가 {len(unassigned)}건 있다: {unassigned[:5]}")
    absent = sorted(set(fold_of_case) - set(case_ids))
    if absent:
        raise ValueError(f"fold 배정에만 있고 특징 CSV 에 없는 케이스가 {len(absent)}건 있다: {absent[:5]}")

    folds = np.array([fold_of_case[case_id] for case_id in case_ids])
    return [(fold, (np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)))
            for fold in sorted(set(folds))]


def split_by_source(features_df):
    """development(`train`) 와 test(`val`) 로 가른다."""
    development = features_df[features_df['data_source'] == 'train'].copy()
    test = features_df[features_df['data_source'] == 'val'].copy()
    if development.empty:
        raise ValueError("development 행이 없다")
    return development, test


def check_input_dimension(x_train, spec):
    """분류기에 실제로 들어간 차원이 갈래가 정한 값과 같은지 본다.

    특징 선택이 잘못 걸리면 107·427 이 조용히 줄어든 채 표에 오르고, 결과만 보고는 어느 실행이 줄어든 것인지 가릴 수 없다.
    """
    if spec.feature_selection != 'none':
        print(f"  분류기 입력 차원: {x_train.shape[1]} ({spec.feature_selection} 선택 후)")
        return

    if x_train.shape[1] != spec.input_feature_count:
        raise RuntimeError(
            f"{spec.label}: 분류기 입력이 {x_train.shape[1]}차원인데 {spec.input_feature_count}차원이어야 한다"
        )
    print(f"  분류기 입력 차원: {x_train.shape[1]}")
