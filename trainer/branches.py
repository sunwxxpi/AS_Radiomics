"""갈래 하나가 정하는 설정과, 갈래가 입력으로 받는 특징 CSV 의 검증.

`FEATURE_SELECTION_METHOD` 는 전역 값 하나인데 갈래마다 달라야 한다 — Radiomics-only 와 Concatenation fusion 은 `'none'`,
Gated fusion 의 stage 2 만 `'lasso'` 다.
실행 사이에 손으로 고치면 107·427 이 조용히 줄어든 채 표에 오르므로, 갈래 이름 하나가 그 설정을 다 정하게 여기 모은다.
"""

import hashlib
import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import Config

META_COLUMNS = ['case_id', 'severity', 'data_source']
SEVERITY_LABELS = ('normal', 'nonsevere', 'severe')
DL_COLUMN_PREFIX = 'dl_embedding_feature_'
DATA_SOURCES = ('train', 'val')
PROVENANCE_JSON_NAME = 'provenance.json'
FEATURES_CSV_NAME = 'features.csv'
GATED_STAGE2_INPUTS = ('fused', 'penultimate', 'hidden1', 'penultimate_radiomics')
RADIOMICS_CLASSIFIER_FIELDS = ('classifiers', 'lr_c', 'lr_class_weight', 'mlp_alpha')


def features_dataset_name(base_dir=None, embedding_source=None):
    """embedding 출처별 특징 디렉토리 이름.

    `'oof'` 는 데이터셋 이름 그대로고 나머지는 그 뒤에 출처를 붙인다 — 한 디렉토리에 두 출처가 겹치면 어느 것으로 낸 표인지 못 가린다.
    """
    source = embedding_source or Config.CANONICAL_EMBEDDING_SOURCE
    name = os.path.basename(os.path.normpath(base_dir or Config.BASE_DIR))
    return name if source == 'oof' else f'{name}_{source}'


def default_features_path(mode, base_dir=None, embedding_source=None):
    """특징 CSV 의 기본 경로. 출처를 안 주면 정본으로 정한 출처를 쓴다."""
    return os.path.join(Config.EXTRACTED_FEATURES_DIR, mode,
                        features_dataset_name(base_dir, embedding_source), FEATURES_CSV_NAME)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_provenance(features_path):
    """특징 CSV 옆의 내력 파일. 없으면 `None` — 이 파일이 생기기 전에 뽑은 CSV 다.

    CSV 자체에는 어느 데이터셋·어느 embedding 출처에서 나왔는지가 안 남아, 두 벌을 놓고 뒤에 가릴 방법이 없다.
    사이드카는 자기가 설명하는 CSV 의 sha256 을 담는다 — 두 파일을 한 번에 바꿀 수 없어서, 대조하지 않으면 낡은 사이드카가 새 CSV 를 설명한 채 남는다.
    링크를 푼 자리를 먼저 보고 없으면 링크가 있던 자리를 본다 — 어느 쪽이든 해시가 안 맞으면 거절하므로, 심어 둔 사이드카는 자리와 무관하게 걸린다.
    읽다 실패하면 예외를 낸다. 못 읽은 것을 없는 것으로 치면 심어 둔 사이드카가 경고 한 줄로 통과한다.
    """
    resolved = os.path.realpath(features_path)
    actual = file_sha256(resolved)
    candidates = [os.path.join(os.path.dirname(resolved), PROVENANCE_JSON_NAME),
                  os.path.join(os.path.dirname(os.path.abspath(features_path)), PROVENANCE_JSON_NAME)]

    path = next((c for c in candidates if os.path.exists(c)), None)
    if path is None:
        return None

    with open(path, encoding='utf-8') as handle:
        provenance = json.load(handle)
    # json.load 는 목록·문자열·null 도 돌려준다. dict 로 가정하고 .get 을 부르면 AttributeError 가 호출부의 except 를 빠져나간다.
    if not isinstance(provenance, dict):
        raise RuntimeError(f"{path} 가 객체가 아니다 ({type(provenance).__name__})")
    if provenance.get('features_sha256') != actual:
        raise RuntimeError(f"{path} 는 {os.path.basename(resolved)} 의 내력이 아니다 "
                           f"(기록 {str(provenance.get('features_sha256'))[:12]}… · 실제 {actual[:12]}…)")
    return provenance


@dataclass(frozen=True)
class BranchSpec:
    """갈래 하나의 설정.

    `classifiers` 는 분류기 하나다. Radiomics-only 와 Concatenation fusion 의 분류기와 정칙화는 `search_classifiers.py` 가
    development 5-fold 로 고른 값이고, Ensemble 은 Radiomics-only 의 것을 그대로 받는다.
    `input_feature_count` 는 특징 선택을 걸지 않는 갈래에서 분류기가 실제로 받아야 하는 차원이다.
    `stage2_input` 은 gated 갈래에서만 뜻이 있고, `lr_c` · `lr_class_weight` · `mlp_alpha` 는 갈래마다 다른 정칙화를 정한다.
    """

    name: str
    label: str
    use_dl_embedding: bool
    feature_selection: str
    use_gated_fusion: bool = False
    use_ensemble: bool = False
    classifiers: tuple = ('LR',)
    input_feature_count: int = field(default=None)
    stage2_input: str = 'fused'
    lr_c: float = 1.0
    lr_class_weight: str = None
    mlp_alpha: float = 1.0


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
        # search_classifiers.py 가 18개 후보에서 고른 값이다. development 5-fold macro-AUROC 0.860 이고 후보 평균은 0.818 이다.
        classifiers=('MLP1',),
        mlp_alpha=10.0,
    ),
    'concat': BranchSpec(
        name='concat',
        label='Concatenation fusion',
        use_dl_embedding=True,
        feature_selection='none',
        input_feature_count=None,
        # search_classifiers.py 가 fold embedding bank 위의 development 5-fold 로 18개 후보에서 고른 값이다.
        # `C` 1e-4~1e-3 의 LR 네 후보가 0.8500~0.8502 로 평평해, 이 구간 안의 어느 값인지는 이 계측으로 안 갈린다.
        classifiers=('LR',),
        lr_c=1e-4,
        lr_class_weight='balanced',
    ),
    'gated': BranchSpec(
        name='gated',
        label='Gated fusion',
        use_dl_embedding=True,
        feature_selection='lasso',
        use_gated_fusion=True,
        classifiers=('LR',),
        # stage 2 도 427차원에 학습 258행이라 Concatenation fusion 과 같은 자리에서 같은 병이 걸렸다 — 기본 `C`=1.0 에서
        # end-to-end 표현 위의 macro-AUROC 이 0.8393 이고 1e-4 에서 0.8623 이다. 1e-4~1e-3 이 0.8605~0.8623 으로 평평해
        # fold 간 sd 0.019~0.029 안이다. `class_weight` 는 두 값의 차가 0.0002 라 Concatenation fusion 과 같은 쪽으로 맞췄다.
        lr_c=1e-4,
        lr_class_weight='balanced',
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
    if spec.use_ensemble:
        # 두 정의를 따로 적으면 Radiomics-only 만 고쳐도 Ensemble 이 옛 분류기로 test 를 연다.
        radiomics = BRANCHES['radiomics']
        spec = BranchSpec(**{**vars(spec), **{field: getattr(radiomics, field) for field in RADIOMICS_CLASSIFIER_FIELDS}})
    if len(spec.classifiers) != 1:
        raise ValueError(f"{spec.label}: 분류기가 하나가 아니다 {list(spec.classifiers)}")
    if spec.use_gated_fusion:
        # stage 2 의 입력과 특징 선택은 실행마다 바꿔 재는 자리라 갈래 정의가 아니라 Config 가 정한다.
        if Config.GATED_STAGE2_INPUT not in GATED_STAGE2_INPUTS:
            raise ValueError(f"모르는 stage 2 입력 {Config.GATED_STAGE2_INPUT} (가능: {', '.join(GATED_STAGE2_INPUTS)})")
        # 특징 선택기는 모르는 이름을 만나면 예외 대신 전 특징을 쓴다 — 여기서 안 막으면 오타 하나로 LASSO 가 조용히 꺼진 표가 나온다.
        methods = Config.get_available_feature_methods()
        if Config.GATED_STAGE2_FEATURE_SELECTION not in methods:
            raise ValueError(f"모르는 stage 2 특징 선택 {Config.GATED_STAGE2_FEATURE_SELECTION} "
                             f"(가능: {', '.join(methods)})")
        return BranchSpec(**{**vars(spec),
                             'feature_selection': Config.GATED_STAGE2_FEATURE_SELECTION,
                             'stage2_input': Config.GATED_STAGE2_INPUT})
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
    Config.LR_C = spec.lr_c
    Config.LR_CLASS_WEIGHT = spec.lr_class_weight
    Config.MLP_ALPHA = spec.mlp_alpha


def classifier_label(spec):
    """분류기 하나와 그것이 받는 정칙화만 적은 이름. 탐색 표의 후보 이름이자 실행 기록의 분류기 칸이다."""
    if len(spec.classifiers) != 1:
        raise ValueError(f"{spec.label}: 분류기가 하나가 아니다 {list(spec.classifiers)}")
    name = spec.classifiers[0]
    if name == 'LR':
        return f"LR (C={spec.lr_c:g}, class_weight={spec.lr_class_weight or 'none'})"
    if name in ('MLP1', 'MLP2'):
        return f"{name} (alpha={spec.mlp_alpha:g})"
    return name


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
    # 여기서는 실행 기록에 찍기만 한다. 내력이 깨졌다고 멀쩡한 CSV 로 도는 실행을 죽일 이유가 없다.
    try:
        provenance = read_provenance(path)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"    내력: 읽을 수 없음 — {error}")
    else:
        if provenance is None:
            print("    내력: 없음 — 어느 데이터셋과 embedding 출처에서 나온 CSV 인지 이 실행 기록에 안 남는다")
        else:
            print(f"    내력: {provenance.get('base_dir')} · embedding 출처 {provenance.get('embedding_source')}")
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


def select_folds(splits, folds):
    """`build_fold_splits` 결과에서 고른 fold 만 남긴다. `folds` 가 None 이면 그대로.

    배정에 없는 번호를 받으면 멈춘다 — 조용히 빈 목록을 돌려주면 학습이 아무것도 안 하고 정상 종료한다.
    """
    if folds is None:
        return splits

    wanted = set(folds)
    unknown = sorted(wanted - {fold for fold, _ in splits})
    if unknown:
        raise ValueError(f"배정에 없는 fold {unknown} 을 학습하라고 받았다")
    return [(fold, index) for fold, index in splits if fold in wanted]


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
