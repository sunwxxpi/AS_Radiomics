"""fold 모델 하나가 development 310행을 전부 뽑은 embedding 한 벌 — 그것이 bank 하나다.

fold k 모델은 fold k 를 학습에서 뺐다. 그래서 bank k 안에서 학습 행(fold≠k)은 그 모델이 외운 것이고 fold k 행은 못 본 것이라,
refit embedding 을 쓸 때의 development/test 비대칭과 구조가 같다. test 를 안 열고 test 조건의 성적을 보는 수단이 이것뿐이다.
"""

import json
import os

import numpy as np

from config import Config
from trainer.branches import DL_COLUMN_PREFIX, PROVENANCE_JSON_NAME, dl_columns, file_sha256

BANKS_NPZ_NAME = 'embedding_banks.npz'
CASE_IDS_KEY = 'case_ids'
BANK_KEY_PREFIX = 'bank_'


def _bank_key(fold):
    return f'{BANK_KEY_PREFIX}{fold}'


def save_banks(path, case_ids, banks):
    """bank 를 npz 한 벌로 낸다. 행 순서를 뒤에 대조할 수 있게 `case_id` 를 같이 담는다."""
    arrays = {CASE_IDS_KEY: np.asarray(case_ids, dtype=str)}
    for fold, values in banks.items():
        arrays[_bank_key(fold)] = np.asarray(values, dtype=np.float32)

    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    np.savez_compressed(path, **arrays)


def read_provenance(banks_path):
    """npz 옆의 내력 파일. 없으면 `None` — 이 파일이 생기기 전에 뽑은 bank 다.

    npz 안에는 어느 특징 CSV·어느 가중치로 뽑은 것인지가 안 남아, DL 을 다시 학습해도 낡은 bank 가 그대로 읽힌다.
    사이드카는 자기가 설명하는 npz 의 sha256 을 담는다 — 대조하지 않으면 낡은 사이드카가 새 npz 를 설명한 채 남는다.
    """
    path = os.path.join(os.path.dirname(os.path.abspath(banks_path)), PROVENANCE_JSON_NAME)
    if not os.path.exists(path):
        return None

    with open(path, encoding='utf-8') as handle:
        provenance = json.load(handle)
    if not isinstance(provenance, dict):
        raise RuntimeError(f"{path} 가 객체가 아니다 ({type(provenance).__name__})")

    actual = file_sha256(banks_path)
    if provenance.get('banks_sha256') != actual:
        raise RuntimeError(f"{path} 는 {os.path.basename(banks_path)} 의 내력이 아니다 "
                           f"(기록 {str(provenance.get('banks_sha256'))[:12]}… · 실제 {actual[:12]}…)")
    return provenance


def load_banks(path, case_ids, features_path=None):
    """npz 를 읽어 `{fold: (N, D) 배열}` 로. 넘긴 `case_ids` 와 행 순서까지 같아야 통과한다.

    행 순서가 어긋난 bank 를 그대로 쓰면 케이스와 embedding 이 뒤섞인 채로 성적이 나오고 결과만 보고는 가릴 수 없다.
    `features_path` 를 주면 그 CSV 로 뽑은 bank 가 맞는지 내력으로 대조한다 — 행 이름과 차원은 맞는 채로 값만 낡을 수 있다.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"embedding bank 를 찾을 수 없다: {path} — extract_embedding_banks.py 를 먼저 돌린다")

    provenance = read_provenance(path)
    if provenance is None:
        print(f"    {path}: 내력이 없어 어느 특징 CSV 로 뽑은 bank 인지 대조하지 못한다")
    elif features_path is not None:
        recorded, actual = provenance.get('features_sha256'), file_sha256(features_path)
        if recorded != actual:
            raise RuntimeError(f"{path} 는 다른 특징 CSV 로 뽑은 bank 다 "
                               f"(기록 {str(recorded)[:12]}… · 실제 {actual[:12]}…) — 다시 뽑는다")

    with np.load(path, allow_pickle=False) as stored:
        if CASE_IDS_KEY not in stored:
            raise ValueError(f"{path}: {CASE_IDS_KEY} 가 없어 행 순서를 대조할 수 없다")

        stored_case_ids = [str(case_id) for case_id in stored[CASE_IDS_KEY]]
        wanted = [str(case_id) for case_id in case_ids]
        if stored_case_ids != wanted:
            if set(stored_case_ids) != set(wanted):
                only_bank = sorted(set(stored_case_ids) - set(wanted))
                only_wanted = sorted(set(wanted) - set(stored_case_ids))
                raise ValueError(f"{path}: 케이스가 다르다 (bank 에만 {len(only_bank)}건 {only_bank[:5]}, "
                                 f"넘긴 쪽에만 {len(only_wanted)}건 {only_wanted[:5]})")
            raise ValueError(f"{path}: 케이스는 같은데 행 순서가 다르다")

        folds = sorted(int(key[len(BANK_KEY_PREFIX):]) for key in stored.files
                       if key.startswith(BANK_KEY_PREFIX))
        expected = list(range(1, Config.DL_NUM_FOLDS + 1))
        if folds != expected:
            raise ValueError(f"{path}: bank 가 fold {folds} 만 있다 (기대 {expected})")

        banks = {}
        for fold in folds:
            values = np.asarray(stored[_bank_key(fold)], dtype=np.float64)
            if values.shape != (len(wanted), Config.DL_EMBEDDING_DIM):
                raise ValueError(f"{path}: bank {fold} 이 {values.shape} 다 "
                                 f"(기대 {(len(wanted), Config.DL_EMBEDDING_DIM)})")
            banks[fold] = values

    return banks


def extract_banks(case_ids, image_paths, model_paths):
    """fold 모델마다 넘긴 케이스를 전부 뽑아 `{fold: (N, D) 배열}` 로.

    추출기가 모델 한 벌을 GPU 에 올리므로 fold 를 다 끝낸 뒤에 다음 fold 로 넘어간다.
    """
    from trainer.dl_embedding_extractor import DLEmbeddingExtractor

    missing = [path for path in image_paths if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(f"영상 파일이 {len(missing)}건 없다: {missing[:3]}")

    banks = {}
    for fold, model_path in sorted(model_paths.items()):
        print(f"\n=== fold {fold} 모델로 {len(case_ids)}행 추출 ===", flush=True)
        extractor = DLEmbeddingExtractor(
            model_path=model_path,
            model_type=Config.DL_MODEL_TYPE,
            nnunet_config=Config.DL_NNUNET_CONFIG if Config.DL_MODEL_TYPE == 'nnunet' else None,
            img_size=Config.DL_IMG_SIZE
        )

        rows = []
        for case_id, image_path in zip(case_ids, image_paths):
            values = extractor.extract_features_for_case(image_path, case_id)
            if not values:
                raise RuntimeError(f"fold {fold} 의 {case_id} 에서 embedding 을 못 뽑았다")
            if len(values) != Config.DL_EMBEDDING_DIM:
                raise RuntimeError(f"fold {fold} 의 {case_id} 가 {len(values)}차원이다 "
                                   f"(기대 {Config.DL_EMBEDDING_DIM})")
            rows.append([values[f'{DL_COLUMN_PREFIX}{index + 1}'] for index in range(len(values))])

        banks[fold] = np.asarray(rows, dtype=np.float32)
        del extractor

    return banks


def frame_with_bank(development_df, bank):
    """development 프레임의 embedding 열만 bank 값으로 갈아끼운 사본."""
    columns = dl_columns(development_df)
    if len(columns) != bank.shape[1]:
        raise ValueError(f"embedding 열이 {len(columns)}개인데 bank 는 {bank.shape[1]}차원이다")
    if len(development_df) != bank.shape[0]:
        raise ValueError(f"development 가 {len(development_df)}행인데 bank 는 {bank.shape[0]}행이다")

    replaced = development_df.copy()
    replaced[columns] = bank
    return replaced
