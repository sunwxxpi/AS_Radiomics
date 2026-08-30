"""fold 체크포인트 하나가 development 322행에서 낸 stage 2 표현 한 벌 — 그것이 bank 하나다.

fold k 체크포인트는 fold k 를 학습에서 뺐으므로 bank k 안에서 fold k 행만 못 본 것이다.
표현을 npz 로 떨어뜨려 두면 GPU 는 한 번만 돌고 그 위의 후보 훑기는 몇 번을 다시 돌려도 sklearn 만 돈다 —
후보가 수백이라 표현을 매번 다시 뽑으면 훑기 자체가 안 된다.
헤드의 마지막 선형층도 같이 담는다. stage 2 를 그 가중치 쪽으로 수축시키려면 표현만으로는 부족하다.
"""

import json
import os

import numpy as np
import pandas as pd
import torch

from config import Config
from gated_models.end_to_end import (DEVELOPMENT_PROBS_CSV_NAME, FOLD_EPOCHS_CSV_NAME, PROBABILITY_COLUMNS,
                                     PROBABILITY_VALUE_COLUMNS)
from stats.metrics import CLASS_LABELS
from trainer.branches import GATED_STAGE2_INPUTS, PROVENANCE_JSON_NAME, build_fold_splits, file_sha256
from trainer.development_cv import check_fold_agreement
from trainer.embedding_banks import read_provenance

STAGE2_BANKS_NPZ_NAME = 'stage2_banks.npz'
CASE_IDS_KEY = 'case_ids'
BANK_KEY_PREFIX = 'bank_'
HEAD_WEIGHT_PREFIX = 'head_weight_'
HEAD_BIAS_PREFIX = 'head_bias_'

REPRESENTATION_MODES = ('within', 'oof')

# float32 왕복에서 오는 폭보다 훨씬 크고, 다른 fold 의 체크포인트가 내는 차(0.6 이상)보다는 훨씬 작다.
HEAD_PROBABILITY_TOLERANCE = 1e-4


def _bank_key(fold, source):
    return f'{BANK_KEY_PREFIX}{fold}_{source}'


def checkpoint_path(checkpoint_dir, fold):
    return os.path.join(checkpoint_dir, f'fold_{fold}_best_model.pth')


def save_banks(path, case_ids, banks, heads):
    """bank 와 헤드 가중치를 npz 한 벌로 낸다. 행 순서를 뒤에 대조할 수 있게 `case_id` 를 같이 담는다."""
    arrays = {CASE_IDS_KEY: np.asarray(case_ids, dtype=str)}
    for (fold, source), values in banks.items():
        arrays[_bank_key(fold, source)] = np.asarray(values, dtype=np.float32)
    for fold, (weight, bias) in heads.items():
        arrays[f'{HEAD_WEIGHT_PREFIX}{fold}'] = np.asarray(weight, dtype=np.float32)
        arrays[f'{HEAD_BIAS_PREFIX}{fold}'] = np.asarray(bias, dtype=np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **arrays)


def write_provenance(banks_path, checkpoint_dir, mode, features_path, assignment_path):
    """npz 안에는 어느 체크포인트·어느 CSV 로 뽑은 것인지가 안 남아, 행 이름과 차원이 맞는 채로 값만 낡은 bank 를 못 가린다."""
    path = os.path.join(os.path.dirname(os.path.abspath(banks_path)), PROVENANCE_JSON_NAME)
    temp_path = path + '.tmp'
    with open(temp_path, 'w', encoding='utf-8') as handle:
        json.dump({'fold_checkpoints': os.path.abspath(checkpoint_dir),
                   'mode': mode,
                   'features': os.path.abspath(features_path),
                   'features_sha256': file_sha256(features_path),
                   'fold_assignment': os.path.abspath(assignment_path),
                   'fold_assignment_sha256': file_sha256(assignment_path),
                   'sources': list(GATED_STAGE2_INPUTS),
                   'banks_sha256': file_sha256(banks_path)},
                  handle, ensure_ascii=False, indent=2)
    os.replace(temp_path, path)
    return path


def load_banks(path, case_ids, features_path=None, fold_assignment_path=None):
    """npz 를 읽어 `({(fold, 표현): (N, D) 배열}, {fold: (W, b)})` 로. 넘긴 `case_ids` 와 행 순서까지 같아야 통과한다.

    행 순서가 어긋난 bank 를 그대로 쓰면 케이스와 표현이 뒤섞인 채로 성적이 나오고 결과만 보고는 가릴 수 없다.
    `features_path` 와 `fold_assignment_path` 를 주면 그것으로 뽑은 bank 가 맞는지 내력으로 대조한다 —
    행 이름과 차원은 맞는 채로 값만 낡을 수 있다.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"stage 2 bank 를 찾을 수 없다: {path} — extract_stage2_banks.py 를 먼저 돌린다")

    provenance = read_provenance(path)
    if provenance is None:
        print(f"    {path}: 내력이 없어 어느 체크포인트로 뽑은 bank 인지 대조하지 못한다")
    else:
        for key, actual_path in (('features_sha256', features_path),
                                 ('fold_assignment_sha256', fold_assignment_path)):
            if actual_path is None:
                continue
            recorded, actual = provenance.get(key), file_sha256(actual_path)
            if recorded != actual:
                raise RuntimeError(f"{path} 는 다른 {key[:-7]} 로 뽑은 bank 다 "
                                   f"(기록 {str(recorded)[:12]}… · 실제 {actual[:12]}…) — 다시 뽑는다")

    folds = sorted(range(1, Config.DL_NUM_FOLDS + 1))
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

        banks, heads = {}, {}
        for fold in folds:
            for source in GATED_STAGE2_INPUTS:
                key = _bank_key(fold, source)
                if key not in stored:
                    raise ValueError(f"{path}: {key} 가 없다 — 표현을 늘린 뒤에 안 다시 뽑은 bank 다")
                values = np.asarray(stored[key], dtype=np.float64)
                if values.shape[0] != len(wanted):
                    raise ValueError(f"{path}: {key} 가 {values.shape[0]}행이다 (기대 {len(wanted)})")
                # NaN 은 전처리의 평균 대체가 조용히 삼켜 그 열만 상수가 된 채 표에 오른다.
                if not np.isfinite(values).all():
                    raise ValueError(f"{path}: {key} 에 유한하지 않은 값이 있다")
                banks[(fold, source)] = values

            weight_key, bias_key = f'{HEAD_WEIGHT_PREFIX}{fold}', f'{HEAD_BIAS_PREFIX}{fold}'
            if weight_key not in stored or bias_key not in stored:
                raise ValueError(f"{path}: fold {fold} 의 헤드 가중치가 없다")
            heads[fold] = (np.asarray(stored[weight_key], dtype=np.float64),
                           np.asarray(stored[bias_key], dtype=np.float64))

    for source in GATED_STAGE2_INPUTS:
        dimensions = {banks[(fold, source)].shape[1] for fold in folds}
        if len(dimensions) != 1:
            raise ValueError(f"{path}: {source} 의 차원이 fold 마다 다르다 ({sorted(dimensions)})")

    # 헤드로 수축시키는 쪽은 모자란 폭을 0 으로 채워 맞추므로, 여기서 안 보면 헤드가 받던 것보다 좁은 가중치도 조용히 통과한다.
    for fold, (weight, bias) in heads.items():
        expected = (len(CLASS_LABELS), banks[(fold, 'penultimate')].shape[1])
        if weight.shape != expected or bias.shape != (expected[0],):
            raise ValueError(f"{path}: fold {fold} 의 헤드가 {weight.shape} · {bias.shape} 다 "
                             f"(기대 {expected} · {(expected[0],)})")

    return banks, heads


def assemble(banks, source, fold_of_row, evaluation_fold, mode):
    """후보 하나가 받을 (N, D) 행렬.

    `'within'` 은 평가 fold 의 체크포인트 하나로 전 행을 채운다 — 학습 행은 그 체크포인트가 외운 것이다.
    `'oof'` 는 행마다 그 행을 안 본 체크포인트로 채워 암기를 없애지만, 출처가 5벌이라 좌표계가 갈릴 수 있다.
    """
    if mode == 'within':
        return banks[(evaluation_fold, source)]
    if mode == 'oof':
        rows = [banks[(fold, source)][index] for index, fold in enumerate(fold_of_row)]
        return np.stack(rows, axis=0)
    raise ValueError(f"모르는 표현 모드 {mode} (가능: {', '.join(REPRESENTATION_MODES)})")


def check_checkpoint_provenance(checkpoint_dir, features_path, fold_of_case):
    """체크포인트를 낸 실행이 이번과 같은 fold 배정·같은 특징 CSV 로 돌았는지 보고, stage 1 이 남긴 확률을 돌려준다.

    배정이 갈리면 그 fold 모델이 학습한 행을 채점해 macro-AUROC 이 1.0 에 붙고, 특징 CSV 가 갈리면 radiomics 스케일러가
    stage 1 통계가 아니게 돼 표현이 조용히 달라진다. 둘 다 낸 수만 보고는 못 가린다.
    """
    probabilities_path = os.path.join(checkpoint_dir, DEVELOPMENT_PROBS_CSV_NAME)
    if not os.path.exists(probabilities_path):
        raise FileNotFoundError(f"체크포인트가 어느 fold 를 held-out 으로 뒀는지 알 수 없다: {probabilities_path} 가 없다 — "
                                f"이 파일을 안 남기던 때의 실행이면 fold 를 다시 돌린다")
    probabilities = pd.read_csv(probabilities_path)
    absent = [column for column in ('case_id', 'fold') + PROBABILITY_COLUMNS
              if column not in probabilities.columns]
    if absent:
        raise ValueError(f"{probabilities_path}: 필요한 컬럼이 없다: {absent}")
    check_fold_agreement(probabilities, fold_of_case, probabilities_path)

    # fold 하나가 322행 GPU 추론이라, 없는 체크포인트를 돌다가 만나면 그 앞의 fold 를 헛돈다.
    missing = [fold for fold in sorted(set(fold_of_case.values()))
               if not os.path.exists(checkpoint_path(checkpoint_dir, fold))]
    if missing:
        raise FileNotFoundError(f"fold {missing} 의 체크포인트가 없다: {checkpoint_dir}")

    epochs_path = os.path.join(checkpoint_dir, FOLD_EPOCHS_CSV_NAME)
    if not os.path.exists(epochs_path):
        raise FileNotFoundError(f"체크포인트를 학습한 특징 CSV 를 알 수 없다: {epochs_path} 가 없다")
    recorded = pd.read_csv(epochs_path)
    if 'features_sha256' not in recorded.columns:
        raise ValueError(f"{epochs_path}: features_sha256 컬럼이 없다 — 내력을 안 남긴 옛 기록이므로 fold 를 다시 돌린다")
    # 행이 하나도 없으면 아래 대조가 빈 집합을 훑어 조용히 통과한다.
    if sorted(recorded['fold']) != sorted(set(fold_of_case.values())):
        raise ValueError(f"{epochs_path} 에 fold {sorted(recorded['fold'])} 만 있다 "
                         f"(기대 {sorted(set(fold_of_case.values()))})")

    # 경로가 아니라 내용으로 본다 — 같은 자리의 CSV 가 다른 설정으로 덮여도 경로는 그대로다.
    actual = file_sha256(features_path)
    differing = sorted({str(item) for item in recorded['features_sha256'] if str(item) != actual})
    if differing:
        raise ValueError(f"{epochs_path}: 체크포인트가 다른 특징 CSV 로 학습됐다 "
                         f"(기록 {[item[:12] + '…' for item in differing]} · 이번 --features {actual[:12]}…)")
    return probabilities


def check_head_reproduces(model, penultimate, case_ids, recorded, fold):
    """그 `.pth` 가 정말 이 fold 의 것인지, stage 1 이 남긴 held-out 확률을 다시 내어 본다.

    배정과 특징 CSV 가 맞아도 체크포인트 파일끼리 자리가 바뀌어 있으면 그 모델이 학습한 행을 채점하게 되는데,
    그것만은 CSV 셋을 아무리 대조해도 안 드러난다. 마지막 선형층만 더 태우면 되므로 추론을 새로 돌 필요가 없다.
    """
    with torch.no_grad():
        logits = model.fusion.classifier[-1](torch.as_tensor(penultimate, device=next(model.parameters()).device))
        reproduced = torch.softmax(logits, dim=1).cpu().numpy()

    position = {case_id: index for index, case_id in enumerate(case_ids)}
    held_out = recorded[recorded['fold'] == fold]
    delta = np.abs(reproduced[[position[case_id] for case_id in held_out['case_id']]]
                   - held_out[list(PROBABILITY_VALUE_COLUMNS)].to_numpy(dtype=float))
    if delta.max() > HEAD_PROBABILITY_TOLERANCE:
        raise RuntimeError(f"fold {fold} 체크포인트가 stage 1 때와 다른 확률을 낸다 (최대 차 {delta.max():.3g}) — "
                           f"그 fold 의 파일이 아니다")
    return float(delta.max())


def load_model(trainer, data, tag, checkpoint):
    """체크포인트를 통째로 실은 추론용 모델. 인코더 가중치는 체크포인트가 덮으므로 따로 안 싣는다."""
    model = trainer._build_model(data, tag, load_encoder=False)
    model.load_state_dict(torch.load(checkpoint, map_location=trainer.device)['model_state_dict'])
    model.eval()
    return model


def head_layer(model):
    """헤드의 마지막 선형층 `(W, b)`."""
    last = model.fusion.classifier[-1]
    return last.weight.detach().cpu().numpy(), last.bias.detach().cpu().numpy()


def extract_representations(trainer, model, data, sources):
    """`data` 전 행의 stage 2 표현을 `{표현: (N, D)}` 로. 스케일러는 부르는 쪽이 맞춰 둔 것을 쓴다."""
    loader = trainer._loader(data, np.arange(len(data['case_ids'])), trainer.test_transform, shuffle=False)
    collected = {source: [] for source in sources}
    with torch.no_grad():
        for batch in loader:
            radiomics = batch['radiomics'].to(trainer.device)
            embedding = model.embedding_norm(model.backbone(batch['image'].to(trainer.device)))
            for source in sources:
                collected[source].append(
                    model.fusion.extract_stage2_features(radiomics, embedding, source).cpu().numpy())
    return {source: np.concatenate(parts, axis=0) for source, parts in collected.items()}


def extract_banks(trainer, checkpoint_dir, development_df, fold_of_case, stage1_probabilities):
    """fold 체크포인트마다 development 전 행의 표현을 뽑는다.

    스케일러는 그 fold 의 train 으로만 맞춘다 — stage 1 을 학습할 때와 같은 통계여야 표현이 그때와 같다.
    """
    data = trainer.prepare_data(development_df)

    banks, heads = {}, {}
    for fold, (train_idx, _) in build_fold_splits(development_df, fold_of_case):
        print(f"\n  === fold {fold} 표현 추출 ===", flush=True)
        trainer.fit_scaler(data['X_radiomics'][train_idx], fold)
        model = load_model(trainer, data, fold, checkpoint_path(checkpoint_dir, fold))

        for source, values in extract_representations(trainer, model, data, GATED_STAGE2_INPUTS).items():
            banks[(fold, source)] = values
            print(f"    {source}: {values.shape[1]}차원")

        moved = check_head_reproduces(model, banks[(fold, 'penultimate')], data['case_ids'],
                                      stage1_probabilities, fold)
        print(f"    체크포인트 확인: stage 1 이 남긴 held-out 확률과 최대 {moved:.1e} 차이")

        heads[fold] = head_layer(model)
        del model

    return data['case_ids'], banks, heads
