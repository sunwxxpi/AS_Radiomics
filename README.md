# AS_Radiomics

심장 CT 로 대동맥 판막 협착증(AS) 중증도를 `normal` / `nonsevere` / `severe` 3클래스로 분류한다.
nnU-Net 으로 대동맥 판막 석회화(AVC) 마스크를 얻고, 그 마스크 ROI 에서 뽑은 handcrafted radiomics 와 3D CNN 임베딩을 융합해 분류기를 학습한다.

## 사용법

모든 스크립트는 저장소 루트에서 실행한다. 기본 경로가 cwd 상대라 하위 디렉토리에서 실행하면 어긋난다.

```bash
python main.py    # Radiomics + ML 파이프라인. 설정은 config.py 를 직접 고친다 (CLI 인자 없음)

python extract_features.py --base-dir ./data/datasets/<데이터셋>   # 특징만 뽑아 CSV 로 저장
python compare_feature_arms.py                                     # 두 팔 특징 CSV 대조

python run_branch.py --branch radiomics|concat|gated|ensemble      # 뽑아 둔 특징 CSV 로 갈래 하나를 학습·평가
python evaluate_development.py                                     # development 322 안에서만 여섯 후보를 견주는 계측기
python check_embedding_source.py                                   # development embedding 이 한 좌표계에서 나왔는지 점검
python extract_embedding_banks.py                                  # fold 모델별 development embedding. 계측기의 --embedding-banks 입력
python train_gated_end_to_end.py --stage folds|refit|all           # 인코더까지 여는 gated fusion 학습 (--smoke-test 로 배선만 확인)
python extract_stage2_banks.py --fold-checkpoints <디렉토리>        # 그 fold 체크포인트별 stage 2 표현. GPU 를 쓰는 유일한 단계다
python evaluate_end_to_end_stage2.py --banks <npz>                 # 그 표현 위에서 stage 2 입력·특징 선택·분류기를 고른다
python predict_end_to_end_stage2.py --checkpoint-dir <디렉토리>     # refit 체크포인트로 제안 모델을 stage 2 까지 태워 test 추론. --fake-test-fold 는 test 를 안 연다

python DL_Classification/dl_cls_train.py
python DL_Classification/dl_cls_test.py --enable_cam
python DL_Classification/dl_cls_test.py --stage development        # development 확률 CSV. test 를 열지 않는다

python analyze_statistics.py --manifest <manifest.json> --output-dir <dir>
python collect_results.py                                          # results/manifest.json 이 정본으로 지정한 run 에서 test · development 결과를 results/ 로 모은다

tensorboard --logdir DL_Classification/logs/{writer_comment}
```

`{writer_comment}` 는 `config.py` 의 `Config.DL_COMMENT_WRITER` 하나가 정한다 — `{model_type}_{D}_{H}_{W}_{BASE_DIR 폴더 이름}` 이다.
`main.py` 도 이 이름으로 DL 산출물을 찾는다. DL 스크립트의 모델·입력 크기·경로·fold 수·분할 인자는 `config.py` 의 같은 값을 기본값으로 받고, 다르게 주면 시작 전에 멈춘다.

`dl_cls_train.py` 는 5-fold 를 돌린 뒤 development 전체로 refit 까지 한다 — GPU 학습 6회다. `--stage folds` / `--stage refit` 로 끊어 돌릴 수 있다.
refit 종료 epoch 은 fold 별 best epoch 의 중앙값이라, `weights/{writer_comment}/fold_best_epochs.csv` 에 fold 가 `DL_NUM_FOLDS` 만큼 다 있어야 `--stage refit` 이 돈다.
`--resume` 은 그 기록과 `best_model.pth` 가 둘 다 있는 fold 만 건너뛴다. 기록에 적힌 학습 인자나 `cls_fold_assignment.csv` 의 배정이 지금과 다르면 덮어쓰기 전에 멈춘다.
이어 돌릴 때는 fold 를 돌릴 때 쓴 인자를 그대로 다시 넘기고, 처음부터 돌릴 때는 그 가중치 디렉토리를 먼저 지운다.

`dl_cls_test.py` 도 같은 `--stage` 를 받는다. 융합 갈래가 읽는 DL 확률은 refit 것(`results/{writer_comment}/probs/refit.csv`) 하나다.
그 가중치가 없으면 그 자리에서 멈춘다. fold 5개 평가는 DL 팔 내부 점검용이라 가중치가 없는 fold 만 건너뛴다.
`--stage development` 는 test 를 열지 않고 fold 모델이 자기 held-out development fold 만 추론해 `probs/development.csv` 를 남긴다.
development 계측기의 DL-only 행이 이것이다.
`--stage all` 에는 안 들어가고, fold 가중치가 하나라도 없으면 행이 모자란 CSV 를 쓰지 않고 멈춘다. 학습 쪽은 `--stage development` 를 받으면 시작 전에 멈춘다.

`extract_features.py` 는 radiomics 와 DL 임베딩을 뽑아 CSV 로만 쓴다 — 분류기는 학습하지 않는다.
`--embedding-source` 가 development 행의 임베딩 출처를 정한다(`oof` / `refit`).
`--reuse-radiomics` 는 이미 뽑아 둔 CSV 의 radiomics 열을 그대로 써서 DL 부분만 다시 붙인다.
**출처가 출력 디렉토리 이름에 붙는다** — `oof` 는 데이터셋 이름 그대로, 나머지는 그 뒤에 출처를 붙인다. 두 출처가 같은 자리를 겨누지 않게 하려는 것이다.
정본 출처는 `Config.CANONICAL_EMBEDDING_SOURCE` 하나가 정하고 지금은 `refit` 이다 — `--embedding-source` 의 기본값이자 갈래 진입점들이 `--features` 없이 읽는 자리다.
(`compare_feature_arms.py` 는 예외다. 두 마스크 팔의 radiomics 를 대조하는 것이라 출처와 무관하게 접미사 없는 디렉토리를 본다.)
GT 마스크 팔처럼 자기 DL 학습이 없는 데이터셋도 `--base-dir` 로 넘길 수 있다.
DL 가중치는 `Config.BASE_DIR` 이 정한 `{writer_comment}` 에 묶인 채라 데이터셋을 바꿔도 따라가지 않는다.
특징 개수가 `RADIOMICS_FEATURE_COUNT` · `DL_EMBEDDING_DIM` 과 다르거나, 행 수가 영상 파일 수와 다르거나, `case_id` 가 겹치거나 결측이 있으면 CSV 를 쓰지 않는다.
출력은 `--mode` 별로 갈라 쓴다 — 모드가 라벨 어휘를 바꾸므로 한자리에 두면 다른 모드의 CSV 를 그대로 읽는다.

`compare_feature_arms.py` 는 두 팔의 CSV 가 `case_id` 로 바로 짝지어지는지 확인한 뒤, 케이스마다 crop 창·임베딩·radiomics 가 두 팔에서 같은지를 남긴다.
crop 창이 같으면 영상이 같아 임베딩도 바이트 동일이어야 하므로, 둘이 어긋나는 케이스가 있으면 종료코드 1 이다.

`run_branch.py` 는 `extract_features.py` 가 남긴 CSV 를 입력으로 받아 갈래 하나만 돈다 — 갈래마다 추출을 되풀이하지 않으려는 것이다.
`--branch` 하나가 특징 선택 방법과 융합 방식·분류기 후보를 다 정하므로 실행 사이에 `config.py` 를 고칠 일이 없다.

| `--branch` | 특징 | `FEATURE_SELECTION_METHOD` | 분류기 | 선행 조건 |
| --- | --- | --- | --- | --- |
| `radiomics` | radiomics 107 | `none` | development 5-fold 로 {LR, MLP1, MLP2} 중 선택 | fold 배정 CSV |
| `concat` | radiomics + DL 427 | `none` | 같은 방식으로 선택 | fold 배정 CSV |
| `gated` | stage 2 입력은 `Config.GATED_STAGE2_INPUT` 이 정한다 | `Config.GATED_STAGE2_FEATURE_SELECTION` | LR 고정 | fold 배정 CSV |
| `ensemble` | radiomics 107 + DL 확률 | `none` | radiomics 쪽만 선택 | 위에 더해 `probs/refit.csv` 와 `probs/development.csv` |

- **분류기 선택은 development 5-fold macro-AUROC 최대**이고 동점이면 후보 리스트에서 앞선 것이다. 근거는 `classifier_selection.csv` 에 fold 별로 남는다.
  test 는 고른 뒤에만 열고, 고른 분류기 하나만 development 322 로 fit 해 test 를 추론한다.
- **`ensemble` 은 DL 임베딩 없이 돈다.** radiomics-only 확률과 `probs/refit.csv` 를 섞을 뿐이라 427차원 concat 모델과는 무관하다.
  **50:50 이 아니라 가중 평균이고, 가중치는 development 의 held-out 확률에서 macro-AUROC 가 가장 높은 것으로 고른다.**
  그래서 `probs/development.csv` 도 선행 조건이다 — test 확률로 고르면 그 뒤의 test 평가가 held-out 이 아니게 된다.
  고른 값은 `ensemble_weight.csv` 로 남는다. `Config.ENSEMBLE_RADIOMICS_WEIGHT` 에 값을 박으면 고르지 않고 그것을 쓴다.
- **`gated` 의 stage 2 는 네 입력 중 하나를 받는다.** `fused` 는 gate 를 막 통과한 427, `penultimate` 는 분류 헤드의 마지막 선형층 직전 128,
  `hidden1` 은 헤드의 첫 은닉 블록 직후 256, `penultimate_radiomics` 는 그 128 에 radiomics 107 을 다시 붙인 235 다.
  기본값은 원고 명세 그대로인 `fused` + `lasso` 다. 계측기는 `--gated-stage2-input` · `--gated-stage2-selection` 으로 받는다.
- 갈래마다 분류기 입력 차원을 실측해 `none` 인 갈래가 107·427 이 아니면 멈춘다.

`evaluate_development.py` 는 test 를 열지 않고 여섯 후보를 development 322 안에서만 견준다.
DL 학습과 **같은** 5-fold 로 갈라 fold 별 accuracy · macro-F1 · macro-AUROC 를 낸다.
C1(제안 모델이 세 지표 다 1위) · C2(융합 4개가 단일 모달 2개보다 macro-AUROC 높음)를 판정한다.
`dl_cls_test.py --stage development` 가 만든 확률 CSV 가 DL-only 행이라 그것이 선행 조건이다.
C3 는 test 확률 위의 부트스트랩 검정이라 여기서 판정하지 않는다.
`run_settings.csv` 에 이 실행이 무엇으로 돈 것인지 한 행으로 남는다 — 요약 CSV 의 갈래 이름만으로는 설정을 알 수 없다.

`--embedding-banks` 를 주면 **test 조건을 흉내 낸 채로** 잰다.
fold k 모델은 fold k 를 학습에서 뺐으므로, 그 모델로 development 322행을 다 뽑으면 fold k 행은 못 본 것이고 나머지는 외운 것이다.
bank 는 `extract_embedding_banks.py` 가 만들고, npz 가 `case_id` 를 같이 담아 행 순서가 어긋나면 읽는 자리에서 멈춘다.
npz 옆 내력이 그것을 뽑은 특징 CSV 의 sha256 을 담아, 행 이름과 차원은 맞는 채로 값만 낡은 bank 도 걸린다.
영상은 `--base-dir` 이 정하고 특징 CSV 의 내력에 적힌 데이터셋과 다르면 멈춘다 — 두 마스크 팔의 케이스가 부분집합 관계라 어긋나도 "영상이 없다" 로는 안 걸린다.

`check_embedding_source.py` 는 embedding 만으로 fold 번호를 맞히는 정확도를 낸다.
좌표계가 한 벌이면 우연 수준(1/fold 수)이고 행마다 다른 fold 모델에서 나왔으면 1.0 에 붙는다. radiomics 를 같은 방식으로 재 대조군으로 둔다.

`train_gated_end_to_end.py` 는 인코더 · gate · 분류 헤드를 한 그래프에 놓고 같이 학습한다.
임베딩을 얼린 채 뒤에 분류기를 얹으면 융합 갈래의 천장이 DL 팔의 헤드 자신이라, 그 밖으로 나가려면 인코더까지 열어야 한다.
fold 배정은 `cls_fold_assignment.csv` 를 그대로 쓰고, radiomics 스케일러는 그 fold 의 train 으로만 맞추며, backbone 학습률은 헤드의 `backbone_lr_ratio` 배다.
stage 1 설정(`--seed` · `--learning-rate` · `--backbone-lr-ratio` · `--weight-decay` · `--dropout` · `--epochs` · `--patience`)은 CLI 로 덮고, 덮은 값은 fold 기록에 남아 다른 설정의 fold 위에 refit 이 얹히지 않는다.
인코더 초기 가중치는 그 fold 의 DL 팔 체크포인트에서 온다(`--encoder-init dl`) — fold k 모델은 fold k 를 안 봤다.
낸 `test_cases_prediction_results.csv` 와 `model_validation_summary.csv` 는 `run_branch.py` 가 내는 것과 이름·컬럼이 같다.
gate 가 두 입력에 건 가중치 크기는 `gate_weight_norms.csv` 로 남는다 — radiomics 쪽이 DL 쪽보다 훨씬 작으면 융합이 이름뿐이다.
실행 전에 무작위 입력 한 배치로 **두 입력이 분류 헤드까지 닿는지** 먼저 본다 — 한쪽만 쓰는 그래프가 돼도 학습은 예외 없이 끝나고 표까지 나오기 때문이다.
`--folds` 로 fold 를 나눠 돌릴 수 있고, 그때는 `--stage folds` 여야 한다 — `--stage all` 은 다섯 fold 의 중앙값으로 종료 epoch 을 정한다.
`gated_fold_best_epochs.csv` 는 이번에 돌린 fold 만 갈아끼우고 나머지는 남긴다.
**나눠 돌리는 실행에는 전부 같은 `--output-dir` 을 준다** — 기본 출력 자리가 실행마다 새 타임스탬프라 안 주면 앞 실행의 기록이 안 보인다.
**학습을 시작하기 전에 그 자리에 이미 있는 기록이 이번 실행에 이어 붙을 수 있는 것인지 본다** — 다른 진입점이 같은 이름으로 낸 파일인지, 남을 fold 들이 이번 배정·이번 설정으로 돈 것인지.
어긋나면 아무것도 쓰지 않고 멈춘다. `--stage refit` 은 fold 가 다 있는지와 그 fold 들이 이번과 같은 설정으로 돌았는지를 같이 본다.
실행 로그는 `logs/<단계>_<타임스탬프>/log.txt` 로 따로 남는다.
`--smoke-test` 는 몇 케이스짜리 가짜 데이터와 작은 인코더로 한 바퀴 돌려 배선만 본다 — 성적에는 뜻이 없다.
`--stage` 기본값이 `folds` 라 refit 까지 보려면 `--stage all` 을 준다.
**`--encoder-init dl` 의 fold k 가중치는 fold k 를 학습에 안 썼지만 어느 epoch 을 저장할지는 fold k 의 val loss 가 골랐다.**
그래서 그 fold 의 조기 종료가 조금 낙관적이고, test 로 넘어가는 것은 fold 별 best epoch 의 중앙값 하나다.

`extract_stage2_banks.py` 는 fold k 체크포인트로 development 322행의 stage 2 표현 네 벌을 한 번에 뽑아 npz 로 낸다.
후보가 수백이라 훑을 때마다 표현을 다시 뽑으면 GPU 가 훑기마다 다시 드는데, 이 단계를 떼어 두면 GPU 는 한 번만 돈다 (fold 5개에 5분 남짓).
헤드의 마지막 선형층 가중치도 같이 담는다 — stage 2 를 그 가중치 쪽으로 수축시키는 후보는 표현만으로는 못 선다.
**시작 전에 체크포인트의 내력을 본다** — fold 배정이 stage 1 때와 같은지, 특징 CSV 가 경로가 아니라 sha256 으로 같은 내용인지, fold 마다 그 `.pth` 가 정말 그 fold 의 것인지.
마지막 것은 뽑은 헤드 직전 표현에 마지막 선형층만 더 태워 stage 1 이 남긴 held-out 확률과 대조한다. 하나라도 어긋나면 시작하지 않는다.

`evaluate_end_to_end_stage2.py` 는 그 표현 위에서 stage 2 를 다시 고른다.
인코더가 같이 학습되면서 gate 에 들어가는 320차원 자체가 달라져 얼린 경로에서 고른 값이 안 넘어온다.
fold k 행은 그 체크포인트가 못 본 행이라 성적이 held-out 이고, test 는 열지 않는다.
격자는 표현 모드 2 × stage 2 입력 4 × 특징 선택 6 × 분류기다. 분류기는 LR 이 `C` 6개 × `class_weight` 2개, 거기에 MLP1 과 헤드로 수축시키는 후보가 붙는다.
표현 모드 `within` 은 평가 fold 체크포인트 하나로 전 행을 채우고, `oof` 는 행마다 그 행을 안 본 체크포인트로 채워 stage 2 학습 행의 암기를 없앤다.
**`oof` 는 출처가 5벌이라 좌표계가 갈릴 수 있어, 후보를 돌리기 전에 표현만으로 체크포인트 번호를 맞혀 본다.**
우연 수준(1/fold 수)이면 한 벌이고 1.0 에 붙으면 갈린 것이다.
헤드로 수축시키는 후보는 헤드의 마지막 선형층이 받는 표현(`penultimate`·`penultimate_radiomics`)에 특징 선택 없이만 걸린다.
열을 떨어뜨리면 헤드의 계수가 다른 열을 가리킨다. 정칙화를 세게 걸수록 헤드에 수렴하므로 그 후보는 구조적으로 헤드 아래로 안 내려간다.
**stage 1 헤드 자신이 같은 표에 한 행으로 오른다.** stage 2 는 그 헤드가 낸 표현을 받으므로 헤드를 못 넘으면 두 단계 구조에서 얻은 것이 없다.
후보 최댓값은 후보를 늘릴수록 커지므로 후보 수·후보 평균과의 거리·현재 명세의 등수를 `stage2_optimism.csv` 로 같이 남긴다.
낸 CSV 는 전부 `stage2_` 로 시작해 `--output-dir` 을 체크포인트 디렉토리로 줘도 stage 1 의 기록을 안 덮는다.

`predict_end_to_end_stage2.py` 는 제안 모델의 test 진입점이다 — refit 체크포인트 하나로 development 322 와 test 83 의 `헤드 직전 128 ⊕ radiomics 107` 을 뽑고,
development 로 표준화와 헤드로 수축시킨 다항 LR(`--anchor-c`, 기본 1e-3)을 맞춰 test 를 추론한다. test 프레임은 스케일러도 표준화도 transform 만 받는다.
낸 `test_cases_prediction_results.csv` · `model_validation_summary.csv` 는 `run_branch.py` 와 같은 규약이라 통계 계층이 그대로 읽는다.
`--gt-features` 와 `--gt-base-dir` 로 GT 마스크 벌의 test 프레임을 같이 주면 **같은 fit** 으로 그 프레임도 추론해 `gt_arm/` 아래에 낸다 — 짝비교는 두 프레임이 같은 stage 2 를 지나야 성립한다.
**`--fake-test-fold N` 은 development 의 fold N 을 test 자리에 두고 그 fold 의 체크포인트로 돈다.** 진짜 test 행은 읽지 않으므로 test 관측 횟수가 안 오른다.
`--reference-stage2-eval` 로 계측기 출력 디렉토리를 주면 그 fold 의 성적을 `stage2_fold_metrics.csv` 의 같은 후보와 대조하고, 어긋나면 멈춘다.
refit 체크포인트로 돌리면 test 83 을 여는 것이다 — `RUN_LOG.md` 의 관측 횟수를 올린다.

`main.py` 의 갈래는 `config.py` 의 세 플래그로 정한다.

| 갈래 | `ENABLE_DL_EMBEDDING` | `USE_GATED_FUSION` | `USE_ENSEMBLE` | 선행 조건 |
| --- | --- | --- | --- | --- |
| Radiomics 단독 | False | False | False | 없음 |
| Concat fusion | True | False | False | fold 5개 + refit 가중치 + fold 배정 CSV |
| Gated fusion | True | True | False | fold 5개 + refit 가중치 + fold 배정 CSV |
| Soft voting ensemble | True | False | True | 위에 더해 `dl_cls_test.py` 가 만든 `probs/refit.csv` |

- **`main.py` 는 DL 임베딩을 `oof` 로 뽑아 정본과 좌표계가 다른 CSV 를 낸다** — development 행이 fold 모델 5개에서 나오기 때문이고, 표에 오르는 벌은 `refit` 이다.
  배정은 `weights/{writer_comment}/cls_fold_assignment.csv` 를 따르고, 산출물이 하나라도 없거나 배정과 어긋나는 케이스가 있으면 추출 전에 멈춘다.
  전부 없을 때도 갈래를 바꾸지 않는다. Radiomics 단독으로 돌릴 생각이면 `ENABLE_DL_EMBEDDING` 을 직접 내린다.
- Gated 를 켜면 Ensemble 은 실행되지 않는다 — `main.py` 가 gated 분석 직후 반환한다.
- Gated 는 two-stage 다. Stage 1 이 `GatedFusionLayer` + MLP 를 학습하고, Stage 2 가 그 표현 위에 sklearn 분류기를 학습한다.
  Stage 1 은 DL 팔과 같은 fold 배정으로 5-fold 를 돌아 조기 종료 epoch 만 정하고, 그 중앙값으로 development 322 전체를 다시 학습한다.
  test 추론과 fused feature 추출은 그 refit 모델 하나로 하므로 결과도 한 벌이다 — fold 하나를 고르면 그 모델만 development 의 4/5 를 본 채 표에 오른다.
  `model_validation_summary.csv` 한 표에 두 stage 결과가 섞여 있다 — `GatedMLP` 이 Stage 1 의 torch 헤드고, 나머지 행이 Stage 2 의 sklearn 분류기다.

### 통계 계층

`analyze_statistics.py` 는 위 갈래들이 남긴 test 확률 CSV 만 읽어 95% CI 와 제안 모델 대비 Δ macro-AUROC 검정을 낸다.
영상도 모델도 열지 않아 몇 번을 돌려도 test 재관측이 아니다.
구간은 정답 클래스별 표본 수를 유지한 환자 단위 복원추출 2,000회의 percentile 이고, Δ 검정은 **같은 재표본 배열** 위에서 두 갈래를 뺀 뒤 Holm–Bonferroni 로 조정한다.

manifest 는 갈래마다 어느 CSV 의 어느 열을 읽을지 적는다. `proposed` 가 Δ 와 p 값의 기준이고 `sources` 의 이름 중 하나여야 한다.
`confidence` 는 구간의 신뢰수준, `alpha` 는 유의 판정의 경계이고 둘 다 0 과 1 사이여야 한다.

```json
{
  "proposed": "Gated fusion-Lasso-LR",
  "n_bootstrap": 2000,
  "random_state": 42,
  "confidence": 0.95,
  "alpha": 0.05,
  "sources": [
    {"name": "Deep-learning-only",    "layout": "dl",        "path": "DL_Classification/results/{writer_comment}/probs/refit.csv"},
    {"name": "Gated fusion-Lasso-LR", "layout": "radiomics", "path": "...(gated run)/test_cases_prediction_results.csv",                 "model": "LR"},
    {"name": "Ensemble",              "layout": "ensemble",  "path": "...(ensemble run)/ensemble/ensemble_results_fold_ensemble.csv",    "model": "DL+LR"},
    {"name": "Gated fusion-MLP",      "layout": "gated_mlp", "path": "...(gated run)/gated_fusion_predictions.csv",
                                      "features": "...(gated run)/gated_fused_features_test.csv"}
  ]
}
```

`layout` 이 확률 컬럼 규약을 고른다.
`dl` 은 `proba_{class}`, `radiomics` 는 `{model}_{class}_probability`, `ensemble` 은 `{model}_proba_{class}`, `gated_mlp` 은 `prob_{class}` 다.
`gated_mlp` 은 CSV 에 `case_id` 가 없는 옛 실행만 `features` 가 가리키는 특징 CSV 의 test 행 순서로 되살리며, 정답 라벨이 한 건이라도 어긋나면 쓰지 않고 멈춘다.
확률이 [0, 1] 밖이거나 행 합이 1 이 아니거나 정답에 없는 클래스가 있으면 멈춘다.
갈래끼리 `case_id` 집합이나 정답이 다르거나 저장된 예측 라벨이 확률의 argmax 와 다를 때도 멈춘다.

`--output-dir` 에 `overall_metrics.csv` · `classwise_metrics.csv` · `agreement.csv` · `auroc_comparison.csv` · `sources.csv` 를 쓴다.
계층을 고쳤으면 `python stats/self_check.py` 로 확인한다 — 45초쯤 걸리고 실패가 있으면 종료코드 1 이다.

### 결과 모으기

`collect_results.py` 는 `results/manifest.json` 이 실험마다 가리키는 정본 run 에서 test 와 development 결과를 읽어 `results/{실험}/` 아래에 모은다.
어느 run 이 정본인지는 이 manifest 하나가 정한다 — 타임스탬프 디렉토리는 실행마다 새로 생기므로, 결과를 갱신했으면 manifest 의 경로를 바꾸고 다시 돌린다.
`test.sources` 는 통계 계층의 manifest 와 같은 형식이고, `comparison` 을 false 로 둔 갈래는 예측 · 확률 · 지표 표에는 실리지만 Δ 검정의 비교 대상에서는 빠진다.
`development.rename` 은 계측기가 쓴 갈래 이름을 test 쪽 이름으로 맞추며, 여섯 갈래의 이름 집합이 test 의 비교 갈래와 다르면 멈춘다.
`results/{실험}/` 의 `test/` · `development/` · `sources.csv` 는 돌릴 때마다 지우고 다시 만드니 손으로 고친 파일을 거기 두지 않는다.
CSV 는 git 밖이고 manifest 와 스크립트만 추적한다 — 표가 필요하면 다시 돌린다.

## 데이터

영상·마스크는 `data/datasets/`, 원본 DICOM 은 `data/datasets_raw/` 에 있고 둘 다 git 밖이다.
`Config.BASE_DIR` 이 가리키는 폴더가 파이프라인이 읽는 데이터셋이다.

### 디렉토리와 파일명

```
Dataset{NNN}_{name}/
├── imagesTr/   {patient_id}_{sequence}_0000.nii.gz   # 1채널 CT, _0000 은 입력 채널 0
├── labelsTr/   {patient_id}_{sequence}.nii.gz        # binary mask (foreground=1)
├── imagesVal/, labelsVal/                            # 동일 패턴
└── crop_window.csv                                   # cropped 데이터셋만. 창 좌표와 마스크 손실 기록
```

`patient_id` 는 `KUDH0001` 형식, `sequence` 는 4자리 이상 숫자다.
같은 환자라도 데이터셋마다 시퀀스 번호가 다르므로 데이터셋 간 조인은 파일명이 아니라 `patient_id` 로 한다.

분류에서 `imagesVal` 은 validation 이 아니라 **hold-out test** 다. `DATA_SPLIT_MODE='fix'` 는 디렉토리 위치로만 분할을 정한다.

### 데이터셋

| 폴더 | imagesTr | imagesVal | 마스크 | 용도 |
| --- | ---: | ---: | --- | --- |
| `Dataset004_mix_KUDH0467rm_cropped` | 322 | 83 | 예측 | **분류 메인 데이터셋** (예측 마스크 centroid 창으로 crop) |
| `Dataset004_gt_cropped` | 167 | 83 | GT | 마스크 출처 ablation 의 GT 팔 (GT centroid 창, 250건) |
| `Dataset004_mix_KUDH0467rm`, `Dataset004_gt` | | | 예측 / GT | 위 두 벌의 crop 전 원본 해상도 |
| `Dataset001_KMU_Cardiac_AVC_TRAIN_ONLY` | 250 | — | GT | GT 마스크 250건의 원본. GT 팔이 여기서 나온다 |

`_cropped` 두 벌은 마스크뿐 아니라 `images*` 도 서로 다르다 — 팔마다 자기 마스크의 centroid 로 창을 잡아 영상과 마스크를 함께 잘랐기 때문이다.
crop 은 `data/dataprep/utils/crop_avc.py` 가 centroid 기준 고정 크기 `(160, 160, 32)` 박스로 수행한다.

`Dataset003_*` 와 `Dataset001_*_TOTAL*` 은 이전 기준(406건, `fold=all` 마스크)이라 지금 실험과 섞어 쓸 수 없다.

이 데이터셋들은 `data/dataprep/organize_ablation_dataset.py` 와 `data/dataprep/utils/` 의 스크립트가 만든다.
파이프라인이 호출하지 않는 1회성 스크립트이고, 실행하면 곧바로 파일을 만들거나 지운다.

### 클래스 분포 (405건)

| severity | development (`imagesTr`) | test (`imagesVal`) | 합계 |
| --- | ---: | ---: | ---: |
| normal | 69 | 18 | 87 |
| nonsevere | 88 | 23 | 111 |
| severe | 165 | 42 | 207 |
| **합계** | **322** | **83** | **405** |

### GT 마스크 보유 (segmentation 학습셋 250건)

| severity | development | test | 계 | 405 중 커버리지 |
| --- | ---: | ---: | ---: | ---: |
| normal | 69 | 18 | 87 | 100% |
| nonsevere | 1 | 23 | 24 | 21.6% |
| severe | 97 | 42 | 139 | 67.1% |
| **합계** | **167** | **83** | **250** | 61.7% |

test 83 은 GT 보유 환자 안에서만 뽑아 전원 GT 를 갖는다. 분류가 쓰는 405개 마스크는 이 250건으로 학습한 5-fold 의 cross-fitting 예측물이다.

segmentation 학습 자체는 이 저장소에서 돌지 않는다.
같은 250건이 nnU-Net 워크스페이스(`/home/psw/nnUNet/data/`)에 ID 003 으로 등록돼 있고, `nnUNetv2_*` 에 넘기는 번호는 003 이다.

### 태스크별 분할

| 태스크 | train | val | test |
| --- | ---: | --- | ---: |
| Segmentation (nnU-Net) | fold 별 200 | fold 별 50 | 공통 83 (OOF 예측으로 평가) |
| Classification (ML) `main.py` | 322 | 322 내부 CV (특징 선택 전용) | 83 |
| Classification (DL) `dl_cls_train.py` | fold 별 257~258 | fold 별 64~65 | 83 |
| Classification (DL refit) `dl_cls_train.py` | 322 | 없음 (종료 epoch 은 5-fold 에서 온다) | 83 |

## 설정 (`config.py:Config`)

`main.py` 파이프라인의 설정 소스다. 하드코딩 예외가 둘 있다.
Gated Stage 1 의 학습 하이퍼파라미터(learning rate, batch size, epoch, patience)와 모델 구조(`hidden_dims=[256, 128]`, `dropout=0.3`)는
`gated_models/gated_pipeline.py` 안에 있고, 그쪽 seed 는 `GatedFusionTrainer` 기본값 42 가 아니라 50 이다.
인코더까지 여는 학습은 `gated_models/end_to_end.py` 의 `END_TO_END_TRAIN_CONFIG` · `END_TO_END_MODEL_CONFIG` 에 있고 seed 는 50 이다.
DL 학습/평가는 `DL_Classification/dl_cls_config.py` 의 argparse 를 쓰지만,
`LABEL_FILE` · `CLASSIFICATION_MODE` · `IMAGE_TR_DIR`/`IMAGE_VAL_DIR` · `DL_NNUNET_CONFIG` 는 그쪽에서도 `Config` 를 직접 읽어 CLI 로 바꿀 수 없다.

| 속성 | 기본값 | 의미 |
| --- | --- | --- |
| `BASE_DIR` | `./data/datasets/Dataset004_mix_KUDH0467rm_cropped` | 데이터셋 루트. `IMAGE_*_DIR`/`LABEL_*_DIR` 이 여기서 파생된다 |
| `CLASSIFICATION_MODE` | `'multi'` | `'multi'` \| `'binary'` |
| `DATA_SPLIT_MODE` | `'fix'` | `'fix'`=디렉토리 기반, `'random'`=`TEST_SIZE_RATIO`(0.2) stratified |
| `ENABLE_DL_EMBEDDING` | `False` | DL 임베딩 결합 여부. `USE_*` 를 쓰려면 직접 켜야 한다 |
| `USE_GATED_FUSION` / `USE_ENSEMBLE` | `False` / `False` | 융합 방식 선택 |
| `CANONICAL_EMBEDDING_SOURCE` | `'refit'` | 표에 오르는 특징 CSV 의 임베딩 출처. 읽는 쪽의 기본 경로와 `extract_features.py` 의 기본 출력 자리를 같이 정한다 |
| `GATED_STAGE2_INPUT` / `GATED_STAGE2_FEATURE_SELECTION` | `'fused'` / `'lasso'` | gated stage 2 가 받는 표현과 그 위의 특징 선택. `'fused'`/`'penultimate'`/`'hidden1'`/`'penultimate_radiomics'` |
| `ENSEMBLE_RADIOMICS_WEIGHT` / `ENSEMBLE_WEIGHT_GRID_STEPS` | `None` / `21` | radiomics 확률의 가중치. `None` 이면 development held-out 확률에서 격자를 훑어 고른다 |
| `DL_MODEL_TYPE` | `'nnunet'` | `'nnunet'` \| `'custom'`(MONAI ResNet50) |
| `DL_IMG_SIZE` | `(32, 384, 320)` | (D, H, W). nnUNet 사전학습 patch size. custom 은 `(56, 448, 448)` |
| `DL_NUM_FOLDS` | `5` | DL cross-fitting fold 수. `dl_cls_train.py --fold` 기본값이고 다른 값을 주면 시작 전에 멈춘다 |
| `DL_COMMENT_WRITER` | `f'{type}_{D}_{H}_{W}_{DL_DATASET_TAG}'` | 가중치·결과 디렉토리 이름. `DL_DATASET_TAG` 가 `BASE_DIR` 의 폴더 이름이라 데이터셋을 바꾸면 이름도 같이 바뀐다 |
| `RESAMPLED_SPACING` | `[0.3828125, 0.3828125, 3.0]` | radiomics 추출 전 목표 spacing `[x, y, z]` mm. `None` 이면 원본 |
| `RADIOMICS_FEATURE_COUNT` / `DL_EMBEDDING_DIM` | `107` / `320` | 특징 CSV 를 쓰거나 대조하기 전에 절댓값으로 맞춰 보는 개수. 합 427 이 concat fusion 차원이다 |
| `ENABLE_DILATION` / `DILATION_ITERATIONS` | `False` / `1` | 마스크 팽창. 켜면 결과 디렉토리 이름에 `_dil{N}` 이 붙는다 |
| `FEATURE_SELECTION_METHOD` | `'lasso'` | `'lasso'`/`'rfe'`/`'univariate'`/`'mutual_info'`/`'random_forest'`/`'none'` |
| `CLASSIFICATION_MODELS` | `['LR', 'MLP1', 'MLP2']` | `MLP1`/`MLP2` 는 은닉층 1개/2개 `MLPClassifier`. `'SVM'`/`'RF'`/`'GB'`/`'KNN'`/`'NB'` 추가 가능 |
| `CV_FOLDS` | `5` | 특징 선택 내부 CV 전용. 학습/평가는 hold-out 1회다 |

nnUNet 사전학습 자산은 `DL_NNUNET_CONFIG` 로 묶여 있다 — 아키텍처 plans(COCA), 정규화 통계 plans(AVC), 체크포인트.
**`DL_NNUNET_CONFIG` 의 파일이 하나라도 없으면 `dl_cls_train.py` 가 학습 시작 전에 멈춘다** — 체크포인트가 없어도 random init 으로 폴백하지 않는다.

## 결과

```
classification_runs/{dataset_type}/{feature_method}/{mode}/{run_name}/[fold_oof/]   # main.py
classification_runs/{dataset 이름}/{branch}/{타임스탬프}/                            # run_branch.py
├── log.txt                                       # 실행 로그
├── model_validation_summary.csv                  # 모델별 Accuracy / F1 / AUC / AP
├── test_cases_prediction_results.csv
├── run_settings.csv                              # 이 실행의 특징 CSV · 정칙화 · stage 2 입력 · DL 확률 경로
├── classifier_selection{,_summary}.csv           # run_branch.py 의 radiomics·concat·ensemble. development fold 별 성적과 선택
├── ensemble_weight.csv                           # ensemble 전용. development 에서 고른 radiomics/DL 가중치
├── radiomics_features_{all,train,test}.csv       # Gated 는 gated_fused_features_*.csv
├── fold_{N}_best_model.pth, refit_model.pth      # Gated 전용. Stage 1 의 CV 체크포인트와 refit 체크포인트
├── gated_fold_best_epochs.csv, gated_training.log  # Gated 전용. fold 별 best epoch 과 refit 종료 epoch
├── gated_fusion_predictions.csv                  # Gated 전용. refit 모델의 GatedMLP 예측 확률
├── lasso_feature_analysis.csv
└── {model}_confusion_matrix.png, {model}_multiclass_{ROC,PR}_curve.png

classification_runs/{dataset 이름}/development_eval/{타임스탬프}/                    # evaluate_development.py
├── fold_metrics.csv, summary.csv                 # 여섯 후보 × fold 별 세 지표와 mean ± sd
├── classifier_selection.csv                      # radiomics·concat 후보의 fold 별 성적
├── criteria.csv                                  # C1 · C2 판정
├── run_settings.csv                              # 이 실행의 특징 CSV · bank · stage 2 입력 · concat 정칙화
├── ensemble_weights.csv                          # fold 별로 고른 radiomics 가중치
├── development_probabilities.csv                 # 후보별 held-out 확률
└── gated/                                        # stage 1 의 fold 체크포인트와 학습 로그. bank 를 주면 bank_{N}/ 아래로 갈린다

classification_runs/{dataset 이름}/gated_end_to_end/{타임스탬프}/                    # train_gated_end_to_end.py
├── fold_{N}_best_model.pth, refit_model.pth      # 인코더까지 담긴 체크포인트
├── gated_fold_best_epochs.csv                    # fold 별 best epoch 과 그 fold 를 돌린 설정. refit 종료 epoch 을 이것의 중앙값으로 정한다
├── fold_metrics.csv                              # fold 별 held-out 세 지표. development_eval 의 여섯 갈래와 견주는 자리
├── development_probabilities.csv                 # fold 별 held-out 확률. 체크포인트가 어느 fold 를 안 봤는지의 근거
├── gate_weight_norms.csv                         # gate 와 변환층이 두 입력에 건 입력 차원당 평균 |W|
├── test_cases_prediction_results.csv             # run_branch.py 와 같은 컬럼 규약
├── model_validation_summary.csv
├── stage2_banks/stage2_banks.npz                 # fold 체크포인트별 development 표현 네 벌과 헤드의 마지막 선형층
├── stage2_banks/provenance.json                  # 그 npz 의 체크포인트 · 특징 CSV sha256 · fold 배정 sha256 · sha256
└── logs/{단계}_{타임스탬프}/log.txt                  # 실행마다 따로. fold 를 나눠 돌려도 앞선 로그가 안 지워진다

classification_runs/{dataset 이름}/gated_stage2_eval/{타임스탬프}/                   # evaluate_end_to_end_stage2.py
├── stage2_fold_metrics.csv, stage2_summary.csv   # 후보와 stage 1 헤드의 fold 별 세 지표와 mean ± sd
├── stage2_candidates.csv                         # 후보 이름을 표현 모드 · 입력 · 특징 선택 · 분류기로 푼 표
├── stage2_axis_means.csv                         # 축마다 그 값을 고른 후보들의 macro-AUROC 평균과 최댓값
├── stage2_optimism.csv                           # 후보 수 · 후보 평균과 최댓값의 거리 · 현재 명세의 등수 · 헤드를 넘은 후보 수
├── stage2_coordinate_check.csv                   # 표현만으로 체크포인트 번호를 맞히는 정확도. oof 표현의 좌표계가 한 벌인지
├── stage2_paired.csv                             # 1위 후보와의 fold 별 Δ. 순위가 식별된 것인지 보는 자리
├── stage2_run_settings.csv                       # 이 계측이 읽은 bank · 특징 CSV · fold 배정과 그 sha256, 격자와 후보 수
└── logs/{타임스탬프}/log.txt                        # 실행마다 따로. 같은 자리에 다시 돌려도 앞선 내력이 안 지워진다

classification_runs/{dataset 이름}/gated_end_to_end_stage2/{타임스탬프}/             # predict_end_to_end_stage2.py (--fake-test-fold N 은 fake_test_fold_{N}_{타임스탬프}/)
├── test_cases_prediction_results.csv             # 예측 마스크 벌 test. run_branch.py 와 같은 컬럼 규약
├── model_validation_summary.csv
├── gt_arm/                                       # --gt-features 를 줬을 때 GT 마스크 벌 test 를 같은 fit 으로 추론한 같은 두 파일
├── stage2_settings.csv                           # 체크포인트 · 특징 CSV · GT 벌과 그 sha256 · stage 2 입력과 C · 가짜 test fold · 행 수
├── fake_test_check.csv                           # --reference-stage2-eval 을 줬을 때 계측기의 같은 fold 성적과의 Δ
└── log.txt

extracted_features/{mode}/
├── {dataset 이름}[_{출처}]/features.csv              # case_id · severity · data_source + radiomics 107(이름순) + DL embedding 320(번호순)
├── {dataset 이름}[_{출처}]/provenance.json           # 그 CSV 의 데이터셋 · 모드 · 임베딩 출처 · sha256
├── {dataset 이름}[_{출처}]/log.txt                   # 설정 요약, 건너뛴 케이스, 축퇴 마스크 팽창 기록
├── {dataset 이름}[_{출처}]/embedding_banks/embedding_banks.npz  # fold 모델별 development 임베딩. 계측기의 --embedding-banks 입력
├── {dataset 이름}[_{출처}]/embedding_banks/provenance.json      # 그 npz 의 데이터셋 · 특징 CSV sha256 · DL 가중치 · sha256
└── arm_comparison.csv                               # 두 팔 케이스별 대조
```

`classification_runs/` 는 실행마다 새로 생기지만 `extracted_features/` 는 뒤 단계가 전부 입력으로 읽는다. 지우면 GPU 로 655건을 다시 뽑아야 한다.

```
DL_Classification/
├── weights/{writer_comment}/cls_fold_assignment.csv # development 322 의 patient_id → fold
├── weights/{writer_comment}/fold_best_epochs.csv   # fold 별 best epoch. refit 종료 epoch 의 근거
├── weights/{writer_comment}/{1..5}/best_model.pth   # 융합 갈래 세 개의 선행 조건
├── weights/{writer_comment}/refit/refit_model.pth   # development 322 전체로 다시 학습한 모델
├── logs/{writer_comment}/{1..5}/, logs/{writer_comment}/refit/  # TensorBoard
├── results/{writer_comment}/probs/refit.csv         # test 확률. ensemble 의 선행 조건
├── results/{writer_comment}/probs/fold_{N}.csv      # fold 별 test 확률. DL 팔 내부 점검용
└── results/{writer_comment}/probs/development.csv   # development 322 의 OOF 확률. 계측기의 선행 조건
```

```
results/                                             # collect_results.py. 위 run 들 가운데 manifest 가 정본으로 지정한 것만 모은다
├── manifest.json                                    # 실험 이름 → 갈래별 정본 run 경로. git 이 추적하는 유일한 파일
└── {실험}/
    ├── sources.csv                                  # 읽은 원본 파일 전부의 경로 · sha256 · 수집 시각
    ├── test/predictions.csv                         # 환자 × 갈래 예측 라벨
    ├── test/probabilities.csv                       # 환자 × 갈래 × 클래스 확률 (long)
    ├── test/metrics.csv                             # 갈래별 accuracy · macro-F1 · macro-AUROC 점추정. CI 는 stats/ 에 있다
    ├── test/stats/                                  # analyze_statistics.py 의 다섯 표. 비교 갈래로만 낸다
    ├── development/metrics.csv, fold_metrics.csv    # 계측기의 여섯 갈래 mean ± sd 와 fold 별 지표
    ├── development/stage2_grid.csv                  # stage 2 격자 전체에 순위와 제안 후보 표시를 붙인 표. stage2_optimism.csv 도 같이 둔다
    └── development/stage1_sweep.csv                 # sweep 벌마다 설정과 stage 1 헤드 · 제안 후보의 development 평균, 그 Δ
```

`main.py` 쪽 `dataset_type` 은 `BASE_DIR` 이름에서 유도된다.
`run_name` 은 `default_` 또는 `dl{type}_{D}_{H}_{W}_` 에 `_ensemble` · `_gated` · `_dil{N}` 이 붙고 끝에 `_YYYYMMDD_HHMMSS` 가 온다.
DL 임베딩을 쓰면 `fold_oof/` 하나가 생기고 Radiomics 단독은 `run_name/` 직속이다.
`run_branch.py` 쪽은 특징 CSV 가 가리키는 데이터셋 이름과 갈래로 자리를 잡는다.
갈래마다 `FEATURE_SELECTION_METHOD` 가 달라 그것을 경로에 두면 radiomics 와 concat 이 한 디렉토리에 섞인다.

## 규약

- **클래스 라벨 순서 고정** — multi=`['normal','nonsevere','severe']`, binary=`['nonsevere','severe']`.
  `data/preprocessor.py`, `DL_Classification/dl_cls_dataset.py`, `utils/ensemble.py`, `gated_models/` 가 이 순서를 가정한다.
- **파일명은 위 nnU-Net 패턴을 지킨다.** 어긋난 케이스는 에러 없이 건너뛴다.
- **DL 확률 CSV 의 컬럼명은 `proba_{class}`** 다. `utils/ensemble.py` 가 이 이름으로 DL/ML 확률을 합친다.
  Gated 의 `gated_fusion_predictions.csv` 만 `prob_{class}` 를 쓴다.
- **메트릭은 multi=One-vs-Rest macro, binary=양성 `severe`** 기준이다. 새 평가 코드도 `trainer/train.py:_calculate_metrics` 와 맞춘다.
  `gated_trainer.py:evaluate_final_performance` 만 예외로 binary 에서도 F1 을 macro 로 계산하므로, binary 모드의 `GatedMLP` 행은 같은 표의 다른 행과 직접 비교되지 않는다.
- **증강 시드는 두 곳에서 주입된다** — `seed_torch` 의 `monai.utils.set_determinism` 이 `Compose` 가 자식 transform 에 넣을 시드를 정하고,
  loader 의 `worker_init_fn` 이 worker·epoch 마다 그 시드를 다시 뿌린다.
  `set_determinism` 을 transform 생성 뒤에 부르거나 `worker_init_fn` 을 빼면 같은 학습이 두 번 나오지 않는다.
- **`RESAMPLED_SPACING` 은 `[x, y, z]` 순서**다. nnU-Net plans.json 은 `[z, y, x]` 라 그대로 옮기면 z 축을 잘못 리샘플링한다.
- 새 하이퍼파라미터는 `Config` 클래스 속성으로 추가하고 `print_config_summary()` 에 반영한다.