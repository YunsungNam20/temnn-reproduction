# T-EMNN 재구현 및 재현 실험

KAIST DSAIL 하계 연구 인턴(2026.06.29 ~ 08.21) 기간에 진행한 논문 재구현·재현 프로젝트입니다.

- 논문: **Thickness-aware E(3)-Equivariant 3D Mesh Neural Networks** (Kim et al., ICML 2025)
- 내용: 논문 4장(방법론)을 보고 모델을 처음부터 직접 구현하고, 공개 데이터셋(Deforming Plate)으로 논문 Table 3의 두께(thickness) 효과를 재현해 본 뒤, 재현이 안 된 원인을 추가 실험으로 분석했습니다.
- 발표 자료: [`docs/TEMNN_presentation.pdf`](docs/TEMNN_presentation.pdf)

> 논문의 주 실험 데이터(LG전자 사출성형)는 비공개라 이 저장소에 포함되어 있지 않습니다. 모든 실험은 공개 데이터인 Deforming Plate(Pfaff et al., 2020, MeshGraphNets)로 진행했습니다.

## T-EMNN 한눈에 보기

표면 메시만 쓰는 기존 메시 GNN(MGN, EGNN, EMNN)은 물체의 맞은편 표면을 잇는 연결이 없어 **두께**를 반영하지 못합니다. T-EMNN은 두 가지를 더합니다.

1. **두께 프로세서**: 각 노드에서 법선 반대 방향으로 가장 가까운 맞은편 노드를 찾아 두께 엣지로 연결하고, 학습 가능한 임계값 τ로 얇은 부분에 가중치를 줍니다.
2. **데이터 기반 좌표계**: 질량중심 정렬 + PCA 주축 + 부호 통일로 E(3)-불변 좌표를 만들어, 회전·이동에 강하면서도 전역 위치 정보를 씁니다.

## 저장소 구성

| 경로 | 내용 |
|---|---|
| `notebooks/01_temnn_from_scratch.ipynb` | 논문 4장을 따라 모델 전체를 단계별로 구현. 더미 데이터로 E(3)-불변성, forward/backward 동작 확인 |
| `experiments/01_reproduction_thickness_spatial.ipynb` | 논문 5.4.3(Table 3) 재현 첫 시도: 두께 프로세서 유무(A/B) + spatial encoder 추가(C) |
| `experiments/02_edge_construction_comparison.ipynb` | MGN에서 엣지 구성 비교: 삼각형 / 반경 기반 / 두께 엣지 |
| `experiments/02b_edge_comparison_with_knn.ipynb` | 02의 초기 버전. kNN 엣지(E3)를 포함한 4가지 비교 설계 (d=128, L=15) |
| `experiments/03_dynamic_per_timestep_pca.ipynb` | 동적 예측에서 매 타임스텝 PCA 좌표(x_inv)를 쓰면 어떻게 되는지 실험 |
| `experiments/04_multiseed_and_thickness_stratified.ipynb` | **최종 재현 실험**: 3개 시드 × A/B, 50 epoch + 두께별 그룹 분석 |
| `scripts/dynamic_pca_experiment.py` | 03 실험의 스크립트 버전(서버 실행용, 체크포인트 저장·재개 포함) |
| `checkpoints_released/` | 04 실험의 학습 완료 모델 6개 (시드 3개 × A/B, 마지막 epoch) |
| `figures/` | 실험 결과 그래프 |
| `docs/TEMNN_presentation.pdf` | 논문 리뷰와 실험 결과 발표 자료(23쪽) |

## 주요 결과

모든 수치는 **검증(valid) 데이터** 기준입니다. 자세한 내용은 아래 [한계](#한계와-주의할-점)를 봐 주세요.

### 1. 두께 효과 재현 (실패)

논문은 Deforming Plate에서 두께 프로세서를 넣으면 R²가 0.7007 → 0.7579로 오른다고 보고합니다. 직접 구현해 3개 시드로 돌려 보니, 모든 시드에서 두께 프로세서가 **없는** 쪽이 더 좋았습니다. (`experiments/04`, 검증 R²가 가장 높았던 epoch 기준)

| Seed | A (두께 없음) | B (두께 있음) |
|---|---|---|
| 42 | 0.9430 | 0.9253 |
| 123 | 0.9425 | 0.9260 |
| 2024 | 0.9446 | 0.9253 |

![seed별 비교](figures/table3_comparison_seeds.png)

### 2. 원인 분석: 얇은 판이라 두께 엣지가 쓸모가 적음

**엣지 구성 비교 (MGN, `experiments/02`)**

| 방식 | 엣지 수 | RMSE ↓ | R² ↑ |
|---|---|---|---|
| E1 삼각형 (기본) | 4,218 | 0.0363 | 0.9349 |
| E2 반경 기반 | 13,507 | 0.0247 | 0.9418 |
| E4 두께 엣지 | 5,830 | 0.0364 | 0.9311 |

두께 엣지는 기본 삼각형 엣지와 비슷했고, 반경 기반 엣지가 가장 좋았습니다.

**두께별 그룹 분석 (`experiments/04`)**: 검증 데이터의 형상 50개를 평균 두께 중앙값(0.221)으로 나누고, 학습된 체크포인트로 다시 평가만 했습니다(3개 시드 평균).

| 그룹 | A (두께 없음) | B (두께 있음) | ΔR² (B − A) |
|---|---|---|---|
| 얇은 그룹 | 0.9393 | 0.9207 | −0.0186 |
| 두꺼운 그룹 | 0.9290 | 0.9282 | −0.0008 |

두께 프로세서의 손해가 얇은 그룹에서 두꺼운 그룹으로 가며 약 23분의 1로 줄었습니다. 논문의 사출성형 부품처럼 두껍고 맞은편 표면이 함께 움직이는 형상에서만 두께 엣지가 도움이 되고, 얇은 판에서는 효과가 거의 없다고 해석했습니다. 다만 이 데이터의 "두꺼운 그룹"도 최대 두께가 약 0.28로 여전히 얇은 편이라, B가 A를 넘어서는 것까지는 확인하지 못했습니다.

### 3. 동적 예측에서 매 타임스텝 PCA 좌표 (`experiments/03`)

논문은 동적 실험에서 데이터 기반 좌표 대신 원래 좌표(x_orig)를 씁니다. 매 타임스텝 PCA를 적용해 보니 주축 방향이 시간에 따라 바뀌어 같은 숫자가 다른 방향을 뜻하게 됐고, 성능이 크게 떨어졌습니다.

| 방법 | RMSE ↓ | MAE ↓ | R² ↑ |
|---|---|---|---|
| A: x_orig (논문 방식) | 0.0473 | 0.0266 | 0.8964 |
| B: x_inv (매 타임스텝 PCA) | 0.2290 | 0.1509 | −0.8566 |

## 한계와 주의할 점

1. **별도의 테스트셋이 없습니다.** 학습에는 train 앞 200개, 평가에는 valid 앞 50개만 썼습니다. 가장 좋은 epoch를 고른 데이터와 성능을 보고한 데이터가 같아서, 위 수치는 실제보다 낙관적일 수 있습니다. 발표 자료에서 "test set"이라고 쓴 부분도 실제로는 이 검증 데이터입니다. 다만 A와 B를 같은 조건으로 비교했기 때문에 "어느 쪽이 나은가"라는 방향에는 영향이 적다고 봅니다.
2. **시드별 표와 두께별 분석이 서로 다른 시점의 모델을 씁니다.** 시드별 표는 검증 성능이 가장 좋았던 epoch의 값이고, `checkpoints_released/`에는 매 epoch 덮어쓴 **마지막 epoch** 모델이 남아 있어 두께별 분석은 이 모델로 했습니다.
3. **엣지 비교에서 엣지 수가 다릅니다.** 반경 기반 엣지는 두께 엣지의 2배가 넘어서, E2가 가장 좋은 이유가 엣지 수 때문일 수 있습니다. 엣지 수를 맞춘 비교는 하지 못했습니다.
4. **논문 수치와 크기를 직접 비교할 수 없습니다.** 논문은 R² 약 0.70, 이 실험은 약 0.94입니다. 사용한 데이터 양, 타깃 스케일, 평가 방식이 달라서 숫자 크기가 아니라 "두께를 넣으면 좋아지는가"라는 방향만 비교했습니다.
5. **노트북 출력이 일부만 남아 있습니다.** 04의 실험 A 셀과 02b의 학습 셀은 다시 돌리다 중단해 학습 로그가 남아 있지 않고, 02는 마지막에 돌린 E4 결과만 출력에 남아 있습니다. 03 노트북도 출력이 없습니다. 표의 E1·E2 수치, 04 실험 A의 시드별 수치, 03의 결과는 발표 자료에 정리한 값입니다. 또 02 노트북 출력의 E2 엣지 수는 13,479개로 발표 자료(13,507개)와 조금 다릅니다.
6. **법선 벡터 근사**: 데이터에 정답 법선이 없어 메시에서 계산했고, 이 근사가 두께 쌍 탐색에 영향을 줄 수 있습니다.

## 실행 방법

```bash
pip install -r requirements.txt
```

1. Deforming Plate 데이터를 받습니다 (DeepMind 공식 스크립트).
   ```bash
   wget https://raw.githubusercontent.com/google-deepmind/deepmind-research/master/meshgraphnets/download_dataset.sh
   bash download_dataset.sh deforming_plate ./data
   ```
2. 각 노트북·스크립트의 `DATA_DIR`을 데이터 경로에 맞게 바꿉니다 (기본값 `./data/deforming_plate`).
3. 처음 실행할 때 TFRecord를 읽어 `{split}_np/` 폴더에 `.npz`로 변환해 두고, 이후에는 `.npz`를 바로 읽습니다. 변환에는 `tensorflow`가 필요합니다.
4. 두께별 그룹 분석만 다시 해 보려면 `experiments/04`에서 데이터 로딩·함수 정의 셀을 실행한 뒤, 학습 셀은 건너뛰고 마지막 "두께별 그룹 분석" 셀을 실행하면 됩니다. `checkpoints_released/`의 모델을 불러와 몇 초 안에 끝납니다.

개발 환경: PyTorch 2.0.1, PyTorch Geometric 2.4.0

## 참고

- 이 저장소는 논문을 읽고 **직접 다시 구현한** 코드이며, 저자들의 공식 구현이 아닙니다.
- 일부 그래프 제목의 한글은 폰트 문제로 깨져 보입니다.

## Reference

- Kim, S., Lee, N., Doh, Y., Shin, S., Cho, G., Jeon, S.-W., Kim, S., & Park, C. (2025). *Thickness-aware E(3)-Equivariant 3D Mesh Neural Networks*. ICML 2025.
- Pfaff, T., Fortunato, M., Sanchez-Gonzalez, A., & Battaglia, P. (2020). *Learning Mesh-Based Simulation with Graph Networks*. ICLR 2021.
