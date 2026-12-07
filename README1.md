# 패션 상품 이미지 기반 의류 유형 분류

상품 이미지 한 장으로 의류 카테고리(원피스 / 재킷 / 바지 / 스커트 / 상의)를 분류하는 모델을 개발함.
ResNet18을 처음부터 학습(Scratch)한 경우와 ImageNet 사전학습 가중치로 전이학습(Feature Extraction, Partial / Full Fine-tuning)한 경우를 같은 조건에서 비교하고, 하이퍼파라미터 탐색, 오류 분석(Grad-CAM, VLM), 개선 실험을 거쳐 최종 모델을 확정함.

## 결과 요약

| 항목 | 결과 |
|---|---|
| 최종 모델 | ResNet18 (ImageNet 사전학습), layer2 ~ 4 + 분류기 학습, Label Smoothing 0.2, 분류기 Dropout 0.3 |
| **Test Macro F1** | **0.9435** (Accuracy 0.9438, 2,597장 중 146장 오분류) |
| baseline 대비 | Test Macro F1 0.9340 → 0.9435 (+0.0095, 짝지은 Bootstrap 95% 구간 +0.0010 ~ +0.0178, 확실한 향상) |
| Scratch 대비 | Val Macro F1 0.8873 → 0.9545 (사전학습 + 튜닝) |
| 학습 비용 | Epoch당 약 29 ~ 31초, GPU 메모리 약 0.5 ~ 0.7 GB (RTX 5060 Laptop) |

- ImageNet 사전학습 모델의 뒤쪽 층(layer2 ~ 4)을 조정하는 Partial Fine-tuning이 가장 효과적이었음
- 성능 향상에 기여한 설정은 Label Smoothing(과신형 과적합 억제)이며, 나머지 학습 설정과 증강은 효과가 없었음
- 남은 오류의 주원인은 이미지 자체의 정보 부족(디테일 컷, 판단 부위가 잘린 크롭)과 사람이 봐도 애매한 사례로, 모델 개선보다 서비스 단계의 확신도 기반 검수가 적절하다고 판단함

---

## 1. 데이터

| 항목 | 내용 |
|---|---|
| 출처 | Fashion200K 기반 교육용 정제본 (Han et al., Automatic Spatially-aware Fashion Concept Discovery, ICCV 2017) |
| 규모 | 12,842장, 5클래스 (dress / jacket / pants / skirt / top) |
| 분할 | Train 8,523 / Val 1,722 / Test 2,597 (약 66 : 13 : 20) |
| 라벨 | `metadata.csv`의 `target_id` (클래스별 하위 폴더 없음 → CSV 기반 Dataset) |

**데이터 검증 (01_eda)**
- 결측·중복·라벨 표기 오류 없음, CSV와 실제 이미지 12,842장 모두 연결, 손상 파일 0
- 분할 간 상품(product_id)·파일(MD5) 겹침 0 → 제공 분할 유지
- train 폴더의 `fashion_sample.zip`(352장)은 기존 이미지와 MD5가 모두 같은 복사본으로 확인 → CSV 경로 기준으로 로드하여 학습에서 제외
- 클래스 분포는 거의 균형 (최대 / 최소 비율 1.09 ~ 1.14) → 재표집 없이 Macro F1을 주 지표로 사용
- 세로로 긴 이미지가 97.1% (종횡비 중앙값 0.57) → 종횡비를 유지하는 Resize + Padding 채택
- 하위분류 31개는 최대 / 최소 약 9.8배로 불균형

![클래스 분포](figures/eda_class_distribution.png)
![종횡비 분포](figures/eda_aspect_ratio.png)

## 2. 전처리 (02_preprocessing_dataset)

| 단계 | 내용 | 적용 |
|---|---|---|
| Letterbox | 종횡비 유지 Resize → 224 × 224 패딩. 좌우 테두리의 70% 이상이 고른 색이면 그 배경색, 아니면 흰색으로 패딩 | Train / Val / Test |
| 정규화 | ImageNet 평균·표준편차 (Scratch 포함 모든 방법에 동일 적용) | Train / Val / Test |
| 증강 | 좌우 반전 (p = 0.5) | Train만 |

- 패딩 색 결정: 흰색 고정 / 이미지별 배경색 / 가장자리 늘리기 + 흐림을 비교하여, 의류 정보가 패딩에 섞이지 않는 이미지별 배경색 방식을 채택
    - 흰색이 아닌 색으로 패딩되는 이미지는 약 6.8%
- ImageNet 표준 전처리(Resize 256 → Center Crop 224)는 의류의 길이·밑단이 잘릴 수 있어 사용하지 않음
- Crop 계열 증강은 같은 이유로 baseline에서 제외 (10장에서 실험으로 확인)
- 패딩 규칙은 Train으로 정하고, 적용은 이미지 한 장의 테두리만 보므로 데이터 누수 없음

![고른 배경 판단 기준](figures/preprocessing_border_uniformity.png)

좌우 테두리 픽셀 중 대표 색(중앙값)과 비슷한 픽셀의 비율 분포. 뚜렷한 경계가 없어 70%(점선)를 기준으로 정했으며, 기준 전후(60 ~ 70%, 70 ~ 80%) 이미지를 직접 확인한 결과 차이가 없어 기준값에 따른 영향이 작다고 판단함.

![전처리 예시](figures/preprocessing_letterbox.png)

종횡비별 Letterbox 결과 (왼쪽: 원본, 오른쪽: Val·Test용 eval 전처리와 Train용 전처리 2회). 어두운 고른 배경은 배경색으로(첫째 줄), 흰 배경은 흰색으로(둘째 줄) 패딩되며, 정사각형에 가까운 이미지는 패딩이 거의 없음(셋째 줄). 모든 경우에 의류의 길이·밑단이 잘리지 않음.

## 3. 기준 비교: Scratch vs Transfer Learning (03_baseline_comparison)

**공통 설정**: AdamW (분류기 1e-3, 백본 1e-4, weight decay 1e-4), CrossEntropyLoss, Batch 32, 최대 30 Epoch, Val Macro F1 최고 Epoch 모델 선택, Seed 42 (실험마다 Seed 고정 후 DataLoader 새로 생성)

| 방법 | 학습 범위 | 학습 가중치 비율 | Val Macro F1 | Epoch당 시간 | GPU 메모리 | Val 손실 증가 |
|---|---|---|---|---|---|---|
| Scratch | 전체 (무작위 시작) | 100% | 0.8873 | 35.5초 | 0.87 GB | 0.131 |
| Feature Extraction | 분류기 | 0.02% | 0.8820 | 23.8초 | 0.29 GB | 0.029 |
| Partial FT | layer4 + 분류기 | 75.1% | 0.9351 | 26.1초 | 0.38 GB | 0.267 |
| Partial FT | layer3 ~ 4 + 분류기 | 93.9% | 0.9398 | 27.8초 | 0.45 GB | 0.283 |
| **Partial FT (baseline)** | **layer2 ~ 4 + 분류기** | **98.6%** | **0.9409** | **30.8초** | **0.48 GB** | **0.136** |
| Full FT | 전체 | 100% | 0.9385 | 33.2초 | 0.87 GB | 0.144 |

**Fine-tuning이 효과적인 근거**
1. ImageNet 원래 모델(학습 전)이 Val의 84.1%를 의류 관련 클래스(gown, jean, suit 등)로 예측 → 학습 전부터 의류를 인식
2. 층별 가중치 변화율: 앞쪽 층(stem 0.02)은 거의 바뀌지 않고 뒤쪽 층(layer4 0.27)이 크게 조정됨. layer4 조정 허용만으로 +0.053, 그 이후는 0.938 ~ 0.941로 평평
3. Fine-tuning은 1 ~ 2 Epoch에 Val Macro F1 0.90 도달 (Scratch, Feature Extraction은 30 Epoch 안에 미도달)

**클래스별 성능**: 모든 방법에서 top ↔ jacket 혼동이 가장 많으며, Transfer Learning은 가장 어려운 top(+0.091)·jacket(+0.097)의 Recall을 가장 크게 높임

**baseline 선정**: 상위 세 학습 범위의 성능 차이는 흔들림 안(8장 Bootstrap으로 확인)이라, 성능 순위가 아닌 과적합·학습 시간·메모리로 layer2 ~ 4를 선정 (Full FT 대비 Epoch당 약 2.4초 빠르고 메모리 약 45% 적음, layer3 ~ 4 대비 Val 손실 증가가 약 절반)

![방법별 학습곡선](figures/baseline_learning_curves.png)
![방법별 혼동행렬](figures/baseline_confusion_matrix.png)

## 4. 하이퍼파라미터 탐색 (04_hyperparameter_tuning)

**비교 기준 (8-0)**
- Bootstrap(1,000회)으로 측정한 Val Macro F1의 흔들림: 표준편차 0.0056 (Val 1,722장에서 이미지 1장이 F1을 약 0.0006씩 움직임)
- 두 모델 비교는 짝지은 Bootstrap으로 차이의 95% 구간을 확인

| 차이 | 판단 |
|---|---|
| 95% 구간이 0을 포함하지 않음 (약 0.01 이상) | 확실한 향상 / 하락 |
| 0.005 ~ 0.01 | 가능성 있는 향상 / 하락 |
| 0.005 미만 | 차이 없음 → 과적합·학습 시간·단순함으로 선택 |

**탐색 결과**
| 단계 | 비교 값 | 결과 | 결정 |
|---|---|---|---|
| Early Stopping | patience 3 / 5 / 8 / 10 (학습 기록 시뮬레이션) | patience 8에서 baseline의 놓친 성능 0 | patience 8 |
| Batch Size | 16 / 64 / 128 | 모두 차이 없음, Epoch 시간도 무관 (데이터 로딩이 병목) | 32 유지 |
| 학습률 | × 0.3 / × 3 (분류기 : 백본 = 10 : 1 유지) | 모두 baseline보다 낮음 | 유지 |
| **Label Smoothing** | **0.1 / 0.2 / 0.3** | **0.2에서 +0.0084, 과신형 과적합 억제** | **0.2** |
| weight decay | 1e-2 / 5e-2 | 차이 없음 (기존 1e-4는 효과가 거의 없던 값이었음을 계산으로 확인) | 유지 |
| 분류기 구조 | 1층 / 2층 × Dropout 없음 / 0.3 (+ 0.5) | 2층은 확실한 하락, 1층 + Dropout 0.3에서 +0.0052 | 1층 + Dropout 0.3 |
| 색상 증강 | ColorJitter 약하게 / 강하게 | 둘 다 확실한 하락 | 미적용 |

**Label Smoothing의 효과**
- 모델 안에서 같은 기준의 Train·Val 손실로 비교한 손실 격차: 0.278 → 0.079, Val 손실이 최저점 이후 평평하게 유지
- 정답 목표 확률을 0.84로 두어, 학습 데이터를 맞힌 뒤에도 확신을 계속 키우는 학습을 막음
- 확신도로 맞힘·틀림을 구분하는 능력(AUROC 약 0.9)은 유지되나, 확신도가 실제 정답률보다 낮아짐(ECE 0.038 → 0.165) → 서비스 단계에서 Temperature Scaling으로 보정 예정

**누적 향상 (Val)**: 0.9409 → 0.9545 (+0.0136, 95% 구간 +0.0038 ~ +0.0232, 확실한 향상)

![Label Smoothing별 학습곡선](figures/tuning_label_smoothing_curves.png)

**분류기 구조·Dropout (2 × 2 설계)**
| | Dropout 없음 | Dropout 0.3 |
|---|---|---|
| fc 1층 | 0.9492 (기준) | 0.9545 |
| fc 2층 | 0.9374 | 0.9431 |
 
- fc 2층은 Dropout 유무와 관계없이 1층보다 약 0.011 낮은 확실한 하락 → 백본이 이미 충분한 특징을 추출하여 분류기를 복잡하게 할 필요가 없고, 새로 학습할 가중치만 약 2,565개 → 약 13만 개로 늘어 불리한 것으로 판단
- 1층 + Dropout 0.3은 Seed 42에서 손실 격차 0.079 → 0.070, 정확도 격차 0.050 → 0.044로 과적합이 약간 줄었음
- 단, 07의 Seed 반복(3개)에서는 성능(평균 +0.0012)과 과적합 모두 일관된 차이가 없음
    - 정확도 격차 0.048 vs 0.049, 손실 격차는 Seed 7·42에서 B가 작고 Seed 123에서 A가 작아 방향이 엇갈림 (평균 0.076 vs 0.073, Seed에 따른 흔들림 0.024보다 작은 차이)
    - → 과적합 감소는 Seed 42의 학습 경로 영향으로 판단
- 대신 확신도와 실제 정답률의 어긋남(ECE)은 Seed 3개 모두에서 Dropout 쪽이 작음 (0.165 → 0.156, 0.167 → 0.146, 0.177 → 0.158, 평균 0.170 → 0.153)
    - Label Smoothing으로 생긴 과소 확신을 약간 줄이는 효과로, 성능·과적합과 달리 Seed와 관계없이 나타남
    - 서비스 정책 단계의 Temperature Scaling 이후에도 차이가 유지되는지 확인 예정
- → 손해가 없고 확신도 보정에 일관된 이점이 있어 최종 모델에 유지
 
![분류기 구조·Dropout별 학습곡선](figures/tuning_head_dropout_curves.png)


## 5. 오류 분석 (05_error_analysis)

최종 후보 모델의 Val 오분류 78장(baseline 101장)을 정량 분석, Grad-CAM, VLM(GPT API)으로 분석함.

**남은 약점**
- top이 가장 많이 틀림 (78장 중 32장), top ↔ jacket 29장
- pants → skirt 13장 중 10장이 통바지(wide-leg_and_palazzo_pants)이며, 하이퍼파라미터 탐색으로 줄지 않음
- 오류는 생김새가 비슷한 하위분류에 집중 (통바지 ↔ 롱스커트, 셔츠·블라우스 ↔ 가벼운 재킷, 민소매 상의 ↔ 원피스)

**Grad-CAM**
- 모델은 패딩보다 의류 영역을 주로 근거로 사용 (열지도 중 패딩 비율 ÷ 패딩 면적 0.37 ~ 0.52, 틀린 예측이 오히려 패딩을 덜 봄) → 패딩 폭을 단서로 쓴다는 가설 기각
- 통바지는 맞힌 경우에도 다리가 갈라지는 부위를 보며, 틀린 이미지는 그 부위에 갈라짐이 잘 보이지 않음 (검은 원단이 겹침, 크롭, 흰 옷 + 흰 배경)

![Grad-CAM: pants → skirt 오분류](figures/gradcam_pants_to_skirt.png)

**VLM 분석: 오분류 78장 vs 정답 156장**
- 정답 라벨·모델 예측을 숨기고 이미지만 제공하여 정해진 항목(크롭 여부, 방향, 여러 옷, 색, 무늬 등)으로 설명하게 한 뒤, 항목별 비율을 Fisher 정확 검정으로 비교

| 유형 | 오분류 | 정답 | p |
|---|---|---|---|
| 옷 종류를 판단할 특징이 보이지 않음 | 38% | 13% | < 0.0001 |
| 원단·부분 확대 컷 | 14% | 2% | 0.0005 |
| 강한 무늬·질감 | 49% | 32% | 0.015 |
| 어두운 의류 | 42% | 45% | 0.78 (차이 없음) |

- 오분류 78장 중 VLM이 정답으로 판단 46장(모델 개선 여지), 우리 모델과 같은 클래스로 판단 25장(이미지 자체가 애매)
- 모델 예측이 그럴듯해 보인 7장은 같은 상품의 다른 이미지로 확인한 결과 라벨 문제 없음

| 혼동 쌍 | 오분류 | VLM이 정답으로 판단 | VLM도 모델처럼 판단 |
|---|---|---|---|
| top → jacket | 17 | 11 | 6 |
| pants → skirt | 13 | 10 | 2 |
| jacket → top | 12 | 9 | 2 |
| top → dress | 12 | 5 | 7 |
| dress → top | 6 | 1 | 5 |
 
**VLM이 정답으로 판단한 오분류 (46장, 모델 개선 여지)**
 
![VLM이 정답으로 판단한 오분류](figures/errors_vlm_right.png)
 
pants → skirt(13장 중 10장), jacket → top(12장 중 9장)이 주로 이 그룹에 속함. 이미지에 판단할 정보가 있는데 모델이 틀린 경우로, 개선 실험(06)의 대상으로 삼음.
 
**VLM도 우리 모델과 같은 클래스로 판단한 오분류 (25장, 이미지 자체가 애매)**
 
![VLM도 모델처럼 판단한 오분류](figures/errors_vlm_same_as_model.png)
 
dress → top(6장 중 5장), top → dress(12장 중 7장)가 주로 이 그룹에 속함. 원피스의 윗부분만 보이는 사진이나 길이가 긴 상의처럼, 사람이 봐도 판단이 어려운 경우로 모델 개선보다 서비스 단계의 검수 대상으로 분류함.

**확신도**: 확신도 0.7 이하 구간이 전체의 17%이지만 오분류의 76%를 차지 → 확신도 기반 검수의 근거

![확신도 분포](figures/error_confidence_distribution.png)

## 6. 개선 실험 (06_improvement_experiments)

오류 분석의 가설을 하나씩 검증함 (기준: Val Macro F1 0.9545).

| 실험 | 가설 | Val Macro F1 | 겨냥 지표 | 결정 |
|---|---|---|---|---|
| 헷갈리는 하위분류 재표집 | 비슷한 하위분류를 충분히 학습하지 못함 | 0.9428 | 통바지 Recall 0.821 → 0.768, 과적합 증가 | 기각 |
| Random Erasing | 무늬에 끌려 형태를 덜 봄 | 0.9462 | jacket → top 12 → 15 | 기각 |
| 무늬 제거 (슈퍼픽셀 평균색) | 무늬에 끌려 형태를 덜 봄 | 0.9409 | jacket → top 12 → 26 | 기각 |
| 약한 Crop (비율 유지, 80 ~ 100%) | 판단 특징이 가려진 크롭에 약함 | 0.9435 | dress → top 6 → 9, 과적합은 감소 | 기각 |

- 재표집: 같은 이미지를 더 자주 학습시키면 해당 이미지를 외우는 방향으로 학습되어 오히려 악화
- **무늬: 가리거나 지우면 재킷을 상의로 보는 경우가 크게 증가 → 무늬·질감은 방해 요소가 아니라 재킷 구분에 쓰이는 단서** (가설 기각, 새로운 발견)
- 크롭: 과적합은 줄었으나 길이·밑단 정보도 줄어 성능 하락 (2장에서 Crop 증강을 제외한 판단과 일치)
- → 남은 오류는 학습 데이터·증강을 바꾸는 방식으로는 개선되지 않으며, 서비스 단계에서 처리하는 것이 적절

![무늬 제거 증강 예시](figures/augment_superpixel.png)

## 7. 최종 모델 선정과 Test 평가 (07_final_test)

**Seed 반복 (Val Macro F1)**: 개선 실험이 모두 기준보다 낮게 모여, 기준 모델이 Seed 42에서 유리하게 나왔을 가능성을 확인
| Seed | A. Label Smoothing 0.2 | B. + Dropout 0.3 |
|---|---|---|
| 42 | 0.9492 | 0.9545 |
| 7 | 0.9432 | 0.9434 |
| 123 | 0.9517 | 0.9498 |
| 평균 ± 표준편차 | 0.9480 ± 0.0044 | 0.9492 ± 0.0056 |

- Dropout 0.3의 향상은 Seed 42에서만 나타남 (평균 차이 +0.0012) → 성능·과적합에 차이가 없어 04에서 정한 설정(B)을 유지
- 같은 설정도 Seed만 바꾸면 약 0.943 ~ 0.955로 흔들림 → 0.005 수준의 차이는 이 데이터에서 쉽게 생김
- Seed 앙상블(3개)은 단일 모델 평균과 비슷하여(0.9485) 단일 모델 사용, Seed는 미리 정한 42 사용

**Test 결과 (1회 평가)**
| 모델 | Val Macro F1 | Test Macro F1 | Test Accuracy | Test 오분류 |
|---|---|---|---|---|
| baseline (layer2 ~ 4 + fc) | 0.9409 | 0.9340 | 0.9342 | 171 |
| **최종 모델** | 0.9545 | **0.9435** | **0.9438** | **146** |

| 클래스 | baseline Recall | 최종 Recall |
|---|---|---|
| dress | 0.929 | 0.929 |
| jacket | 0.926 | 0.934 |
| pants | 0.972 | 0.972 |
| skirt | 0.950 | 0.975 |
| top | 0.892 | 0.906 |

- 최종 모델은 Val 대비 0.011 하락 (Seed 42의 Val 점수가 평균보다 높았고 Val로 선택했기 때문, 사전에 예상) → 현실적인 성능은 Macro F1 약 0.94
- Val 오류 분석과 같은 패턴이 Test에서도 확인됨: top ↔ jacket이 가장 많은 혼동, pants → skirt는 Val(13 → 13)과 Test(14 → 14) 모두 줄지 않음

![Test 혼동행렬](figures/test_confusion_matrix.png)
![Test 오류 장수 비교](figures/test_error_counts.png)
![Test 혼동 쌍별 오류](figures/test_confusion_pairs.png)

---

## 프로젝트 구조

```
cv_project/
├── fashion_dataset/                  # 데이터 (Git 제외, 원본 이용 조건에 따름)
├── fashion_utils.py                  # 공통 모듈 (데이터 로드, 전처리, Dataset, 학습·평가, 비교, Grad-CAM)
├── 01_eda.ipynb                      # 데이터 확인
├── 02_preprocessing_dataset.ipynb    # 전처리 설계, Dataset / DataLoader
├── 03_baseline_comparison.ipynb      # Scratch vs Transfer Learning, baseline 선정
├── 04_hyperparameter_tuning.ipynb    # 비교 기준(Bootstrap), 하이퍼파라미터 탐색
├── 05_error_analysis.ipynb           # 정량 분석, Grad-CAM, VLM 분석
├── 06_improvement_experiments.ipynb  # 가설 기반 개선 실험
├── 07_final_test.ipynb               # Seed 반복, 앙상블, 최종 모델 확정, Test 평가
├── results/                          # 학습 기록·요약·분석 결과 (CSV, 그림)
├── checkpoints/                      # 학습된 가중치 (Git 제외)
└── figures/                     # README 그림
```

## 실행 환경과 실행 방법

| 항목 | 내용 |
|---|---|
| OS / GPU | Windows 11 / NVIDIA GeForce RTX 5060 Laptop GPU (7.9 GB) |
| 프레임워크 | PyTorch 2.15 (CUDA 13.2), torchvision, scikit-learn, scikit-image |
| 패키지 관리 | uv (`pyproject.toml`에 PyTorch CUDA 저장소 설정) |

```bash
uv sync                         # 패키지 설치
# fashion_dataset/ 폴더를 프로젝트 루트에 배치
# 01 → 07 순서로 노트북 실행 (학습 결과가 있으면 학습 셀은 건너뜀)
```

- VLM 분석(05)은 OpenAI API 키가 필요하며, 프로젝트 루트의 `.env`에 `OPENAI_API_KEY=...`로 설정 (`.env`는 Git 제외)
- 학습 시 노트북 전원 연결 필요 (배터리 상태에서 Epoch 시간이 약 1.4배 증가)
- Windows Jupyter에서 멀티 프로세스 데이터 로딩이 멈추는 문제로 `num_workers=0` 사용

## 재현성

- 실험마다 `set_seed()`(파이썬·NumPy·PyTorch, cuDNN 결정적 연산) → DataLoader 새로 생성 → 모델 생성 순서를 유지
- 같은 설정을 다시 학습하면 결과가 소수점까지 동일하게 재현됨을 확인 (03, 04)
- Batch Size를 바꾼 실험은 배치 구성이 달라져 섞는 순서까지 완전히 같지는 않음

## 한계

- Val 1,722장에서는 Macro F1 약 0.005 미만의 차이를 확정하기 어렵고, Seed에 따른 흔들림도 비슷한 크기 (표준편차 약 0.005)
- 분할은 상품 단위로만 보장되며, 착용 모델·브랜드 단위의 교차 가능성은 검증하지 못함
- Test도 학습 이미지와 같은 출처(Fashion200K)로 촬영 스타일이 비슷하여, 셀러가 직접 촬영한 사진·복잡한 배경 등 실제 플랫폼 이미지에서는 성능이 낮아질 수 있음
- 닫힌 분류 모델이라 의류가 아닌 입력도 5개 중 하나로 분류함 → 이상 탐지 필요
- 원인 분석(Grad-CAM, VLM)은 오분류와 함께 나타나는 유형을 보여줄 뿐 인과관계를 증명하지 않으며, VLM 판단도 정답 그룹에서 4% 불일치
- 색상 증강은 네 항목(밝기·대비·채도·색조)을 함께 적용하여 항목별 효과를 확인하지 못함
- 하위분류 정보는 모델 입력으로 쓰지 않았으며, 분석과 재표집 실험(Train 이미지 선택)에만 사용

## 향후 과제

- **서비스 정책 (진행 예정)**: Temperature Scaling으로 확신도 보정, 확신도 구간별 자동 입력 / 추천 / 검수 기준을 Val로 정하고 Test로 확인, Seed 앙상블의 확신도 품질 비교
- **이상 탐지 (진행 예정)**: Train 특징 분포와의 거리로 의류가 아닌 이미지 판별
- **Streamlit (진행 예정)**: 분석 대시보드, 셀러용 카테고리 자동 분류 PoC (확신도에 따라 자동 입력·추천·검수 요청)
- 입력 해상도 확대(224 → 288): 다리 갈라짐 등 작은 단서의 구분에 도움이 될 수 있으나 기본 입력 크기 유지를 위해 미진행
- 사전학습 가중치 쪽으로 규제하는 방법(L2-SP), 옷 영역 마스크를 이용한 근거 영역 지정
- 실제 플랫폼 이미지로 추가 검증

## 출처

- 데이터: Han, X. et al., *Automatic Spatially-aware Fashion Concept Discovery*, ICCV 2017 (Fashion200K)
- 원본 이미지의 이용·재배포 조건에 따라 이미지는 저장소에 포함하지 않음
