# 패션 상품 이미지 기반 의류 유형 분류

쇼핑몰 상품 이미지 한 장으로 의류 카테고리(원피스 / 재킷 / 바지 / 스커트 / 상의)를 분류하기 위해, ResNet18을 처음부터 학습한 경우와 ImageNet 사전학습 가중치로 전이학습한 경우를 같은 조건에서 비교하고, 하이퍼파라미터 탐색·오류 분석(Grad-CAM, VLM)·개선 실험을 거쳐 최종 모델을 확정했습니다.

최종 모델(layer2 ~ 4 Partial Fine-tuning + Label Smoothing 0.2)은 **Test Macro F1 0.9435**로, 기준 모델(0.9340) 대비 +0.0095(짝지은 Bootstrap 95% 구간 +0.0010 ~ +0.0178)의 확실한 향상을 확인했습니다. Scratch(Val Macro F1 0.8873)와 비교하면 사전학습 + 튜닝으로 Val Macro F1이 0.9545까지 올랐습니다. 오류 분석으로 세운 개선 가설 4가지는 모두 효과가 없어, 남은 오류는 이미지 자체의 정보 부족에서 온다고 판단하고 서비스 단계에서 처리했습니다.
 
서비스 정책은 Temperature Scaling으로 확신도를 보정한 뒤(ECE 0.148 → 0.0095, Test) 확신도 구간별로 자동 입력 / 상위 2개 추천 / 검수를 나누고, Train 특징 유사도로 의류가 아닌 이미지를 걸러내도록 설계했습니다. Val로 정한 기준을 Test에 그대로 적용한 결과 **상품의 78.4%를 정확도 99.1%로 자동 입력**하고, 운영자 검수는 약 5%로 유지하면서 오분류 146장 중 약 114장(78%)을 셀러의 선택이나 검수로 해결할 수 있었습니다.

> 상세 코드와 전체 실험 기록은 각 노트북과 `results/`에 있으며, 장별 상세 정리는 [README1.md](README1.md)를 참고합니다.

## 1. 프로젝트 개요
 
- **해결하려던 문제:** 쇼핑몰 플랫폼에서 셀러가 상품을 등록할 때 카테고리를 직접 고르는 번거로움을 줄이기 위해, 상품 이미지만으로 의류 카테고리를 자동 분류하는 모델이 필요함. 데이터가 약 1만 장 규모라, 처음부터 학습하는 것과 사전학습 모델을 활용하는 것 중 무엇이 효과적인지 확인하고자 함
- **목표와 평가 기준:**
    - Scratch와 Transfer Learning(Feature Extraction, Partial / Full Fine-tuning)을 같은 분할·전처리·학습 설정에서 비교
    - 주 지표는 **Macro F1** (클래스별 성능을 고르게 반영), 보조로 Accuracy, 클래스별 Recall, 혼동행렬, 학습곡선, 학습 시간·GPU 메모리 기록
    - 모델 선택과 개선 실험은 Validation으로만 수행하고, Test는 최종 모델 확정 후 1회 평가
    - 성능 차이는 짝지은 Bootstrap으로 우연인지 확인 (0.01 이상 확실한 차이, 0.005 ~ 0.01 가능성 있는 차이, 0.005 미만 차이 없음)
 
| 항목 | 내용 |
|---|---|
| 기간 | 2026.11.26 ~ 2026.12.07 |
| 사용 데이터 | Fashion200K 기반 교육용 정제본 12,842장, 5클래스 (Han et al., [Automatic Spatially-aware Fashion Concept Discovery](https://openaccess.thecvf.com/content_iccv_2017/html/Han_Automatic_Spatially-Aware_Fashion_ICCV_2017_paper.html), ICCV 2017) |
| 주요 기술 | Python, PyTorch 2.15 (CUDA 13.2), torchvision, scikit-learn, scikit-image, SciPy, pandas, matplotlib, OpenAI API (VLM 분석), uv |
 
## 2. 프로젝트 구조
 
```text
cv_project/
├── README.md                         # 프로젝트 요약 (이 문서)
├── README1.md                        # 장별 상세 정리
├── pyproject.toml
├── uv.lock
├── .python-version
├── .gitignore
├── .env                              # OpenAI API 키 (Git 제외)
├── fashion_dataset/                  # 데이터 (Git 제외, 원본 이용 조건에 따름)
│   ├── metadata.csv
│   ├── class_mapping.csv
│   ├── class_counts.csv
│   └── images/{train,val,test}/
├── fashion_utils.py                  # 공통 모듈 (데이터 로드, 전처리, Dataset, 학습·평가, 비교, Grad-CAM)
├── 01_eda.ipynb
├── 02_preprocessing_dataset.ipynb
├── 03_baseline_comparison.ipynb
├── 04_hyperparameter_tuning.ipynb
├── 05_error_analysis.ipynb
├── 06_improvement_experiments.ipynb
├── 07_final_test.ipynb
├── 08_service_policy.ipynb
├── results/                          # 학습 기록·요약·분석 결과 (CSV, 그림, VLM 응답)
│   └── service/                      # 서비스 정책 기준(policy.json), Train 특징(train_feats.npy, Git 제외)
├── checkpoints/                      # 학습된 가중치 (Git 제외)
├── ood_data/                         # 이상 탐지 시험용 공개 데이터 (08에서 자동 다운로드, Git 제외)
└── figures/                          # README 그림
```

## 3. 설치 및 실행 방법

### 환경 설치

- Python 버전은 `.python-version`, 패키지와 버전은 `pyproject.toml` 및 `uv.lock`을 확인합니다.
- [uv 공식 설치 안내](https://docs.astral.sh/uv/getting-started/installation/)에 따라 uv를 설치합니다.
- 저장소를 내려받은 후 프로젝트 폴더에서 의존성을 설치합니다.

```bash
git clone <repository-url>
cd cv_project
uv sync
```

- PyTorch는 CUDA 13.2 빌드를 사용하며, `pyproject.toml`에 PyTorch CUDA 저장소가 설정되어 있습니다. (RTX 50 시리즈 등 최신 GPU 기준)
- Notebook 실행에 필요한 `ipykernel`은 프로젝트 의존성에 포함되어 있습니다.

### 데이터 준비 및 실행

1. `fashion_dataset/` 폴더(metadata.csv, class_mapping.csv, class_counts.csv, images/)를 프로젝트 루트에 둡니다. 이미지는 원본 이용 조건에 따라 저장소에 포함하지 않습니다.
2. VS Code에서 프로젝트 폴더와 Notebook을 엽니다.
3. 우측 상단의 **Select Kernel**에서 프로젝트 **`.venv`의 Python 환경**을 선택합니다.
4. 아래 순서대로 Notebook을 실행합니다. 학습 결과(`results/`)가 있으면 학습 셀은 건너뜁니다.

| 순서 | 파일 | 내용 |
|---|---|---|
| 1 | `01_eda.ipynb` | 데이터 검증, 분포·종횡비·하위분류 확인, 분할 겹침 점검 |
| 2 | `02_preprocessing_dataset.ipynb` | 전처리 설계(Letterbox, 정규화, 증강), Dataset / DataLoader |
| 3 | `03_baseline_comparison.ipynb` | Scratch vs Transfer Learning 비교, 학습 범위 비교, baseline 선정 |
| 4 | `04_hyperparameter_tuning.ipynb` | 비교 기준(Bootstrap) 설정, 하이퍼파라미터 탐색 |
| 5 | `05_error_analysis.ipynb` | 오분류 정량 분석, Grad-CAM, VLM 분석, 개선 가설 |
| 6 | `06_improvement_experiments.ipynb` | 가설 기반 개선 실험 |
| 7 | `07_final_test.ipynb` | Seed 반복, 앙상블 비교, 최종 모델 확정, Test 1회 평가 |
| 8 | `08_service_policy.ipynb` | 확신도 보정, 자동 입력 / 추천 / 검수 기준, 이상 탐지 |

**추가 설정**
- GPU: NVIDIA GeForce RTX 5060 Laptop GPU (7.9 GB) 기준. Epoch당 약 25 ~ 35초, GPU 메모리 0.3 ~ 0.9 GB. 노트북 사용 시 전원 연결 필요 (배터리 상태에서 Epoch 시간 약 1.4배)
- Windows Jupyter에서 멀티 프로세스 데이터 로딩이 멈추는 문제로 `num_workers=0` 사용
- VLM 분석(05): 프로젝트 루트의 `.env`에 `OPENAI_API_KEY=...`를 설정합니다. 응답은 `results/error_analysis/vlm/`에 이미지별로 저장되어, 다시 실행해도 API를 다시 호출하지 않습니다.
- 이상 탐지(08): 처음 실행 시 FashionMNIST와 CIFAR-10(약 200MB)을 `ood_data/`에 내려받습니다.

## 4. 수행 내역

| 작업 구분 | 직접 수행한 작업 | 근거 자료 |
|---|---|---|
| 데이터 검증 | 결측·중복·라벨 표기·이미지 연결 확인, 분할 간 상품·파일(MD5) 겹침 점검, train 폴더의 zip 352장이 기존 이미지 복사본임을 MD5로 확인 | `01_eda.ipynb` |
| 데이터 특성 분석 | 클래스 균형(최대/최소 1.14배), 세로형 97.1%·클래스별 종횡비 차이, 하위분류 불균형(약 9.8배) 확인 → 전처리·지표 선택의 근거로 사용 | `01_eda.ipynb` |
| 전처리 설계 | 패딩 방식 3가지 비교 후 이미지별 배경색 Letterbox 채택, 측정 방법 오류(테두리 평균)를 찾아 픽셀 비율 기준으로 수정 | `02_preprocessing_dataset.ipynb`, `fashion_utils.py` |
| 학습 파이프라인 | CSV 기반 Dataset, 고정 층 BatchNorm 평가 모드 유지, 실험마다 Seed 고정 후 DataLoader 재생성(섞는 순서가 실험 간 이어지던 문제 수정), 공통 모듈화 | `fashion_utils.py` |
| 학습 전략 비교 | Scratch, Feature Extraction, Partial(layer4 / layer3 ~ 4 / layer2 ~ 4), Full FT 비교, 학습 전 Epoch 시간 측정으로 예상 시간 계산 | `03_baseline_comparison.ipynb` |
| 비교 기준 수립 | Bootstrap·짝지은 Bootstrap으로 기준을 정함 | `04_hyperparameter_tuning.ipynb` 8-0 |
| 하이퍼파라미터 탐색 | Early Stopping(시뮬레이션), Batch Size, 학습률, Label Smoothing, weight decay, 분류기 구조·Dropout, 색상 증강을 한 번에 하나씩 비교. Label Smoothing 모델의 과적합을 같은 기준 손실로 다시 기록하여 판단 | `04_hyperparameter_tuning.ipynb` |
| 오류 분석 | 하위분류별 오분류 방향, 특징 유사도로 헷갈리는 하위분류 추정, Grad-CAM 패딩 주목 비율 계산, VLM으로 오분류·정답 그룹 비교, 라벨 확인 | `05_error_analysis.ipynb`, `results/error_analysis/` |
| 개선 실험 | 재표집, Random Erasing, 무늬 제거(슈퍼픽셀 평균색) 증강 구현, 비율 유지 Crop 구현 및 검증 | `06_improvement_experiments.ipynb`, `fashion_utils.py` |
| 최종 검증 | Seed 반복으로 기준 모델의 운 영향 확인, 앙상블 비교, 최종 모델 Test 1회 평가 | `07_final_test.ipynb` |
| 서비스 정책 | Temperature Scaling 구현, 목표 정확도 기준으로 자동 입력·검수 기준 결정, 앙상블과 확신도 품질 비교, Train 특징 유사도 기반 이상 탐지 구현 및 기준 결정 | `08_service_policy.ipynb`, `results/service/` |

## 5. 문제 해결 과정

### 주요 접근

- **데이터 특징과 처리:** 세로로 긴 이미지가 97%라 Center Crop 대신 종횡비를 유지하는 Letterbox를 사용하고, 흰 배경이 아닌 이미지(약 23%)에서 패딩 경계가 생기지 않도록 이미지별 배경색으로 패딩함. 이미 Crop된 이미지라 추가 Crop 증강은 길이·밑단 정보 손실을 우려해 baseline에서 제외함
- **모델 선택:** ImageNet 원래 모델이 학습 전부터 Val의 84.1%를 의류 관련 클래스로 예측하고, 층별 가중치 변화율이 뒤쪽 층에 집중되어 Partial Fine-tuning을 선택. 상위 학습 범위끼리는 성능 차이가 흔들림 안이라, 과적합·시간·메모리로 layer2 ~ 4를 baseline으로 정함
- **검증 방법:** 모든 실험을 같은 Seed·같은 DataLoader 순서에서 시작하고, 차이는 짝지은 Bootstrap으로 판단. 모델 안 과적합은 Train·Val을 같은 기준의 손실로 비교. 최종 후보는 Seed 반복으로 평균 성능을 확인한 뒤 Test는 1회만 사용
- **서비스 연결:** 모델 성능을 더 올리는 대신, 확신도를 보정해 "믿어도 되는 예측"과 "사람이 봐야 하는 예측"을 나눔. 보정 온도와 모든 기준은 Val로 정하고 Test는 확인에만 사용

### 중요한 문제와 판단

**사례 1. 작은 성능 차이를 어떻게 믿을 것인가**
- **문제·관찰:** 학습 범위·하이퍼파라미터에 따른 Val Macro F1 차이가 0.001 ~ 0.005 수준이라, 처음에는 "0.002 이하는 단정하지 않는다"는 근거 없는 기준을 썼음
- **판단 근거:** Bootstrap으로 측정한 Val Macro F1의 흔들림이 표준편차 0.0056으로 예상보다 컸고, 짝지은 Bootstrap에서도 두 모델 차이의 95% 구간이 약 ±0.01이었음
- **수행한 작업:** 판단 기준을 0.01 / 0.005 / 0.005 미만 세 단계로 다시 정하고, 차이가 없으면 과적합·시간·단순함으로 선택. 최종 단계에서는 후보 설정을 Seed 3개로 반복 학습
- **판단의 변화:** 04에서 "가능성 있는 향상"으로 채택한 Dropout 0.3(+0.0052)은 Seed 반복 결과 Seed 42에서만 나타난 효과였음(평균 차이 +0.0012). 성능·과적합 차이가 없어 설정은 유지하되, 효과가 있다고 주장하지 않도록 결론을 수정함. 같은 설정도 Seed만 바꾸면 0.943 ~ 0.955로 흔들린다는 점을 확인

**사례 2. 오류 분석으로 세운 가설이 모두 틀렸을 때**
- **문제·관찰:** Grad-CAM과 VLM 분석에서 오분류에 강한 무늬(49% vs 정답 32%), 판단 특징이 보이지 않는 크롭(38% vs 13%), 생김새가 비슷한 하위분류(통바지 ↔ 롱스커트 등)가 많았음
- **판단 근거:** 정답 이미지 그룹과 비교했을 때 이 유형들이 오분류에서 유의하게 많았고, 무늬가 강한 재킷에서 열지도가 무늬 전체로 퍼짐
- **수행한 작업:** 재표집, Random Erasing, 무늬 제거(슈퍼픽셀 평균색), 비율 유지 Crop을 각각 실험하고, 전체 F1뿐 아니라 겨냥한 오류(예: jacket → top 장수)의 변화를 함께 확인
- **판단의 변화:** 네 실험 모두 성능이 오르지 않았고, 특히 무늬를 지우자 재킷을 상의로 보는 경우가 12 → 26장으로 늘어 **무늬·질감은 방해 요소가 아니라 재킷 구분의 단서**였음을 확인. 남은 오류는 이미지 자체의 정보 부족에서 온다고 판단하고, 확신도 0.7 이하(전체의 17%)에 오분류의 76%가 모인다는 근거로 서비스 단계의 검수로 처리하는 방향으로 전환

**사례 3. 확신도를 그대로 서비스 기준으로 쓸 수 없었던 문제**
- **문제·관찰:** Label Smoothing으로 과적합은 줄었지만 확신도가 실제 정답률보다 낮아져(ECE 0.156, Val), 확신도 0.9가 실제로는 거의 항상 맞는 예측이었음. 또한 닫힌 분류라 신발·가방 이미지도 5개 중 하나로 높은 확신도를 내며 분류함
- **판단 근거:** 확신도로 맞힘·틀림을 가르는 능력(AUROC 약 0.9)은 유지되어 순서는 믿을 수 있고 크기만 어긋남. 신발·가방은 확신도 AUROC가 0.892로 낮아 7.4%가 자동 입력 구간에 들어감
- **수행한 작업:** Val에서 Temperature Scaling 온도(T = 0.521)를 찾아 확신도를 보정하고, "자동 입력 정확도 99% 이상"이라는 목표로 기준을 정함. 이상 탐지는 확신도 대신 가장 닮은 Train 이미지와의 특징 유사도로 판단
- **판단의 변화:** 04에서 Dropout을 유지한 근거였던 ECE 이점(0.170 → 0.153)은 보정 후 거의 사라져(0.0104 vs 0.0085) 근거에서 제외함. 앙상블도 보정 후 자동 입력 비율이 단일 모델보다 낮아(77.6% vs 79.1%) 단일 모델로 확정

## 6. 주요 실험 및 결과

### 학습 전략 비교

**비교 조건:** 같은 분할(Train 8,523 / Val 1,722), 같은 전처리(Letterbox 224 × 224, ImageNet 정규화, 좌우 반전), AdamW(분류기 1e-3, 백본 1e-4, weight decay 1e-4), CrossEntropyLoss, Batch 32, 최대 30 Epoch, Val Macro F1 최고 Epoch 모델 선택, Seed 42, RTX 5060 Laptop GPU. 학습 시간은 **개별 학습 1회**의 소요 시간입니다.

| 비교 항목 | Training from Scratch | Feature Extraction | Partial FT (baseline) | Full FT | 최종 모델 (튜닝) |
|---|---|---|---|---|---|
| 모델 구조 | ResNet18 | ResNet18 | ResNet18 | ResNet18 | ResNet18 |
| 초기 가중치 | 무작위 초기화 | ImageNet (IMAGENET1K_V1) | ImageNet | ImageNet | ImageNet |
| 학습 범위 | 전체 레이어 | 분류기만 (백본·BatchNorm 고정) | layer2 ~ 4 + 분류기 | 전체 레이어 | layer2 ~ 4 + 분류기 (Dropout 0.3) |
| 전체 파라미터 수 | 11,179,077 | 11,179,077 | 11,179,077 | 11,179,077 | 11,179,077 |
| 학습 가능 파라미터 수 | 11,179,077 (100%) | 2,565 (0.02%) | 11,021,573 (98.6%) | 11,179,077 (100%) | 11,021,573 (98.6%) |
| 학습 Epoch 수 (최고 Epoch) | 30 (25) | 30 (22) | 30 (25) | 30 (24) | 15 (7), Early Stopping |
| 학습 시간 (Epoch당) | 17.8분 (35.5초) | 11.9분 (23.8초) | 15.4분 (30.8초) | 16.6분 (33.2초) | 7.3분 (29.4초) |
| GPU 메모리 | 0.87 GB | 0.29 GB | 0.48 GB | 0.87 GB | 0.73 GB |
| Validation Macro F1 | 0.8873 | 0.8820 | 0.9409 | 0.9385 | **0.9545** |
| Validation Accuracy | 0.8885 | 0.8827 | 0.9413 | 0.9390 | 0.9547 |
| 1 Epoch 후 Val Macro F1 | 0.654 | 0.837 | 0.906 | 0.889 | 0.896 |
| Train·Val 정확도 격차 | 0.078 | 0.026 | 0.054 | 0.052 | 0.044 |

- **수렴 속도:** Fine-tuning은 1 ~ 2 Epoch에 Val Macro F1 0.90에 도달, Scratch와 Feature Extraction은 30 Epoch 안에 도달하지 못함
- **과적합:** Scratch는 정확도 격차가 가장 크고(0.078), Fine-tuning은 1 ~ 6 Epoch부터 Val 손실이 오르는 과신형 과적합을 보임 → Label Smoothing으로 억제 (모델 안 손실 격차 0.278 → 0.079)
- **클래스별:** 가장 어려운 top·jacket에서 Transfer Learning의 Recall 향상이 가장 큼 (Scratch 대비 +0.091, +0.097)
- 학습 범위 추가 비교: layer4만 0.9351, layer3 ~ 4 0.9398 → layer4 조정 허용에서 대부분 향상되고 이후는 평평
- Scratch는 사전학습 대비 성능 격차가 커서 튜닝 대상에서 제외하고, 이후 탐색은 Transfer Learning(baseline)에서 진행

### 주요 실험 및 개선 결과

판단 기준: 기준 모델 대비 짝지은 Bootstrap (0.01 이상 확실, 0.005 ~ 0.01 가능성, 0.005 미만 차이 없음). 지표는 모두 Val Macro F1.

| 시도 또는 방법 | 목적·변경 내용 | 검증 결과 | 해석 및 결정 |
|---|---|---|---|
| Training from Scratch — 기본 학습 | 사전학습 없이 전체 학습 | 0.8873, 30 Epoch 안에 0.90 미도달 | 사전학습 대비 크게 낮아 비교 기준으로만 사용 |
| Training from Scratch — 튜닝 | (미진행) | - | 사전학습과의 격차(약 0.05)가 커서 튜닝 대상에서 제외 |
| Transfer Learning — 기본 학습 | 4가지 전략 + 학습 범위 비교 | layer2 ~ 4 0.9409, Full 0.9385, layer3 ~ 4 0.9398 (서로 차이 없음) | 성능이 아닌 과적합·시간·메모리로 layer2 ~ 4를 baseline으로 선정 |
| 튜닝 — Batch Size / 학습률 / weight decay | 16 · 64 · 128 / × 0.3 · × 3 / 1e-2 · 5e-2 | 모두 차이 없음 또는 하락 | 기존 설정 유지 |
| 튜닝 — Label Smoothing | 0.1 · 0.2 · 0.3 | 0.2에서 +0.0084, 손실 격차 0.278 → 0.079 | **채택** (과신형 과적합 억제) |
| 튜닝 — 분류기 구조·Dropout | 1층 / 2층 × Dropout 0 / 0.3 (+ 0.5) | 2층은 확실한 하락, 1층 + Dropout 0.3 +0.0052 | 채택 (Seed 반복 결과 효과는 확인되지 않았으나 차이가 없어 유지) |
| 튜닝 — 색상 증강 | ColorJitter 약하게 / 강하게 | 둘 다 확실한 하락 | 미적용 (Val에 없는 조명·배경 변화를 학습한 것으로 추정) |
| 오류 분석 기반 — 재표집 | 헷갈리는 하위분류 6개를 2배로 학습 | 0.9428, 통바지 Recall 하락, 과적합 증가 | 기각 (해당 이미지를 외우는 방향으로 학습) |
| 오류 분석 기반 — Random Erasing | 일부를 가려 무늬 의존 감소 | 0.9462, jacket → top 12 → 15 | 기각 |
| 오류 분석 기반 — 무늬 제거 | 슈퍼픽셀 평균색으로 무늬·질감 제거 | 0.9409, jacket → top 12 → 26 | 기각 (무늬·질감이 재킷 구분의 단서임을 확인) |
| 오류 분석 기반 — 약한 Crop | 비율 유지 80 ~ 100% Crop | 0.9435, 과적합은 감소 | 기각 (길이·밑단 정보 손실) |
| Seed 반복 · 앙상블 | 최종 후보를 Seed 3개로 학습, 확률 평균 앙상블 | Seed 평균 0.9492 ± 0.0056, 앙상블 0.9485 | 단일 모델(Seed 42) 사용 |

### 최종 결과 및 해석

- **최종 결과:**
    - Validation으로 선정한 최종 모델: ResNet18, ImageNet 사전학습, layer2 ~ 4 + 분류기(Dropout 0.3) 학습, Label Smoothing 0.2 — Val Macro F1 0.9545 (Seed 평균 0.9492)
    - Test 1회 평가 (2,597장):

| 모델 | Val Macro F1 | Test Macro F1 | Test Accuracy | Test 오분류 |
|---|---|---|---|---|
| baseline (layer2 ~ 4) | 0.9409 | 0.9340 | 0.9342 | 171 |
| **최종 모델** | 0.9545 | **0.9435** | **0.9438** | **146** |

| 클래스 | baseline Recall (Test) | 최종 Recall (Test) |
|---|---|---|
| dress | 0.929 | 0.929 |
| jacket | 0.926 | 0.934 |
| pants | 0.972 | 0.972 |
| skirt | 0.950 | 0.975 |
| top | 0.892 | 0.906 |

- **결과의 의미:**
    - Scratch 대비 사전학습 Fine-tuning이 Val Macro F1을 약 0.05 높였고, 튜닝으로 Test에서도 baseline 대비 확실한 향상(+0.0095)을 확인
    - 최종 모델은 Val 대비 Test가 0.011 낮음. Seed 42의 Val 점수가 평균보다 높았고 Val로 선택했기 때문으로, 현실적인 성능은 Macro F1 약 0.94
    - Val 오류 분석의 결론이 Test에서도 유지됨: top ↔ jacket이 가장 많은 혼동(Test 53장), pants → skirt는 Val(13 → 13)과 Test(14 → 14) 모두 줄지 않음
- **근거 자료:** `results/` (학습 기록·요약 CSV), `results/error_analysis/` (오분류 목록, Grad-CAM 그림, VLM 응답), `results/final/` (Test 예측 확률), `results/service/` (서비스 정책 기준), 각 노트북의 결과 마크다운

### 서비스 정책
 
**확신도 보정 (Temperature Scaling, T = 0.521)**
| | 보정 전 ECE | 보정 후 ECE | Macro F1 |
|---|---|---|---|
| Val (온도 결정) | 0.156 | 0.011 | 변화 없음 |
| Test (확인) | 0.148 | 0.0095 | 0.9435 (변화 없음) |
 
- Label Smoothing으로 낮아진 확신도를 실제 정답률에 맞춤. 예측 클래스의 순서는 바뀌지 않아 성능은 그대로
 
**판단 순서와 기준 (Val로 결정, Test 1회 확인)**
1. 가장 닮은 Train 이미지와의 특징 유사도 < 0.844 → 의류 아님 → 검수
2. 보정된 확신도 ≥ 0.96 → 자동 입력 (Val에서 자동 입력 정확도 99% 이상이 되는 가장 낮은 기준)
3. 0.70 ~ 0.96 → 상위 2개 추천 (셀러가 선택)
4. < 0.70 → 운영자 검수 (검수 비율과 추천 구간의 상위 2개 오답 수를 비교해 결정)
 
| 구간 | Val 비율 | Test 비율 | Val 정확도 | Test 정확도 | Test 오류 |
|---|---|---|---|---|---|
| 자동 입력 (≥ 0.96) | 79.1% | 78.4% | 99.0% (1순위) | **99.1%** (1순위) | 19 |
| 추천 (0.70 ~ 0.96) | 16.4% | 16.7% | 98.2% (상위 2개) | 97.0% (상위 2개) | 66 |
| 검수 (< 0.70) | 4.5% | 4.9% | 68.8% (1순위) | 52.0% (1순위) | 61 |
 
- 구간별 비율과 자동 입력 정확도가 Val과 Test에서 거의 같아, 운영 시 자동 처리 약 78%, 검수 약 5%로 업무량 예측 가능
- Test 오분류 146장 중 약 114장(78%)이 셀러의 선택(정답이 상위 2개 안)이나 운영자 검수로 해결
 
**이상 탐지 (의류가 아닌 이미지)**
| 시험 세트 | 확신도 AUROC | Train 유사도 AUROC | 탐지율 (기준 0.844) |
|---|---|---|---|
| FashionMNIST 신발·가방 500장 | 0.892 | **0.999** | 96.2% |
| CIFAR-10 사물·동물 500장 | 0.962 | **1.000** | 98.8% |
 
- 기준은 Val 정상 의류의 99%가 통과하는 값(0.844)으로 정함. 오경보(정상 의류를 잘못 거름)는 Val·Test 모두 1.0%
- 95% 기준(0.885)은 탐지율이 약 3%p 높지만 정상 상품 5 ~ 6%가 검수로 가서 검수 비율이 2배 이상이 되어 제외
- 잘못 걸러진 정상 의류의 72 ~ 81%는 원래도 검수 구간이라, 이상 탐지로 실제 늘어나는 검수는 0.2 ~ 0.3%


### 주요 결과 시각화

#### 학습 전략별 학습 곡선

![Learning Curves](figures/baseline_learning_curves.png)

Fine-tuning은 1 ~ 2 Epoch에 Val Macro F1 0.90에 도달하는 반면 Scratch와 Feature Extraction은 30 Epoch 안에 도달하지 못함. Fine-tuning은 이른 시점부터 Val 손실이 오르는 과신형 과적합을 보임.

#### Label Smoothing에 따른 Train / Validation 손실

![Label Smoothing Curves](figures/tuning_label_smoothing_curves.png)

baseline은 Train 손실이 0 근처로 내려가는데 Val 손실은 2 Epoch 이후 크게 오르내림. Label Smoothing 모델은 Train 손실이 이론적 최소값(점선) 근처에서 멈추고 Val 손실이 평평하게 유지됨.

#### 분류기 구조·Dropout에 따른 Train / Validation 손실
 
![Head and Dropout Curves](figures/tuning_head_dropout_curves.png)
 
분류기를 2층으로 늘리면 Dropout 유무와 관계없이 Val Macro F1이 확실히 하락(약 −0.011)하여 제외함. 1층 + Dropout 0.3은 Seed 42에서 손실 격차(0.079 → 0.070)와 정확도 격차(0.050 → 0.044)가 약간 줄었으나, Seed 3개 반복에서는 성능(평균 +0.0012)·과적합(정확도 격차 0.048 vs 0.049) 모두 차이가 확인되지 않음. 손해가 없어 최종 모델에 유지함.

#### 최종 모델 평가 (Test)

![Confusion Matrix](figures/test_confusion_matrix.png)

![Test Error Pairs](figures/test_confusion_pairs.png)

최종 모델은 skirt의 Recall이 가장 크게 올랐고(0.950 → 0.975, skirt → pants 14 → 3), top ↔ jacket이 가장 많은 오류로 남음. pants → skirt는 줄지 않음.

#### 대표 오분류 사례 (Grad-CAM)

![Error Examples](figures/gradcam_pants_to_skirt.png)

통바지를 스커트로 틀린 사례. 맞힌 통바지도 다리가 갈라지는 부위를 근거로 보지만, 틀린 이미지는 검은 원단이 겹치거나 크롭되어 그 부위의 갈라짐이 보이지 않음. VLM 분석에서도 오분류 이미지에 "판단 특징이 보이지 않음"이 38%(정답 13%)로 유의하게 많아, 모델 개선보다 확신도 기반 검수로 처리하는 가설을 세움.

#### VLM 판단에 따른 오분류 구분
 
![VLM이 정답으로 판단한 오분류](figures/errors_vlm_right.png)
 
VLM이 정답 라벨로 판단한 오분류 46장. pants → skirt(13장 중 10장), jacket → top(12장 중 9장)이 주로 속하며, 이미지에 판단할 정보가 있어 모델 개선의 대상으로 삼음.
 
![VLM도 모델처럼 판단한 오분류](figures/errors_vlm_same_as_model.png)
 
VLM도 우리 모델과 같은 클래스로 판단한 오분류 25장. dress → top(6장 중 5장), top → dress(12장 중 7장)가 주로 속하며, 원피스 윗부분만 보이는 사진·길이가 긴 상의처럼 사람이 봐도 애매한 경우라 서비스 단계의 검수 대상으로 분류함.

#### 확신도 분포

![Confidence](figures/error_confidence_distribution.png)

틀린 예측은 확신도 0.3 ~ 0.7에 넓게 퍼지고, 맞힌 예측은 0.8 ~ 0.9에 몰림. 확신도 0.7 이하 구간(전체의 17%)에 오분류의 76%가 있어, 서비스 단계에서 검수 기준으로 활용할 예정.

#### 이상 탐지 점수 분포
 
![OOD Scores](figures/service_ood_scores.png)
 
확신도(왼쪽)는 신발·가방(주황)도 0.9 ~ 1.0에 상당수 몰려 정상 의류와 겹침. Train 유사도(오른쪽)는 정상 의류 0.9 ~ 1.0, 의류가 아닌 이미지 0.70 ~ 0.85로 거의 겹치지 않음.

## 7. 한계 및 배운 점

- **한계:**
    - Val 1,722장에서는 Macro F1 약 0.005 미만의 차이를 확정하기 어렵고, Seed에 따른 흔들림도 같은 크기(표준편차 약 0.005)라 작은 설정 변경의 효과는 검증 범위 밖
    - 분할은 상품 단위로만 보장되어 착용 모델·브랜드 단위 교차 가능성은 검증하지 못했고, Test도 같은 출처라 실제 셀러 촬영 이미지에서의 성능은 확인하지 못함
    - 이상 탐지 시험 이미지(FashionMNIST 28 × 28, CIFAR-10 32 × 32)는 해상도가 매우 낮아, 유사도가 낮은 이유가 "의류가 아니어서"인지 "흐려서"인지 구분할 수 없음 → 탐지율은 실제보다 낙관적일 수 있으며, 실제 상품 사진 수준의 신발·가방으로 확인 필요
    - 서비스 기준은 이 데이터의 Val 분포로 정했으므로, 실제 업로드 이미지의 분포가 다르면 구간별 비율과 자동 입력 정확도가 달라질 수 있음
    - Grad-CAM·VLM은 오분류와 함께 나타나는 유형을 보여줄 뿐 인과관계를 증명하지 않음
    - 색상 증강은 네 항목을 함께 적용해 항목별 효과를 확인하지 못함


- **배운 점:**
    - 성능 비교 시에는 SEED를 고정해 놓는 것이 중요함
    - SEED별 성능이 다르게 나오는 일종의 데이터 흔들림이 발생할 수 있으므로 여러 SEED로 데이터 흔들림이 존재하는지 확인해야 함
    - 오류 분석을 수행 할 때에는 사람 검수가 반드시 필요하며, 오류 분석을 수행하면서 세운 가설은 이후 가설 검증을 통해 확인해야 함
    - 전체 F1이 수치 흔들림인지 판단하기 위해 세운 기준치를 넘지 못한 경우에는 다른 판단 기준으로 근거를 세움 (EX. 특정 혼동 쌍, 하위분류 Recall 등)