"""
01 ~ 08 노트북에 출력·정리된 결과 수치 모음.
(모든 값은 업로드된 노트북의 출력/결과 표에서 옮겨 적은 값이며, 새로 계산하거나 지어낸 값이 없음)
"""

CLASSES = ["dress", "jacket", "pants", "skirt", "top"]
CLASS_KO = {"dress": "원피스", "jacket": "재킷", "pants": "바지", "skirt": "스커트", "top": "상의"}

# ---------------------------------------------------------------- 개요 (문제 정의서)
PROBLEM = {
    "goal": "판매자가 등록한 의류 상품 이미지만으로 의류 유형(원피스·재킷·바지·스커트·상의)을 자동 분류",
    "type": "지도학습 기반 다중 클래스 이미지 분류 (5-class, 단일 라벨)",
    "unit": "예측 단위: 이미지 1장 / 분할 단위: 상품(product_id)",
    "input": "모델 입력은 이미지뿐 (카테고리·하위분류·product_id·파일 경로·상품 설명·검출 점수 미사용)",
    "metric": "주 지표 Macro F1 / 보조: 클래스별 Precision·Recall, Confusion Matrix, 학습곡선·학습 시간",
}
SUCCESS_CRITERIA = [
    ("전이학습 모델이 Val Macro F1에서 Scratch보다 의미 있게 높다",
     "Fine-tuning 0.9409 vs Scratch 0.8873 (+0.054)", True),
    ("특정 클래스의 Recall이 크게 낮지 않다",
     "Test Recall 최저 top 0.906, 최고 skirt 0.975", True),
    ("모델 선택·개선은 Val로만, Test는 최종 확정 후 1회",
     "07에서 Test 1회 평가 (Macro F1 0.9435)", True),
    ("오분류를 원인별로 분석해 개선 가설을 세우고 효과 확인",
     "05 VLM·Grad-CAM 분석 → 06 개선 실험 4건 (모두 기각) → 08 검수 정책", True),
]

# ---------------------------------------------------------------- 01 데이터
SPLIT_COUNTS = {  # 클래스별 이미지 수
    "train": {"dress": 1736, "jacket": 1615, "pants": 1670, "skirt": 1834, "top": 1668},
    "val":   {"dress": 346, "jacket": 331, "pants": 340, "skirt": 362, "top": 343},
    "test":  {"dress": 533, "jacket": 502, "pants": 503, "skirt": 558, "top": 501},
}
DATA_FACTS = {"images": 12842, "products": 7495, "subcategories": 31}
DATA_CHECKS = [
    ("결측치 / 중복", "결측 0, 완전 중복 행 0, image_id·image_path 중복 0", "정제 불필요"),
    ("라벨 표기", "라벨 조합 5개 모두 기준표와 일치, 공백 0", "표기 오류 없음"),
    ("경로–분할", "폴더명·파일명 불일치 0, 확장자 .jpg 통일", "경로 정보 신뢰 가능"),
    ("product_id–group_id", "7,495개로 완전히 1:1 대응", "product_id만 사용"),
    ("split–original_split", "Val 1,722장이 원본 Train에서 분리됨", "의도된 차이"),
    ("수집·가공 정보", "crop_applied 전부 1, image_source 전부 url", "추가 crop 시 정보 손실 주의"),
    ("누락 / 비등록 파일", "누락 0, train에 fashion_sample.zip 1개 (352장 모두 기존 train 복사본)", "CSV 기준 로드로 학습 제외"),
    ("분할 간 겹침", "상품·파일(MD5) 기준 train∩val, train∩test, val∩test 모두 0", "제공 분할 그대로 사용"),
]
IMAGE_FORMAT = [
    ("실제 형식 / 색상", "전부 JPEG, 전부 RGB"),
    ("크기 범위", "가로 52 ~ 384, 세로 79 ~ 384"),
    ("종횡비 (가로/세로)", "중앙값 0.57 (약 1:1.75), 하위 5%는 0.33 이하"),
    ("이미지 방향", "세로형 97.1%, 가로형 2.9%"),
    ("224 변환 시", "축소 95.0%, 확대 5.0% (2배 이상 확대 8장)"),
]
ASPECT_MEDIAN = {"dress": 0.44, "jacket": 0.69, "pants": 0.41, "skirt": 0.64, "top": 0.71}
SUBCATS = [  # (class, subcategory, train images)
    ("dress", "casual_and_day_dresses", 302), ("dress", "cocktail_dresses", 302), ("dress", "gowns", 271),
    ("dress", "maxi_and_long_dresses", 300), ("dress", "mini_and_short_dresses", 274),
    ("dress", "prom_and_formal_dresses", 287),
    ("jacket", "blazers_and_suit_jackets", 229), ("jacket", "casual_jackets", 378), ("jacket", "denim_jackets", 129),
    ("jacket", "fur_jackets", 117), ("jacket", "leather_jackets", 342), ("jacket", "padded_and_down_jackets", 191),
    ("jacket", "waistcoats_and_gilets", 229),
    ("pants", "cargo_pants", 58), ("pants", "cropped_pants", 292), ("pants", "full_length_pants", 172),
    ("pants", "harem_pants", 69), ("pants", "leggings", 315), ("pants", "skinny_pants", 240),
    ("pants", "straight-leg_pants", 219), ("pants", "wide-leg_and_palazzo_pants", 305),
    ("skirt", "knee_length_skirts", 570), ("skirt", "maxi_skirts", 377), ("skirt", "mid_length_skirts", 485),
    ("skirt", "mini_skirts", 402),
    ("top", "blouses", 280), ("top", "long_sleeved_tops", 332), ("top", "shirts", 240),
    ("top", "short_sleeve_tops", 317), ("top", "sleeveless_and_tank_tops", 272), ("top", "t-shirts", 227),
]
EDA_HYPOTHESES = [
    ("정보 부족 이미지(디테일 컷, crop 실패)가 오분류에 영향", "05에서 확인 (판단 특징 미노출 38% vs 13%)"),
    ("이미지가 적은 하위분류의 Recall이 낮음", "05에서 기각 (순위 상관 −0.31)"),
    ("시각적으로 비슷한 하위분류끼리 혼동", "05에서 확인 (통바지→스커트, 셔츠·블라우스↔캐주얼 재킷)"),
    ("패딩 폭(종횡비)이 클래스 단서가 됨", "05 Grad-CAM으로 기각 (패딩 주목 비율÷면적 0.37 ~ 0.52)"),
]

# ---------------------------------------------------------------- 02 전처리
BORDER_STATS = [
    ("1차: 테두리 전체 평균 색 ≥ 240", "흰 배경 14.2%", "육안 확인과 불일치 → 측정 방법 수정"),
    ("2차: 좌우 테두리 흰색 픽셀(≥230) 비율", "중앙값 81.9% / 90% 이상 흰색 40.7% / 50% 이상 흰색 77.3%", "약 23%는 회색·베이지 배경"),
]
PAD_SPLIT = {"고른 흰 배경 → 흰색 패딩": 64.9, "고른 비흰색 배경 → 배경색 패딩": 6.8, "섞인 배경 → 흰색 패딩": 28.4}
PIPELINE = [
    ("RGB 변환", "모든 이미지 3채널"),
    ("Letterbox 224×224", "종횡비 유지 Resize + 이미지별 배경색 패딩 (좌우 테두리 대표색 70% 이상 → 그 색, 아니면 흰색)"),
    ("좌우 반전 (Train만)", "RandomHorizontalFlip p=0.5 — 길이·소매·밑단 정보 유지"),
    ("ToTensor", "0~255 → 0~1"),
    ("Normalize", "ImageNet mean (0.485, 0.456, 0.406) / std (0.229, 0.224, 0.225)"),
]
LOADER = [
    ("Batch Size", "32 (train 267 / val 54 / test 82 배치)"),
    ("num_workers", "0 (Windows Jupyter 멀티프로세스 멈춤 → Epoch당 로딩 약 12.7초)"),
    ("환경", "Windows 11, RTX 5060 Laptop GPU 7.9GB, PyTorch (CUDA)"),
    ("제외한 증강", "RandomResizedCrop 등 Crop 계열 — 길이·밑단 정보 손실 우려"),
]

# ---------------------------------------------------------------- 03 기준 비교
METHODS = [  # key, label, train_ratio, sec_per_epoch, total_min, gpu_gb, f1_ep1, best_ep, acc_gap, val_loss_min_ep, loss_rise, val_f1, val_acc
    ("scratch", "Scratch", 100.0, 35.5, 17.8, 0.87, 0.654, 25, 0.078, 19, 0.131, 0.8873, 0.8885),
    ("feature_extraction", "Feature Extraction", 0.02, 23.8, 11.9, 0.29, 0.837, 22, 0.026, 26, 0.029, 0.8820, 0.8827),
    ("partial_ft", "Partial FT (layer4)", 75.1, 26.1, 13.0, 0.38, 0.906, 21, 0.063, 1, 0.267, 0.9351, 0.9355),
    ("partial_ft_l3", "Partial FT (layer3~4)", 93.9, 27.8, 13.9, 0.45, None, 19, 0.055, 1, 0.283, 0.9398, None),
    ("partial_ft_l2", "Partial FT (layer2~4) ★baseline", 98.6, 30.8, 15.4, 0.48, None, 25, 0.054, 2, 0.136, 0.9409, None),
    ("full_ft", "Full FT", 100.0, 33.2, 16.6, 0.87, 0.889, 24, 0.052, 6, 0.144, 0.9385, 0.9390),
]
METHOD_RECALL = {  # class recall (Val)
    "scratch":            [0.934, 0.837, 0.929, 0.956, 0.781],
    "feature_extraction": [0.847, 0.867, 0.935, 0.953, 0.808],
    "partial_ft":         [0.934, 0.924, 0.950, 0.986, 0.880],
    "partial_ft_l3":      [0.954, 0.897, 0.959, 0.978, 0.910],
    "partial_ft_l2":      [0.962, 0.934, 0.962, 0.975, 0.872],
    "full_ft":            [0.962, 0.918, 0.974, 0.970, 0.869],
}
LAYER_CHANGE = {  # 층별 가중치 변화율
    "layers": ["stem", "layer1", "layer2", "layer3", "layer4"],
    "Partial FT (layer4)": [0.0, 0.0, 0.0, 0.0, 0.2589],
    "Full FT": [0.0235, 0.1062, 0.1767, 0.2618, 0.2721],
}
LAYER_PARAMS = [("stem", 9536), ("layer1", 147968), ("layer2", 525568), ("layer3", 2099712),
                ("layer4", 8393728), ("fc", 2565)]
IMAGENET_PRED = [
    ("dress", "gown 32%, sarong 7%, velvet 7%"),
    ("jacket", "suit 18%, trench coat 15%, velvet 11%, jean 11%"),
    ("pants", "jean 39%, suit 15%, maillot 7%"),
    ("skirt", "overskirt 13%, gown 12%, sarong 11%, apron 10%"),
    ("top", "jersey 16%, cardigan 12%, sweatshirt 10%"),
]

# ---------------------------------------------------------------- 04 하이퍼파라미터
TUNING_BOOTSTRAP_SD = 0.0056
TUNING = [  # group, run key, label, val_f1, diff, ci_low, ci_high, verdict, stop_ep, best_ep
    ("기준", "partial_ft_l2", "baseline (bs32, lr 1e-3/1e-4)", 0.9409, 0.0, None, None, "기준", 30, 25),
    ("8-2 Batch Size", "bs16", "Batch 16", 0.9366, -0.0043, -0.0147, 0.0072, "차이 없음", 18, 10),
    ("8-2 Batch Size", "bs64", "Batch 64", 0.9422, 0.0013, -0.0091, 0.0111, "차이 없음", 30, 27),
    ("8-2 Batch Size", "bs128", "Batch 128", 0.9389, -0.0020, -0.0125, 0.0088, "차이 없음", 12, 4),
    ("8-3 학습률", "bs32_lr_low", "Batch 32 · 학습률 ×0.3", 0.9376, -0.0033, -0.0139, 0.0072, "차이 없음", 21, 13),
    ("8-3 학습률", "bs32_lr_high", "Batch 32 · 학습률 ×3", 0.9364, -0.0045, -0.0156, 0.0075, "차이 없음", 25, 17),
    ("8-3 학습률", "bs128_lr_low", "Batch 128 · 학습률 ×0.3", 0.9364, -0.0045, -0.0142, 0.0063, "차이 없음", 30, 23),
    ("8-3 학습률", "bs128_lr_high", "Batch 128 · 학습률 ×3", 0.9326, -0.0083, -0.0208, 0.0031, "가능성 있는 하락", 10, 2),
    ("8-4 Label Smoothing", "ls0.1", "Label Smoothing 0.1", 0.9462, 0.0053, -0.0036, 0.0151, "가능성 있는 향상", 18, 10),
    ("8-4 Label Smoothing", "ls0.2", "Label Smoothing 0.2 ✔", 0.9492, 0.0084, -0.0010, 0.0182, "가능성 있는 향상", 15, 7),
    ("8-4 Label Smoothing", "ls0.3", "Label Smoothing 0.3", 0.9441, 0.0032, -0.0074, 0.0144, "차이 없음", 22, 14),
    # 아래부터는 ls0.2 대비 차이
    ("8-5 weight decay", "ls0.2_wd1e-2", "weight decay 1e-2", 0.9491, -0.0001, -0.0066, 0.0069, "차이 없음", 23, 15),
    ("8-5 weight decay", "ls0.2_wd5e-2", "weight decay 5e-2", 0.9464, -0.0029, -0.0077, 0.0020, "차이 없음", 15, 7),
    ("8-6 분류기·Dropout", "ls0.2_drop0.3", "fc 1층 + Dropout 0.3 ✔", 0.9545, 0.0052, -0.0017, 0.0123, "가능성 있는 향상", 15, 7),
    ("8-6 분류기·Dropout", "ls0.2_drop0.5", "fc 1층 + Dropout 0.5", 0.9457, -0.0035, -0.0107, 0.0037, "차이 없음", 15, 7),
    ("8-6 분류기·Dropout", "ls0.2_mlp", "fc 2층", 0.9374, -0.0118, -0.0203, -0.0039, "확실한 하락", 13, 5),
    ("8-6 분류기·Dropout", "ls0.2_mlp_drop0.3", "fc 2층 + Dropout 0.3", 0.9431, -0.0114, -0.0198, -0.0029, "확실한 하락", 18, 10),
    # 아래는 ls0.2_drop0.3 대비 차이
    ("8-7 색상 증강", "ls0.2_drop0.3_cj_weak", "ColorJitter 약하게", 0.9429, -0.0116, -0.0194, -0.0040, "확실한 하락", 17, 9),
    ("8-7 색상 증강", "ls0.2_drop0.3_cj_strong", "ColorJitter 강하게", 0.9429, -0.0115, -0.0199, -0.0029, "확실한 하락", 15, 7),
]
TUNING_REF = {  # 각 그룹 비교 기준
    "8-2 Batch Size": "baseline (0.9409)", "8-3 학습률": "baseline (0.9409)",
    "8-4 Label Smoothing": "baseline (0.9409)", "8-5 weight decay": "Label Smoothing 0.2 (0.9492)",
    "8-6 분류기·Dropout": "Label Smoothing 0.2 (0.9492)", "8-7 색상 증강": "LS 0.2 + Dropout 0.3 (0.9545)",
}
PATIENCE_SIM = [(3, 9, 0.0074), (5, 22, 0.0057), (8, 30, 0.0), (10, 30, 0.0)]
LS_OVERFIT = [  # ls, train_loss, val_loss, gap, val_min_ep, rise, acc_gap
    (0.0, 0.014, 0.292, 0.278, 2, 0.136, 0.054),
    (0.1, 0.403, 0.521, 0.118, 7, 0.023, 0.053),
    (0.2, 0.683, 0.762, 0.079, 7, 0.011, 0.050),
    (0.3, 0.892, 0.961, 0.070, 19, 0.014, 0.056),
]
FINAL_CONFIG = [
    ("Early Stopping", "없음 (30 Epoch)", "patience 8", "baseline의 놓친 성능 0"),
    ("Batch Size", "32", "32", "16/64/128 모두 차이 없음"),
    ("학습률", "분류기 1e-3, 백본 1e-4", "유지", "×0.3, ×3 모두 낮음"),
    ("Label Smoothing", "0", "0.2", "가능성 있는 향상, 과신형 과적합 억제"),
    ("weight decay", "1e-4", "유지", "1e-2, 5e-2 차이 없음"),
    ("분류기", "fc 1층", "fc 1층 + Dropout 0.3", "가능성 있는 향상"),
    ("증강", "좌우 반전", "유지", "색상 증강은 확실한 하락"),
]
CUMULATIVE = [("처음 baseline", 0.9409), ("+ Label Smoothing 0.2", 0.9492), ("+ Dropout 0.3 (최종)", 0.9545)]

# ---------------------------------------------------------------- 05 오류 분석
VAL_PAIRS_BASE = {("top", "jacket"): 23, ("pants", "skirt"): 13, ("jacket", "top"): 15, ("top", "dress"): 16,
                  ("dress", "top"): 7, ("dress", "skirt"): 2, ("top", "skirt"): 5, ("dress", "jacket"): 4,
                  ("jacket", "dress"): 5, ("skirt", "pants"): 3, ("skirt", "dress"): 6, ("jacket", "skirt"): 1,
                  ("jacket", "pants"): 1}
VAL_PAIRS_FINAL = {("top", "jacket"): 17, ("pants", "skirt"): 13, ("jacket", "top"): 12, ("top", "dress"): 12,
                   ("dress", "top"): 6, ("dress", "skirt"): 5, ("top", "skirt"): 3, ("dress", "jacket"): 2,
                   ("jacket", "dress"): 2, ("skirt", "pants"): 2, ("skirt", "dress"): 1, ("jacket", "skirt"): 1,
                   ("pants", "dress"): 1, ("skirt", "top"): 1}
VAL_RECALL = {"baseline": [0.962, 0.934, 0.962, 0.975, 0.872], "final": [0.962, 0.955, 0.959, 0.989, 0.907]}
SUBCAT_ERRORS = [  # subcategory, recall, errors, main direction, nearest train subcats
    ("wide-leg_and_palazzo_pants", 0.821, 10, "skirt (10장 전부)", "maxi_skirts"),
    ("sleeveless_and_tank_tops", 0.857, 7, "dress (6장, 86%)", "maxi_and_long_dresses, casual_and_day_dresses"),
    ("shirts", 0.846, 8, "jacket (5장, 62%)", "casual_jackets, leather_jackets"),
    ("blouses", 0.882, 8, "jacket (6장, 75%)", "casual_jackets"),
    ("long_sleeved_tops", 0.899, 8, "jacket (4장, 50%)", "casual_jackets"),
    ("casual_jackets", 0.901, 8, "top (7장, 88%)", "long_sleeved_tops, blouses"),
]
CONF_BINS = [  # 보정 전 확신도 구간, images, errors, accuracy
    ("≤ 0.5", 84, 25, 0.702), ("0.5 ~ 0.6", 63, 15, 0.762), ("0.6 ~ 0.7", 147, 19, 0.871),
    ("0.7 ~ 0.8", 269, 6, 0.978), ("0.8 ~ 0.9", 998, 11, 0.989), ("≥ 0.9", 161, 2, 0.988),
]
GRADCAM_PAD = [  # group, pad area, heat on pad, ratio
    ("dress", 0.547, 0.280, 0.51), ("pants", 0.572, 0.297, 0.52), ("skirt", 0.352, 0.142, 0.40),
    ("jacket", 0.313, 0.119, 0.38), ("top", 0.296, 0.111, 0.37),
    ("틀린 예측", 0.366, 0.146, 0.40), ("맞힌 예측", 0.418, 0.192, 0.46),
]
VLM_SIG = [  # type, err%, correct%, p, err n, correct n
    ("옷 종류를 판단할 특징이 보이지 않음", 38, 13, "< 0.0001", "30/78", "20/156"),
    ("원단·부분 확대 컷", 14, 2, "0.0005", "11/78", "3/156"),
    ("아주 작은 부분만 보임", 13, 1, "0.0004", "10/78", "2/156"),
    ("방향을 알 수 없음", 10, 1, "0.0028", "8/78", "2/156"),
    ("복잡한 배경", 10, 1, "0.0028", "8/78", "2/156"),
    ("강한 무늬·질감", 49, 32, "0.015", "38/78", "50/156"),
    ("옷·배경 경계 불분명 (보류)", 23, 13, "0.059", "", ""),
    ("여러 옷이 함께 보임 (차이 없음)", 31, 36, "n.s.", "", ""),
    ("뒷모습 (차이 없음)", 12, 15, "n.s.", "", ""),
    ("어두운 의류 (기각)", 42, 45, "n.s.", "", ""),
]
VLM_SPLIT = [("VLM이 정답으로 판단 → 모델 개선 여지 (06)", 46), ("VLM도 모델과 같은 클래스 → 이미지 자체가 애매 (08 검수)", 25),
             ("둘 다 아님 → 개별 사례 (08 검수)", 7)]
PAD_ERR = [("흰색 패딩", 1616, 67, 4.1), ("배경색 패딩", 106, 11, 10.4)]

# ---------------------------------------------------------------- 06 개선 실험
IMPROVE = [  # key, label, hypothesis, f1, diff, ci, verdict, target metric, acc_gap, loss_gap, errors
    ("resample_hard_subs", "10-1 헷갈리는 하위분류 재표집", "비슷한 하위분류를 충분히 학습하지 못함", 0.9428, -0.0117,
     "−0.0198 ~ −0.0035", "확실한 하락", "통바지 Recall 0.821 → 0.768", 0.056, 0.086, 98),
    ("random_erasing", "10-2 Random Erasing", "무늬에 끌려 형태를 덜 봄", 0.9462, -0.0083,
     "−0.0164 ~ +0.0003", "가능성 있는 하락", "jacket → top 12 → 15", 0.048, 0.071, 92),
    ("superpixel_mean", "10-3 무늬 제거 (슈퍼픽셀)", "무늬에 끌려 형태를 덜 봄", 0.9409, -0.0136,
     "−0.0233 ~ −0.0036", "확실한 하락", "jacket → top 12 → 26", 0.048, 0.071, 101),
    ("aspect_crop", "10-4 약한 Crop 증강", "판단 특징이 가려진 크롭에 약함", 0.9435, -0.0109,
     "−0.0200 ~ −0.0024", "확실한 하락", "dress → top 6 → 9, dress → skirt 5 → 2", 0.038, 0.057, 97),
]
IMPROVE_PAIRS = {  # 혼동 쌍 장수: 기준 / 각 실험
    "pair": ["jacket → top", "top → jacket", "top → dress", "pants → skirt", "dress → top", "dress → skirt"],
    "기준 (0.9545)": [12, 17, 12, 13, 6, 5],
    "재표집": [20, None, 17, 18, None, None],
    "Random Erasing": [15, 16, 19, 15, None, None],
    "무늬 제거": [26, 13, 16, None, None, 1],
    "약한 Crop": [17, None, None, None, 9, 2],
}

# ---------------------------------------------------------------- 07 최종 모델·Test
SEEDS = [  # seed, A(LS0.2), B(TUNED), B-A
    (42, 0.9492, 0.9545, 0.0052), (7, 0.9432, 0.9434, 0.0002), (123, 0.9517, 0.9498, -0.0019)]
SEED_MEAN = {"A": (0.9480, 0.0044), "B": (0.9492, 0.0056)}
ENSEMBLE = [("Seed 42", 0.9545, 0.853, 0.156), ("Seed 7", 0.9434, 0.874, 0.146),
            ("Seed 123", 0.9498, 0.891, 0.158), ("앙상블 (3개)", 0.9485, 0.894, 0.156)]
VAL_VS_TEST = [("baseline (layer2~4 + fc)", 0.9409, 0.9340, 0.9342, 171),
               ("최종 모델 (TUNED, Seed 42)", 0.9545, 0.9435, 0.9438, 146)]
TEST_RECALL = {"baseline": [0.929, 0.926, 0.972, 0.950, 0.892], "final": [0.929, 0.934, 0.972, 0.975, 0.906]}
TEST_PAIRS_BASE = {("dress", "jacket"): 6, ("dress", "pants"): 1, ("dress", "skirt"): 15, ("dress", "top"): 16,
                   ("jacket", "dress"): 5, ("jacket", "skirt"): 7, ("jacket", "top"): 25,
                   ("pants", "skirt"): 14,
                   ("skirt", "dress"): 9, ("skirt", "pants"): 14, ("skirt", "top"): 5,
                   ("top", "dress"): 15, ("top", "jacket"): 28, ("top", "skirt"): 11}
TEST_PAIRS_FINAL = {("dress", "jacket"): 6, ("dress", "pants"): 1, ("dress", "skirt"): 10, ("dress", "top"): 21,
                    ("jacket", "dress"): 5, ("jacket", "skirt"): 5, ("jacket", "top"): 23,
                    ("pants", "skirt"): 14,
                    ("skirt", "dress"): 4, ("skirt", "jacket"): 2, ("skirt", "pants"): 3, ("skirt", "top"): 5,
                    ("top", "dress"): 10, ("top", "jacket"): 30, ("top", "skirt"): 7}
FINAL_MODEL = [
    ("백본", "ResNet18, ImageNet 사전학습"), ("학습 범위", "layer2 ~ 4 + fc"),
    ("분류기", "fc 1층 + Dropout 0.3"), ("손실", "CrossEntropy + Label Smoothing 0.2"),
    ("Optimizer", "AdamW (분류기 1e-3 / 백본 1e-4, wd 1e-4)"), ("Batch / Epoch", "32 / 최대 30, patience 8"),
    ("입력", "224×224 Letterbox(이미지별 배경색) + ImageNet 정규화"), ("Seed", "42 (단일 모델)"),
]

# ---------------------------------------------------------------- 08 서비스 정책
POLICY = {"temperature": 0.521, "t_auto": 0.96, "t_review": 0.70, "ood_threshold": 0.8440476655960083,
          "ood_keep_rate_val": 0.99}
CALIBRATION = [  # metric, before, after
    ("Macro F1", 0.9545, 0.9545), ("평균 확신도", 0.799, 0.952), ("실제 정답률", 0.955, 0.955),
    ("ECE", 0.1563, 0.0111), ("AUROC", 0.8528, 0.8580)]
RELIABILITY_AFTER = [  # bin, images, avg_conf, accuracy (Val, 보정 후)
    (0.3, 3, 0.348, 0.333), (0.4, 12, 0.473, 0.750), (0.5, 29, 0.545, 0.690), (0.6, 33, 0.651, 0.697),
    (0.7, 44, 0.750, 0.727), (0.8, 91, 0.863, 0.890), (0.9, 1510, 0.983, 0.979)]
TS_SEEDS = [  # setting, seed, ece_before, ece_after, T
    ("A. LS 0.2", 7, 0.1667, 0.0079, 0.517), ("A. LS 0.2", 42, 0.1647, 0.0133, 0.508), ("A. LS 0.2", 123, 0.1769, 0.0099, 0.486),
    ("B. + Dropout 0.3", 7, 0.1463, 0.0071, 0.543), ("B. + Dropout 0.3", 42, 0.1563, 0.0111, 0.521),
    ("B. + Dropout 0.3", 123, 0.1581, 0.0074, 0.518)]
REVIEW_THRESHOLDS = [  # thr, review_share, review_errors, recommend_share, rec_top2_acc, rec_top2_miss
    (0.4, 0.002, 2, 0.207, 0.969, 11), (0.5, 0.009, 5, 0.200, 0.971, 10), (0.6, 0.026, 14, 0.184, 0.972, 9),
    (0.7, 0.045, 24, 0.164, 0.982, 5), (0.8, 0.070, 36, 0.139, 0.983, 4)]
POLICY_RESULT = [  # policy, val images, val share, val top1, val top2, val err, test images, test share, test top1, test top2, test err
    ("자동 입력 (≥ 0.96)", 1362, 0.791, 0.990, 0.994, 13, 2036, 0.784, 0.991, 0.995, 19),
    ("추천 상위 2개 (0.70 ~ 0.96)", 283, 0.164, 0.855, 0.982, 41, 434, 0.167, 0.848, 0.970, 66),
    ("검수 (< 0.70)", 77, 0.045, 0.688, 0.922, 24, 127, 0.049, 0.520, 0.890, 61)]
SINGLE_VS_ENS = [  # metric, single, ensemble
    ("Temperature T", "0.521", "0.508"), ("Macro F1", "0.9545", "0.9485"), ("ECE", "0.011", "0.009"),
    ("AUROC", "0.858", "0.899"), ("자동 입력 기준 (정확도 99%)", "0.96", "0.97"),
    ("자동 처리율", "79.1%", "77.6%"), ("자동 입력 정확도", "99.05%", "99.18%"), ("CPU 예측 시간 (1장)", "7 ms", "23 ms")]
OOD_AUROC = [("FashionMNIST (신발·가방)", 0.892, 0.999), ("CIFAR-10 (사물·동물)", 0.962, 1.000)]
OOD_THRESH = [  # keep, thr, val FA, test FA, fmnist det, cifar det
    ("95%", 0.885, 5.1, 6.0, 99.8, 100.0), ("99% ✔", 0.844, 1.0, 1.0, 96.2, 98.8)]
OOD_NO_FILTER_AUTO = [("FashionMNIST (신발·가방)", 7.4), ("CIFAR-10 (사물·동물)", 1.2)]
