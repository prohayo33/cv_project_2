"""Fashion200K 의류 분류 프로젝트 공통 유틸리티"""
# 표준 라이브러리
import random
import time
from pathlib import Path

# 외부 라이브러리
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18
from tqdm.auto import tqdm



# =========================================================
# 상수
# =========================================================
DATA_ROOT = Path("fashion_dataset")
SPLITS = ["train", "val", "test"]

IMG_SIZE = 224
# torchvision ResNet18_Weights.IMAGENET1K_V1에 명시된 정규화 값
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SEED = 42
BATCH_SIZE = 32
NUM_WORKERS = 0   # Windows Jupyter에서 멀티 프로세스 로딩이 멈추는 문제로 0 사용 (6-3)

# =========================================================
# 1. 데이터 로드 (01_EDA에서 검증한 처리)
# =========================================================
def load_data(data_root=DATA_ROOT, check_files=False):
    """
    metadata.csv와 class_mapping.csv를 불러와 학습에 쓸 형태로 정리한다.

    반환값
    - meta: 이미지 1장당 1행 (full_path, aspect_ratio 추가, group_id 제외)
    - class_map: target_id ↔ category ↔ 한글명 대응표
    - class_names: target_id 순서의 클래스 이름 리스트
    """
    data_root = Path(data_root)

    meta = pd.read_csv(data_root / "metadata.csv", encoding="utf-8-sig")
    class_map = pd.read_csv(data_root / "class_mapping.csv", encoding="utf-8-sig")

    meta = meta.drop(columns=["group_id"])   # product_id와 1:1 대응
    meta["full_path"] = meta["image_path"].apply(lambda p: data_root / p)
    meta["aspect_ratio"] = meta["width"] / meta["height"]

    class_names = class_map.sort_values("target_id")["category"].tolist()

    if check_files:
        missing = (~meta["full_path"].apply(lambda p: p.exists())).sum()
        assert missing == 0, f"찾지 못한 이미지 {missing}장 → DATA_ROOT 경로 확인"

    return meta, class_map, class_names


# =========================================================
# 2. 전처리 (02 노트북 5장에서 설계)
# =========================================================
def to_rgb(img):
    """흑백·CMYK·PNG 등이 들어와도 3채널로 통일 (안전장치)"""
    return img.convert("RGB")


def pick_pad_color(img, tol=20, min_ratio=0.7):
    """
    좌우 테두리가 한 가지 색으로 고르면 그 색(배경색)을, 섞여 있으면 흰색을 반환 (5-1)
    - tol: 대표 색과 '비슷하다'고 볼 채널별 차이
    - min_ratio: 대표 색과 비슷한 픽셀이 이 비율 이상이면 '고른 배경'으로 판단
    """
    arr = np.array(img)
    sides = np.concatenate([arr[:, 0], arr[:, -1]])        # 좌우 테두리 픽셀
    color = np.median(sides, axis=0)                       # 대표 색 (중앙값)
    close = (np.abs(sides - color) <= tol).all(axis=1).mean()
    if close >= min_ratio:
        return tuple(int(c) for c in color)
    return (255, 255, 255)


def letterbox(img, size=IMG_SIZE):
    """종횡비 유지 Resize + 이미지별 배경색 패딩으로 size×size 만들기 (5-1)"""
    return ImageOps.pad(img, (size, size), method=Image.BICUBIC, color=pick_pad_color(img))


def get_train_augs():
    """Baseline 증강: 좌우 반전 (모든 실험 공통, 5-3). 실험별 추가 증강은 cfg의 pre_augs(letterbox 앞), post_augs(텐서)로 지정"""
    return [transforms.RandomHorizontalFlip(p=0.5)]


class SuperpixelMean:
    """
    무늬 제거 증강: 이미지를 비슷한 색의 작은 영역(슈퍼픽셀)으로 나누고 영역마다 평균 색으로 칠함 (06 노트북 10-3)
    - 무늬·질감은 사라지고 옷의 윤곽과 형태는 유지됨
    - p: 적용 확률 / n_segments: 영역 개수 범위 (작을수록 강하게 지워짐)
    - letterbox 앞(pre_augs)에 넣어 원본 이미지에 적용
    """
    def __init__(self, p=0.5, n_segments=(200, 400), compactness=10):
        self.p = p
        self.n_segments = n_segments
        self.compactness = compactness

    def __call__(self, img):
        from skimage.color import label2rgb
        from skimage.segmentation import slic

        if random.random() >= self.p:
            return img
        n = random.randint(*self.n_segments)

        small = img.copy()
        small.thumbnail((192, 192))                          # 긴 변 192로 축소 (계산량 감소)
        arr = np.array(small)
        segments = slic(arr, n_segments=n, compactness=self.compactness, start_label=0, max_num_iter=5)
        out = label2rgb(segments, arr, kind="avg", bg_label=-1)
        return Image.fromarray(out.astype(np.uint8)).resize(img.size, Image.BICUBIC)   # 원래 크기로 복원

    def __repr__(self):
        return f"SuperpixelMean(p={self.p}, n_segments={self.n_segments})"


class RandomAspectCrop:
    """
    약한 Crop 증강: 원본 비율을 유지한 채 가로·세로를 같은 비율로 조금만 잘라냄 (06 노트북 10-4)
    - 일부만 보이는 크롭 이미지를 학습 때 미리 경험하도록 함
    - p: 적용 확률 / scale: 남길 변의 비율 범위 (0.8이면 가로·세로 80%, 넓이 약 64%)
    - letterbox 앞(pre_augs)에 넣어 원본 이미지에 적용 → 잘라낸 뒤 letterbox로 224×224
    """
    def __init__(self, p=0.5, scale=(0.8, 1.0)):
        self.p = p
        self.scale = scale

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        s = random.uniform(*self.scale)
        w, h = img.size
        cw, ch = int(w * s), int(h * s)               # 같은 비율로 줄여 원본 종횡비 유지
        left = random.randint(0, w - cw)
        top = random.randint(0, h - ch)
        return img.crop((left, top, left + cw, top + ch))

    def __repr__(self):
        return f"RandomAspectCrop(p={self.p}, scale={self.scale})"


def build_transform(train: bool, pre_augs=None, post_augs=None):
    """
    전처리 파이프라인
    RGB 변환 → (Train만: pre_augs) → Letterbox → (Train만: 좌우 반전) → ToTensor → Normalize → (Train만: post_augs)
    - pre_augs: 이미지 전체의 평균으로 조정하는 색상 증강(대비·채도 등)이 패딩의 영향을 받지 않도록 letterbox 앞에 적용
    - post_augs: 텐서에 적용하는 증강 (예: Random Erasing)
    """
    steps = [to_rgb]
    if train and pre_augs:
        steps += pre_augs
    steps.append(letterbox)
    if train:
        steps += get_train_augs()
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    if train and post_augs:
        steps += post_augs
    return transforms.Compose(steps)


def to_display(x):
    """정규화된 텐서 (3,H,W) → 화면 표시용 이미지 (H,W,3), 정규화 되돌리기"""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()



# =========================================================
# 3. Dataset (02 노트북 6장)
# =========================================================

class FashionDataset(Dataset):
    """metadata 기반 Dataset: (전처리된 이미지 텐서, target_id) 반환"""

    def __init__(self, df, transform):
        self.paths = df["full_path"].tolist()
        self.labels = df["target_id"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as img:
            x = self.transform(img)
        y = self.labels[idx]
        return x, y



# =========================================================
# 4. 재현성 / DataLoader (02 노트북 6장)
# =========================================================
def set_seed(seed=SEED):
    """파이썬·NumPy·PyTorch의 무작위 시작점과 GPU 연산 방식을 고정"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True    # GPU 연산을 매번 같은 방식으로
    torch.backends.cudnn.benchmark = False       # 가장 빠른 연산 방식을 자동으로 고르지 않음


def make_loaders(meta, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, seed=SEED, pre_augs=None, post_augs=None):
    """
    분할별 Dataset과 DataLoader를 만들어 반환
    - Train: 증강 포함, 순서 섞음(Seed 고정)
    - Val/Test: 고정 전처리, 순서 고정
    """
    datasets = {}
    for split in SPLITS:
        is_train = split == "train"
        transform = build_transform(train=is_train, pre_augs=pre_augs, post_augs=post_augs)
        datasets[split] = FashionDataset(meta[meta["split"] == split], transform)

    g = torch.Generator()
    g.manual_seed(seed)

    loaders = {}
    for split, ds in datasets.items():
        shuffle = split == "train"
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=num_workers > 0,
            generator=g if shuffle else None,
        )
    return loaders

# =========================================================
# 5. 학습·평가 (03 노트북 7장)
# =========================================================
def set_train_mode(model):
    """model.train() 후, 학습하지 않는(고정된) 층의 BatchNorm만 평가 모드로 되돌림"""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not m.weight.requires_grad:
            m.eval()


def train_one_epoch(model, loader, optimizer, criterion, device):
    """Train 1 Epoch 학습, (평균 손실, 정확도) 반환"""
    set_train_mode(model)
    total_loss, correct, n = 0.0, 0, 0
    for images, labels in tqdm(loader, desc='train', leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        correct += (outputs.argmax(1) == labels).sum().item()
        n += len(labels)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, criterion, device, extra_criterion=None):
    """
    가중치 갱신 없이 평가, 손실·정확도·Macro F1·예측값 반환
    - extra_criterion: 다른 기준의 손실도 같이 계산하고 싶을 때 (예: Label Smoothing 손실)
    """
    model.eval()
    total_loss, total_extra, n = 0.0, 0.0, 0
    all_preds, all_labels = [], []
    for images, labels in tqdm(loader, desc="eval", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        total_loss += criterion(outputs, labels).item() * len(labels)
        if extra_criterion is not None:
            total_extra += extra_criterion(outputs, labels).item() * len(labels)
        n += len(labels)
        all_preds.append(outputs.argmax(1).cpu())
        all_labels.append(labels.cpu())

    preds = torch.cat(all_preds).numpy()
    labels = torch.cat(all_labels).numpy()
    result = {
        "loss": total_loss / n,
        "acc": (preds == labels).mean(),
        "macro_f1": f1_score(labels, preds, average="macro"),
        "preds": preds,
        "labels": labels,
    }
    if extra_criterion is not None:
        result["loss_extra"] = total_extra / n
    return result


# =========================================================
# 6. baseline 설정과 모델 생성 (03 노트북 7장 결과)
# =========================================================
NUM_CLASSES = 5

BASELINE = {
    "train_layers": ["layer2", "layer3", "layer4"],   # 학습할 백본 층 (+ fc)
    "batch_size": 32,
    "lr_head": 1e-3,              # 분류기 학습률
    "lr_backbone": 1e-4,          # 백본 학습률
    "weight_decay": 1e-4,
    "label_smoothing": 0.0,
    "head": "linear",             # "linear": fc 1층 / "mlp": fc 2층
    "dropout": 0.0,
    "pre_augs": None,             # letterbox 앞 증강 (예: 색상 증강)
    "post_augs": None,             # 텐서 증강 (예: Random Erasing)
    "epochs": 30,
}

# 04 노트북 8장 하이퍼파라미터 탐색 결과 (Val Macro F1 0.9545)
TUNED = {
    **BASELINE,
    "label_smoothing": 0.2,
    "head": "linear",
    "dropout": 0.3,
}
TUNED_CKPT = Path("checkpoints") / "tuning" / "ls0.2_drop0.3_best.pt"


def build_head(cfg, in_features=512):
    """분류기(fc) 생성: 1층 또는 2층, Dropout 선택"""
    if cfg["head"] == "linear":
        if cfg["dropout"] > 0:
            return nn.Sequential(nn.Dropout(cfg["dropout"]), nn.Linear(in_features, NUM_CLASSES))
        return nn.Linear(in_features, NUM_CLASSES)
    if cfg["head"] == "mlp":
        return nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(256, NUM_CLASSES),
        )
    raise ValueError(f"알 수 없는 head: {cfg['head']}")


def build_model(cfg, device):
    """ImageNet 가중치에서 시작해 cfg의 학습 범위·분류기·학습률로 (모델, Optimizer) 생성"""
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = build_head(cfg, model.fc.in_features)

    # 전체 고정 후, 지정한 층만 학습
    for p in model.parameters():
        p.requires_grad = False

    backbone_params = []
    for layer_name in cfg["train_layers"]:
        for p in getattr(model, layer_name).parameters():
            p.requires_grad = True
            backbone_params.append(p)

    for p in model.fc.parameters():
        p.requires_grad = True

    param_groups = [
        {"params": backbone_params, "lr": cfg["lr_backbone"]},
        {"params": model.fc.parameters(), "lr": cfg["lr_head"]},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg["weight_decay"])
    return model.to(device), optimizer


def count_params(model):
    """(전체 파라미터 수, 학습 가능 파라미터 수)"""
    total, trainable = 0, 0
    for p in model.parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    return total, trainable


# =========================================================
# 7. 실험 실행 (Seed 고정 → DataLoader 새로 생성 → 모델 생성 순서 유지)
# =========================================================
def measure_epoch_time(cfg, meta, device, n_epochs=3):
    """학습 전에 n_epochs만 실행해 1 Epoch 평균 시간(학습 + 검증)과 GPU 메모리 측정"""
    set_seed()
    loaders = make_loaders(meta, batch_size=cfg["batch_size"], pre_augs=cfg["pre_augs"], post_augs=cfg.get("post_augs"))
    model, optimizer = build_model(cfg, device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"]) # 학습용
    eval_criterion = nn.CrossEntropyLoss()   # 평가용
    torch.cuda.reset_peak_memory_stats()

    secs = []
    for i in range(n_epochs):
        start = time.perf_counter()
        train_one_epoch(model, loaders["train"], optimizer, criterion, device)
        evaluate(model, loaders["val"], eval_criterion, device)
        secs.append(time.perf_counter() - start)
        print(f"    측정 {i + 1}/{n_epochs} Epoch: {secs[-1]:.1f}초")

    gpu_gb = torch.cuda.max_memory_allocated() / 1024**3
    del model, optimizer
    torch.cuda.empty_cache()
    return {"avg_epoch_sec": round(sum(secs) / len(secs), 1), "gpu_mem_gb": round(gpu_gb, 2)}


def estimate_time(avg_epoch_sec, epochs, n_runs=1, buffer=0.1):
    """예상 시간 = 평균 × Epoch 수 × 실험 수 × (1 + 여유). Early Stopping이면 최대 Epoch로 계산"""
    base_sec = avg_epoch_sec * epochs * n_runs
    total_sec = base_sec * (1 + buffer)
    print(f"[예상 시간] {avg_epoch_sec:.1f}초 × {epochs} Epoch × {n_runs}회 = {base_sec / 60:.1f}분"
          f" → 여유 {buffer:.0%} 포함 약 {total_sec / 60:.0f}분")


def run_experiment(name, cfg, meta, result_dir, ckpt_dir, device, patience=None, seed=SEED):
    """
    cfg 설정으로 학습하고 학습 기록·요약·최고 모델 저장
    - patience가 숫자면 Val Macro F1이 그만큼 연속 개선되지 않을 때 중단 (None이면 끝까지)
    - seed: 기본은 SEED(42). 같은 설정을 다른 Seed로 반복할 때만 바꿈 (07 노트북 11-1)
    """
    set_seed(seed)
    loaders = make_loaders(meta, batch_size=cfg["batch_size"], pre_augs=cfg["pre_augs"],
                           post_augs=cfg.get("post_augs"), seed=seed)
    model, optimizer = build_model(cfg, device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"]) # 학습용
    eval_criterion = nn.CrossEntropyLoss() # 평가용 (항상 일반 손실)
    total_params, trainable_params = count_params(model)
    torch.cuda.reset_peak_memory_stats()

    history = []
    best_f1, best_epoch, no_improve = -1, -1, 0
    start_all = time.perf_counter()

    for epoch in range(1, cfg["epochs"] + 1):
        start = time.perf_counter()
        train_loss, train_acc = train_one_epoch(model, loaders["train"], optimizer, criterion, device)
        val = evaluate(model, loaders["val"], eval_criterion, device, extra_criterion=criterion)
        epoch_sec = time.perf_counter() - start

        history.append({
            "epoch": epoch,
            "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val["loss"],  # 일반 CE (모델끼리 비교용)
            "val_loss_train_crit": val["loss_extra"],    # ← 학습 손실 기준 (모델 안 비교용)
            "val_acc": val["acc"], "val_macro_f1": val["macro_f1"],
            "epoch_sec": epoch_sec,
        })

        mark = ""
        if val["macro_f1"] > best_f1:
            best_f1, best_epoch, no_improve = val["macro_f1"], epoch, 0
            torch.save(model.state_dict(), ckpt_dir / f"{name}_best.pt")
            mark = " ← best"
        else:
            no_improve += 1

        print(f"    [{name}] Epoch {epoch:2d}/{cfg['epochs']} | train loss {train_loss:.3f} acc {train_acc:.3f}"
              f" | val loss {val['loss']:.3f} acc {val['acc']:.3f} F1 {val['macro_f1']:.3f}"
              f" | {epoch_sec:4.1f}s{mark}")

        if patience is not None and no_improve >= patience:
            print(f"    → Early Stopping: {patience} Epoch 연속 개선 없음")
            break

    total_min = (time.perf_counter() - start_all) / 60
    gpu_gb = torch.cuda.max_memory_allocated() / 1024**3

    pd.DataFrame(history).to_csv(result_dir / f"{name}_history.csv", index=False)

    summary = {
        "method": name,
        "seed": seed,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "gpu_mem_gb": round(gpu_gb, 2),
        "total_min": round(total_min, 1),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 4),
    }
    # 어떤 설정으로 학습했는지도 함께 기록 (pre_augs는 이름만)
    for key, value in cfg.items():
        summary[f"cfg_{key}"] = str(value) if key in ("pre_augs", "post_augs") else value
    pd.DataFrame([summary]).to_csv(result_dir / f"{name}_summary.csv", index=False)

    print(f"[완료] {name}: best Val Macro F1 {best_f1:.4f} (Epoch {best_epoch})"
          f" | 총 {total_min:.1f}분 | GPU 최대 {gpu_gb:.2f}GB\n")

    del model, optimizer
    torch.cuda.empty_cache()

# =========================================================
# 8. 결과 비교 (03 노트북 7-5)
# =========================================================
def build_comparison(methods, result_dir):
    """저장된 학습 기록과 요약으로 6가지 기준 종합 비교 표 생성"""
    rows = []
    for method in methods:
        h = pd.read_csv(result_dir / f"{method}_history.csv")
        s = pd.read_csv(result_dir / f"{method}_summary.csv").iloc[0]
        best_row = h.loc[h["val_macro_f1"].idxmax()]

        reached = h[h["val_macro_f1"] >= 0.90]
        reach_090 = int(reached["epoch"].iloc[0]) if len(reached) > 0 else None

        # 과적합 판단용 Val 손실: 학습 손실과 같은 기준 (없으면 일반 Val 손실, Label Smoothing 0이면 둘이 같음)
        if "val_loss_train_crit" in h.columns:
            val_same = h["val_loss_train_crit"]
        else:
            val_same = h["val_loss"]

        min_val_loss = val_same.min()
        min_loss_epoch = int(h.loc[val_same.idxmin(), "epoch"])

        rows.append({
            "method": method,
            # 1) 모델 크기
            "total_params": int(s["total_params"]),
            "trainable_params": int(s["trainable_params"]),
            "trainable_ratio": round(s["trainable_params"] / s["total_params"], 4),
            # 2) 학습 시간
            "avg_epoch_sec": round(h["epoch_sec"].mean(), 1),
            "total_min": s["total_min"],
            "gpu_mem_gb": s["gpu_mem_gb"],
            # 3) 수렴 속도
            "epoch1_f1": round(h["val_macro_f1"].iloc[0], 3),
            "reach_0.90": reach_090,
            "best_epoch": int(best_row["epoch"]),
            "last_epoch": int(h["epoch"].max()),          # Early Stopping 시 멈춘 Epoch
            # 4) 과적합
            "train_val_gap": round(best_row["train_acc"] - best_row["val_acc"], 3),
            "min_val_loss_epoch": min_loss_epoch,
            "val_loss_rise": round(val_same.iloc[-1] - min_val_loss, 3),
            # 5) 분류 성능
            "val_macro_f1": round(best_row["val_macro_f1"], 4),
            "val_acc": round(best_row["val_acc"], 4),
        })
    return pd.DataFrame(rows).set_index("method")

# =========================================================
# 9. 평가·비교 (04 노트북 8장, 05 노트북 9장)
# =========================================================
@torch.no_grad()
def predict_probs(cfg, weights_path, loader, device):
    """저장된 모델로 이미지마다 클래스별 확률을 구함 → (이미지 수, 클래스 수)"""
    model, _ = build_model(cfg, device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    all_probs = []
    for images, _ in loader:
        all_probs.append(torch.softmax(model(images.to(device)), dim=1).cpu())
    del model
    torch.cuda.empty_cache()
    return torch.cat(all_probs).numpy()


def compare_models(labels, preds_a, preds_b, n_boot=1000, seed=SEED):
    """
    같은 Val에서 모델 A와 B의 Macro F1 차이(B − A)를 짝지은 Bootstrap으로 확인
    - 매번 같은 번호로 뽑아 두 모델의 F1을 동시에 계산하여 차이를 모음
    - 차이의 95% 구간이 0을 포함하지 않으면 의미 있는 차이
    """
    rng = np.random.default_rng(seed)
    n = len(labels)
    diffs = []
    for _ in range(n_boot):
        picked = rng.integers(0, n, size=n)
        f1_a = f1_score(labels[picked], preds_a[picked], average="macro")
        f1_b = f1_score(labels[picked], preds_b[picked], average="macro")
        diffs.append(f1_b - f1_a)
    diffs = np.array(diffs)
    low, high = np.percentile(diffs, [2.5, 97.5])
    diff = f1_score(labels, preds_b, average="macro") - f1_score(labels, preds_a, average="macro")
    return {
        "diff": round(diff, 4),
        "ci_low": round(low, 4),
        "ci_high": round(high, 4),
        "diff_std": round(diffs.std(), 4),
        "meaningful": bool(low > 0 or high < 0),
    }


def judge(result):
    """04 노트북 8-0-3 기준으로 차이를 세 단계로 판단"""
    diff = result["diff"]
    if result["meaningful"]:
        return "확실한 향상" if diff > 0 else "확실한 하락"
    if diff >= 0.005:
        return "가능성 있는 향상"
    if diff <= -0.005:
        return "가능성 있는 하락"
    return "차이 없음"


def target_metrics(split_df, preds, class_names, subcategories=None, pairs=None):
    """
    개선 실험의 겨냥 지표 계산 (05 노트북 9-6)
    - split_df: 평가 분할의 metadata (DataLoader와 같은 순서), preds: 예측 클래스 번호
    - subcategories: Recall을 볼 하위분류 목록 / pairs: 장수를 볼 혼동 쌍 [("pants", "skirt"), ...]
    """
    labels = split_df["target_id"].values
    correct = preds == labels
    result = {}

    for sub in subcategories or []:
        mask = (split_df["subcategory"] == sub).values
        result[f"recall_{sub}"] = round(correct[mask].mean(), 3)

    cm = confusion_matrix(labels, preds, labels=range(len(class_names)))
    for true_name, pred_name in pairs or []:
        i, j = class_names.index(true_name), class_names.index(pred_name)
        result[f"{true_name}→{pred_name}"] = int(cm[i, j])

    result["total_errors"] = int((~correct).sum())
    return result


def ls_loss_floor(label_smoothing, n_classes=5):
    """Label Smoothing 손실의 이론적 최소값 (정답 목표 확률을 그대로 예측할 때의 손실)"""
    if label_smoothing == 0:
        return 0.0
    p_correct = 1 - label_smoothing + label_smoothing / n_classes
    p_other = label_smoothing / n_classes
    return -(p_correct * np.log(p_correct) + (n_classes - 1) * p_other * np.log(p_other))


def overfit_summary(history):
    """모델 안에서 같은 기준의 Train·Val 손실로 과적합 수치 계산 (04 노트북 8-4)"""
    val_same = history["val_loss_train_crit"] if "val_loss_train_crit" in history.columns else history["val_loss"]
    best_idx = history["val_macro_f1"].idxmax()
    min_idx = val_same.idxmin()
    return {
        "val_macro_f1": round(history.loc[best_idx, "val_macro_f1"], 4),
        "best_epoch": int(history.loc[best_idx, "epoch"]),
        "loss_gap_at_best": round(val_same[best_idx] - history.loc[best_idx, "train_loss"], 3),
        "val_loss_rise": round(val_same.iloc[-1] - val_same[min_idx], 3),
        "last_epoch": int(history["epoch"].max()),
        "acc_gap_at_best": round(history.loc[best_idx, "train_acc"] - history.loc[best_idx, "val_acc"], 3),
    }


# =========================================================
# 10. Grad-CAM (05 노트북 9-2, 9-3)
# =========================================================
def gradcam_batch(model, images, target_ids):
    """배치 이미지의 Grad-CAM (224 × 224, 이미지마다 합이 1이 되도록 정규화)"""
    feats, grads = {}, {}
    h1 = model.layer4.register_forward_hook(lambda m, i, o: feats.update(a=o))
    h2 = model.layer4.register_full_backward_hook(lambda m, gi, go: grads.update(a=go[0]))

    model.zero_grad()
    scores = model(images)
    scores.gather(1, target_ids.view(-1, 1)).sum().backward()
    h1.remove()
    h2.remove()

    weights = grads["a"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * feats["a"]).sum(dim=1))
    cam = F.interpolate(cam.unsqueeze(1), size=(224, 224), mode="bilinear", align_corners=False).squeeze(1)
    cam = cam / (cam.sum(dim=(1, 2), keepdim=True) + 1e-8)
    return cam.detach().cpu().numpy()


def padding_mask(aspect_ratio, size=224):
    """letterbox에서 패딩이 들어간 위치 (True = 패딩), ImageOps.pad처럼 가운데 정렬"""
    mask = np.ones((size, size), dtype=bool)
    if aspect_ratio < 1:
        w = round(size * aspect_ratio)
        left = (size - w) // 2
        mask[:, left:left + w] = False
    else:
        h = round(size / aspect_ratio)
        top = (size - h) // 2
        mask[top:top + h, :] = False
    return mask