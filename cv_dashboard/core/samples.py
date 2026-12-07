"""
POC 샘플 이미지: 직접 업로드하지 않고 프로젝트 데이터에서 골라 등록 테스트
  - Test 이미지                (fashion_dataset, 학습·선택에 쓰지 않은 데이터)
  - 모델이 틀린 Val 이미지      (results/error_analysis/val_errors.csv)
  - VLM도 애매해한 이미지       (vlm_results.csv: 모델과 VLM이 같은 오답)
  - 의류 아님: FashionMNIST 신발·가방 / CIFAR-10 (08에서 받은 ood_data) / ood_samples 폴더
"""
from __future__ import annotations

import gzip
import io
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from core.poc_infer import find_project_file, project_dirs

FMNIST_NAMES = {5: "샌들", 7: "운동화", 8: "가방", 9: "앵클부츠"}
CIFAR_NAMES = ["비행기", "자동차", "새", "고양이", "사슴", "개", "개구리", "말", "배", "트럭"]
OOD_LABEL = {5: "shoes", 7: "shoes", 8: "bag", 9: "shoes"}

SETS = {
    "test": ("Test 이미지", "학습·모델 선택에 쓰지 않은 상품 사진"),
    "errors": ("모델이 틀린 이미지", "05 오류 분석의 Val 오분류 78장"),
    "ambiguous": ("VLM도 애매한 이미지", "모델과 VLM이 같은 오답 → 검수 흐름 확인용"),
    "fmnist": ("의류 아님: 신발·가방", "FashionMNIST (08 이상 탐지 시험용)"),
    "cifar": ("의류 아님: 사물·동물", "CIFAR-10 (08 이상 탐지 시험용)"),
    "folder": ("의류 아님: 직접 준비", "프로젝트의 ood_samples 폴더"),
}


def _idx(path: Path) -> np.ndarray:
    raw = gzip.open(path).read() if path.suffix == ".gz" else path.read_bytes()
    ndim = raw[3]
    dims = [int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def _find(*rels) -> Path | None:
    for r in rels:
        f = find_project_file(r)
        if f:
            return f
    return None


@st.cache_data(show_spinner=False)
def _fmnist(img_path: str, lbl_path: str):
    x, y = _idx(Path(img_path)), _idx(Path(lbl_path))
    keep = np.isin(y, list(FMNIST_NAMES))
    return x[keep], y[keep]


@st.cache_data(show_spinner=False)
def _cifar(path: str):
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return x, np.array(d[b"labels"])


def pool(kind: str) -> pd.DataFrame | None:
    return _pool(kind, "|".join(str(d) for d in project_dirs()))


@st.cache_data(show_spinner=False)
def _pool(kind: str, dirs_sig: str) -> pd.DataFrame | None:
    """샘플 목록: columns = key, caption, label(정답 카테고리 또는 None), src, ref"""
    meta_f = find_project_file("fashion_dataset/metadata.csv")
    if kind in ("test", "errors", "ambiguous"):
        if meta_f is None:
            return None
        meta = pd.read_csv(meta_f, encoding="utf-8-sig")
        root = meta_f.parent
        if kind == "test":
            m = meta[meta["split"] == "test"]
            cap = pd.Series("", index=m.index)
        elif kind == "errors":
            e = find_project_file("results/error_analysis/val_errors.csv")
            if e is None:
                return None
            err = pd.read_csv(e)
            m = meta.merge(err[["image_id", "pred_name", "confidence"]], on="image_id")
            cap = "예측 " + m["pred_name"] + " " + (m["confidence"] * 100).round().astype(int).astype(str) + "%"
        else:
            v = find_project_file("results/error_analysis/vlm/vlm_results.csv")
            if v is None:
                return None
            vd = pd.read_csv(v)
            vd = vd[(vd["category"] != vd["pred_name"]) & (vd["vlm_category"] == vd["pred_name"])]
            m = meta.merge(vd[["image_id", "pred_name", "short_reason"]], on="image_id")
            cap = "모델·VLM: " + m["pred_name"]
        return pd.DataFrame({"key": m["image_id"].values, "caption": cap.values, "label": m["category"].values,
                             "src": "file", "ref": [str(root / p) for p in m["image_path"]],
                             "sub": m["subcategory"].values})
    if kind == "fmnist":
        ip = _find("ood_data/FashionMNIST/raw/t10k-images-idx3-ubyte", "ood_data/FashionMNIST/raw/t10k-images-idx3-ubyte.gz")
        lp = _find("ood_data/FashionMNIST/raw/t10k-labels-idx1-ubyte", "ood_data/FashionMNIST/raw/t10k-labels-idx1-ubyte.gz")
        if not (ip and lp):
            return None
        x, y = _fmnist(str(ip), str(lp))
        return pd.DataFrame({"key": [f"fmnist_{i}" for i in range(len(y))], "caption": [FMNIST_NAMES[v] for v in y],
                             "label": [OOD_LABEL[v] for v in y], "src": "fmnist", "ref": [str(i) for i in range(len(y))],
                             "sub": [FMNIST_NAMES[v] for v in y], "_ip": str(ip), "_lp": str(lp)})
    if kind == "cifar":
        cp = _find("ood_data/cifar-10-batches-py/test_batch")
        if not cp:
            return None
        _, y = _cifar(str(cp))
        return pd.DataFrame({"key": [f"cifar_{i}" for i in range(len(y))], "caption": [CIFAR_NAMES[v] for v in y],
                             "label": "etc", "src": "cifar", "ref": [str(i) for i in range(len(y))],
                             "sub": [CIFAR_NAMES[v] for v in y], "_cp": str(cp)})
    if kind == "folder":
        d = find_project_file("ood_samples")
        if d is None or not d.is_dir():
            return None
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        if not files:
            return None
        return pd.DataFrame({"key": [f.name for f in files], "caption": [f.stem[:14] for f in files], "label": "etc",
                             "src": "file", "ref": [str(f) for f in files], "sub": [f.stem for f in files]})
    return None


def load_bytes(row) -> bytes:
    if row["src"] == "file":
        return Path(row["ref"]).read_bytes()
    i = int(row["ref"])
    if row["src"] == "fmnist":
        x, _ = _fmnist(row["_ip"], row["_lp"])
        img = Image.fromarray(x[i]).convert("RGB")
    else:
        x, _ = _cifar(row["_cp"])
        img = Image.fromarray(x[i])
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def available() -> dict:
    return {k: v for k, v in SETS.items() if pool(k) is not None}
