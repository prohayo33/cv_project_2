"""
POC 추론: 08 노트북의 서비스 정책을 그대로 구현
  1) 이상 탐지: 512차원 특징의 가장 비슷한 Train 이미지 코사인 유사도 < ood_threshold → 의류 아님 → 검수
  2) Temperature Scaling: softmax(log p / T)
  3) 보정된 확신도 ≥ t_auto → 자동 입력 / ≥ t_review → 추천(상위 2개) / 그 외 → 검수

프로젝트 폴더(노트북을 실행한 폴더, 예: C:\\cv_project)에 아래 파일이 있으면 실제 모델로 동작:
  checkpoints/tuning/ls0.2_drop0.3_best.pt   (최종 모델 fu.TUNED, Seed 42)
  results/service/policy.json                (08에서 저장한 정책, 없으면 기본값 사용)
  results/service/train_feats.npy            (08에서 저장한 Train 특징, 없으면 이상 탐지 생략)
없으면 '데모 모드'(모델 없이 시뮬레이션)로 동작.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from core.preprocess import to_input_array
from core.results import CLASSES, POLICY

APP_DIR = Path(__file__).resolve().parents[1]
CKPT_CANDIDATES = ["checkpoints/tuning/ls0.2_drop0.3_best.pt", "checkpoints/final/B_tuned_seed42_best.pt"]
POLICY_FILE = "results/service/policy.json"
FEATS_FILE = "results/service/train_feats.npy"

DECISION_LABEL = {"auto": "자동 입력", "recommend": "추천", "review": "검수 요청", "ood": "의류 아님"}


def project_dirs() -> list[Path]:
    """프로젝트 폴더 후보: 화면에서 지정한 경로 → 환경변수 CV_PROJECT_DIR → 앱 폴더 → 앱 상위 폴더"""
    cands = []
    user = st.session_state.get("project_dir") if hasattr(st, "session_state") else None
    for p in [user, os.environ.get("CV_PROJECT_DIR"), APP_DIR, APP_DIR.parent]:
        if p:
            p = Path(p).expanduser()
            if p not in cands:
                cands.append(p)
    return cands


def find_project_file(rel: str) -> Path | None:
    for d in project_dirs():
        f = d / rel
        if f.exists():
            return f
    return None


@dataclass
class Prediction:
    probs_raw: np.ndarray            # 보정 전 확률 (5,)
    probs: np.ndarray                # 보정 후 확률 (5,)
    similarity: float | None         # 가장 비슷한 Train 이미지와의 코사인 유사도
    decision: str                    # auto / recommend / review / ood
    mode: str                        # model / demo
    policy: dict = field(default_factory=dict)

    @property
    def top(self) -> list[int]:
        return list(np.argsort(-self.probs))

    @property
    def conf(self) -> float:
        return float(self.probs.max())

    @property
    def reason(self) -> str:
        P = self.policy
        if self.decision == "ood":
            return f"학습한 의류와의 유사도 {self.similarity:.3f} < 기준 {P['ood_threshold']:.3f}"
        if self.decision == "auto":
            return f"보정 확신도 {self.conf:.1%} ≥ {P['t_auto']:.0%}"
        if self.decision == "recommend":
            return f"보정 확신도 {self.conf:.1%} ({P['t_review']:.0%} ~ {P['t_auto']:.0%})"
        return f"보정 확신도 {self.conf:.1%} < {P['t_review']:.0%}"


def apply_temperature(probs: np.ndarray, T: float) -> np.ndarray:
    lg = np.log(np.clip(probs, 1e-12, 1.0)) / T
    lg = lg - lg.max(axis=-1, keepdims=True)
    e = np.exp(lg)
    return e / e.sum(axis=-1, keepdims=True)


def decide(probs_cal: np.ndarray, sim: float | None, P: dict) -> str:
    if sim is not None and sim < P["ood_threshold"]:
        return "ood"
    conf = float(probs_cal.max())
    if conf >= P["t_auto"]:
        return "auto"
    if conf >= P["t_review"]:
        return "recommend"
    return "review"


class Classifier:
    def __init__(self, ckpt: Path | None, policy_file: Path | None, feats_file: Path | None):
        self.messages: list[str] = []
        self.policy = dict(POLICY)
        if policy_file is not None:
            try:
                self.policy.update(json.loads(policy_file.read_text(encoding="utf-8")))
                self.messages.append(f"정책: {policy_file}")
            except Exception as e:  # noqa: BLE001
                self.messages.append(f"policy.json 읽기 실패 → 기본값 사용 ({e})")
        else:
            self.messages.append("policy.json 없음 → 08 노트북 결과값(기본값) 사용")
        self.mode = "demo"
        self.model = self.head = self.train_feats = None
        self.ckpt = ckpt
        if ckpt is None:
            self.messages.append("체크포인트 없음 → 데모 모드")
            return
        try:
            import torch  # noqa: F401
            import torchvision  # noqa: F401
        except ImportError:
            self.messages.append("torch / torchvision 미설치 → 데모 모드 (pip install torch torchvision)")
            return
        try:
            self._load(ckpt)
            self.mode = "model"
            self.messages.append(f"모델: {ckpt}")
        except Exception as e:  # noqa: BLE001
            self.messages.append(f"모델 로드 실패 → 데모 모드 ({type(e).__name__}: {e})")
            return
        if feats_file is not None:
            f = np.load(feats_file).astype(np.float32)
            self.train_feats = f / np.linalg.norm(f, axis=1, keepdims=True)
            self.messages.append(f"이상 탐지 특징: {feats_file} ({len(f):,}장)")
        else:
            self.messages.append("train_feats.npy 없음 → 이상 탐지(의류 아님) 생략")

    # -------------------------------------------------------------- 실제 모델
    def _load(self, ckpt: Path):
        import torch
        import torch.nn as nn
        from torchvision.models import resnet18

        state = torch.load(ckpt, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        state = {k.removeprefix("module."): v for k, v in state.items()}
        model = resnet18(weights=None)
        n = len(CLASSES)
        if "fc.1.weight" in state:                     # fc 1층 + Dropout (fu.TUNED)
            model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, n))
        elif "fc.3.weight" in state:                   # fc 2층
            model.fc = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.0), nn.Linear(256, n))
        else:                                          # fc 1층
            model.fc = nn.Linear(512, n)
        model.load_state_dict(state)
        self.head = model.fc.eval()
        model.fc = nn.Identity()                       # 512개 특징만 출력
        self.model = model.eval()
        self.torch = torch

    def _forward(self, img: Image.Image):
        torch = self.torch
        x = torch.from_numpy(to_input_array(img)).unsqueeze(0)
        with torch.no_grad():
            f = self.model(x)
            probs = torch.softmax(self.head(f), dim=1)[0].numpy()
            f = torch.nn.functional.normalize(f, dim=1)[0].numpy()
        sim = float((self.train_feats @ f).max()) if self.train_feats is not None else None
        return probs, sim

    # -------------------------------------------------------------- 데모 (모델 없음)
    @staticmethod
    def _demo(img: Image.Image, scenario: str):
        """모델 없이 화면 흐름을 확인하기 위한 시뮬레이션 (실제 예측 아님)"""
        h = int(hashlib.md5(img.tobytes()[:200000]).hexdigest(), 16)
        rng = np.random.default_rng(h % (2 ** 32))
        ar = img.width / img.height
        prior = np.array([0.44, 0.69, 0.41, 0.64, 0.71])          # 01 노트북의 클래스별 종횡비 중앙값
        score = -np.abs(prior - ar) * 6 + rng.normal(0, 0.8, 5)
        order = np.argsort(-score)
        # 보정 후 확신도를 08 정책 구간에 맞춰 만든 뒤, 보정 전 확률로 되돌림
        target_conf = {"auto": rng.uniform(0.965, 0.995), "recommend": rng.uniform(0.72, 0.95),
                       "review": rng.uniform(0.40, 0.68), "ood": rng.uniform(0.5, 0.99)}
        if scenario == "무작위":   # 08 Test 비율(자동 78% / 추천 17% / 검수 5%)과 비슷하게
            scenario = rng.choice(["auto", "recommend", "review"], p=[0.78, 0.17, 0.05])
        c = target_conf[scenario]
        cal = np.zeros(5)
        rest = rng.dirichlet(np.ones(4) * 1.5) * (1 - c)
        while rest.max() >= c:                                    # 1순위가 바뀌지 않도록
            rest = rng.dirichlet(np.ones(4) * 3) * (1 - c)
        cal[order[0]] = c
        cal[order[1:]] = np.sort(rest)[::-1]
        raw = cal ** POLICY["temperature"]
        raw = raw / raw.sum()
        sim = rng.uniform(0.70, 0.83) if scenario == "ood" else rng.uniform(0.88, 0.99)
        return raw, sim

    # -------------------------------------------------------------- 공통
    def predict(self, img: Image.Image, scenario: str = "무작위") -> Prediction:
        img = img.convert("RGB")
        if self.mode == "model":
            raw, sim = self._forward(img)
        else:
            raw, sim = self._demo(img, scenario)
        cal = apply_temperature(raw, self.policy["temperature"])
        return Prediction(raw, cal, sim, decide(cal, sim, self.policy), self.mode, self.policy)


@st.cache_resource(show_spinner="AI 분류 모델 불러오는 중...")
def _cached(ckpt: str | None, policy: str | None, feats: str | None) -> Classifier:
    return Classifier(Path(ckpt) if ckpt else None, Path(policy) if policy else None, Path(feats) if feats else None)


def get_classifier() -> Classifier:
    ckpt = None
    for rel in CKPT_CANDIDATES:
        ckpt = find_project_file(rel)
        if ckpt:
            break
    pol, feats = find_project_file(POLICY_FILE), find_project_file(FEATS_FILE)
    return _cached(str(ckpt) if ckpt else None, str(pol) if pol else None, str(feats) if feats else None)
