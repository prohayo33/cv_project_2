"""POC 상품 저장소: poc_data/products.json + poc_data/images/ (로컬 파일, 새로고침해도 유지)"""
from __future__ import annotations

import base64
import io
import json
import random
from datetime import datetime
from pathlib import Path

from PIL import Image

from core.preprocess import letterbox

DATA_DIR = Path(__file__).resolve().parents[1] / "poc_data"
IMG_DIR = DATA_DIR / "images"
DB = DATA_DIR / "products.json"

# 모델이 분류하는 5개 + 판매자가 직접 고를 수 있는 기타 카테고리
CATEGORIES = {
    "dress": "패션의류 > 여성의류 > 원피스",
    "jacket": "패션의류 > 여성의류 > 아우터 > 재킷",
    "pants": "패션의류 > 여성의류 > 바지",
    "skirt": "패션의류 > 여성의류 > 스커트",
    "top": "패션의류 > 여성의류 > 상의",
    "shoes": "패션잡화 > 신발",
    "bag": "패션잡화 > 가방",
    "etc": "패션잡화 > 기타 잡화",
}
SHORT = {"dress": "원피스", "jacket": "재킷", "pants": "바지", "skirt": "스커트", "top": "상의",
         "shoes": "신발", "bag": "가방", "etc": "기타 잡화"}


def cat_label(key: str | None, full=True) -> str:
    if not key:
        return "-"
    return CATEGORIES.get(key, key) if full else SHORT.get(key, key)


def load() -> list[dict]:
    if DB.exists():
        try:
            return json.loads(DB.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
    return []


def save(products: list[dict]):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = DB.with_suffix(".tmp")
    tmp.write_text(json.dumps(products, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(DB)


def thumb_uri(img: Image.Image, size=72) -> str:
    t = letterbox(img, size)
    buf = io.BytesIO()
    t.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def new_id(products) -> str:
    used = {p["id"] for p in products}
    while True:
        pid = str(4382000000 + random.randint(0, 999999))
        if pid not in used:
            return pid


def add_product(img: Image.Image, name: str, price: int, stock: int, desc: str, pred, category: str,
                source: str, true_label: str | None = None) -> dict:
    products = load()
    pid = new_id(products)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(IMG_DIR / f"{pid}.jpg", quality=90)
    needs_review = pred.decision in ("review", "ood")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    p = {
        "id": pid, "name": name, "price": int(price), "stock": int(stock), "desc": desc,
        "created": now, "thumb": thumb_uri(img),
        "ai": {"decision": pred.decision, "probs": [round(float(x), 5) for x in pred.probs],
               "probs_raw": [round(float(x), 5) for x in pred.probs_raw],
               "sim": None if pred.similarity is None else round(float(pred.similarity), 4),
               "conf": round(pred.conf, 5), "top1": _cls(pred.top[0]), "top2": _cls(pred.top[1]),
               "mode": pred.mode, "reason": pred.reason},
        "category": category, "source": source,
        "review": "검수 대기" if needs_review else "-",
        "status": "판매 대기" if needs_review else "판매중",
        "true_label": true_label,
        "history": [f"{now} 등록 · AI {pred.decision} · 카테고리 {cat_label(category, False)} ({source})"],
    }
    products.insert(0, p)
    save(products)
    return p


def update(pid: str, **changes):
    products = load()
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    for p in products:
        if p["id"] == pid:
            note = changes.pop("note", None)
            p.update(changes)
            if note:
                p["history"].append(f"{now} {note}")
    save(products)


def delete(ids: list[str]):
    products = [p for p in load() if p["id"] not in ids]
    for i in ids:
        (IMG_DIR / f"{i}.jpg").unlink(missing_ok=True)
    save(products)


def image_path(pid: str) -> Path:
    return IMG_DIR / f"{pid}.jpg"


def _cls(i: int) -> str:
    from core.results import CLASSES
    return CLASSES[i]
