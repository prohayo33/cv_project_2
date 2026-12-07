"""02 노트북에서 확정한 전처리 (Letterbox + 이미지별 배경색 패딩) — 학습 때와 같은 규칙."""
import numpy as np
from PIL import Image, ImageOps

IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def border_uniformity(img: Image.Image):
    """좌우 테두리 대표색(중앙값)과, 그 색과 비슷한(채널 차 ≤ 20) 픽셀 비율"""
    arr = np.asarray(img.convert("RGB")).astype(np.int16)
    sides = np.concatenate([arr[:, 0], arr[:, -1]])
    color = np.median(sides, axis=0)
    close = (np.abs(sides - color) <= 20).all(axis=1).mean()
    return tuple(int(c) for c in color), float(close)


def pick_pad_color(img: Image.Image):
    """좌우 테두리가 한 가지 색으로 고르면(70% 이상) 그 색, 섞여 있으면 흰색"""
    color, close = border_uniformity(img)
    return color if close >= 0.7 else (255, 255, 255)


def letterbox(img: Image.Image, size: int = IMG_SIZE) -> Image.Image:
    img = img.convert("RGB")
    return ImageOps.pad(img, (size, size), method=Image.BICUBIC, color=pick_pad_color(img))


def white_pad(img: Image.Image, size: int = IMG_SIZE) -> Image.Image:
    return ImageOps.pad(img.convert("RGB"), (size, size), method=Image.BICUBIC, color=(255, 255, 255))


def stretch(img: Image.Image, size: int = IMG_SIZE) -> Image.Image:
    return img.convert("RGB").resize((size, size), Image.BICUBIC)


def to_input_array(img: Image.Image) -> np.ndarray:
    """letterbox → 0~1 → ImageNet 정규화, (3, 224, 224) float32"""
    arr = np.asarray(letterbox(img), dtype=np.float32) / 255.0
    arr = (arr - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
    return arr.transpose(2, 0, 1).copy()
