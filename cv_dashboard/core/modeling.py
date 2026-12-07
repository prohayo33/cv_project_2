"""모델링 대시보드: 개요 + 01 ~ 08 노트북 결과를 단계별로 시각화"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from core import results as R
from core.charts import (CLASS_COLOR, NEUTRAL, SERIES, STATUS, BLUE_SEQ, TEXT2, bar_marker, style)
from core.preprocess import border_uniformity, letterbox, stretch, white_pad

ASSETS = Path(__file__).resolve().parents[1] / "assets"
C = R.CLASSES
KO = R.CLASS_KO

STEPS = [
    ("0", "개요", "문제 정의 · 전체 흐름"),
    ("1", "데이터 확인", "01 data_class_distribution"),
    ("2", "전처리·학습 준비", "02 preprocessing_and_training"),
    ("3", "기준 비교", "03 baseline_comparison"),
    ("4", "하이퍼파라미터", "04 hyperparameter_tuning"),
    ("5", "오류 분석", "05 error_analysis"),
    ("6", "개선 실험", "06 improvement_experiments"),
    ("7", "최종 모델·Test", "07 final_test"),
    ("8", "서비스 정책", "08 service_policy"),
]


# ------------------------------------------------------------------ 공통
@st.cache_data
def load_histories() -> pd.DataFrame:
    return pd.read_csv(ASSETS / "histories.csv")


@st.cache_data
def load_figures() -> list:
    return json.loads((ASSETS / "figures.json").read_text(encoding="utf-8"))


def kpi(col, label, value, sub=""):
    col.markdown(
        f"<div class='kpi'><div class='kpi-label'>{label}</div><div class='kpi-value'>{value}</div>"
        f"<div class='kpi-sub'>{sub}</div></div>", unsafe_allow_html=True)


def section(title, caption=None):
    st.markdown(f"<div class='sec-title'>{title}</div>", unsafe_allow_html=True)
    if caption:
        st.caption(caption)


def table(rows, columns, **kw):
    st.dataframe(pd.DataFrame(rows, columns=columns), hide_index=True, width="stretch", **kw)


def figures(step: str, keyword: str | None = None, title="노트북 원본 그림 보기"):
    figs = [f for f in load_figures() if f["step"] == step and (keyword is None or keyword in f["section"]
                                                                  or keyword in f["caption"])]
    if not figs:
        return
    with st.expander(f"🖼 {title} ({len(figs)}장)"):
        labels = [f"{f['section']} — {f['caption']}" for f in figs]
        i = st.selectbox("그림 선택", range(len(figs)), format_func=lambda k: labels[k],
                         key=f"fig_{step}_{keyword}")
        st.image(str(ASSETS / "figures" / figs[i]["file"]), width="stretch")


def confusion_from_pairs(pairs: dict, totals: dict) -> np.ndarray:
    cm = np.zeros((5, 5), dtype=int)
    for (a, p), n in pairs.items():
        cm[C.index(a), C.index(p)] = n
    for i, c in enumerate(C):
        cm[i, i] = totals[c] - cm[i].sum()
    return cm


def confusion_fig(cm: np.ndarray, normalize: bool, title: str):
    z = cm / cm.sum(axis=1, keepdims=True) if normalize else cm
    text = [[f"{z[i, j]:.2f}" if normalize else f"{z[i, j]:d}" for j in range(5)] for i in range(5)]
    fig = go.Figure(go.Heatmap(
        z=z, x=[f"{c}<br>{KO[c]}" for c in C], y=[f"{c} {KO[c]}" for c in C],
        colorscale=[[k / 5, col] for k, col in enumerate(BLUE_SEQ)], showscale=False,
        text=text, texttemplate="%{text}", textfont=dict(size=12),
        customdata=cm, hovertemplate="실제 %{y} → 예측 %{x}<br>%{customdata}장<extra></extra>",
        xgap=2, ygap=2))
    fig.update_yaxes(autorange="reversed", title="실제")
    fig.update_xaxes(title="예측", side="bottom")
    return style(fig, height=380, legend=False, title=title)


def pair_bar(base: dict, final: dict, title: str, labels=("baseline", "최종 모델")):
    keys = sorted(set(base) | set(final), key=lambda k: (final.get(k, 0), base.get(k, 0)))
    names = [f"{a} → {p}" for a, p in keys]
    fig = go.Figure()
    fig.add_bar(y=names, x=[base.get(k, 0) for k in keys], name=labels[0], orientation="h",
                marker=bar_marker(NEUTRAL), hovertemplate="%{y}: %{x}장<extra>" + labels[0] + "</extra>")
    fig.add_bar(y=names, x=[final.get(k, 0) for k in keys], name=labels[1], orientation="h",
                marker=bar_marker(SERIES[0]), hovertemplate="%{y}: %{x}장<extra>" + labels[1] + "</extra>")
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="틀린 장수")
    return style(fig, height=max(300, 26 * len(keys) + 80), title=title)


def curves(runs: list[tuple[str, str]], metric: str, title: str, height=360, mark_best=True):
    hist = load_histories()
    fig = go.Figure()
    for k, (run, label) in enumerate(runs):
        h = hist[hist["run"] == run]
        if h.empty:
            continue
        color = SERIES[k % len(SERIES)]
        fig.add_scatter(x=h["epoch"], y=h[metric], name=label, mode="lines+markers",
                        line=dict(color=color, width=2), marker=dict(size=6),
                        hovertemplate=f"{label}<br>Epoch %{{x}}: %{{y:.4f}}<extra></extra>")
        if mark_best and metric == "val_f1":
            b = h.loc[h["val_f1"].idxmax()]
            fig.add_scatter(x=[b["epoch"]], y=[b["val_f1"]], mode="markers", showlegend=False,
                            marker=dict(size=13, color=color, symbol="star", line=dict(color="#fff", width=2)),
                            hovertemplate=f"{label} 최고<br>Epoch %{{x}}: %{{y:.4f}}<extra></extra>")
    fig.update_xaxes(title="Epoch", dtick=5)
    fig.update_yaxes(title=METRIC_LABEL[metric])
    return style(fig, height=height, title=title)


METRIC_LABEL = {"val_f1": "Val Macro F1", "val_loss": "Val 손실", "train_loss": "Train 손실",
                "val_acc": "Val 정확도", "train_acc": "Train 정확도", "sec": "Epoch 시간(초)"}


# ------------------------------------------------------------------ 0 개요
def step0():
    st.markdown(f"<div class='hero'><div class='hero-k'>최종 목적</div><div class='hero-t'>{R.PROBLEM['goal']}</div>"
                "<div class='hero-s'>판매자가 상품 이미지를 올리면 카테고리를 <b>자동 입력 · 추천 · 검수 요청</b> 중 하나로 처리하는 "
                "서비스까지 연결</div></div>", unsafe_allow_html=True)
    c = st.columns(5)
    kpi(c[0], "데이터", "12,842장", "상품 7,495개 · 5개 클래스")
    kpi(c[1], "Scratch → 전이학습", "0.887 → 0.941", "Val Macro F1 (03)")
    kpi(c[2], "최종 모델 Val", "0.9545", "LS 0.2 + Dropout 0.3 (04)")
    kpi(c[3], "최종 모델 Test", "0.9435", "baseline 0.9340 대비 +0.0095 (07)")
    kpi(c[4], "자동 처리 (Test)", "78.4%", "정확도 99.1% · 검수 4.9% (08)")

    section("진행 흐름", "각 단계는 위의 1 ~ 8 버튼으로 자세히 볼 수 있음")
    flow = [("1", "데이터 확인", "품질 점검·EDA\n가설 4개"), ("2", "전처리", "Letterbox\n배경색 패딩"),
            ("3", "기준 비교", "Scratch vs\n전이학습 6종"), ("4", "튜닝", "7개 항목\n+0.0136"),
            ("5", "오류 분석", "Grad-CAM·VLM\n78장"), ("6", "개선 실험", "4개 가설\n모두 기각"),
            ("7", "최종·Test", "Seed 반복\nTest 1회"), ("8", "서비스 정책", "보정·기준\n이상 탐지")]
    cols = st.columns(8)
    for col, (n, t, s) in zip(cols, flow):
        col.markdown(f"<div class='flow'><div class='flow-n'>{n}</div><div class='flow-t'>{t}</div>"
                     f"<div class='flow-s'>{s}</div></div>", unsafe_allow_html=True)

    left, right = st.columns([1.1, 1])
    with left:
        section("문제 정의")
        table([("문제 유형", R.PROBLEM["type"]), ("분석 단위", R.PROBLEM["unit"]), ("입력 제약", R.PROBLEM["input"]),
               ("평가 지표", R.PROBLEM["metric"])], ["항목", "내용"])
        section("성공 기준 점검")
        table([("✅" if ok else "⬜", k, v) for k, v, ok in R.SUCCESS_CRITERIA], ["", "기준", "결과"])
    with right:
        section("단계별 Val Macro F1 변화")
        steps = [("Scratch", 0.8873), ("Feature Extraction", 0.8820), ("Full FT", 0.9385),
                 ("baseline (layer2~4)", 0.9409), ("+ Label Smoothing 0.2", 0.9492), ("+ Dropout 0.3 (최종)", 0.9545)]
        fig = go.Figure(go.Bar(x=[s[1] for s in steps], y=[s[0] for s in steps], orientation="h",
                               marker=bar_marker([NEUTRAL, NEUTRAL, NEUTRAL, SERIES[0], SERIES[0], SERIES[0]]),
                               text=[f"{s[1]:.4f}" for s in steps], textposition="outside",
                               hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
        fig.update_xaxes(range=[0.86, 0.965], title="Val Macro F1")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style(fig, height=300, legend=False), width="stretch")
        section("클래스 정의")
        table([(i, c, KO[c]) for i, c in enumerate(C)], ["target_id", "category", "의류 유형"])


# ------------------------------------------------------------------ 1 데이터
def step1():
    c = st.columns(4)
    kpi(c[0], "전체 이미지", "12,842장", "train 8,523 · val 1,722 · test 2,597")
    kpi(c[1], "상품 수", "7,495개", "분할 간 상품 겹침 0")
    kpi(c[2], "클래스 비율", "19.0 ~ 21.5%", "최대/최소 1.09 ~ 1.14배")
    kpi(c[3], "세로형 이미지", "97.1%", "종횡비 중앙값 1 : 1.75")

    l, r = st.columns([1.2, 1])
    with l:
        section("클래스별 이미지 수", "분할을 골라 비교 (막대에 마우스를 올리면 비율 표시)")
        view = st.segmented_control("보기", ["장수", "비율(%)"], default="장수", key="s1_view")
        fig = go.Figure()
        for k, split in enumerate(["train", "val", "test"]):
            vals = np.array([R.SPLIT_COUNTS[split][c] for c in C], dtype=float)
            pct = vals / vals.sum() * 100
            fig.add_bar(x=[f"{c} {KO[c]}" for c in C], y=pct if view == "비율(%)" else vals, name=split,
                        marker=bar_marker(SERIES[k]), customdata=np.c_[vals, pct],
                        hovertemplate=f"{split} %{{x}}<br>%{{customdata[0]:,.0f}}장 (%{{customdata[1]:.2f}}%)<extra></extra>")
        fig.update_layout(barmode="group")
        if view == "비율(%)":
            fig.add_hline(y=20, line=dict(color=TEXT2, dash="dot", width=1), annotation_text="균형 20%")
        st.plotly_chart(style(fig, height=340), width="stretch")
    with r:
        section("클래스별 종횡비 중앙값 (가로/세로)", "값이 작을수록 세로로 긴 이미지 → letterbox 시 패딩이 넓음")
        fig = go.Figure(go.Bar(x=[f"{c} {KO[c]}" for c in C], y=[R.ASPECT_MEDIAN[c] for c in C],
                               marker=bar_marker([CLASS_COLOR[c] for c in C]),
                               text=[R.ASPECT_MEDIAN[c] for c in C], textposition="outside",
                               hovertemplate="%{x}: %{y}<extra></extra>"))
        fig.update_yaxes(range=[0, 0.85], title="가로 / 세로")
        st.plotly_chart(style(fig, height=340, legend=False), width="stretch")

    section("하위분류(31개)별 Train 이미지 수", "클래스는 균형이지만 하위분류는 최대 10배 차이 — 클래스를 골라 확인")
    pick = st.multiselect("클래스", C, default=C, format_func=lambda c: f"{c} {KO[c]}", key="s1_sub")
    sub = pd.DataFrame(R.SUBCATS, columns=["class", "subcategory", "images"])
    sub = sub[sub["class"].isin(pick)].sort_values(["class", "images"], ascending=[True, True])
    fig = go.Figure()
    for c in [c for c in C if c in pick]:
        s = sub[sub["class"] == c]
        fig.add_bar(y=s["subcategory"], x=s["images"], orientation="h", name=f"{c} {KO[c]}",
                    marker=bar_marker(CLASS_COLOR[c]), hovertemplate="%{y}: %{x}장<extra>" + c + "</extra>")
    fig.update_xaxes(title="Train 이미지 수")
    st.plotly_chart(style(fig, height=max(280, 22 * len(sub) + 80)), width="stretch")

    l, r = st.columns(2)
    with l:
        section("데이터 품질 점검")
        table(R.DATA_CHECKS, ["항목", "결과", "판단"])
    with r:
        section("이미지 형식·크기")
        table(R.IMAGE_FORMAT, ["항목", "결과"])
        section("EDA에서 세운 가설 → 이후 검증 결과")
        table(R.EDA_HYPOTHESES, ["가설", "결과"])
    figures("01")


# ------------------------------------------------------------------ 2 전처리
def step2():
    c = st.columns(4)
    kpi(c[0], "입력 크기", "224 × 224", "종횡비 유지 Letterbox")
    kpi(c[1], "배경색 패딩 대상", "6.8%", "고른 비흰색 배경 (Train)")
    kpi(c[2], "증강", "좌우 반전", "p = 0.5, Train만")
    kpi(c[3], "정규화", "ImageNet", "Scratch 포함 모든 방법 동일")

    l, r = st.columns([1, 1.15])
    with l:
        section("패딩 색 결정 결과 (Train 8,523장)")
        fig = go.Figure(go.Bar(x=list(R.PAD_SPLIT.values()), y=list(R.PAD_SPLIT.keys()), orientation="h",
                               marker=bar_marker([SERIES[0], SERIES[1], NEUTRAL]),
                               text=[f"{v}%" for v in R.PAD_SPLIT.values()], textposition="outside",
                               hovertemplate="%{y}: %{x}%<extra></extra>"))
        fig.update_xaxes(range=[0, 80], title="이미지 비율(%)")
        st.plotly_chart(style(fig, height=230, legend=False), width="stretch")
        section("배경색 측정 방법")
        table(R.BORDER_STATS, ["측정", "결과", "판단"])
        section("전처리 파이프라인 (순서대로)")
        table([(i + 1, a, b) for i, (a, b) in enumerate(R.PIPELINE)], ["#", "단계", "내용"])
        section("Dataset / DataLoader")
        table(R.LOADER, ["항목", "설정"])
    with r:
        section("직접 해보기: 이미지 전처리 비교", "학습에 쓴 규칙(좌우 테두리 대표색 70% 이상 → 그 색으로 패딩)을 그대로 적용")
        up = st.file_uploader("의류 이미지 업로드", type=["jpg", "jpeg", "png", "webp"], key="s2_up")
        if up is None:
            st.info("이미지를 올리면 ① 정사각형 늘리기 ② 흰색 패딩 ③ 이미지별 배경색 패딩(채택)을 나란히 보여줍니다.")
        else:
            img = Image.open(up).convert("RGB")
            color, close = border_uniformity(img)
            cols = st.columns(4)
            cols[0].image(img, caption=f"원본 {img.width}×{img.height}", width="stretch")
            cols[1].image(stretch(img), caption="늘리기 (형태 왜곡)", width="stretch")
            cols[2].image(white_pad(img), caption="흰색 패딩", width="stretch")
            cols[3].image(letterbox(img), caption="배경색 패딩 ✔", width="stretch")
            used = "대표색으로 패딩" if close >= 0.7 else "흰색으로 패딩 (테두리 색이 섞임)"
            st.markdown(f"좌우 테두리 대표색 <span style='display:inline-block;width:14px;height:14px;"
                        f"background:rgb{color};border:1px solid #ccc;vertical-align:middle'></span> `{color}` · "
                        f"비슷한 픽셀 비율 **{close:.1%}** → **{used}**", unsafe_allow_html=True)
            pad = 1 - min(img.width, img.height) / max(img.width, img.height)
            st.caption(f"종횡비(가로/세로) {img.width / img.height:.2f} → 패딩이 차지하는 폭 약 {pad:.0%}")
        st.markdown("**결정 근거**")
        st.markdown("- 가장자리 늘리기 + 흐림 방식은 테두리에 닿은 의류·피부 색이 패딩 전체로 번져 잘못된 단서가 될 수 있음\n"
                    "- 일부 경계가 생기더라도 패딩에 의류 정보가 섞이지 않는 것을 우선\n"
                    "- 이미지 자체 정보만 사용하므로 Train·Val·Test에 동일 적용해도 누수 없음")
    figures("02")


# ------------------------------------------------------------------ 3 기준 비교
def step3():
    m = pd.DataFrame(R.METHODS, columns=["key", "label", "train_ratio", "sec", "total_min", "gpu", "f1_ep1",
                                         "best_ep", "acc_gap", "loss_min_ep", "loss_rise", "val_f1", "val_acc"])
    c = st.columns(4)
    kpi(c[0], "Scratch", "0.8873", "30 Epoch에도 0.90 미도달")
    kpi(c[1], "Feature Extraction", "0.8820", "분류기만 학습 (0.02%)")
    kpi(c[2], "Full Fine-tuning", "0.9385", "2 Epoch에 0.90 도달")
    kpi(c[3], "baseline 확정", "0.9409", "Partial FT layer2~4 + fc")

    section("학습곡선 비교", "방법과 지표를 골라 비교 (★ = Val Macro F1 최고 Epoch, 모델 선택 기준)")
    a, b = st.columns([3, 1])
    labels = dict(zip(m["key"], m["label"]))
    sel = a.multiselect("방법", list(labels), default=["scratch", "feature_extraction", "partial_ft_l2", "full_ft"],
                        format_func=lambda k: labels[k], key="s3_methods")
    metric = b.selectbox("지표", ["val_f1", "val_loss", "train_loss", "val_acc", "train_acc", "sec"],
                         format_func=lambda k: METRIC_LABEL[k], key="s3_metric")
    st.plotly_chart(curves([(k, labels[k]) for k in sel], metric, None), width="stretch")
    if metric == "val_loss":
        st.caption("Fine-tuning은 1 ~ 6 Epoch에 Val 손실 최저 → 이후 증가하지만 F1은 유지: 틀린 이미지에 대한 확신만 커지는 **과신형 과적합**")

    l, r = st.columns(2)
    with l:
        section("성능 vs 학습 비용", "점 크기 = GPU 메모리")
        fig = go.Figure()
        for k, row in m.iterrows():
            fig.add_scatter(x=[row["sec"]], y=[row["val_f1"]], mode="markers+text", name=row["label"],
                            text=[row["label"].replace(" ★baseline", "★")], textposition="top center",
                            textfont=dict(size=11, color=TEXT2),
                            marker=dict(size=10 + row["gpu"] * 22, color=SERIES[k], line=dict(color="#fff", width=2)),
                            hovertemplate=f"{row['label']}<br>Epoch당 %{{x}}초<br>Val F1 %{{y:.4f}}<br>"
                                          f"GPU {row['gpu']}GB<br>학습 가중치 {row['train_ratio']}%<extra></extra>")
        fig.update_xaxes(title="Epoch당 시간 (초)", range=[21, 38])
        fig.update_yaxes(title="Val Macro F1", range=[0.87, 0.95])
        st.plotly_chart(style(fig, height=360, legend=False), width="stretch")
    with r:
        section("클래스별 Recall (Val)", "셀에 마우스를 올려 값 확인 — top·jacket이 모든 방법에서 가장 어려움")
        z = np.array([R.METHOD_RECALL[k] for k in m["key"]])
        fig = go.Figure(go.Heatmap(z=z, x=[f"{c} {KO[c]}" for c in C], y=m["label"], zmin=0.78, zmax=1.0,
                                   colorscale=[[k / 5, col] for k, col in enumerate(BLUE_SEQ)], showscale=False,
                                   text=np.round(z, 3), texttemplate="%{text}", xgap=2, ygap=2,
                                   hovertemplate="%{y}<br>%{x} Recall %{z:.3f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style(fig, height=360, legend=False), width="stretch")

    l, r = st.columns(2)
    with l:
        section("층별 가중치 변화율 (학습 전 대비)", "Fine-tuning은 뒤쪽 층(형태 특징)을 크게 조정 → Feature Extraction보다 우수")
        fig = go.Figure()
        for k, name in enumerate(["Partial FT (layer4)", "Full FT"]):
            fig.add_bar(x=R.LAYER_CHANGE["layers"], y=R.LAYER_CHANGE[name], name=name, marker=bar_marker(SERIES[k + 2]),
                        hovertemplate="%{x}: %{y:.4f}<extra>" + name + "</extra>")
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="변화율")
        st.plotly_chart(style(fig, height=300), width="stretch")
    with r:
        section("ImageNet 원래 모델의 예측 (분류기 교체 전)", "Val 이미지의 84.1%를 의류 클래스로 예측 → 학습 전부터 의류를 인식")
        table(R.IMAGENET_PRED, ["클래스", "ImageNet 예측 상위"])

    section("종합 비교표 (Val)")
    show = m[["label", "train_ratio", "sec", "total_min", "gpu", "best_ep", "acc_gap", "loss_min_ep", "loss_rise", "val_f1"]]
    show.columns = ["방법", "학습 가중치(%)", "Epoch당(초)", "총 시간(분)", "GPU(GB)", "최고 Epoch",
                    "Train·Val 정확도 차", "Val 손실 최저 Epoch", "이후 Val 손실 증가", "Val Macro F1"]
    st.dataframe(show, hide_index=True, width="stretch",
                 column_config={"Val Macro F1": st.column_config.ProgressColumn(format="%.4f", min_value=0.85, max_value=0.95)})
    st.success("**baseline 확정: layer2 ~ 4 + fc** — Val Macro F1 0.9409로 가장 높고, Full FT보다 Epoch당 약 2.4초 빠르며 "
               "GPU 메모리 약 45% 절약, layer3~4보다 과신형 과적합(Val 손실 증가)이 약 절반")
    figures("03")


# ------------------------------------------------------------------ 4 하이퍼파라미터
def step4():
    t = pd.DataFrame(R.TUNING, columns=["group", "run", "label", "f1", "diff", "lo", "hi", "verdict", "stop", "best"])
    c = st.columns(4)
    kpi(c[0], "처음 baseline", "0.9409", "layer2~4 + fc")
    kpi(c[1], "+ Label Smoothing 0.2", "0.9492", "+0.0084")
    kpi(c[2], "+ Dropout 0.3 (최종)", "0.9545", "+0.0136 (95% 구간 +0.0038 ~ +0.0232)")
    kpi(c[3], "비교 기준 흔들림", "±0.0056", "Val Bootstrap 표준편차")

    groups = [g for g in dict.fromkeys(t["group"]) if g != "기준"]
    g = st.segmented_control("탐색 항목", groups, default="8-4 Label Smoothing", key="s4_group")
    g = g or groups[0]
    sub = t[t["group"] == g]
    l, r = st.columns([1, 1.25])
    with l:
        section(f"{g}: 기준 대비 F1 차이와 95% 구간", f"비교 기준: {R.TUNING_REF[g]} · 구간이 0을 포함하면 확실한 차이로 보지 않음")
        colors = [STATUS["auto"] if "향상" in v else STATUS["ood"] if "확실한 하락" in v else
                  STATUS["review"] if "하락" in v else NEUTRAL for v in sub["verdict"]]
        fig = go.Figure(go.Scatter(
            x=sub["diff"], y=sub["label"], mode="markers",
            marker=dict(size=12, color=colors, line=dict(color="#fff", width=2)),
            error_x=dict(type="data", symmetric=False, array=sub["hi"] - sub["diff"], arrayminus=sub["diff"] - sub["lo"],
                         color="#9aa1ab", thickness=2, width=6),
            customdata=np.c_[sub["f1"], sub["verdict"]],
            hovertemplate="%{y}<br>Val F1 %{customdata[0]:.4f}<br>차이 %{x:+.4f}<br>%{customdata[1]}<extra></extra>"))
        fig.add_vline(x=0, line=dict(color=TEXT2, width=1))
        fig.update_xaxes(title="기준 대비 Val Macro F1 차이")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style(fig, height=110 + 60 * len(sub), legend=False), width="stretch")
        show = sub[["label", "f1", "diff", "verdict", "stop", "best"]].copy()
        show.columns = ["설정", "Val F1", "차이", "판단", "멈춘 Epoch", "최고 Epoch"]
        st.dataframe(show, hide_index=True, width="stretch")
    with r:
        section("학습곡선", "같은 탐색 항목의 런 + 비교 기준")
        ref_run = {"8-5 weight decay": "ls0.2", "8-6 분류기·Dropout": "ls0.2",
                   "8-7 색상 증강": "ls0.2_drop0.3"}.get(g, "partial_ft_l2")
        ref_label = {"ls0.2": "기준: LS 0.2", "ls0.2_drop0.3": "기준: LS 0.2 + Dropout 0.3"}.get(ref_run, "기준: baseline")
        metric = st.radio("지표", ["val_f1", "val_loss", "train_loss"], format_func=lambda k: METRIC_LABEL[k],
                          horizontal=True, key="s4_metric")
        runs = [(ref_run, ref_label)] + [(r_, lb) for r_, lb in zip(sub["run"], sub["label"]) if r_ != ref_run]
        st.plotly_chart(curves(runs, metric, None, height=380), width="stretch")
        if g == "8-4 Label Smoothing":
            st.caption("Label Smoothing은 손실의 이론적 최소값이 0보다 커서 손실 '값' 자체는 비교할 수 없고, 모델 안의 Val−Train 격차로 비교")
            table([(f"{a}", b, c_, d, e, f, g_) for a, b, c_, d, e, f, g_ in R.LS_OVERFIT],
                  ["LS", "Train 손실", "Val 손실", "손실 격차", "Val 손실 최저 Epoch", "최저점 후 증가", "정확도 격차"])

    l, r = st.columns(2)
    with l:
        section("누적 향상")
        fig = go.Figure(go.Bar(x=[a for a, _ in R.CUMULATIVE], y=[b for _, b in R.CUMULATIVE],
                               marker=bar_marker([NEUTRAL, SERIES[0], SERIES[0]]),
                               text=[f"{b:.4f}" for _, b in R.CUMULATIVE], textposition="outside",
                               hovertemplate="%{x}: %{y:.4f}<extra></extra>"))
        fig.update_yaxes(range=[0.93, 0.96], title="Val Macro F1")
        st.plotly_chart(style(fig, height=300, legend=False), width="stretch")
        section("Early Stopping patience 시뮬레이션 (baseline 기록)")
        table(R.PATIENCE_SIM, ["patience", "멈췄을 Epoch", "놓친 Val F1"])
    with r:
        section("최종 학습 설정")
        table(R.FINAL_CONFIG, ["항목", "baseline", "최종", "근거"])
        st.info("효과가 있었던 것은 **과적합을 겨냥한 두 가지**(Label Smoothing, Dropout)뿐이며, Batch Size·학습률·weight decay는 "
                "효과 없음, 일반 색상 증강은 오히려 확실한 하락")
    figures("04")


# ------------------------------------------------------------------ 5 오류 분석
def step5():
    t1, t2 = st.tabs(["📈 정량 분석", "🔍 VLM 오분류 탐색기"])
    with t1:
        _step5_summary()
    with t2:
        from core import vlm_explorer
        vlm_explorer.render()


def _step5_summary():
    c = st.columns(4)
    kpi(c[0], "Val 오분류", "101 → 78장", "baseline → 최종 모델")
    kpi(c[1], "가장 약한 클래스", "top 0.907", "Recall (0.872에서 개선)")
    kpi(c[2], "확신도 ≤ 0.7 구간", "17% → 오류 76%", "검수 정책의 근거")
    kpi(c[3], "판단 특징 미노출", "38% vs 13%", "오분류 vs 정답 (p < 0.0001)")

    l, r = st.columns(2)
    with l:
        section("혼동행렬 (Val)")
        a, b = st.columns(2)
        which = a.segmented_control("모델", ["baseline", "최종 모델"], default="최종 모델", key="s5_cm")
        norm = b.toggle("행별 비율로 보기", value=False, key="s5_norm")
        pairs = R.VAL_PAIRS_FINAL if which != "baseline" else R.VAL_PAIRS_BASE
        cm = confusion_from_pairs(pairs, R.SPLIT_COUNTS["val"])
        st.plotly_chart(confusion_fig(cm, norm, None), width="stretch")
    with r:
        section("혼동 쌍 (실제 → 예측)")
        st.plotly_chart(pair_bar(R.VAL_PAIRS_BASE, R.VAL_PAIRS_FINAL, None), width="stretch")

    l, r = st.columns(2)
    with l:
        section("확신도 구간별 정확도와 오류 수 (보정 전)", "오류가 낮은 확신도에 몰림 → 확신도 기반 검수가 효율적")
        bins = pd.DataFrame(R.CONF_BINS, columns=["bin", "images", "errors", "acc"])
        fig = go.Figure()
        fig.add_bar(x=bins["bin"], y=bins["images"] - bins["errors"], name="맞힘", marker=bar_marker(SERIES[0]),
                    hovertemplate="%{x}: 맞힘 %{y}장<extra></extra>")
        fig.add_bar(x=bins["bin"], y=bins["errors"], name="오분류", marker=bar_marker(SERIES[7]),
                    customdata=bins["acc"], hovertemplate="%{x}: 오분류 %{y}장<br>정확도 %{customdata:.3f}<extra></extra>")
        fig.update_layout(barmode="stack")
        fig.update_yaxes(title="이미지 수")
        fig.update_xaxes(title="최종 모델 확신도 (Temperature 보정 전)")
        st.plotly_chart(style(fig, height=320), width="stretch")
    with r:
        section("오분류 78장의 구성 (VLM 판단 기준)")
        fig = go.Figure(go.Bar(x=[n for _, n in R.VLM_SPLIT], y=[a for a, _ in R.VLM_SPLIT], orientation="h",
                               marker=bar_marker([SERIES[0], STATUS["review"], NEUTRAL]),
                               text=[f"{n}장" for _, n in R.VLM_SPLIT], textposition="outside",
                               hovertemplate="%{y}: %{x}장<extra></extra>"))
        fig.update_xaxes(range=[0, 55])
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style(fig, height=230, legend=False), width="stretch")
        st.caption("VLM 판단이 라벨과 일치: 정답 그룹 96%, 오분류 그룹 59%")

    section("VLM 이미지 특징: 오분류 그룹(78장) vs 정답 그룹(156장)", "Fisher 정확 검정, 엄격 기준(0.05÷24 ≈ 0.002)")
    v = pd.DataFrame(R.VLM_SIG, columns=["type", "err", "ok", "p", "en", "on"])
    fig = go.Figure()
    fig.add_bar(y=v["type"], x=v["err"], name="오분류 그룹", orientation="h", marker=bar_marker(SERIES[7]),
                customdata=v["p"], hovertemplate="%{y}<br>오분류 %{x}% (p %{customdata})<extra></extra>")
    fig.add_bar(y=v["type"], x=v["ok"], name="정답 그룹", orientation="h", marker=bar_marker(NEUTRAL),
                hovertemplate="%{y}<br>정답 %{x}%<extra></extra>")
    fig.update_layout(barmode="group")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="해당 유형 비율 (%)")
    st.plotly_chart(style(fig, height=470), width="stretch")

    l, r = st.columns(2)
    with l:
        section("오류가 몰린 하위분류")
        table(R.SUBCAT_ERRORS, ["실제 하위분류", "Recall", "오분류", "주된 방향", "가장 비슷한 Train 하위분류"])
        section("받은 패딩별 오류율")
        table(R.PAD_ERR, ["패딩", "이미지", "오분류", "오류율(%)"])
        st.caption("배경색 패딩 오분류 대부분이 어두운 원단의 디테일 컷 → 패딩 색 자체가 원인은 아님")
    with r:
        section("Grad-CAM: 열지도 중 패딩에 떨어진 비율 ÷ 패딩 면적", "1.0 = 골고루 봄 · 0 = 패딩을 전혀 안 봄 → 모델은 의류 영역 위주")
        gp = pd.DataFrame(R.GRADCAM_PAD, columns=["g", "area", "heat", "ratio"])
        fig = go.Figure(go.Bar(x=gp["g"], y=gp["ratio"],
                               marker=bar_marker([CLASS_COLOR.get(g, NEUTRAL) for g in gp["g"]]),
                               customdata=np.c_[gp["area"], gp["heat"]], text=gp["ratio"], textposition="outside",
                               hovertemplate="%{x}<br>패딩 면적 %{customdata[0]}<br>패딩 주목 %{customdata[1]}"
                                             "<br>비율÷면적 %{y}<extra></extra>"))
        fig.add_hline(y=1.0, line=dict(color=TEXT2, dash="dot", width=1), annotation_text="골고루 볼 때")
        fig.update_yaxes(range=[0, 1.1])
        st.plotly_chart(style(fig, height=320, legend=False), width="stretch")

    section("오분류 이미지 + Grad-CAM (노트북 원본)", "혼동 쌍을 골라 확인 — 빨간색일수록 모델이 근거로 많이 사용한 위치")
    figs = [f for f in load_figures() if f["step"] == "05" and ("→" in f["caption"] or "같은 상품" in f["caption"]
                                                                or "통바지" in f["caption"] or "배경" in f["caption"])]
    i = st.selectbox("그림", range(len(figs)), format_func=lambda k: figs[k]["caption"], key="s5_gallery")
    st.image(str(ASSETS / "figures" / figs[i]["file"]), width="stretch")
    figures("05", "9-5", "VLM 집계 원본 그림")


# ------------------------------------------------------------------ 6 개선 실험
def step6():
    imp = pd.DataFrame(R.IMPROVE, columns=["run", "label", "hyp", "f1", "diff", "ci", "verdict", "target",
                                           "acc_gap", "loss_gap", "errors"])
    c = st.columns(4)
    kpi(c[0], "기준 모델", "0.9545", "fu.TUNED · Val 오분류 78장")
    kpi(c[1], "개선 실험", "4건", "05의 가설 3개 대상")
    kpi(c[2], "결과", "모두 기각", "F1 0.941 ~ 0.946")
    kpi(c[3], "결론", "검수로 처리", "정보 부족 이미지는 모델로 해결 어려움")

    l, r = st.columns([1, 1.2])
    with l:
        section("실험별 Val Macro F1과 전체 오분류")
        fig = go.Figure()
        fig.add_bar(x=["기준"] + list(imp["label"].str.split(" ", n=1).str[1]), y=[78] + list(imp["errors"]),
                    marker=bar_marker([SERIES[0]] + [NEUTRAL] * 4),
                    text=[78] + list(imp["errors"]), textposition="outside",
                    customdata=[0.9545] + list(imp["f1"]),
                    hovertemplate="%{x}<br>오분류 %{y}장<br>Val F1 %{customdata:.4f}<extra></extra>")
        fig.update_yaxes(title="Val 오분류 장수", range=[0, 115])
        st.plotly_chart(style(fig, height=320, legend=False), width="stretch")
    with r:
        section("겨냥한 혼동 쌍의 변화", "막대에 마우스를 올려 장수 확인 (빈 칸 = 노트북에 기록 없음)")
        p = R.IMPROVE_PAIRS
        fig = go.Figure()
        for k, name in enumerate([n for n in p if n != "pair"]):
            fig.add_bar(x=p["pair"], y=p[name], name=name, marker=bar_marker(SERIES[0] if k == 0 else SERIES[k + 1]),
                        hovertemplate="%{x}: %{y}장<extra>" + name + "</extra>")
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="장수")
        st.plotly_chart(style(fig, height=320), width="stretch")

    run = st.selectbox("실험 상세", list(imp["run"]), format_func=lambda k: imp.set_index("run").loc[k, "label"],
                       key="s6_run")
    row = imp.set_index("run").loc[run]
    l, r = st.columns([1, 1.2])
    with l:
        st.markdown(f"**가설** {row['hyp']}")
        table([("Val Macro F1", f"0.9545 → {row['f1']:.4f}", f"{row['diff']:+.4f} ({row['verdict']}, 95% {row['ci']})"),
               ("겨냥 지표", row["target"], ""),
               ("정확도 격차", f"0.044 → {row['acc_gap']}", "과적합 " + ("감소" if row["acc_gap"] < 0.044 else "증가/유지")),
               ("손실 격차", f"0.070 → {row['loss_gap']}", ""),
               ("전체 오분류", f"78 → {row['errors']}", f"{row['errors'] - 78:+d}장")], ["지표", "변화", "비고"])
    with r:
        st.plotly_chart(curves([("ls0.2_drop0.3", "기준 (LS 0.2 + Dropout 0.3)"), (run, row["label"])], "val_f1", None,
                               height=300), width="stretch")

    section("가설별 결론")
    table([("비슷한 하위분류 (재표집)", "같은 이미지를 더 자주 학습시키면 외우는 방향으로 악화 → 오류는 빈도가 아닌 구분 단서 부족에서 옴"),
           ("무늬 (Random Erasing·무늬 제거)", "가리거나 지우면 jacket → top 증가 → 무늬·질감은 방해 요소가 아니라 재킷 구분 단서 (새로운 발견)"),
           ("크롭 (약한 Crop)", "과적합은 줄지만 길이·밑단 정보도 줄어 하락 → 판단 특징이 없는 이미지는 모델로 해결 어려움")],
          ["가설", "결론"])
    st.warning("오분류의 주원인은 **이미지 자체의 정보 부족**과 **사람이 봐도 애매한 경우** → 08 서비스 단계에서 확신도 기반 검수로 처리")
    figures("06")


# ------------------------------------------------------------------ 7 최종 모델·Test
def step7():
    c = st.columns(4)
    kpi(c[0], "Test Macro F1", "0.9435", "최종 모델 (Test 1회)")
    kpi(c[1], "baseline 대비", "+0.0095", "95% 구간 +0.0010 ~ +0.0178")
    kpi(c[2], "Test 오분류", "171 → 146장", "2,597장 중")
    kpi(c[3], "Seed 평균 (B)", "0.9492 ± 0.0056", "Seed 42는 평균보다 높게 나옴")

    l, r = st.columns(2)
    with l:
        section("Seed 반복 (Val Macro F1)", "A: LS 0.2 / B: LS 0.2 + Dropout 0.3 · 점선 = 평균")
        fig = go.Figure()
        for k, (name, idx) in enumerate([("A. Label Smoothing 0.2", 1), ("B. fu.TUNED (+Dropout 0.3)", 2)]):
            fig.add_scatter(x=[f"Seed {s[0]}" for s in R.SEEDS], y=[s[idx] for s in R.SEEDS], name=name,
                            mode="lines+markers", line=dict(color=SERIES[k], width=2), marker=dict(size=10),
                            hovertemplate=name + "<br>%{x}: %{y:.4f}<extra></extra>")
            mean = R.SEED_MEAN["AB"[k]][0]
            fig.add_hline(y=mean, line=dict(color=SERIES[k], dash="dot", width=1))
        fig.update_yaxes(title="Val Macro F1", range=[0.94, 0.957])
        st.plotly_chart(style(fig, height=320), width="stretch")
    with r:
        section("Seed 앙상블 vs 단일 모델 (Val)")
        e = pd.DataFrame(R.ENSEMBLE, columns=["모델", "Val Macro F1", "AUROC", "ECE"])
        st.dataframe(e, hide_index=True, width="stretch")
        st.markdown("- 앙상블 성능은 단일 3개 평균과 비슷 → **단일 모델(Seed 42) 사용**\n"
                    "- AUROC(맞힘·틀림 구분)는 앙상블이 안정적 → 08에서 서비스 관점 재비교\n"
                    "- CPU 예측 시간: 단일 7 ms / 앙상블 23 ms")

    section("Val vs Test")
    table([(a, b, c_, d, b - c_, e) for a, b, c_, d, e in R.VAL_VS_TEST],
          ["모델", "Val Macro F1", "Test Macro F1", "Test 정확도", "Val − Test", "Test 오분류"])

    l, r = st.columns(2)
    with l:
        section("Test 혼동행렬")
        a, b = st.columns(2)
        which = a.segmented_control("모델", ["baseline", "최종 모델"], default="최종 모델", key="s7_cm")
        norm = b.toggle("행별 비율로 보기", value=True, key="s7_norm")
        cm = confusion_from_pairs(R.TEST_PAIRS_FINAL if which != "baseline" else R.TEST_PAIRS_BASE, R.SPLIT_COUNTS["test"])
        st.plotly_chart(confusion_fig(cm, norm, None), width="stretch")
    with r:
        section("Test 클래스별 Recall")
        fig = go.Figure()
        for k, (name, key) in enumerate([("baseline", "baseline"), ("최종 모델", "final")]):
            fig.add_bar(x=[f"{c} {KO[c]}" for c in C], y=R.TEST_RECALL[key], name=name,
                        marker=bar_marker(NEUTRAL if k == 0 else SERIES[0]),
                        hovertemplate="%{x}: %{y:.3f}<extra>" + name + "</extra>")
        fig.update_layout(barmode="group")
        fig.update_yaxes(range=[0.85, 1.0], title="Recall")
        st.plotly_chart(style(fig, height=380), width="stretch")
    st.plotly_chart(pair_bar(R.TEST_PAIRS_BASE, R.TEST_PAIRS_FINAL, "Test 혼동 쌍 (실제 → 예측)"), width="stretch")

    l, r = st.columns(2)
    with l:
        section("최종 모델 사양")
        table(R.FINAL_MODEL, ["항목", "설정"])
    with r:
        section("Val 분석과의 비교")
        st.markdown("- 가장 많이 틀리는 클래스는 **top**, 가장 많은 혼동은 **top ↔ jacket** (Test 53장)\n"
                    "- **pants → skirt**는 Val(13→13)·Test(14→14) 모두 그대로 → 통바지의 다리 갈라짐이 이미지에서 잘 보이지 않는 문제\n"
                    "- 가장 큰 개선은 **skirt → pants 14 → 3**, skirt Recall +0.025\n"
                    "- 남은 약점은 서비스 단계의 확신도 기반 검수로 처리")
    figures("07")


# ------------------------------------------------------------------ 8 서비스 정책
def _project_test_probs():
    """사용자 프로젝트 폴더에 07의 Test 확률·메타데이터가 있으면 불러와 실시간 시뮬레이션에 사용"""
    from core.poc_infer import find_project_file
    p = find_project_file("results/final/test_probs_final.npy")
    m = find_project_file("fashion_dataset/metadata.csv")
    if p is None or m is None:
        return None
    try:
        probs = np.load(p)
        meta = pd.read_csv(m, encoding="utf-8-sig")
        labels = meta[meta["split"] == "test"]["target_id"].to_numpy()
        return (probs, labels) if len(labels) == len(probs) else None
    except Exception:
        return None


def _calibrate(probs, T):
    lg = np.log(np.clip(probs, 1e-12, 1.0)) / T
    lg -= lg.max(axis=1, keepdims=True)
    e = np.exp(lg)
    return e / e.sum(axis=1, keepdims=True)


def step8():
    P = R.POLICY
    c = st.columns(4)
    kpi(c[0], "Temperature", f"T = {P['temperature']}", "ECE 0.156 → 0.011 (Val)")
    kpi(c[1], "자동 입력", "≥ 0.96", "Test 78.4% · 정확도 99.1%")
    kpi(c[2], "추천 (상위 2개)", "0.70 ~ 0.96", "Test 16.7% · 상위2 정확도 97.0%")
    kpi(c[3], "검수", "< 0.70 + 의류 아님", f"Test 4.9% · 유사도 < {P['ood_threshold']:.3f}")

    section("서비스 흐름", "판매자가 대표 이미지를 올리면 아래 순서로 처리 (POC 탭에서 직접 체험)")
    flow = [("📷", "이미지 업로드", "판매자"), ("🧭", "이상 탐지", f"Train 유사도 < {P['ood_threshold']:.3f}\n→ 의류 아님 → 검수"),
            ("🌡", "확신도 보정", f"softmax(log p / {P['temperature']})"),
            ("✅", "자동 입력", "≥ 0.96\n셀러 수정 가능"), ("💡", "추천", "0.70 ~ 0.96\n상위 2개 중 선택"),
            ("🔎", "검수 요청", "< 0.70\n운영자 대기열")]
    cols = st.columns(6)
    for col, (ic, t, s) in zip(cols, flow):
        col.markdown(f"<div class='flow'><div class='flow-n'>{ic}</div><div class='flow-t'>{t}</div>"
                     f"<div class='flow-s'>{s}</div></div>", unsafe_allow_html=True)

    l, r = st.columns(2)
    with l:
        section("12-1. Temperature Scaling", "Label Smoothing으로 생긴 과소 확신(실제 95.5% vs 확신 79.9%)을 보정")
        table([(a, b, c_) for a, b, c_ in R.CALIBRATION], ["지표 (Val)", "보정 전", f"보정 후 (T = {P['temperature']})"])
        rb = pd.DataFrame(R.RELIABILITY_AFTER, columns=["bin", "n", "conf", "acc"])
        fig = go.Figure()
        fig.add_bar(x=rb["bin"] + 0.05, y=rb["acc"], width=0.09, name="실제 정답률", marker=bar_marker(SERIES[0]),
                    customdata=rb["n"], hovertemplate="구간 %{x:.2f}<br>정답률 %{y:.3f}<br>%{customdata}장<extra></extra>")
        fig.add_scatter(x=rb["bin"] + 0.05, y=rb["conf"], name="평균 확신도", mode="lines+markers",
                        line=dict(color=SERIES[7], width=2), marker=dict(size=8),
                        hovertemplate="평균 확신도 %{y:.3f}<extra></extra>")
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=TEXT2, dash="dot", width=1), showlegend=False,
                        hoverinfo="skip")
        fig.update_xaxes(range=[0.25, 1.0], title="보정 후 확신도 구간")
        fig.update_yaxes(range=[0, 1.05], title="정답률")
        st.caption("신뢰도 그림 (Val, 보정 후) — 막대가 점선(대각선)에 붙을수록 확신도를 믿을 수 있음")
        st.plotly_chart(style(fig, height=320), width="stretch")
    with r:
        section("12-2. 검수 기준 선택", "자동 입력 기준 0.96 고정 · 검수 기준을 움직여 업무량과 '추천 2개 다 틀림'을 비교")
        thr = st.select_slider("검수 기준 (보정된 확신도 미만이면 검수)", options=[t[0] for t in R.REVIEW_THRESHOLDS],
                               value=0.7, key="s8_thr")
        row = next(t for t in R.REVIEW_THRESHOLDS if t[0] == thr)
        a, b, c_ = st.columns(3)
        kpi(a, "검수 비율", f"{row[1]:.1%}", f"검수로 잡는 오류 {row[2]}장")
        kpi(b, "추천 비율", f"{row[3]:.1%}", f"상위 2개 정확도 {row[4]:.1%}")
        kpi(c_, "추천 2개 다 틀림", f"{row[5]}장", "셀러가 곤란한 경우")
        rt = pd.DataFrame(R.REVIEW_THRESHOLDS, columns=["thr", "rs", "re", "rec", "acc", "miss"])
        fig = go.Figure()
        fig.add_bar(x=rt["thr"].astype(str), y=rt["rs"] * 100, name="검수 비율(%)",
                    marker=bar_marker([STATUS["review"] if t == thr else NEUTRAL for t in rt["thr"]]),
                    hovertemplate="기준 %{x}: 검수 %{y:.1f}%<extra></extra>")
        fig.update_yaxes(title="검수 비율 (%)")
        fig.update_xaxes(title="검수 기준")
        st.plotly_chart(style(fig, height=200, legend=False), width="stretch")
        fig = go.Figure(go.Scatter(x=rt["thr"].astype(str), y=rt["miss"], mode="lines+markers+text", text=rt["miss"],
                                   textposition="top center", line=dict(color=SERIES[7], width=2), marker=dict(size=9),
                                   hovertemplate="기준 %{x}: 추천 2개 다 틀림 %{y}장<extra></extra>"))
        fig.update_yaxes(title="추천 2개 다 틀림", range=[0, 13])
        fig.update_xaxes(title="검수 기준")
        st.plotly_chart(style(fig, height=200, legend=False), width="stretch")
        st.caption("0.6 → 0.7: 검수 +1.9%p로 9 → 5건 / 0.7 → 0.8: 검수 +2.5%p로 1건만 감소 → **업무량 대비 효과가 가장 큰 0.7 선택**")

    section("12-4. 최종 정책: Val로 정하고 Test로 1회 확인")
    pr = pd.DataFrame(R.POLICY_RESULT, columns=["p", "vi", "vs", "v1", "v2", "ve", "ti", "ts", "t1", "t2", "te"])
    l, r = st.columns([1, 1.2])
    with l:
        fig = go.Figure()
        for k, (split, col) in enumerate([("Val", "vs"), ("Test", "ts")]):
            base = 0
            for j, (name, colr) in enumerate(zip(pr["p"], [STATUS["auto"], STATUS["recommend"], STATUS["review"]])):
                fig.add_bar(y=[split], x=[pr.loc[j, col] * 100], name=name, orientation="h", legendgroup=name,
                            showlegend=k == 0, marker=bar_marker(colr),
                            text=f"{pr.loc[j, col]:.1%}", textposition="inside",
                            hovertemplate=f"{split} · {name}<br>%{{x:.1f}}%<extra></extra>")
        fig.update_layout(barmode="stack")
        fig.update_xaxes(range=[0, 100], title="이미지 비율 (%)")
        st.plotly_chart(style(fig, height=230), width="stretch")
    with r:
        show = pd.DataFrame({
            "구간": pr["p"], "비율 Val / Test": [f"{a:.1%} / {b:.1%}" for a, b in zip(pr["vs"], pr["ts"])],
            "1순위 정확도 Val / Test": [f"{a:.1%} / {b:.1%}" for a, b in zip(pr["v1"], pr["t1"])],
            "상위2 정확도 Val / Test": [f"{a:.1%} / {b:.1%}" for a, b in zip(pr["v2"], pr["t2"])],
            "Test 오류": pr["te"]})
        st.dataframe(show, hide_index=True, width="stretch")
        st.caption("Test 오류 146장 중 약 114장(78%)이 셀러 선택(추천)이나 운영자 검수로 해결")

    live = _project_test_probs()
    with st.expander("🎛 정책 시뮬레이터 " + ("(프로젝트의 실제 Test 확률 사용)" if live else "(프로젝트 파일 연결 시 활성화)"),
                     expanded=bool(live)):
        if live is None:
            st.info("프로젝트 폴더에 `results/final/test_probs_final.npy`와 `fashion_dataset/metadata.csv`가 있으면, "
                    "기준값을 자유롭게 바꿔 Test 2,597장에 대한 자동 처리율·정확도를 실시간으로 계산합니다. "
                    "(폴더 위치는 POC → AI 분류 현황 → 모델 연결에서 지정)")
        else:
            probs, labels = live
            a, b, c_ = st.columns(3)
            T = a.number_input("Temperature T", 0.1, 3.0, float(P["temperature"]), 0.01, key="sim_T")
            ta = b.slider("자동 입력 기준", 0.50, 0.99, float(P["t_auto"]), 0.01, key="sim_ta")
            tr = c_.slider("검수 기준", 0.30, float(ta), min(float(P["t_review"]), float(ta)), 0.01, key="sim_tr")
            cal = _calibrate(probs, T)
            conf, pred = cal.max(1), cal.argmax(1)
            ok = pred == labels
            top2 = (np.argsort(-cal, 1)[:, :2] == labels[:, None]).any(1)
            rows = []
            for name, mask in [("자동 입력", conf >= ta), ("추천", (conf >= tr) & (conf < ta)), ("검수", conf < tr)]:
                rows.append((name, int(mask.sum()), f"{mask.mean():.1%}",
                             f"{ok[mask].mean():.1%}" if mask.any() else "-",
                             f"{top2[mask].mean():.1%}" if mask.any() else "-", int((~ok & mask).sum())))
            table(rows, ["구간", "이미지", "비율", "1순위 정확도", "상위2 정확도", "1순위 오류"])
            st.caption(f"전체 정확도 {ok.mean():.2%} (보정은 예측 클래스를 바꾸지 않음)")

    section("12-3. 단일 모델 vs Seed 앙상블 (보정 후, Val)")
    table(R.SINGLE_VS_ENS, ["지표", "단일 (Seed 42)", "앙상블 (3개)"])
    st.caption("앙상블은 AUROC가 높지만 전체 정확도가 낮아 자동 처리율은 오히려 낮고, 예측 시간은 약 3배 → 단일 모델 사용")

    section("12-5. 이상 탐지: 의류가 아닌 이미지 걸러내기")
    l, r = st.columns(2)
    with l:
        o = pd.DataFrame(R.OOD_AUROC, columns=["set", "conf", "sim"])
        fig = go.Figure()
        fig.add_bar(x=o["set"], y=o["conf"], name="확신도", marker=bar_marker(NEUTRAL),
                    hovertemplate="%{x}<br>확신도 AUROC %{y:.3f}<extra></extra>")
        fig.add_bar(x=o["set"], y=o["sim"], name="Train 유사도 ✔", marker=bar_marker(SERIES[0]),
                    hovertemplate="%{x}<br>유사도 AUROC %{y:.3f}<extra></extra>")
        fig.update_layout(barmode="group")
        fig.update_yaxes(range=[0.8, 1.01], title="AUROC (정상 의류 vs 의류 아님)")
        st.plotly_chart(style(fig, height=300), width="stretch")
        st.caption("이상 탐지가 없으면 신발·가방의 7.4%, 사물·동물의 1.2%가 자동 입력 구간(≥ 0.96)에 들어감")
    with r:
        table(R.OOD_THRESH, ["Val 통과 목표", "기준 유사도", "Val 오경보(%)", "Test 오경보(%)",
                             "신발·가방 탐지(%)", "사물·동물 탐지(%)"])
        st.markdown("- **99% 선택**: 오경보가 Val/Test 모두 1.0%로 기준이 그대로 통함\n"
                    "- 잘못 걸러진 정상 의류의 72 ~ 81%는 원래도 검수 구간 → 실제 검수 증가는 0.2 ~ 0.3%\n"
                    "- 한계: FashionMNIST(28×28)·CIFAR-10(32×32)은 저해상도라 AUROC가 낙관적일 수 있음")
        st.code(json.dumps(R.POLICY, indent=2), language="json")
    figures("08")


RENDER = {"0": step0, "1": step1, "2": step2, "3": step3, "4": step4, "5": step5, "6": step6, "7": step7, "8": step8}


def render():
    labels = {s[0]: (f"{s[0]}. {s[1]}" if s[0] != "0" else "개요") for s in STEPS}
    cur = st.session_state.get("step", "0")
    with st.container(key="stepnav"):
        cols = st.columns(len(STEPS))
    for col, (k, name, nb) in zip(cols, STEPS):
        if col.button(labels[k], key=f"stepbtn_{k}", type="primary" if k == cur else "secondary",
                      width="stretch", help=nb):
            st.session_state["step"] = k
            st.rerun()
    k, name, nb = next(s for s in STEPS if s[0] == cur)
    st.markdown(f"<div class='page-h'><span class='page-t'>{name}</span><span class='page-nb'>{nb}</span></div>",
                unsafe_allow_html=True)
    RENDER[cur]()
