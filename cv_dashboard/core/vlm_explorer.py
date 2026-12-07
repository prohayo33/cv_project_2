"""
VLM 오분류 탐색기 (05 노트북 9-4 ~ 9-6)
  - 데이터: results/error_analysis/vlm/vlm_results.csv (VLM 응답 234장: 오분류 78 + 정답 156)
            results/error_analysis/val_predictions.csv (모델 확률·확신도)
            fashion_dataset/metadata.csv (이미지 경로)
  - 결과 그룹: 모델 맞힘/틀림 × VLM 맞힘/틀림
  - 항목별 필터(촬영·방향·보이는 범위 …) + 카드 갤러리 + 항목 분포 비교
"""
from __future__ import annotations

import re
import base64
import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from core.charts import CLASS_COLOR, NEUTRAL, SERIES, STATUS, TEXT2, bar_marker, style
from core.poc_infer import find_project_file
from core.preprocess import letterbox
from core.results import CLASSES, CLASS_KO

VLM_CSV = "results/error_analysis/vlm/vlm_results.csv"
PRED_CSV = "results/error_analysis/val_predictions.csv"
META_CSV = "fashion_dataset/metadata.csv"

# ---------------------------------------------------------------- 결과 그룹 (모델 × VLM)
GROUPS = {
    "both_ok":   ("둘 다 정답", "모델 ✓ · VLM ✓", "쉬운 이미지 (비교 기준)", "#e8f6ec", STATUS["auto"]),
    "model_only": ("모델만 정답", "모델 ✓ · VLM ✗", "VLM이 틀린 정답 이미지", "#eef3ff", SERIES[0]),
    "vlm_only":  ("VLM만 정답", "모델 ✗ · VLM ✓", "이미지에 정보는 있음 → 모델 개선 여지 (06)", "#fff4e5", SERIES[1]),
    "same_wrong": ("둘 다 같은 오답", "모델 ✗ · VLM = 모델", "이미지 자체가 애매 → 서비스 검수 (08)", "#fdecec", STATUS["ood"]),
    "diff_wrong": ("둘 다 다른 오답", "모델 ✗ · VLM ✗ (서로 다름)", "개별 사례 → 서비스 검수 (08)", "#f3f0fb", SERIES[6]),
}

# ---------------------------------------------------------------- VLM 항목 (한글 라벨)
FIELDS = {
    "shot_type": ("촬영 형태", {"worn_by_person": "사람 착용", "mannequin_or_flat_lay": "마네킹·바닥",
                               "detail_closeup": "부분 확대"}),
    "view": ("방향", {"front": "앞", "back": "뒤", "side": "옆", "unclear": "알 수 없음"}),
    "visible_extent": ("보이는 범위", {"whole_garment": "전체", "upper_part_only": "윗부분만",
                                     "lower_part_only": "아랫부분만", "small_area_only": "아주 작은 부분"}),
    "type_features_visible": ("구분 특징 보임", {True: "보임", False: "안 보임"}),
    "multiple_garments_visible": ("여러 옷", {True: "여러 벌", False: "한 벌"}),
    "main_color_tone": ("옷 색", {"dark": "어두움", "light_or_white": "밝음·흰색", "mid_or_colorful": "중간·화려"}),
    "background": ("배경", {"white": "흰색", "plain_non_white": "단색(비흰색)", "complex": "복잡"}),
    "low_contrast_with_background": ("경계 불분명", {True: "불분명", False: "뚜렷"}),
    "strong_pattern": ("강한 무늬", {True: "있음", False: "없음"}),
    "vlm_confidence": ("VLM 확신", {"high": "높음", "medium": "중간", "low": "낮음"}),
}
FILTER_ORDER = ["shot_type", "view", "visible_extent", "type_features_visible", "multiple_garments_visible",
                "strong_pattern", "main_color_tone", "background", "low_contrast_with_background", "vlm_confidence"]


def _bool(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    return str(v).strip().lower() in ("true", "1", "yes")


@st.cache_data(show_spinner="VLM 분석 결과 불러오는 중...")
def load_vlm(vlm_path: str, pred_path: str | None, meta_path: str | None) -> pd.DataFrame:
    df = pd.read_csv(vlm_path)
    for c in ["type_features_visible", "multiple_garments_visible", "low_contrast_with_background", "strong_pattern"]:
        df[c] = df[c].map(_bool)
    df["visible_garment_types"] = df["visible_garment_types"].apply(
        lambda s: re.findall(r"(dress|jacket|pants|skirt|top|other)", s) if isinstance(s, str) else [])
    df["model_ok"] = df["category"] == df["pred_name"]
    df["vlm_ok"] = df["vlm_category"] == df["category"]
    df["result"] = np.select(
        [df.model_ok & df.vlm_ok, df.model_ok & ~df.vlm_ok, ~df.model_ok & df.vlm_ok,
         ~df.model_ok & (df.vlm_category == df.pred_name)],
        ["both_ok", "model_only", "vlm_only", "same_wrong"], "diff_wrong")
    df["pair"] = np.where(df.model_ok, "정답", df["category"] + " → " + df["pred_name"])
    if pred_path:
        pred = pd.read_csv(pred_path)
        keep = ["image_id", "confidence"] + [f"prob_{c}" for c in CLASSES if f"prob_{c}" in pred.columns]
        df = df.merge(pred[keep], on="image_id", how="left")
    if "confidence" not in df:
        df["confidence"] = np.nan
    df["img_path"] = None
    if meta_path:
        meta = pd.read_csv(meta_path, encoding="utf-8-sig")[["image_id", "image_path"]]
        df = df.merge(meta, on="image_id", how="left")
        root = Path(meta_path).parent
        df["img_path"] = df["image_path"].map(lambda p: str(root / p) if isinstance(p, str) else None)
    return df


@st.cache_data(max_entries=600)
def thumb_b64(path: str | None, size: int = 200) -> str:
    if not path or not Path(path).exists():
        return ""
    with Image.open(path) as im:
        t = letterbox(im.convert("RGB"), size)
    buf = io.BytesIO()
    t.save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode()


def _label(field, value):
    return FIELDS[field][1].get(value, str(value))


# ================================================================== 화면
def render():
    vlm_f, pred_f, meta_f = find_project_file(VLM_CSV), find_project_file(PRED_CSV), find_project_file(META_CSV)
    if vlm_f is None:
        st.info(f"프로젝트 폴더에서 `{VLM_CSV}`를 찾지 못했습니다. 05 노트북 9-4에서 저장한 VLM 결과가 있어야 탐색기를 쓸 수 있습니다. "
                "(프로젝트 폴더 지정: POC → AI 분류 현황 → 모델 연결)")
        return
    df = load_vlm(str(vlm_f), str(pred_f) if pred_f else None, str(meta_f) if meta_f else None)
    if meta_f is None:
        st.warning("`fashion_dataset/metadata.csv`를 찾지 못해 이미지는 표시되지 않습니다.")

    # ------------------------------------------------ 1) 결과 그룹 (2×2)
    st.markdown("<div class='sec-title'>① 결과 그룹 고르기</div>", unsafe_allow_html=True)
    st.caption(f"VLM 분석 대상 {len(df)}장 (오분류 {int((~df.model_ok).sum())}장 + 비교용 정답 {int(df.model_ok.sum())}장) · "
               "타일을 눌러 여러 그룹을 함께 볼 수 있음")
    sel = st.session_state.setdefault("vlm_groups", {"vlm_only", "same_wrong", "diff_wrong"})
    counts = df["result"].value_counts()
    head = st.columns([0.55, 2, 2])
    head[1].markdown("<div class='vx-axis'>VLM 정답</div>", unsafe_allow_html=True)
    head[2].markdown("<div class='vx-axis'>VLM 오답</div>", unsafe_allow_html=True)
    for row_label, keys in [("모델<br>정답", [("both_ok",), ("model_only",)]),
                            ("모델<br>오답", [("vlm_only",), ("same_wrong", "diff_wrong")])]:
        cols = st.columns([0.55, 2, 2])
        cols[0].markdown(f"<div class='vx-axis vx-row'>{row_label}</div>", unsafe_allow_html=True)
        for col, ks in zip(cols[1:], keys):
            sub = col.columns(len(ks))
            for c, k in zip(sub, ks):
                name, rule, meaning, _, _ = GROUPS[k]
                on = k in sel
                with c.container(key=f"vxt_{k}_{'on' if on else 'off'}"):
                    if st.button(f"{'☑' if on else '☐'}  {name}  ·  {counts.get(k, 0)}장\n\n{rule}\n\n{meaning}",
                                 key=f"vxbtn_{k}", width="stretch"):
                        sel.symmetric_difference_update({k})
                        st.rerun()
    q = st.columns([1, 1, 1, 4])
    if q[0].button("오분류만", width="stretch"):
        st.session_state["vlm_groups"] = {"vlm_only", "same_wrong", "diff_wrong"}; st.rerun()
    if q[1].button("전체", width="stretch"):
        st.session_state["vlm_groups"] = set(GROUPS); st.rerun()
    if q[2].button("선택 해제", width="stretch"):
        st.session_state["vlm_groups"] = set(); st.rerun()

    base = df[df["result"].isin(sel)]

    # ------------------------------------------------ 2) 항목 필터 + 결과
    st.markdown("<div class='sec-title'>② 항목별로 좁혀 보기</div>", unsafe_allow_html=True)
    left, right = st.columns([1, 3.2], gap="large")
    with left:
        with st.container(key="vx_filters"):
            if st.button("필터 초기화", width="stretch"):
                for f in FILTER_ORDER + ["cls", "pair"]:
                    st.session_state.pop(f"vxf_{f}", None)
                st.rerun()
            filt = {}
            # 실제 클래스
            opts = list(CLASSES)
            filt["category"] = st.pills("실제 클래스", opts, selection_mode="multi", key="vxf_cls",
                                        format_func=lambda c: f"{CLASS_KO[c]} {int((base['category'] == c).sum())}")
            pairs = df.loc[~df.model_ok, "pair"].value_counts()
            bp = base["pair"].value_counts()
            filt["pair"] = st.multiselect("혼동 쌍 (실제 → 모델)", list(pairs.index), key="vxf_pair",
                                          format_func=lambda p: f"{p} ({int(bp.get(p, 0))})", placeholder="전체")
            for f in FILTER_ORDER:
                title, labels = FIELDS[f]
                vals = list(labels)
                filt[f] = st.pills(title, vals, selection_mode="multi", key=f"vxf_{f}",
                                   format_func=lambda v, f=f, lb=labels: f"{lb[v]} {int((base[f] == v).sum())}")

    view = base
    for f, chosen in filt.items():
        if chosen:
            view = view[view[f].isin(chosen)]

    with right:
        names = {"category": "실제", "pair": "혼동 쌍"}
        active = [(FIELDS[f][0] if f in FIELDS else names[f]) + ": "
                  + ", ".join(_label(f, v) if f in FIELDS else CLASS_KO.get(v, v) for v in chosen)
                  for f, chosen in filt.items() if chosen]
        # 이 조건에서 오분류가 몰리는가 (전체 234장 기준)
        cond = df.copy()
        for f, chosen in filt.items():
            if chosen:
                cond = cond[cond[f].isin(chosen)]
        k = st.columns(4)
        _kpi(k[0], "표시 중", f"{len(view)}장", f"선택 그룹 {len(base)}장 중")
        _kpi(k[1], "이 조건의 오분류 비율", f"{(~cond.model_ok).mean():.0%}" if len(cond) else "-",
             f"전체 234장 기준 {(~df.model_ok).mean():.0%} · 해당 {len(cond)}장")
        _kpi(k[2], "VLM이 정답 맞힘", f"{view.vlm_ok.mean():.0%}" if len(view) else "-", "표시 중인 이미지 기준")
        _kpi(k[3], "모델 평균 확신도", f"{view.confidence.mean():.2f}" if view.confidence.notna().any() else "-",
             "보정 전 확률")
        if active:
            st.markdown("".join(f"<span class='vx-chip on'>{a}</span>" for a in active), unsafe_allow_html=True)

        tab_g, tab_c = st.tabs(["🖼 이미지 카드", "📊 항목 분포 비교"])
        with tab_g:
            gallery(view)
        with tab_c:
            compare(df, sel, filt)


def _kpi(col, label, value, sub):
    col.markdown(f"<div class='kpi'><div class='kpi-label'>{label}</div><div class='kpi-value'>{value}</div>"
                 f"<div class='kpi-sub'>{sub}</div></div>", unsafe_allow_html=True)


def gallery(view: pd.DataFrame):
    if view.empty:
        st.markdown("<div class='pc-empty'>조건에 맞는 이미지가 없습니다.<br>결과 그룹이나 필터를 바꿔 보세요.</div>",
                    unsafe_allow_html=True)
        return
    a, b, c = st.columns([1.4, 1, 1])
    sort = a.selectbox("정렬", ["혼동 쌍", "모델 확신도 낮은 순", "모델 확신도 높은 순", "VLM 확신 낮은 순"],
                       key="vx_sort")
    per = b.selectbox("한 페이지", [12, 24, 48], key="vx_per")
    if sort == "혼동 쌍":
        view = view.sort_values(["pair", "confidence"])
    elif sort.startswith("모델 확신도"):
        view = view.sort_values("confidence", ascending="낮은" in sort)
    else:
        view = view.assign(_c=view.vlm_confidence.map({"low": 0, "medium": 1, "high": 2})).sort_values("_c")
    pages = max(1, int(np.ceil(len(view) / per)))
    page = c.number_input(f"페이지 (총 {pages})", 1, pages, 1, key=f"vx_page_{len(view)}_{per}_{sort}")
    chunk = view.iloc[(page - 1) * per: page * per]

    cards = [card_html(r) for _, r in chunk.iterrows()]
    st.markdown("<div class='vx-grid'>" + "".join(cards) + "</div>", unsafe_allow_html=True)

    st.markdown("<div class='sec-title'>이미지 상세</div>", unsafe_allow_html=True)
    pick = st.selectbox("카드의 ID를 골라 크게 보기", list(chunk["image_id"]), index=None, placeholder="이미지 ID 선택",
                        format_func=lambda i: f"{i[-8:]} · " + chunk.set_index("image_id").loc[i, "pair"],
                        key="vx_pick")
    if pick:
        detail(chunk.set_index("image_id").loc[pick])


def card_html(r) -> str:
    g = GROUPS[r["result"]]
    b64 = thumb_b64(r.get("img_path"))
    img = (f"<img src='data:image/jpeg;base64,{b64}'>" if b64 else "<div class='vx-noimg'>이미지 없음</div>")
    m_ok = "✓" if r["model_ok"] else "✗"
    v_ok = "✓" if r["vlm_ok"] else "✗"
    conf = "" if pd.isna(r.get("confidence")) else f" {r['confidence']:.0%}"
    chips = []
    for f in ["shot_type", "view", "visible_extent"]:
        chips.append(f"<span class='vx-chip'>{_label(f, r[f])}</span>")
    if not r["type_features_visible"]:
        chips.append("<span class='vx-chip warn'>구분 특징 안 보임</span>")
    if r["multiple_garments_visible"]:
        kinds = "·".join(CLASS_KO.get(t, "기타") for t in r["visible_garment_types"])
        chips.append(f"<span class='vx-chip'>여러 옷 {kinds}</span>")
    if r["strong_pattern"]:
        chips.append("<span class='vx-chip'>강한 무늬</span>")
    if r["low_contrast_with_background"]:
        chips.append("<span class='vx-chip warn'>경계 불분명</span>")
    if r["background"] == "complex":
        chips.append("<span class='vx-chip warn'>복잡한 배경</span>")
    return f"""
    <div class='vx-card' style='border-top:4px solid {g[4]}'>
      <div class='vx-img'>{img}</div>
      <div class='vx-body'>
        <div class='vx-top'><span class='vx-id'>{r['image_id'][-8:]}</span>
          <span class='vx-grp' style='background:{g[3]}'>{g[0]}</span></div>
        <div class='vx-line'>실제 <b>{CLASS_KO[r['category']]}</b></div>
        <div class='vx-line'>{m_ok} 모델 <b>{CLASS_KO[r['pred_name']]}</b>{conf}</div>
        <div class='vx-line'>{v_ok} VLM <b>{CLASS_KO[r['vlm_category']]}</b> ({_label('vlm_confidence', r['vlm_confidence'])})</div>
        <div class='vx-chips'>{''.join(chips)}</div>
        <div class='vx-reason'>“{r['short_reason']}”</div>
        <div class='vx-sub'>{r.get('subcategory', '')}</div>
      </div>
    </div>"""


def detail(r):
    a, b, c = st.columns([1, 1.3, 1.2])
    if r.get("img_path") and Path(r["img_path"]).exists():
        a.image(r["img_path"], width=260)
    with b:
        rows = [(FIELDS[f][0], _label(f, r[f])) for f in FILTER_ORDER]
        rows.insert(0, ("결과 그룹", GROUPS[r["result"]][0]))
        rows.append(("보이는 옷 종류", ", ".join(CLASS_KO.get(t, "기타") for t in r["visible_garment_types"]) or "-"))
        rows.append(("VLM 설명", r["short_reason"]))
        rows.append(("하위분류 / 상품", f"{r.get('subcategory', '-')} / {r.get('product_id', '-')}"))
        st.dataframe(pd.DataFrame(rows, columns=["항목", "값"]), hide_index=True, width="stretch")
    with c:
        probs = [r.get(f"prob_{k}") for k in CLASSES]
        if all(p is not None and not pd.isna(p) for p in probs):
            order = np.argsort(probs)
            fig = go.Figure(go.Bar(
                x=[probs[i] * 100 for i in order], y=[CLASS_KO[CLASSES[i]] for i in order], orientation="h",
                marker=bar_marker([CLASS_COLOR[CLASSES[i]] if CLASSES[i] in (r["category"], r["pred_name"])
                                   else NEUTRAL for i in order]),
                text=[f"{probs[i]:.1%}" for i in order], textposition="outside",
                hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
            fig.update_xaxes(range=[0, 115], visible=False)
            st.caption("모델 확률 (보정 전) — 색: 실제·예측 클래스")
            st.plotly_chart(style(fig, height=220, legend=False), width="stretch", config={"displayModeBar": False},
                            key=f"vxd_{r.name}")


def compare(df: pd.DataFrame, sel: set, filt: dict):
    """항목 하나를 골라 결과 그룹별 분포를 100% 막대로 비교"""
    f = st.selectbox("비교할 항목", FILTER_ORDER, format_func=lambda k: FIELDS[k][0], key="vx_cmp")
    groups = [g for g in GROUPS if g in sel or g == "both_ok"]       # 비교 기준으로 '둘 다 정답'은 항상 포함
    title, labels = FIELDS[f]
    fig = go.Figure()
    for k, v in enumerate(labels):
        xs, ns = [], []
        for g in groups:
            s = df[df["result"] == g]
            xs.append((s[f] == v).mean() * 100 if len(s) else 0)
            ns.append(int((s[f] == v).sum()))
        fig.add_bar(y=[f"{GROUPS[g][0]} ({int((df.result == g).sum())})" for g in groups], x=xs, name=labels[v],
                    orientation="h", marker=bar_marker(SERIES[k]), customdata=ns,
                    text=[f"{x:.0f}%" if x >= 8 else "" for x in xs], textposition="inside",
                    hovertemplate=f"{labels[v]}<br>%{{y}}: %{{x:.0f}}% (%{{customdata}}장)<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_xaxes(range=[0, 100], title="그룹 안 비율 (%)")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(style(fig, height=120 + 48 * len(groups)), width="stretch")
    st.caption("필터와 관계없이 그룹 전체를 비교 · 맨 위 '둘 다 정답'(쉬운 이미지)이 비교 기준 — 이보다 비율이 크면 그 그룹에 많은 유형")

    # 항목 전체 요약: 오분류 그룹 vs 정답 그룹 차이가 큰 순
    rows = []
    err, ok = df[~df.model_ok], df[df.model_ok]
    for fld in FILTER_ORDER:
        for v, lb in FIELDS[fld][1].items():
            e, o = (err[fld] == v).mean(), (ok[fld] == v).mean()
            if (df[fld] == v).sum() >= 3:
                rows.append((f"{FIELDS[fld][0]} = {lb}", round(e * 100), round(o * 100), round((e - o) * 100)))
    t = pd.DataFrame(rows, columns=["유형", "오분류 그룹(%)", "모델 정답 그룹(%)", "차이(%p)"]).sort_values(
        "차이(%p)", ascending=False)
    st.markdown("**모든 유형: 모델 오분류(78) vs 모델 정답(156) 비율 차이** (05 노트북 9-5와 같은 비교, 검정 없이 비율만)")
    st.dataframe(t, hide_index=True, width="stretch", height=320,
                 column_config={"차이(%p)": st.column_config.ProgressColumn(format="%+d", min_value=-40, max_value=40)})
