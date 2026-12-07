"""POC: 파트너센터 스타일 판매자 화면 — 상품 이미지 기반 카테고리 자동 분류"""
from __future__ import annotations

import hashlib
import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from core import poc_store as S
from core import samples
from core.charts import CLASS_COLOR, NEUTRAL, SERIES, STATUS, bar_marker, style
from core.poc_infer import (CKPT_CANDIDATES, DECISION_LABEL, FEATS_FILE, POLICY_FILE, _cached, find_project_file,
                            get_classifier, project_dirs)
from core.preprocess import letterbox
from core.results import CLASSES, CLASS_KO

ICON = {"auto": "✅", "recommend": "💡", "review": "🔎", "ood": "⚠️"}
MENU = [("상품 등록", "register"), ("상품 조회/수정", "list"), ("카테고리 검수", "review"), ("AI 분류 현황", "ai")]
DISABLED_MENU = ["주문 배송 관리", "혜택 및 프로모션", "광고 관리", "정산 관리", "문의/리뷰 관리", "내 스토어 정보 관리"]


def badge(decision: str, text: str | None = None) -> str:
    return (f"<span class='badge b-{decision}'>{ICON[decision]} {text or DECISION_LABEL[decision]}</span>")


# ================================================================== 레이아웃
def header():
    clf = get_classifier()
    mode = ("<span class='hdr-pill ok'>● AI 모델 연결됨</span>" if clf.mode == "model"
            else "<span class='hdr-pill demo'>● 데모 모드 (모델 미연결)</span>")
    st.markdown(
        "<div class='pc-header'><div class='pc-logo'><span class='pc-mark'>◆</span> FASHION <b>파트너센터</b>"
        "<span class='pc-poc'>POC</span></div>"
        "<div class='pc-notice'>📢 [안내] 상품 등록 시 AI 카테고리 자동 분류가 적용됩니다 (베타)</div>"
        f"<div class='pc-right'>{mode}<span>seller@example.com</span><span>도움말</span></div></div>",
        unsafe_allow_html=True)


def sidebar_menu(products):
    pending = sum(p["review"] == "검수 대기" for p in products)
    n = len(products)
    auto = sum(p["ai"]["decision"] == "auto" for p in products)
    cur = st.session_state.get("poc_page", "register")
    with st.container(key="pc_side"):
        st.markdown(
            "<div class='pc-profile'><div class='pc-avatar'>👗</div><div class='pc-store'>POC 쇼핑몰</div>"
            "<div class='pc-store-link'>내 스토어 바로가기 ›</div></div>"
            f"<div class='pc-stat'><div><span>등록 상품</span><b>{n:,}개</b></div>"
            f"<div><span>AI 자동 처리율</span><b>{(auto / n if n else 0):.0%}</b></div>"
            f"<div><span>검수 대기</span><b class='warn'>{pending}건</b></div></div>",
            unsafe_allow_html=True)
        st.markdown("<div class='pc-group'>🛍 상품 등록/관리</div>", unsafe_allow_html=True)
        for label, key in MENU:
            txt = f"{label}  ({pending})" if key == "review" and pending else label
            if st.button(txt, key=f"menu_{key}", type="primary" if cur == key else "tertiary",
                         width="stretch"):
                st.session_state["poc_page"] = key
                st.rerun()
        for m in DISABLED_MENU:
            st.markdown(f"<div class='pc-disabled'>{m} <span>›</span></div>", unsafe_allow_html=True)


def page_title(title, desc, links=()):
    links_html = "".join(f"<span class='pc-link'>ⓘ {l}</span>" for l in links)
    st.markdown(f"<div class='pc-title'>{title}</div><div class='pc-desc'>{desc}</div>"
                f"<div class='pc-links'>{links_html}</div>", unsafe_allow_html=True)


def label(text, required=False, help_text=None):
    req = "<span class='req'>*</span>" if required else ""
    h = f"<span class='pc-help'>{help_text}</span>" if help_text else ""
    st.markdown(f"<div class='pc-label'>{text}{req}{h}</div>", unsafe_allow_html=True)


def prob_chart(probs, highlight: list[int] | None = None, height=200):
    order = list(np.argsort(probs))
    names = [f"{CLASS_KO[CLASSES[i]]} ({CLASSES[i]})" for i in order]
    colors = [CLASS_COLOR[CLASSES[i]] if (highlight is None or i in highlight) else NEUTRAL for i in order]
    fig = go.Figure(go.Bar(x=[probs[i] * 100 for i in order], y=names, orientation="h", marker=bar_marker(colors),
                           text=[f"{probs[i]:.1%}" for i in order], textposition="outside",
                           hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    fig.update_xaxes(range=[0, 115], visible=False)
    return style(fig, height=height, legend=False)


# ================================================================== 상품 등록
def _predict(img_bytes: bytes, scenario: str):
    key = hashlib.md5(img_bytes).hexdigest() + scenario
    cache = st.session_state.setdefault("pred_cache", {})
    if key not in cache:
        img = Image.open(io.BytesIO(img_bytes))
        cache[key] = get_classifier().predict(img, scenario)
    return cache[key]


def _choose(fid, kind, row: dict):
    st.session_state[f"sample_{fid}"] = {"bytes": samples.load_bytes(row), "label": row["label"], "kind": kind,
                                         "caption": row["caption"], "sub": row["sub"], "key": row["key"]}
    if not st.session_state.get(f"name_{fid}"):
        st.session_state[f"name_{fid}"] = f"[샘플] {row['sub']}"


@st.cache_data(max_entries=400, show_spinner=False)
def _sample_thumb(kind: str, key: str, data: bytes) -> bytes:
    t = letterbox(Image.open(io.BytesIO(data)), 120)
    buf = io.BytesIO()
    t.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def sample_picker(fid):
    avail = samples.available()
    if not avail:
        st.info("프로젝트 폴더에서 샘플 이미지를 찾지 못했습니다 (`fashion_dataset/metadata.csv`, `ood_data/` 등). "
                "AI 분류 현황 → 모델 연결에서 프로젝트 폴더를 지정하세요.")
        return
    with st.container(key="smp_box"):
        a, b, c = st.columns([2.2, 1.3, 0.9])
        kind = a.selectbox("샘플 세트", list(avail), key=f"skind_{fid}",
                           format_func=lambda k: f"{avail[k][0]}  —  {avail[k][1]}")
        df = samples.pool(kind)
        if kind in ("test", "errors", "ambiguous"):
            cls = b.selectbox("실제 클래스", ["전체"] + CLASSES, key=f"scls_{fid}",
                              format_func=lambda k: k if k == "전체" else f"{CLASS_KO[k]} ({k})")
            if cls != "전체":
                df = df[df["label"] == cls]
        else:
            names = ["전체"] + sorted(df["sub"].unique())
            nm = b.selectbox("종류", names, key=f"ssub_{fid}")
            if nm != "전체":
                df = df[df["sub"] == nm]
        c.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        if c.button("🔀 다른 샘플", key=f"sshuf_{fid}", width="stretch"):
            st.session_state[f"sseed_{fid}"] = st.session_state.get(f"sseed_{fid}", 0) + 1
        if df.empty:
            st.caption("해당 조건의 샘플이 없습니다.")
            return
        seed = st.session_state.get(f"sseed_{fid}", 0)
        pick = df.sample(min(8, len(df)), random_state=seed)
        chosen = (st.session_state.get(f"sample_{fid}") or {}).get("key")
        cols = st.columns(8)
        for col, (_, r) in zip(cols, pick.iterrows()):
            row = r.to_dict()
            with col:
                st.image(_sample_thumb(kind, row["key"], samples.load_bytes(row)), width="stretch")
                st.markdown(f"<div class='smp-cap'>{row['sub']}<br><span>{row['caption']}</span></div>",
                            unsafe_allow_html=True)
                on = chosen == row["key"]
                st.button("✓ 선택됨" if on else "선택", key=f"spick_{fid}_{row['key']}", width="stretch",
                          type="primary" if on else "secondary", on_click=_choose, args=(fid, kind, row))
        st.caption(f"{len(df):,}장 중 무작위 {len(pick)}장 · 정답 라벨은 등록 후 'AI 분류 현황'의 정확도 계산에만 사용")


def page_register():
    page_title("상품 등록", "상품 정보를 입력하고 등록하는 화면입니다. 대표 이미지를 올리면 AI가 카테고리를 자동으로 분류합니다.",
               ["상품 등록 가이드", "AI 카테고리 자동 분류 안내"])
    clf = get_classifier()
    fid = st.session_state.setdefault("form_id", 0)
    done = st.session_state.pop("register_done", None)
    if done:
        st.success(done)

    # ------------------------------------------------ 상품 이미지
    img_bytes, true_label = None, None
    with st.container(border=True, key="card_img"):
        h1, h2 = st.columns([1, 1.6])
        h1.markdown("<div class='card-h'>상품 이미지</div>", unsafe_allow_html=True)
        src = h2.segmented_control("이미지 가져오기", ["📤 직접 업로드", "🗂 샘플 이미지"], default="📤 직접 업로드",
                                   key=f"src_{fid}", label_visibility="collapsed")
        use_sample = src == "🗂 샘플 이미지"
        if use_sample:
            sample_picker(fid)
        c1, c2 = st.columns([1.2, 2])
        with c1:
            if not use_sample:
                label("대표 이미지", True, "의류 영역이 잘 보이는 사진을 올려주세요 (jpg, png, webp)")
                up = st.file_uploader("대표 이미지", type=["jpg", "jpeg", "png", "webp"], key=f"img_{fid}",
                                      label_visibility="collapsed")
                if up is not None:
                    img_bytes = up.getvalue()
            else:
                sel = st.session_state.get(f"sample_{fid}")
                label("선택한 샘플 이미지", True)
                if sel:
                    img_bytes, true_label = sel["bytes"], sel["label"]
                    st.markdown(f"<div class='smp-sel'><b>{samples.SETS[sel['kind']][0]}</b><br>{sel['sub']}"
                                f"<br><span class='pc-help' style='margin:0'>{sel['caption']}</span></div>",
                                unsafe_allow_html=True)
                    if true_label:
                        st.caption(f"정답 라벨: {S.SHORT.get(true_label, true_label)} · 테스트 확인용 정보이며 AI 입력에는 쓰지 않음")
                    if st.button("선택 취소", key=f"sclear_{fid}"):
                        st.session_state.pop(f"sample_{fid}", None)
                        st.rerun()
                else:
                    st.caption("위 목록에서 '선택'을 누르세요.")
            scenario = "무작위"
            if clf.mode == "demo":
                scenario = st.selectbox(
                    "데모 시나리오", ["무작위", "auto", "recommend", "review", "ood"],
                    format_func=lambda s: "무작위 (08 Test 비율)" if s == "무작위" else f"{DECISION_LABEL[s]} 강제",
                    key=f"scn_{fid}", help="데모 모드에서는 실제 예측 대신 시뮬레이션 값을 사용합니다. 각 처리 흐름을 확인할 때 사용하세요.")
        with c2:
            if img_bytes is None:
                st.markdown("<div class='pc-empty'>🖼<br>대표 이미지를 등록하면<br>AI가 카테고리를 분류합니다</div>",
                            unsafe_allow_html=True)
                pred = None
            else:
                img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                pred = _predict(img_bytes, scenario)
                a, b, _ = st.columns([1, 1, 0.6])
                a.image(img, caption=f"원본 {img.width}×{img.height}",
                        width=min(300, max(80, int(224 * img.width / img.height))))
                b.image(letterbox(img), caption="AI 입력 (224×224 Letterbox)", width=224)

    # ------------------------------------------------ 카테고리
    category, source = None, None
    with st.container(border=True, key="card_cat"):
        st.markdown("<div class='card-h'>카테고리</div>", unsafe_allow_html=True)
        keys = list(S.CATEGORIES)
        if pred is None:
            label("카테고리", True)
            st.caption("대표 이미지를 먼저 등록하면 AI가 카테고리를 자동 입력하거나 추천합니다. 직접 선택할 수도 있습니다.")
            category = st.selectbox("카테고리", keys, index=None, format_func=S.cat_label, placeholder="카테고리 선택",
                                    key=f"cat_manual_{fid}", label_visibility="collapsed")
            source = "셀러 직접 선택"
        else:
            t1, t2 = CLASSES[pred.top[0]], CLASSES[pred.top[1]]
            left, right = st.columns([1.5, 1])
            with left:
                st.markdown(f"<div class='ai-box ai-{pred.decision}'>{badge(pred.decision)}"
                            f"<span class='ai-reason'>{pred.reason}</span></div>", unsafe_allow_html=True)
                if pred.decision == "auto":
                    st.markdown(f"AI가 카테고리를 **{S.cat_label(t1)}**(으)로 자동 입력했어요. 다르면 바로 바꿀 수 있어요.")
                    label("카테고리", True)
                    category = st.selectbox("카테고리", keys, index=keys.index(t1), format_func=S.cat_label,
                                            key=f"cat_auto_{fid}", label_visibility="collapsed")
                    source = "AI 자동 입력" if category == t1 else "셀러 수정"
                elif pred.decision == "recommend":
                    st.markdown("AI 추천 카테고리 2개 중에서 선택해 주세요.")
                    opts = [t1, t2, "__manual__"]
                    choice = st.radio(
                        "추천", opts, index=None, key=f"cat_rec_{fid}", label_visibility="collapsed",
                        format_func=lambda k: "직접 선택" if k == "__manual__" else
                        f"{S.cat_label(k)}  ·  {pred.probs[CLASSES.index(k)]:.0%}")
                    if choice == "__manual__":
                        category = st.selectbox("카테고리", keys, index=None, format_func=S.cat_label,
                                                placeholder="카테고리 선택", key=f"cat_recm_{fid}",
                                                label_visibility="collapsed")
                        source = "셀러 직접 선택"
                    elif choice:
                        category, source = choice, "AI 추천 선택"
                else:
                    if pred.decision == "ood":
                        st.error("**의류 이미지가 아닌 것 같습니다.** 신발·가방 등 의류가 아닌 상품이라면 카테고리를 직접 선택해 주세요. "
                                 "등록 후 운영자 검수가 진행되며, 검수 완료 전까지 **판매 대기** 상태입니다.")
                    else:
                        st.warning("AI가 확신하기 어려운 이미지예요 (부분 확대 컷, 애매한 실루엣 등). 카테고리를 선택해 주시면 "
                                   "등록 후 **운영자 검수**가 진행되며, 검수 완료 전까지 **판매 대기** 상태입니다.")
                    label("카테고리", True)
                    category = st.selectbox("카테고리", keys, index=None, format_func=S.cat_label,
                                            placeholder="카테고리 선택", key=f"cat_rev_{fid}",
                                            label_visibility="collapsed")
                    source = "셀러 직접 선택"
            with right:
                hl = [pred.top[0]] if pred.decision == "auto" else pred.top[:2] if pred.decision == "recommend" else None
                st.plotly_chart(prob_chart(pred.probs, hl, height=190), width="stretch",
                                config={"displayModeBar": False}, key=f"pc_{fid}")
            with st.expander("AI 분석 상세"):
                P = pred.policy
                rows = [("처리 모드", "실제 모델" if pred.mode == "model" else "데모 (시뮬레이션 값)"),
                        ("보정 전 1순위 확률", f"{pred.probs_raw.max():.1%}"),
                        (f"보정 후 확신도 (T = {P['temperature']})", f"{pred.conf:.1%}"),
                        ("Train 유사도 (이상 탐지)", "-" if pred.similarity is None else
                         f"{pred.similarity:.3f} (기준 {P['ood_threshold']:.3f})"),
                        ("정책", f"의류 아님 < {P['ood_threshold']:.3f} 유사도 → 검수 / 자동 ≥ {P['t_auto']} / "
                                f"추천 ≥ {P['t_review']} / 그 외 검수")]
                st.dataframe(pd.DataFrame(rows, columns=["항목", "값"]), hide_index=True, width="stretch")

    # ------------------------------------------------ 기본 정보
    with st.container(border=True, key="card_info"):
        st.markdown("<div class='card-h'>기본 정보</div>", unsafe_allow_html=True)
        label("상품명", True)
        name = st.text_input("상품명", key=f"name_{fid}", max_chars=100, placeholder="상품명을 입력해 주세요",
                             label_visibility="collapsed")
        a, b = st.columns(2)
        with a:
            label("판매가 (원)", True)
            price = st.number_input("판매가", min_value=0, step=1000, value=29000, key=f"price_{fid}",
                                    label_visibility="collapsed")
        with b:
            label("재고 수량")
            stock = st.number_input("재고", min_value=0, step=1, value=100, key=f"stock_{fid}",
                                    label_visibility="collapsed")
        label("상품 설명")
        desc = st.text_area("설명", key=f"desc_{fid}", height=80, label_visibility="collapsed",
                            placeholder="상품 설명 (AI 분류에는 사용되지 않습니다)")

    b1, b2, _ = st.columns([1, 1, 5])
    if b2.button("초기화", key=f"reset_{fid}", width="stretch"):
        st.session_state["form_id"] = fid + 1
        st.rerun()
    if b1.button("상품 등록", type="primary", key=f"submit_{fid}", width="stretch"):
        missing = [n for n, v in [("대표 이미지", img_bytes), ("카테고리", category), ("상품명", name.strip())] if not v]
        if missing:
            st.error("필수 항목을 입력해 주세요: " + ", ".join(missing))
            return
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        p = S.add_product(img, name.strip(), price, stock, desc, pred, category, source, true_label=true_label)
        msg = (f"상품번호 {p['id']} 등록 완료 — **{p['status']}** · 카테고리 {S.cat_label(category)} ({source})")
        if p["review"] == "검수 대기":
            msg += " · 운영자 카테고리 검수 후 판매가 시작됩니다."
        st.session_state["register_done"] = msg
        st.session_state["form_id"] = fid + 1
        st.rerun()


# ================================================================== 상품 조회/수정
def page_list():
    page_title("상품 조회/수정", "등록한 상품을 조회하고 카테고리·판매 상태를 수정하는 화면입니다.",
               ["상품 목록 및 조회", "AI 카테고리 처리 결과 안내"])
    products = S.load()
    with st.container(border=True, key="card_filter"):
        c = st.columns([1, 3])
        c[0].markdown("<div class='pc-label'>키워드</div>", unsafe_allow_html=True)
        kw = c[1].text_input("키워드", placeholder="상품명 또는 상품번호", label_visibility="collapsed", key="f_kw")
        c = st.columns([1, 3])
        c[0].markdown("<div class='pc-label'>AI 처리 결과</div>", unsafe_allow_html=True)
        dec = c[1].radio("AI 처리", ["전체", "auto", "recommend", "review", "ood"], horizontal=True,
                         format_func=lambda k: k if k == "전체" else DECISION_LABEL[k], key="f_dec",
                         label_visibility="collapsed")
        c = st.columns([1, 3])
        c[0].markdown("<div class='pc-label'>판매 상태</div>", unsafe_allow_html=True)
        stt = c[1].radio("판매 상태", ["전체", "판매중", "판매 대기", "판매 중지"], horizontal=True, key="f_st",
                         label_visibility="collapsed")
        c = st.columns([1, 3])
        c[0].markdown("<div class='pc-label'>카테고리</div>", unsafe_allow_html=True)
        cats = c[1].multiselect("카테고리", list(S.CATEGORIES), format_func=lambda k: S.cat_label(k, False),
                                placeholder="전체", key="f_cat", label_visibility="collapsed")

    rows = [p for p in products
            if (not kw or kw in p["name"] or kw in p["id"])
            and (dec == "전체" or p["ai"]["decision"] == dec)
            and (stt == "전체" or p["status"] == stt)
            and (not cats or p["category"] in cats)]

    with st.container(border=True, key="card_table"):
        h1, h2 = st.columns([3, 2])
        h1.markdown(f"<div class='card-h'>상품 목록 ({len(rows):,}건) <span class='pc-sub'>전체 등록 상품 {len(products):,}개"
                    "</span></div>", unsafe_allow_html=True)
        if not products:
            st.markdown("<div class='pc-empty'>등록된 상품이 없습니다.<br>상품 등록 메뉴에서 등록하거나, 아래 "
                        "'테스트 데이터로 일괄 등록'을 사용해 보세요.</div>", unsafe_allow_html=True)
        else:
            df = pd.DataFrame([{
                "선택": False, "이미지": p["thumb"], "상품명": p["name"], "상품번호": p["id"], "판매상태": p["status"],
                "카테고리": S.SHORT.get(p["category"], p["category"]),
                "AI 처리": f"{ICON[p['ai']['decision']]} {DECISION_LABEL[p['ai']['decision']]}",
                "AI 1순위": CLASS_KO[p["ai"]["top1"]], "확신도": p["ai"]["conf"] * 100,
                "카테고리 출처": p["source"], "검수": p["review"], "판매가": p["price"], "등록일": p["created"],
            } for p in rows])
            if any(p.get("true_label") for p in rows):
                df["정답(테스트)"] = [S.SHORT.get(p.get("true_label"), "-") for p in rows]
            edited = st.data_editor(
                df, hide_index=True, width="stretch", height=min(560, 60 + 62 * len(df)), key="tbl",
                row_height=60,
                disabled=[c for c in df.columns if c not in ("선택", "카테고리", "판매상태")],
                column_config={
                    "선택": st.column_config.CheckboxColumn(width="small"),
                    "이미지": st.column_config.ImageColumn(width="small"),
                    "카테고리": st.column_config.SelectboxColumn(options=list(S.SHORT.values()), width=90,
                                                              help="클릭해서 수정 후 '변경 저장'"),
                    "판매상태": st.column_config.SelectboxColumn(options=["판매중", "판매 대기", "판매 중지"]),
                    "확신도": st.column_config.ProgressColumn("AI 확신도", format="%.1f%%", min_value=0, max_value=100),
                    "판매가": st.column_config.NumberColumn(format="%d원"),
                })
            inv = {v: k for k, v in S.SHORT.items()}
            a, b, _ = st.columns([1, 1, 4])
            if a.button("변경 저장", type="primary", width="stretch"):
                n = 0
                by_id = {p["id"]: p for p in rows}
                for _, r in edited.iterrows():
                    p = by_id[r["상품번호"]]
                    ch = {}
                    new_cat = inv.get(r["카테고리"], p["category"])
                    if new_cat != p["category"]:
                        ch.update(category=new_cat, source="셀러 수정",
                                  note=f"카테고리 수정 {S.cat_label(p['category'], False)} → {S.cat_label(new_cat, False)}")
                    if r["판매상태"] != p["status"]:
                        if p["review"] == "검수 대기" and r["판매상태"] == "판매중":
                            st.warning(f"{p['id']}: 카테고리 검수 대기 중에는 판매중으로 바꿀 수 없습니다.")
                        else:
                            ch["status"] = r["판매상태"]
                            ch["note"] = (ch.get("note", "") + f" 판매상태 → {r['판매상태']}").strip()
                    if ch:
                        S.update(p["id"], **ch)
                        n += 1
                st.toast(f"{n}개 상품 수정 저장")
                st.rerun()
            if b.button("선택 삭제", width="stretch"):
                ids = list(edited.loc[edited["선택"], "상품번호"])
                if ids:
                    S.delete(ids)
                    st.toast(f"{len(ids)}개 상품 삭제")
                    st.rerun()

            pid = st.selectbox("상품 상세 보기", [p["id"] for p in rows], index=None, placeholder="상품번호 선택",
                               format_func=lambda i: f"{i} · " + next(p["name"] for p in rows if p["id"] == i))
            if pid:
                detail(next(p for p in rows if p["id"] == pid))

    bulk_register()


def detail(p):
    a, b, c = st.columns([1, 1.4, 1.4])
    a.image(str(S.image_path(p["id"])), width=200)
    with b:
        st.markdown(f"**{p['name']}**  \n상품번호 {p['id']} · {p['price']:,}원 · 재고 {p['stock']}")
        st.markdown(badge(p["ai"]["decision"]) + f" <span class='ai-reason'>{p['ai']['reason']}</span>",
                    unsafe_allow_html=True)
        st.markdown(f"- 카테고리: **{S.cat_label(p['category'])}** ({p['source']})\n- 판매상태: {p['status']} · 검수: {p['review']}"
                    + ("\n- ⚠ 데모 모드에서 생성된 값" if p["ai"]["mode"] == "demo" else ""))
        st.markdown("**변경 이력**  \n" + "  \n".join(f"· {h}" for h in p["history"]))
    with c:
        st.plotly_chart(prob_chart(np.array(p["ai"]["probs"]), height=190), width="stretch",
                        config={"displayModeBar": False}, key=f"detail_{p['id']}")


def bulk_register():
    """사용자 프로젝트의 Test 이미지로 일괄 등록 (셀러 행동은 정답 라벨로 시뮬레이션)"""
    meta_f = find_project_file("fashion_dataset/metadata.csv")
    with st.expander("🧪 테스트 데이터로 일괄 등록 (정책 동작 시뮬레이션)"):
        if meta_f is None:
            st.info("프로젝트 폴더에서 `fashion_dataset/metadata.csv`를 찾지 못했습니다. AI 분류 현황 → 모델 연결에서 "
                    "프로젝트 폴더를 지정하면, Test 이미지를 무작위로 뽑아 AI 분류 → 셀러 선택 → 검수 흐름을 한 번에 등록해 볼 수 있습니다.")
            return
        clf = get_classifier()
        st.markdown("Test 이미지를 무작위로 뽑아 등록합니다. 셀러 행동은 **정답 라벨**로 시뮬레이션합니다: "
                    "자동 입력 → 틀렸으면 셀러가 수정 / 추천 → 정답이 2개 안에 있으면 선택, 없으면 직접 선택 / 검수 → 정답 선택 후 검수 대기.")
        if clf.mode == "demo":
            st.warning("현재 데모 모드라 AI 결과가 시뮬레이션 값입니다. 실제 모델을 연결하면 실제 예측으로 등록됩니다.")
        n = st.slider("등록할 이미지 수", 5, 100, 20, 5)
        if st.button("일괄 등록 실행", type="primary"):
            meta = pd.read_csv(meta_f, encoding="utf-8-sig")
            test = meta[meta["split"] == "test"].sample(n, random_state=np.random.randint(1e9))
            bar = st.progress(0.0, "등록 중...")
            for k, (_, r) in enumerate(test.iterrows()):
                img = Image.open(meta_f.parent / r["image_path"]).convert("RGB")
                pred = clf.predict(img)
                true = r["category"]
                t1, t2 = CLASSES[pred.top[0]], CLASSES[pred.top[1]]
                if pred.decision == "auto":
                    cat, src = (t1, "AI 자동 입력") if t1 == true else (true, "셀러 수정")
                elif pred.decision == "recommend":
                    cat, src = (true, "AI 추천 선택") if true in (t1, t2) else (true, "셀러 직접 선택")
                else:
                    cat, src = true, "셀러 직접 선택"
                S.add_product(img, f"[테스트] {r['subcategory']} {r['image_id'][-6:]}", 29000, 100, "", pred, cat, src,
                              true_label=true)
                bar.progress((k + 1) / n, f"등록 중... {k + 1}/{n}")
            st.toast(f"{n}개 등록 완료")
            st.rerun()


# ================================================================== 카테고리 검수 (운영자)
def page_review():
    page_title("카테고리 검수", "AI 확신도가 낮거나 의류가 아닌 것으로 판단된 상품을 운영자가 확인하는 화면입니다.",
               ["검수 기준: 보정 확신도 < 0.70 또는 Train 유사도 < 0.844"])
    products = S.load()
    pending = [p for p in products if p["review"] == "검수 대기"]
    done = [p for p in products if p["review"] in ("검수 완료", "반려")]
    tab1, tab2 = st.tabs([f"검수 대기 ({len(pending)})", f"처리 완료 ({len(done)})"])
    with tab1:
        if not pending:
            st.markdown("<div class='pc-empty'>검수 대기 중인 상품이 없습니다 🎉</div>", unsafe_allow_html=True)
        for p in pending:
            with st.container(border=True, key=f"rv_{p['id']}"):
                a, b, c, d = st.columns([0.8, 1.6, 1.3, 1.3])
                a.image(str(S.image_path(p["id"])), width=200)
                with b:
                    st.markdown(f"**{p['name']}**  \n<span class='pc-sub'>상품번호 {p['id']} · {p['created']}</span>",
                                unsafe_allow_html=True)
                    st.markdown(badge(p["ai"]["decision"]) + f"<br><span class='ai-reason'>{p['ai']['reason']}</span>",
                                unsafe_allow_html=True)
                    st.markdown(f"셀러 선택: **{S.cat_label(p['category'], False)}**"
                                + (f" · 정답(테스트): {S.SHORT.get(p['true_label'], '-')}" if p.get("true_label") else ""))
                with c:
                    st.plotly_chart(prob_chart(np.array(p["ai"]["probs"]), height=170), width="stretch",
                                    config={"displayModeBar": False}, key=f"rvc_{p['id']}")
                with d:
                    keys = list(S.CATEGORIES)
                    final = st.selectbox("최종 카테고리", keys, index=keys.index(p["category"]),
                                         format_func=S.cat_label, key=f"rvs_{p['id']}")
                    x, y = st.columns(2)
                    if x.button("승인", type="primary", key=f"ok_{p['id']}", width="stretch"):
                        S.update(p["id"], category=final, review="검수 완료", status="판매중",
                                 source="운영자 검수" if final != p["category"] else p["source"],
                                 note=f"운영자 검수 승인 · {S.cat_label(final, False)}")
                        st.toast(f"{p['id']} 승인 → 판매중")
                        st.rerun()
                    if y.button("반려", key=f"no_{p['id']}", width="stretch",
                                help="판매 불가 상품 (판매 중지)"):
                        S.update(p["id"], review="반려", status="판매 중지", note="운영자 검수 반려 · 판매 중지")
                        st.toast(f"{p['id']} 반려")
                        st.rerun()
    with tab2:
        if done:
            st.dataframe(pd.DataFrame([{
                "이미지": p["thumb"], "상품명": p["name"], "상품번호": p["id"], "AI": DECISION_LABEL[p["ai"]["decision"]],
                "AI 1순위": CLASS_KO[p["ai"]["top1"]], "최종 카테고리": S.cat_label(p["category"], False),
                "결과": p["review"], "판매상태": p["status"]} for p in done]), hide_index=True, width="stretch",
                row_height=60, column_config={"이미지": st.column_config.ImageColumn(width="small")})
        else:
            st.caption("처리 완료된 상품이 없습니다.")


# ================================================================== AI 분류 현황
def page_ai():
    page_title("AI 분류 현황", "카테고리 자동 분류 모델의 연결 상태, 정책, 등록 상품의 처리 결과를 확인하는 화면입니다.",
               ["08 서비스 정책 노트북 기준"])
    clf = get_classifier()
    products = S.load()

    with st.container(border=True, key="card_model"):
        st.markdown("<div class='card-h'>모델 연결</div>", unsafe_allow_html=True)
        a, b = st.columns([1.3, 1])
        with a:
            st.markdown(("✅ **실제 모델로 분류 중** (ResNet18 · LS 0.2 + Dropout 0.3 · Seed 42)" if clf.mode == "model"
                         else "🟡 **데모 모드** — 모델 파일을 찾지 못해 시뮬레이션 값으로 화면 흐름만 보여줍니다."))
            for m in clf.messages:
                st.caption("· " + m)
            path = st.text_input("프로젝트 폴더 (노트북을 실행한 폴더, 예: C:\\cv_project)",
                                 value=st.session_state.get("project_dir", ""), key="pd_input")
            if st.button("연결 다시 시도"):
                st.session_state["project_dir"] = path.strip()
                _cached.clear()
                st.session_state.pop("pred_cache", None)
                st.rerun()
        with b:
            rows = []
            for rel in CKPT_CANDIDATES + [POLICY_FILE, FEATS_FILE, "fashion_dataset/metadata.csv",
                                          "results/final/test_probs_final.npy"]:
                f = find_project_file(rel)
                rows.append(("✅" if f else "—", rel))
            st.dataframe(pd.DataFrame(rows, columns=["", "찾는 파일"]), hide_index=True, width="stretch")
            st.caption("검색 위치: " + " · ".join(str(d) for d in project_dirs()))

    with st.container(border=True, key="card_policy"):
        st.markdown("<div class='card-h'>분류 정책</div>", unsafe_allow_html=True)
        P = clf.policy
        cols = st.columns(4)
        items = [("ood", "의류 아님 → 검수", f"Train 유사도 < {P['ood_threshold']:.3f}", "Test 오경보 1.0%"),
                 ("auto", "자동 입력", f"보정 확신도 ≥ {P['t_auto']}", "Test 78.4% · 정확도 99.1%"),
                 ("recommend", "추천 (상위 2개)", f"{P['t_review']} ~ {P['t_auto']}", "Test 16.7% · 상위2 97.0%"),
                 ("review", "검수 요청", f"< {P['t_review']}", "Test 4.9%")]
        for col, (k, t, rule, exp) in zip(cols, items):
            col.markdown(f"<div class='pol pol-{k}'>{badge(k, t)}<div class='pol-rule'>{rule}</div>"
                         f"<div class='pol-exp'>{exp}</div></div>", unsafe_allow_html=True)
        st.caption(f"확신도 보정: Temperature Scaling T = {P['temperature']} · 셀러는 모든 경우에 카테고리를 직접 수정할 수 있음")

    with st.container(border=True, key="card_stats"):
        st.markdown(f"<div class='card-h'>등록 상품 처리 결과 ({len(products)}개)</div>", unsafe_allow_html=True)
        if not products:
            st.caption("등록된 상품이 없습니다.")
            return
        df = pd.DataFrame([{"decision": p["ai"]["decision"], "top1": p["ai"]["top1"], "category": p["category"],
                            "source": p["source"], "true": p.get("true_label"), "conf": p["ai"]["conf"],
                            "mode": p["ai"]["mode"]} for p in products])
        if (df["mode"] == "demo").any():
            st.caption(f"⚠ {int((df['mode'] == 'demo').sum())}개 상품은 데모 모드(시뮬레이션 값)로 등록됨")
        c = st.columns(4)
        order = ["auto", "recommend", "review", "ood"]
        for col, k in zip(c, order):
            n = int((df["decision"] == k).sum())
            col.markdown(f"<div class='kpi'><div class='kpi-label'>{ICON[k]} {DECISION_LABEL[k]}</div>"
                         f"<div class='kpi-value'>{n / len(df):.1%}</div><div class='kpi-sub'>{n}개</div></div>",
                         unsafe_allow_html=True)
        l, r = st.columns(2)
        with l:
            fig = go.Figure()
            for k in order:
                fig.add_bar(y=["처리 분포"], x=[(df["decision"] == k).mean() * 100], name=DECISION_LABEL[k],
                            orientation="h", marker=bar_marker(STATUS[k]),
                            hovertemplate=DECISION_LABEL[k] + " %{x:.1f}%<extra></extra>")
            fig.update_layout(barmode="stack")
            fig.update_xaxes(range=[0, 100], title="%")
            st.plotly_chart(style(fig, height=170), width="stretch")
            auto = df[df["decision"] == "auto"]
            rec = df[df["decision"] == "recommend"]
            rows = [("자동 입력 중 셀러가 수정", f"{(auto['source'] == '셀러 수정').mean():.1%}" if len(auto) else "-"),
                    ("추천 중 AI 추천을 선택", f"{(rec['source'] == 'AI 추천 선택').mean():.1%}" if len(rec) else "-"),
                    ("검수 대기", f"{sum(p['review'] == '검수 대기' for p in products)}건")]
            st.dataframe(pd.DataFrame(rows, columns=["지표", "값"]), hide_index=True, width="stretch")
        with r:
            lab = df.dropna(subset=["true"])
            if len(lab):
                rows = []
                for k in order:
                    s = lab[lab["decision"] == k]
                    if len(s):
                        rows.append((DECISION_LABEL[k], len(s), f"{(s['top1'] == s['true']).mean():.1%}",
                                     f"{(s['category'] == s['true']).mean():.1%}"))
                st.markdown("**테스트 데이터 등록분 정확도**")
                st.dataframe(pd.DataFrame(rows, columns=["구간", "상품", "AI 1순위 정확도", "최종 카테고리 정확도"]),
                             hide_index=True, width="stretch")
                st.caption("최종 카테고리 = 셀러 선택·검수까지 반영된 결과")
            fig = go.Figure()
            for k, (cls) in enumerate(CLASSES):
                s = df[df["category"] == cls]
                fig.add_bar(x=[CLASS_KO[cls]], y=[len(s)], name=CLASS_KO[cls], marker=bar_marker(CLASS_COLOR[cls]),
                            hovertemplate="%{x}: %{y}개<extra></extra>")
            other = df[~df["category"].isin(CLASSES)]
            if len(other):
                fig.add_bar(x=["기타(신발·가방 등)"], y=[len(other)], name="기타", marker=bar_marker(NEUTRAL))
            fig.update_yaxes(title="상품 수")
            st.plotly_chart(style(fig, height=230, legend=False, title="최종 카테고리별 상품 수"),
                            width="stretch")


PAGES = {"register": page_register, "list": page_list, "review": page_review, "ai": page_ai}


def render():
    header()
    products = S.load()
    side, main = st.columns([1, 4.3], gap="medium")
    with side:
        sidebar_menu(products)
    with main:
        with st.container(key="pc_main"):
            PAGES[st.session_state.get("poc_page", "register")]()
