"""
패션 상품 이미지 기반 의류 유형 분류 — Streamlit 대시보드
  [모델링]  01 ~ 08 노트북 결과를 단계별로 시각화
  [POC]     파트너센터 상품 등록 화면에서 이미지 기반 카테고리 자동 분류 (자동 입력 / 추천 / 검수)

실행:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="의류 유형 분류 대시보드", page_icon="👗", layout="wide",
                   initial_sidebar_state="collapsed")

from core import modeling, poc_ui  # noqa: E402

CSS = """
<style>
:root { --ink:#191919; --ink2:#666; --line:#e6e8eb; --bg:#f5f6f8; --blue:#3a6ff7; }
html, body, [class*="css"] { font-family: Pretendard, 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif; }
[data-testid="stHeader"] { display: none; }
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1500px; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none; }

/* ---------- 상단 전환 버튼 (모델링 / POC) ---------- */
.st-key-topnav { border-bottom: 1px solid var(--line); padding-bottom: 10px; margin-bottom: 6px; }
.st-key-topnav button { border-radius: 8px; font-weight: 700; padding: 6px 18px; border: 2px solid var(--ink); }
.st-key-topnav button[kind="primary"] { background: var(--ink); color: #fff; }
.app-title { font-size: 15px; color: var(--ink2); padding-top: 10px; text-align: right; }
.app-title b { color: var(--ink); }

/* ---------- 모델링 ---------- */
.st-key-stepnav button { font-size: 13px; padding: 4px 2px; border-radius: 8px; }
.page-h { margin: 14px 0 10px; display: flex; align-items: baseline; gap: 12px; }
.page-t { font-size: 24px; font-weight: 800; color: var(--ink); }
.page-nb { font-size: 13px; color: var(--ink2); background: #f0f2f5; padding: 2px 8px; border-radius: 6px; }
.sec-title { font-size: 16px; font-weight: 700; color: var(--ink); margin: 18px 0 4px; }
.kpi { background: #fff; border: 1px solid var(--line); border-radius: 12px; padding: 12px 14px; height: 100%; }
.kpi-label { font-size: 12.5px; color: var(--ink2); }
.kpi-value { font-size: 24px; font-weight: 800; color: var(--ink); line-height: 1.3; }
.kpi-sub { font-size: 12px; color: var(--ink2); }
.hero { background: linear-gradient(120deg,#eef4ff,#fff); border: 1px solid #dbe6ff; border-radius: 14px;
        padding: 18px 22px; margin-bottom: 12px; }
.hero-k { font-size: 12px; font-weight: 700; color: #257de0; letter-spacing: .04em; }
.hero-t { font-size: 20px; font-weight: 800; color: var(--ink); margin: 4px 0; }
.hero-s { font-size: 14px; color: var(--ink2); }
.flow { background: #fff; border: 1px solid var(--line); border-radius: 12px; padding: 10px; text-align: center;
        min-height: 112px; }
.flow-n { font-size: 18px; font-weight: 800; color: #257de0; }
.flow-t { font-size: 14px; font-weight: 700; color: var(--ink); margin: 2px 0; }
.flow-s { font-size: 12px; color: var(--ink2); white-space: pre-line; }

/* ---------- POC: 파트너센터 ---------- */
.pc-header { background: #1e1f23; color: #fff; border-radius: 10px; padding: 10px 18px; display: flex;
             align-items: center; gap: 22px; margin: 4px 0 14px; font-size: 13px; }
.pc-logo { font-size: 15px; white-space: nowrap; }
.pc-mark { color: #ffd43b; }
.pc-poc { background: #3a6ff7; font-size: 10px; padding: 1px 6px; border-radius: 4px; margin-left: 6px; }
.pc-notice { color: #c9ccd3; flex: 1; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
.pc-right { display: flex; gap: 14px; color: #c9ccd3; white-space: nowrap; align-items: center; }
.hdr-pill { padding: 2px 8px; border-radius: 10px; font-size: 12px; }
.hdr-pill.ok { background: #143d22; color: #7be495; } .hdr-pill.demo { background: #4a3a10; color: #ffd166; }

.st-key-pc_side { background: #fff; border: 1px solid var(--line); border-radius: 12px; padding: 14px 10px; }
.st-key-pc_side [data-testid="stVerticalBlock"] { gap: 2px; }
.st-key-pc_side button { justify-content: flex-start; font-size: 13.5px; padding: 4px 12px; min-height: 34px; }
.st-key-pc_side button div, .st-key-pc_side button p { justify-content: flex-start; text-align: left; width: 100%; }
.st-key-card_img img { border: 1px solid #e6e8eb; border-radius: 6px; }
.st-key-pc_side button[kind="primary"] { background: #eef3ff; color: #2b5bd7; border: none; font-weight: 700; }
.st-key-pc_side button[kind="tertiary"] { color: #333; }
.pc-profile { text-align: center; padding-bottom: 10px; }
.pc-avatar { width: 56px; height: 56px; border-radius: 50%; background: #f1f3f6; margin: 0 auto; font-size: 30px;
             line-height: 56px; }
.pc-store { font-weight: 800; margin-top: 6px; }
.pc-store-link { font-size: 12px; color: var(--ink2); background: #f4f5f7; border-radius: 6px; display: inline-block;
                 padding: 2px 8px; margin-top: 4px; }
.pc-stat { border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); padding: 8px 4px; margin-bottom: 8px; }
.pc-stat div { display: flex; justify-content: space-between; font-size: 12.5px; padding: 2px 0; color: var(--ink2); }
.pc-stat b { color: var(--ink); } .pc-stat b.warn { color: #e8590c; }
.pc-group { font-size: 13px; font-weight: 700; color: #2b5bd7; padding: 6px 6px 2px; }
.pc-disabled { font-size: 13px; color: #9aa0a8; padding: 7px 10px; display: flex; justify-content: space-between;
               border-top: 1px solid #f3f4f6; }

.st-key-pc_main { background: var(--bg); border-radius: 12px; padding: 18px 20px; }
.pc-title { font-size: 22px; font-weight: 800; color: var(--ink); }
.pc-desc { font-size: 13px; color: var(--ink2); margin-top: 2px; }
.pc-links { margin: 6px 0 12px; } .pc-link { font-size: 12.5px; color: #3a6ff7; margin-right: 16px; }
.st-key-pc_main [data-testid="stVerticalBlockBorderWrapper"],
.st-key-pc_main [class*="st-key-card_"], .st-key-pc_main [class*="st-key-rv_"] { background: #fff; border-radius: 10px; }
.card-h { font-size: 16px; font-weight: 800; color: var(--ink); margin-bottom: 8px; }
.pc-sub { font-size: 12.5px; color: var(--ink2); font-weight: 400; margin-left: 6px; }
.pc-label { font-size: 13.5px; font-weight: 600; color: #333; margin: 4px 0 2px; padding-top: 6px; }
.pc-label .req { color: #f03e3e; margin-left: 2px; }
.pc-help { font-weight: 400; font-size: 12px; color: #8a9099; margin-left: 8px; }
.pc-empty { border: 1.5px dashed #d5d9de; border-radius: 10px; padding: 34px 10px; text-align: center; color: #8a9099;
            font-size: 14px; background: #fafbfc; }
.ai-box { border-radius: 10px; padding: 10px 12px; margin-bottom: 8px; border: 1px solid; }
.ai-auto { background: #effaf1; border-color: #b6e9c0; } .ai-recommend { background: #fff8e6; border-color: #ffe2a0; }
.ai-review { background: #fff3ec; border-color: #ffd0b5; } .ai-ood { background: #fdeeee; border-color: #f5b5b5; }
.badge { display: inline-block; font-size: 12.5px; font-weight: 700; padding: 3px 10px; border-radius: 999px;
         color: #191919; margin-right: 8px; }
.b-auto { background: #c9f2d1; } .b-recommend { background: #ffe49a; } .b-review { background: #ffd3bd; }
.b-ood { background: #f8c4c4; }
.ai-reason { font-size: 12.5px; color: #555; }
.pol { border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; background: #fff; }
.pol-rule { font-size: 15px; font-weight: 700; margin-top: 6px; } .pol-exp { font-size: 12px; color: var(--ink2); }
.st-key-pc_main .kpi { background: #fff; }

.st-key-smp_box { background: #f7f9ff; border: 1px solid #dfe7ff; border-radius: 10px; padding: 10px 12px; margin-bottom: 8px; }
.st-key-smp_box img { border-radius: 6px; border: 1px solid #e6e8eb; background: #fff; }
.st-key-smp_box button { min-height: 30px; padding: 2px 6px; font-size: 12.5px; }
.smp-cap { font-size: 11.5px; color: #333; line-height: 1.3; height: 34px; overflow: hidden; text-overflow: ellipsis; }
.smp-cap span { color: #8a9099; }
.smp-sel { background: #f7f9ff; border: 1px solid #dfe7ff; border-radius: 8px; padding: 8px 10px; font-size: 13px; }

/* ---------- VLM 탐색기 ---------- */
.vx-axis { font-size: 12.5px; font-weight: 700; color: var(--ink2); text-align: center; padding: 2px 0; }
.vx-row { padding-top: 34px; line-height: 1.3; }
[class*="st-key-vxt_"] button div, [class*="st-key-vxt_"] button [data-testid="stMarkdownContainer"] {
   justify-content: flex-start; text-align: left; width: 100%; }
[class*="st-key-vxt_"] button { min-height: 92px; border-radius: 12px; text-align: left; white-space: pre-line;
   align-items: flex-start; justify-content: flex-start; padding: 10px 14px; border: 1.5px solid var(--line); }
[class*="st-key-vxt_"] button p { text-align: left; margin: 0 0 2px; font-size: 12.5px; color: var(--ink2); }
[class*="st-key-vxt_"] button p:first-child { font-size: 15px; font-weight: 800; color: var(--ink); }
.st-key-vxt_both_ok_on button { background: #e8f6ec; border-color: #0aac23; }
.st-key-vxt_model_only_on button { background: #eef3ff; border-color: #257de0; }
.st-key-vxt_vlm_only_on button { background: #fff4e5; border-color: #f47230; }
.st-key-vxt_same_wrong_on button { background: #fdecec; border-color: #dc3c3d; }
.st-key-vxt_diff_wrong_on button { background: #f3f0fb; border-color: #6a4ce2; }
[class*="st-key-vxt_"][class*="_off"] button { background: #fafbfc; opacity: .75; }
.st-key-vx_filters { background: #f7f8fa; border: 1px solid var(--line); border-radius: 12px; padding: 12px; }
.st-key-vx_filters [data-testid="stWidgetLabel"] p { font-weight: 700; font-size: 13px; }
.vx-chip { display: inline-block; font-size: 11.5px; padding: 1px 8px; border-radius: 999px; background: #f0f2f5;
   color: #444; margin: 2px 4px 2px 0; }
.vx-chip.warn { background: #fff1e6; color: #b5480b; }
.vx-chip.on { background: #e7efff; color: #2b5bd7; font-size: 12.5px; padding: 3px 10px; margin: 6px 6px 4px 0; }
.vx-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); gap: 12px; margin-top: 6px; }
.vx-card { display: flex; gap: 10px; background: #fff; border: 1px solid var(--line); border-radius: 10px; padding: 8px;
   box-shadow: 0 1px 2px rgba(0,0,0,.03); }
.vx-img img, .vx-noimg { width: 120px; height: 120px; object-fit: contain; border-radius: 6px; background: #f4f5f7; }
.vx-noimg { display: flex; align-items: center; justify-content: center; font-size: 11px; color: #999; }
.vx-body { flex: 1; min-width: 0; font-size: 12.5px; line-height: 1.55; }
.vx-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 2px; }
.vx-id { font-family: ui-monospace, monospace; font-size: 11.5px; color: #888; }
.vx-grp { font-size: 11px; font-weight: 700; padding: 1px 7px; border-radius: 6px; color: #333; }
.vx-line b { color: var(--ink); }
.vx-chips { margin: 3px 0; }
.vx-reason { font-size: 12px; color: #555; font-style: italic; }
.vx-sub { font-size: 11px; color: #9aa0a8; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

with st.container(key="topnav"):
    a, b, _, t = st.columns([1, 1, 5, 4])
    view = st.session_state.get("view", "modeling")
    if a.button("모델링", type="primary" if view == "modeling" else "secondary", width="stretch"):
        st.session_state["view"] = "modeling"
        st.rerun()
    if b.button("POC", type="primary" if view == "poc" else "secondary", width="stretch"):
        st.session_state["view"] = "poc"
        st.rerun()
    t.markdown("<div class='app-title'><b>패션 상품 이미지 기반 의류 유형 분류</b> · ResNet18 전이학습</div>",
               unsafe_allow_html=True)

if st.session_state.get("view", "modeling") == "modeling":
    modeling.render()
else:
    poc_ui.render()
