"""공통 차트 스타일 (plotly). 색은 데이터 역할별로 고정 순서로 지정."""
import plotly.graph_objects as go

# 범주형 팔레트 (고정 순서, 순환하지 않음)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CLASS_COLOR = {"dress": SERIES[0], "jacket": SERIES[1], "pants": SERIES[2], "skirt": SERIES[3], "top": SERIES[4]}
# 상태 색 (자동 / 추천 / 검수 / 의류 아님) — 항상 아이콘·라벨과 함께 사용
STATUS = {"auto": "#0aac23", "recommend": "#fbb315", "review": "#f18a59", "ood": "#dc3c3d"}
NEUTRAL = "#b9bec7"
BLUE_SEQ = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
DIVERGING = [[0, "#ec4647"], [0.5, "#efefef"], [1, "#257de0"]]
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#ececec"


def style(fig: go.Figure, height: int = 360, legend: bool = True, title: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40 if title else 16, b=10),
        title=dict(text=title, font=dict(size=14, color=TEXT), x=0, xanchor="left") if title else None,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff",
        font=dict(family="Pretendard, 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif", size=12, color=TEXT),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color=TEXT2)),
        hoverlabel=dict(bgcolor="#ffffff", font=dict(color=TEXT), bordercolor="#d0d4da"),
        bargap=0.25, bargroupgap=0.08,
    )
    fig.update_xaxes(showgrid=False, linecolor="#d0d4da", tickfont=dict(color=TEXT2), title_font=dict(color=TEXT2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#d0d4da", tickfont=dict(color=TEXT2),
                     title_font=dict(color=TEXT2))
    return fig


def bar_marker(color):
    return dict(color=color, line=dict(color="#ffffff", width=2), cornerradius=4)
