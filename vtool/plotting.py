"""그림 공통 스타일. 모든 그림이 같은 색·선 굵기·글꼴을 쓰도록 여기서만 정한다.

색 규칙
    - 범주(계열 구분): BLUE → ORANGE → AQUA → YELLOW 순서 고정 (색각 이상 구분 검사를 통과한 순서)
    - 크기(연속값): 파랑 한 색의 밝기 단계 (SEQ)
    - 기준 대비 ±: 파랑-회색-빨강 (DIV)
    - 규격선·불량 표시: CRIT (상태색. 계열 색으로 쓰지 않는다)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY = "#9a9a9a"            # 맥락용(강조하지 않는 계열)
CRIT = "#dc3c3d"            # 규격선·불량
INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div_blue_red", ["#1b64be", "#84b9f3", "#efefef", "#f29a9a", "#c62f30"])


def _korean_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR"):
        if cand in names:
            return cand
    return "DejaVu Sans"   # 한글 글꼴이 없으면 한글이 깨질 수 있다


def setup():
    plt.rcParams.update({
        "font.family": _korean_font(), "axes.unicode_minus": False,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 10, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "xtick.major.size": 0, "ytick.major.size": 0, "lines.linewidth": 2.0, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.fontsize": 9, "figure.dpi": 100, "savefig.dpi": 200,
        "savefig.bbox": "tight", "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def save(fig, name):
    import os
    from . import FIG
    path = os.path.join(FIG, name)
    fig.savefig(path)
    plt.close(fig)
    return path


def note(fig, text="모델 기반 가상 데이터 (실측 아님)"):
    """모든 그림 왼쪽 아래에 가상 데이터임을 밝힌다."""
    fig.text(0.01, -0.02, text, fontsize=8, color=INK2, ha="left", va="top")
