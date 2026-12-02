"""vtool — ALD 가상 장비 분석에 쓰는 공통 모듈 묶음.

    equipment.py  장비 상태(밸브·소스·게이지·유량·히터) → 노출량 → 바닥 커버리지, 가상 장비 로그
    stats.py      Sobol 민감도, 공정능력지수, EWMA/MEWMA 관리도
    plotting.py   그림 공통 스타일
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
for _d in (DATA, FIG, RES):
    os.makedirs(_d, exist_ok=True)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SPEC = 0.95          # 바닥 커버리지 규격 하한 (경진대회 설계 기준)
NOTE = "모델 기반 가상 데이터 (실측 아님)"


def save_json(name, obj):
    """results/ 폴더에 요약 수치를 저장한다. 보고서의 모든 숫자는 이 파일들에서 나온다."""
    path = os.path.join(RES, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_tolist)
    return path


def load_json(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def _tolist(o):
    import numpy as np
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
