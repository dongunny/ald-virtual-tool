"""web/build_simulator.py — 웹 시뮬레이터(docs/index.html)를 만든다.

브라우저에서 돌리는 계산은 vtool/equipment.py·purge.py 의 식을 그대로 옮긴 것이다.
공정 모델(홀 내부 확산-반응)은 브라우저에서 풀기 무거우므로, 파이썬으로 미리 계산한 두 가지만 넘긴다.
    1) 웨이퍼별 '필요한 노출량'의 로그 정규 근사 (입고 구조·표면 변동 2만 장에서 맞춤)
    2) 노출량 / 필요한 노출량 비율에 따른 바닥 커버리지 곡선 (기준 구조)
실행: python web/build_simulator.py   →  docs/index.html
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import ald_model_fast as M  # noqa: E402
from vtool import purge as PG  # noqa: E402
from vtool.equipment import FAULTS, NOMINAL, SENSOR, SIGMA, molar_mass, nominal_required_exposure, required_exposure, sample_state  # noqa: E402


def main():
    st = sample_state(20_000, np.random.default_rng(404))
    ln = np.log(required_exposure(st))
    d_nom = nominal_required_exposure()
    x = np.logspace(np.log10(0.05), np.log10(4.0), 160)
    cov = M.simulate_batch(NOMINAL["AR"], x * d_nom, NOMINAL["s0"], NOMINAL["q"], molar_mass(), NOMINAL["T_wafer"])["cov_bottom"]
    with open(os.path.join(ROOT, "results", "fdc.json"), encoding="utf-8") as f:
        h = json.load(f)["calibration"]["mewma"]["threshold"]
    params = {
        "nominal": NOMINAL, "sigma": SIGMA, "sensor": SENSOR,
        "fault_max": {k: v["max"] for k, v in FAULTS.items()},
        "vp": {"A": float(__import__("vtool.equipment", fromlist=["_VP_A"])._VP_A),
               "B": float(__import__("vtool.equipment", fromlist=["_VP_B"])._VP_B)},
        "dreq": {"mu": float(ln.mean()), "sd": float(ln.std()), "nominal": d_nom},
        "cov_curve": {"x": x.round(5).tolist(), "cov": cov.round(5).tolist()},
        "purge": {"tau_slow": PG.TAU_SLOW_S, "a_slow": PG.A_SLOW, "spec": PG.P_RES_SPEC, "tau_jitter": PG.TAU_JITTER},
        "mewma": {"lambda": 0.1, "h_10": h},
    }
    tpl = open(os.path.join(ROOT, "web", "simulator_template.html"), encoding="utf-8").read()
    html = tpl.replace("/*__PARAMS__*/null", json.dumps(params, ensure_ascii=False))
    out = os.path.join(ROOT, "docs", "index.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print("작성:", out, f"({len(html) / 1024:.0f} KB)", " 필요한 노출량 로그 정규:", round(float(ln.mean()), 4), round(float(ln.std()), 4))


if __name__ == "__main__":
    main()
