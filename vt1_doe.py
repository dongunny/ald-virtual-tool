"""vt1_doe.py — 가상 실험계획(DOE): 변수 6개를 라틴 하이퍼큐브(LHS)로 뽑아 반주기 계산을 반복한다.

변수 범위와 난수 씨앗은 경진대회 패키지에 추가했던 run6_doe.py 와 같게 두었다.
같은 조건표로 두 구현(v7, 배치판)의 95 % 통과율을 비교할 수 있다.

입력 변수 (precursor 열은 TMA / H2O 구분)
    AR      종횡비                 10 ~ 100     균등
    d_nm    홀 지름 [nm]           60 ~ 140     균등
    p_Pa    전구체 분압 [Pa]       10 ~ 40      균등
    t_s     펄스 시간 [s]          0.02 ~ 1.0   로그 균등
    s0      부착계수               전구체별 Arts(2019) 범위, 로그 균등
    q       사이트 밀도 [m^-2]     3e18 ~ 5e18  균등
출력: data/doe_runs.csv (한 줄 = 실험 1회), results/doe.json
"""
import argparse
import time

import numpy as np
import pandas as pd
from scipy.stats import qmc

import ald_model_fast as M
from vtool import DATA, NOTE, SPEC, save_json

RANGES = [
    ("AR", 10.0, 100.0, "lin"),
    ("d_nm", 60.0, 140.0, "lin"),
    ("p_Pa", 10.0, 40.0, "lin"),
    ("t_s", 0.02, 1.0, "log"),
    ("s0", None, None, "log"),
    ("q", 3e18, 5e18, "lin"),
]


def bounds_for(prec):
    lo, hi = M.PRECURSORS[prec]["s0_range"]
    return [(n, lo if n == "s0" else a, hi if n == "s0" else b, s) for n, a, b, s in RANGES]


def sample(prec, n, seed):
    u = qmc.LatinHypercube(d=len(RANGES), seed=seed).random(n)
    cols = {}
    for j, (name, lo, hi, scale) in enumerate(bounds_for(prec)):
        cols[name] = np.exp(np.log(lo) + u[:, j] * (np.log(hi) - np.log(lo))) if scale == "log" else lo + u[:, j] * (hi - lo)
    df = pd.DataFrame(cols)
    df.insert(0, "precursor", prec)
    return df


def run(df):
    """조건표 df 를 계산해 결과 열을 붙인다. 홀 지름 d_nm 은 모델 식에 따로 들어가지 않는다(AR 로만 반영)."""
    out = []
    for prec, g in df.groupby("precursor", sort=False):
        Mm = M.PRECURSORS[prec]["M"]
        ex = g["p_Pa"].to_numpy() * g["t_s"].to_numpy()
        r = M.simulate_batch(g["AR"].to_numpy(), ex, g["s0"].to_numpy(), g["q"].to_numpy(), Mm)
        g = g.copy()
        g["cov_bottom"], g["cov_top"], g["cov_mean"] = r["cov_bottom"], r["cov_top"], r["cov_mean"]
        g["step_cov"] = g["cov_bottom"] / g["cov_top"].clip(lower=1e-12)
        g["exposure_Pa_s"] = ex
        g["tau"] = M.tau_from_exposure(ex, g["s0"].to_numpy(), g["q"].to_numpy(), Mm)
        g["phi2"] = 3.0 * g["s0"] * g["AR"] ** 2
        g["pass95"] = (g["cov_bottom"] >= SPEC).astype(int)
        out.append(g)
    return pd.concat(out)


def main():
    ap = argparse.ArgumentParser(description="ALD 가상 DOE")
    ap.add_argument("--n", type=int, default=1500, help="전구체별 실험 횟수")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.time()
    df = pd.concat([sample("TMA", args.n, args.seed), sample("H2O", args.n, args.seed + 1)], ignore_index=True)
    df = run(df)
    df.insert(0, "run_id", np.arange(len(df)))
    df.to_csv(f"{DATA}/doe_runs.csv", index=False, float_format="%.6g")

    res = {"note": NOTE, "n_runs": len(df), "seed": args.seed, "spec": SPEC, "wall_time_s": round(time.time() - t0, 1),
           "pass_rate": {p: float(g["pass95"].mean()) for p, g in df.groupby("precursor")},
           "monotonic_violations": int((df["cov_bottom"] > df["cov_top"] + 1e-9).sum()),
           "spearman": {p: g[["AR", "d_nm", "p_Pa", "t_s", "s0", "q"]].corrwith(g["cov_bottom"], method="spearman").round(3).to_dict()
                        for p, g in df.groupby("precursor")}}
    save_json("doe.json", res)
    print(f"{len(df)}회 계산, {res['wall_time_s']}초")
    for p, v in res["pass_rate"].items():
        print(f"  {p}: 바닥 커버리지 95% 통과율 {v:.1%}   스피어만 상관 {res['spearman'][p]}")
    print("  바닥 > 입구 위반:", res["monotonic_violations"])


if __name__ == "__main__":
    main()
