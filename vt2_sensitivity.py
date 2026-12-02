"""vt2_sensitivity.py — 무엇이 바닥 커버리지를 흔드는가.

1) Sobol 전역 민감도 (전구체별, DOE 탐색 범위 전체)
2) 같은 분석을 운전점 주변 ±10 % 로 다시: 범위를 어떻게 잡느냐에 따라 순위가 바뀌는지 확인
3) 무차원화 확인: 노출량을 '필요한 노출량'으로 나누면 6개 변수의 결과가 한 띠로 모이는지
결과: results/sensitivity.json, figures/fig2_sensitivity.png, figures/fig3_collapse.png
"""
import numpy as np
import pandas as pd

import ald_model_fast as M
from vt1_doe import bounds_for
from vtool import DATA, NOTE, save_json
from vtool import plotting as P
from vtool.equipment import NOMINAL, nominal_required_exposure
from vtool.stats import sobol_indices

N_BASE = 4096   # Sobol 기본 표본 수 (모델 호출은 N_BASE x 8)
LABEL = {"AR": "종횡비 AR", "d_nm": "홀 지름", "p_Pa": "분압", "t_s": "펄스 시간", "s0": "부착계수", "q": "사이트 밀도"}


def model_fn(prec):
    Mm = M.PRECURSORS[prec]["M"]

    def f(X):   # 열 순서: AR, d_nm, p_Pa, t_s, s0, q
        return M.simulate_batch(X[:, 0], X[:, 2] * X[:, 3], X[:, 4], X[:, 5], Mm)["cov_bottom"]
    return f


def pack(s):
    return {n: {"S1": float(a), "ST": float(b), "ST_ci": [float(lo), float(hi)]}
            for n, a, b, lo, hi in zip(s["names"], s["S1"], s["ST"], s["ST_lo"], s["ST_hi"])}


def main():
    P.setup()
    res = {"note": NOTE}

    # 1) 탐색 범위 전체
    wide = {p: sobol_indices(model_fn(p), bounds_for(p), n_base=N_BASE, seed=11) for p in ("TMA", "H2O")}
    res["sobol_wide"] = {p: pack(s) for p, s in wide.items()}
    res["n_eval_each"] = wide["TMA"]["n_eval"]

    # 2) 운전점 ±10 % (TMA, AR 80, 20 Pa, 바닥 커버리지가 정확히 95 % 가 되는 펄스 시간)
    t_nom = nominal_required_exposure() / 20.0
    centre = {"AR": NOMINAL["AR"], "d_nm": NOMINAL["d_nm"], "p_Pa": 20.0, "t_s": t_nom, "s0": NOMINAL["s0"], "q": NOMINAL["q"]}
    local_bounds = [(n, 0.9 * centre[n], 1.1 * centre[n], "lin") for n in centre]
    local = sobol_indices(model_fn("TMA"), local_bounds, n_base=N_BASE, seed=12)
    res["sobol_local"] = {"centre": centre, "rel_range": 0.10, "indices": pack(local)}

    # 3) 무차원화: 노출량 / 필요한 노출량
    d = pd.read_csv(f"{DATA}/doe_runs.csv")
    d["req"] = np.nan
    for prec, g in d.groupby("precursor"):
        d.loc[g.index, "req"] = M.required_exposure(g["AR"].to_numpy(), g["s0"].to_numpy(), g["q"].to_numpy(),
                                                    M.PRECURSORS[prec]["M"])
    d["ratio"] = d["exposure_Pa_s"] / d["req"]
    d.to_csv(f"{DATA}/doe_runs.csv", index=False, float_format="%.6g")
    misclass = int(((d["ratio"] >= 1) != (d["cov_bottom"] >= 0.95)).sum())
    # 필요한 노출량의 근사 설계식: 반응 항 + 확산 항  D95 ≈ q sqrt(2 pi m k T) (ln20 / s0 + 1.5 AR^2)
    unit = d["q"] * d["precursor"].map(lambda p: float(M.impingement_factor(M.PRECURSORS[p]["M"])))
    approx = unit * (np.log(20.0) / d["s0"] + 1.5 * d["AR"] ** 2)
    rel = approx / d["req"] - 1.0
    res["collapse"] = {
        "pass_fail_mismatch_using_ratio": misclass,
        "exposure_range_of_failing_runs_Pa_s": [float(d.loc[d["pass95"] == 0, "exposure_Pa_s"].min()),
                                                float(d.loc[d["pass95"] == 0, "exposure_Pa_s"].max())],
        "exposure_range_of_passing_runs_Pa_s": [float(d.loc[d["pass95"] == 1, "exposure_Pa_s"].min()),
                                                float(d.loc[d["pass95"] == 1, "exposure_Pa_s"].max())],
        "design_formula": "D95 = q*sqrt(2*pi*m*k*T)*(ln20/s0 + 1.5*AR^2)",
        "design_formula_rel_err": {"mean": float(rel.mean()), "min": float(rel.min()), "max": float(rel.max())},
    }

    # ---------------- 그림 2: 민감도
    fig, ax = P.plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    order = ["t_s", "AR", "p_Pa", "s0", "q", "d_nm"]
    for a, s, title in ((ax[0], wide["TMA"], "탐색 범위 전체 (펄스 시간 50배, 종횡비 10배)"),
                        (ax[1], local, "운전점 주변, 모든 변수 ±10 %")):
        idx = [s["names"].index(n) for n in order]
        y = np.arange(len(order))[::-1]
        st, s1 = s["ST"][idx], s["S1"][idx]
        a.barh(y, st, height=0.42, color=P.BLUE)
        a.plot(s1, y, "|", color=P.INK, ms=16, mew=2)
        for yi, v in zip(y, st):
            a.text(v + 0.015, yi, f"{v:.2f}", va="center", fontsize=9)
        a.set_yticks(y)
        a.set_yticklabels([LABEL[n] for n in order])
        a.set_xlim(0, 1.0)
        a.set_xlabel("바닥 커버리지 분산에 대한 기여 (Sobol 지수)")
        a.set_title(title)
        a.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ax[1].legend(handles=[Patch(color=P.BLUE, label="총 지수 (교호작용 포함)"),
                          Line2D([], [], marker="|", ls="", color=P.INK, ms=12, mew=2, label="1차 지수 (단독 기여)")],
                 loc="lower right")
    P.note(fig, "모델 기반 가상 데이터 (실측 아님) · TMA 반주기 · 모델 호출 각 32,768회")
    P.save(fig, "fig2_sensitivity.png")

    # ---------------- 그림 3: 무차원화
    fig, ax = P.plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    groups = [("종횡비 10~40", d["AR"] < 40, P.BLUE), ("종횡비 40~70", (d["AR"] >= 40) & (d["AR"] < 70), P.ORANGE),
              ("종횡비 70~100", d["AR"] >= 70, P.AQUA)]
    for a, col, xl, title in ((ax[0], "exposure_Pa_s", "노출량 = 분압 × 시간 [Pa·s]", "노출량만으로는 흩어진다"),
                              (ax[1], "ratio", "노출량 / 그 구조에 필요한 노출량", "필요한 노출량으로 나누면 합격선이 1로 모인다")):
        for name, m, c in groups:
            a.scatter(d.loc[m, col], d.loc[m, "cov_bottom"], s=7, color=c, alpha=0.55, lw=0, label=name)
        a.axhline(0.95, color=P.CRIT, lw=1.2)
        a.set_xscale("log")
        a.set_xlabel(xl)
        a.set_title(title)
    ax[0].set_ylabel("홀 바닥 커버리지")
    ax[0].text(0.21, 0.965, "규격 0.95", color=P.CRIT, fontsize=8.5, va="bottom")
    ax[1].axvline(1.0, color=P.AXIS, lw=1.0)
    leg = ax[0].legend(loc="lower right", markerscale=2.5)
    for h in leg.legend_handles:
        h.set_alpha(1.0)
    P.note(fig, "모델 기반 가상 데이터 (실측 아님) · DOE 3,000회 (TMA·H2O)")
    P.save(fig, "fig3_collapse.png")

    save_json("sensitivity.json", res)
    for key, s in (("탐색 범위 TMA", wide["TMA"]), ("탐색 범위 H2O", wide["H2O"]), ("운전점 ±10% TMA", local)):
        rank = sorted(zip(s["names"], s["ST"]), key=lambda x: -x[1])
        print(f"{key:16s}:", "  ".join(f"{LABEL[n]} {v:.2f}" for n, v in rank))
    print("무차원화:", res["collapse"])


if __name__ == "__main__":
    main()
