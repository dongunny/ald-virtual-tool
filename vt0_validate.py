"""vt0_validate.py — 공정 모델(ald_model_fast)이 믿을 만한지 먼저 확인한다.

확인 항목
    1) 평면 한계      : 종횡비 → 0 이면 theta = 1 - exp(-tau) (Langmuir 흡착의 해석해)
    2) 독립 구현 비교 : 다른 적분기(scipy solve_ivp, BDF)로 같은 방정식을 풀어 바닥 커버리지 비교
    3) 확산 한계 스케일링 : 침투 깊이 ∝ 노출량^(1/2)
    4) Gordon(2003) 한계 : 부착계수가 크면 필요한 노출량이 Gordon 식으로 수렴
    5) 격자·시간 스텝 수렴 : 기본값(N=200, dtheta=0.02)의 오차
결과: results/validation.json, figures/fig1_validation.png
"""
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_banded

import ald_model_fast as M
from vtool import NOTE, save_json
from vtool import plotting as P


def reference_bottom(phi2, beta, tau_end, N=400):
    """독립 구현: 선 방법(method of lines) + 암시적 BDF 적분."""
    h = 1.0 / N

    def u_of(theta):
        sink = 1.0 - theta[1:]
        ab = np.zeros((3, N))
        ab[0, 1:] = -1.0
        ab[2, :-1] = -1.0
        ab[1] = 2.0 + h * h * phi2 * sink
        ab[1, -1] = 1.0 + h * (0.5 * h * phi2 + beta) * sink[-1]
        rhs = np.zeros(N)
        rhs[0] = 1.0
        return np.concatenate([[1.0], solve_banded((1, 1), ab, rhs)])

    sol = solve_ivp(lambda t, th: (1.0 - th) * u_of(th), (0.0, tau_end), np.zeros(N + 1),
                    method="BDF", rtol=1e-8, atol=1e-10)
    return sol.y[-1, -1]


def main():
    P.setup()
    out = {"note": NOTE, "defaults": {"N": M.N_DEFAULT, "dtheta_max": M.DTHETA_DEFAULT}}
    Mt, Mw = M.PRECURSORS["TMA"]["M"], M.PRECURSORS["H2O"]["M"]

    # 1) 평면 한계
    ex = np.logspace(-2, 1, 40)
    r = M.simulate_batch(1e-3, ex, 1e-3, 4e18, Mt)
    tau = M.tau_from_exposure(ex, 1e-3, 4e18, Mt)
    out["planar_max_abs_err"] = float(np.abs(r["cov_bottom"] - (1 - np.exp(-tau))).max())

    # 2) 독립 구현 비교
    cases = [(s0, AR, f) for s0 in (1.26e-4, 1e-3, 2e-3) for AR in (20.0, 60.0, 100.0) for f in (0.6, 1.0)]
    diffs = []
    for s0, AR, f in cases:
        phi2, beta = 3 * s0 * AR ** 2, 0.75 * s0 * AR
        d95 = M.required_exposure(AR, s0, 4e18, Mt)[0]
        tau_end = float(M.tau_from_exposure(f * d95, s0, 4e18, Mt))
        fast = M.simulate_batch(AR, f * d95, s0, 4e18, Mt)["cov_bottom"][0]
        diffs.append(abs(fast - reference_bottom(phi2, beta, tau_end)))
    out["independent_solver"] = {"n_cases": len(cases), "max_abs_diff": float(max(diffs)),
                                 "mean_abs_diff": float(np.mean(diffs))}

    # 3) 확산 한계: 침투 깊이(theta = 0.5 위치) vs 노출량
    s0d, ARd = 0.1, 300.0
    taus = np.logspace(1.0, 3.2, 12)                      # 전선이 홀 안에 머무는 구간
    th, _ = M.solve_dimensionless(np.full(taus.size, 3 * s0d * ARd ** 2), np.full(taus.size, 0.75 * s0d * ARd),
                                  taus, N=800, dtheta_max=0.02)
    zeta = np.linspace(0, 1, th.shape[1])
    depth = np.array([np.interp(0.5, row[::-1], zeta[::-1]) for row in th])
    ok = (depth > 0.03) & (depth < 0.9)
    slope = np.polyfit(np.log(taus[ok]), np.log(depth[ok]), 1)[0]
    out["penetration_slope"] = float(slope)

    # 4) Gordon 한계와 전구체별 필요한 노출량
    ARs = np.array([5, 10, 20, 30, 50, 70, 100, 150, 200], float)
    unit = 4e18 * M.impingement_factor(Mt)                # 단분자층 1개를 채우는 노출량 [Pa s]
    req = {
        "high": M.required_exposure(ARs, 0.1, 4e18, Mt) / unit,
        "TMA": M.required_exposure(ARs, 1e-3, 4e18, Mt) / unit,
        "H2O": M.required_exposure(ARs, 1.26e-4, 4e18, Mw) / (4e18 * M.impingement_factor(Mw)),
    }
    gordon = 1 + 4.75 * ARs + 1.5 * ARs ** 2
    ratio = req["high"] / gordon
    out["gordon"] = {"AR": ARs, "ratio_high_sticking": ratio,
                     "ratio_AR100": float(ratio[ARs == 100][0]), "ratio_AR200": float(ratio[ARs == 200][0])}
    d95 = {AR: float(M.required_exposure(AR, 1e-3, 4e18, Mt)[0]) for AR in (10.0, 50.0, 80.0, 100.0)}
    out["tma_required_exposure_Pa_s"] = d95
    out["tma_tmin_at_20Pa_s"] = {k: v / 20.0 for k, v in d95.items()}
    out["h2o_tmin_at_20Pa_s"] = {AR: float(M.required_exposure(AR, 1.26e-4, 4e18, Mw)[0]) / 20.0 for AR in (10.0, 100.0)}

    # 5) 수렴: 무작위 조건 300개
    rng = np.random.default_rng(7)
    B = 300
    AR = rng.uniform(10, 100, B)
    exr = rng.uniform(10, 40, B) * np.exp(rng.uniform(np.log(0.02), np.log(1.0), B))
    s0 = np.exp(rng.uniform(np.log(0.5e-3), np.log(2e-3), B))
    q = rng.uniform(3e18, 5e18, B)
    ref = M.simulate_batch(AR, exr, s0, q, Mt, N=800, dtheta_max=0.004)["cov_bottom"]
    conv = []
    for N, dth in ((50, 0.02), (100, 0.02), (200, 0.05), (200, 0.02), (400, 0.01)):
        t0 = time.time()
        c = M.simulate_batch(AR, exr, s0, q, Mt, N=N, dtheta_max=dth)["cov_bottom"]
        conv.append({"N": N, "dtheta_max": dth, "max_abs_err": float(np.abs(c - ref).max()),
                     "ms_per_run": round((time.time() - t0) / B * 1e3, 3)})
    out["convergence"] = conv
    out["default_max_abs_err"] = next(c["max_abs_err"] for c in conv if c["N"] == 200 and c["dtheta_max"] == 0.02)

    # ---------------- 그림
    fig, ax = P.plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw=dict(wspace=0.32))
    a = ax[0]
    a.plot(ARs, gordon, color=P.GRAY, lw=5, alpha=0.45, label="Gordon(2003) 해석식")
    a.plot(ARs, req["high"], color=P.BLUE, marker="o", ms=5, mec="white", mew=1.2, label="모델, 부착계수 0.1 (확산 한계)")
    a.plot(ARs, req["TMA"], color=P.ORANGE, marker="o", ms=5, mec="white", mew=1.2, label="모델, TMA (1.0e-3)")
    a.plot(ARs, req["H2O"], color=P.AQUA, marker="o", ms=5, mec="white", mew=1.2, label="모델, H2O (1.26e-4)")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("종횡비 AR"); a.set_ylabel("필요한 노출량 (단분자층 노출량의 배수)")
    a.set_title("부착계수가 크면 Gordon 식에 수렴")
    a.legend(loc="lower right", fontsize=8.5)
    a.set_ylim(40, 4e5)
    a.text(5, 1.15e5, "낮은 종횡비: 표면 반응이 느려\n확산 한계보다 더 필요", fontsize=8.5, color=P.INK2, va="center")
    b = ax[1]
    xs = taus[ok] / (3 * s0d * ARd ** 2 / 2)              # 확산 한계에서 바닥 도달 노출량 대비
    b.plot(xs, depth[ok], color=P.BLUE, marker="o", ms=5, mec="white", mew=1.2, label="모델 (theta = 0.5 위치)")
    b.plot(xs, np.sqrt(xs), color=P.GRAY, lw=5, alpha=0.45, label="기울기 1/2 (확산 전선)")
    b.set_xscale("log"); b.set_yscale("log")
    b.set_xlabel("노출량 / 바닥 도달 노출량"); b.set_ylabel("침투 깊이 / 홀 깊이")
    b.set_title(f"침투 깊이 ∝ 노출량^{slope:.2f}")
    b.legend(loc="upper left")
    P.note(fig)
    P.save(fig, "fig1_validation.png")

    save_json("validation.json", out)
    print("평면 한계 최대 오차      :", f"{out['planar_max_abs_err']:.1e}")
    print("독립 구현과 최대 차이    :", f"{out['independent_solver']['max_abs_diff']:.1e}")
    print("침투 깊이 기울기         :", f"{slope:.3f} (이론 0.5)")
    print("Gordon 대비 (AR 100/200) :", f"{out['gordon']['ratio_AR100']:.3f} / {out['gordon']['ratio_AR200']:.3f}")
    print("기본 설정 최대 오차      :", f"{out['default_max_abs_err']:.1e}")
    print("TMA 최소 펄스 @20 Pa     :", {k: round(v, 4) for k, v in out["tma_tmin_at_20Pa_s"].items()})


if __name__ == "__main__":
    main()
