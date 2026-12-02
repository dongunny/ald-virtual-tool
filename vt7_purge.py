"""vt7_purge.py — 펄스와 퍼지를 함께 정하기: 단차 피복과 기생 CVD 사이의 절충.

분압을 높이면 펄스는 짧아지지만, 밸브가 닫힌 뒤 남는 TMA 도 많아져 퍼지가 길어진다.
반주기 시간(펄스 + 퍼지)을 최소로 하면서 두 규격을 모두 Cpk 1.33 이상으로 지키는 분압을 찾는다.
    단차 피복 : 가장자리 홀 바닥 커버리지 >= 0.95  (vt4 와 같은 로그 마진)
공정능력은 백분위 방식(ISO 22514-2)으로 잰다. 잔류 분압의 로그 마진은 한쪽으로 기울어(왜도 약 -0.5)
정규분포 Cpk 가 꼬리 불량을 과소평가하기 때문이다.
    기생 CVD  : H2O 도입 시 잔류 TMA 분압 <= 0.02 Pa (가정 규격)
설계 조건 두 가지: 정상 펌프, 배기 성능 30 % 저하(다음 PM 직전 상태를 가정).
결과: results/purge.json, figures/fig11_purge.png
"""
import numpy as np

from vtool import NOTE, save_json
from vtool import plotting as P
from vtool.equipment import NOMINAL, delivered, required_exposure, sample_state
from vtool.purge import A_SLOW, P_RES_SPEC, TAU_SLOW_S, min_purge_nominal, residual_pressure
from vtool.stats import ppk_percentile_lower

N_WAFER = 20_000
CPK = 1.33
PRESSURES = np.array([5, 7.5, 10, 12.5, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 100], float)


def bisect(f, lo, hi, it=40):
    """f(x) 가 True 가 되는 가장 작은 x (f 는 x 에 대해 단조)."""
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if f(mid) else (mid, hi)
    return hi


def main():
    P.setup()
    rng = np.random.default_rng(31)
    st = sample_state(N_WAFER, rng)
    d_req = required_exposure(st)
    st_bad = dict(st, pump_eff=np.full(N_WAFER, 0.70))
    res = {"note": NOTE, "n_wafer": N_WAFER, "cpk_target": CPK, "p_res_spec_Pa": P_RES_SPEC,
           "tau_slow_s": TAU_SLOW_S, "a_slow": A_SLOW, "rows": []}

    def pulse_ok(p, t):
        d = delivered(p, t, st)
        return ppk_percentile_lower(np.log(d["dose_edge"] / d_req), 0.0) >= CPK

    def purge_ok(p, tp, s, seed):
        p_end = delivered(p, 1.0, s)["p_ss"]                      # 펄스 끝 분압 (펄스가 충분히 길어 정상상태)
        pr = residual_pressure(tp, s, p_end, np.random.default_rng(seed))
        return ppk_percentile_lower(np.log(P_RES_SPEC / pr), 0.0) >= CPK

    for p in PRESSURES:
        t_pulse = bisect(lambda t: pulse_ok(p, t), 0.01, 3.0)
        t_purge = bisect(lambda tp: purge_ok(p, tp, st, 5), 0.0, 2.0)
        t_purge_bad = bisect(lambda tp: purge_ok(p, tp, st_bad, 5), 0.0, 2.0)
        res["rows"].append({"p_Pa": float(p), "t_pulse_ms": 1e3 * t_pulse, "t_purge_ms": 1e3 * t_purge,
                            "t_purge_pumpdeg_ms": 1e3 * t_purge_bad,
                            "half_cycle_ms": 1e3 * (t_pulse + t_purge), "half_cycle_pumpdeg_ms": 1e3 * (t_pulse + t_purge_bad),
                            "t_purge_nominal_ms": 1e3 * min_purge_nominal(p)})
    rows = res["rows"]
    best = min(rows, key=lambda r: r["half_cycle_ms"])
    best_bad = min(rows, key=lambda r: r["half_cycle_pumpdeg_ms"])
    res["optimum_healthy"], res["optimum_pumpdeg"] = best, best_bad

    # 같은 퍼지 시간에서 정규분포 Cpk 와 백분위 Ppk 의 차이 (20 Pa 행)
    from vtool.stats import cpk_lower
    r20 = next(r for r in rows if r["p_Pa"] == 20.0)
    pr = residual_pressure(r20["t_purge_ms"] * 1e-3, st, delivered(20.0, 1.0, st)["p_ss"], np.random.default_rng(5))
    res["cvd_20Pa_normal_cpk_at_ppk_design"] = cpk_lower(np.log(P_RES_SPEC / pr), 0.0)
    # 정상 펌프 기준으로 최적화한 레시피를 쓰는데 펌프가 30 % 약해지면?
    p, tp = best["p_Pa"], best["t_purge_ms"] * 1e-3
    for name, s in (("healthy", st), ("pump_-30%", st_bad)):
        pr = residual_pressure(tp, s, delivered(p, 1.0, s)["p_ss"], np.random.default_rng(9))
        res[f"cvd_fail_rate_healthy_recipe_{name}"] = float(np.mean(pr > P_RES_SPEC))

    # ---------------- 그림
    fig, ax = P.plt.subplots(1, 2, figsize=(10.2, 3.9), gridspec_kw=dict(wspace=0.32, width_ratios=[1, 1.15]))
    a = ax[0]
    t = np.linspace(0, 0.4, 400)
    for pe, c, lab in ((1.0, P.BLUE, "정상 펌프"), (0.7, P.ORANGE, "배기 성능 30 % 저하")):
        tau_f = NOMINAL["tau_fill_ms"] * 1e-3 / pe
        r = 20.0 * ((1 - A_SLOW) * np.exp(-t / tau_f) + A_SLOW * np.exp(-t / TAU_SLOW_S))
        a.plot(1e3 * t, r, color=c, label=lab)
    a.axhline(P_RES_SPEC, color=P.CRIT, lw=1.2)
    a.text(395, P_RES_SPEC * 1.25, "규격 0.02 Pa", color=P.CRIT, fontsize=8.5, ha="right")
    a.set_yscale("log"); a.set_xlim(0, 400)
    a.set_xlabel("TMA 밸브가 닫힌 뒤 시간 [ms]"); a.set_ylabel("잔류 TMA 분압 [Pa]")
    a.set_title("퍼지: 펌프가 약해지면 꼬리가 늦게 빠진다 (20 Pa)")
    a.text(262, 0.0085, "벽 탈착 꼬리\n(펌프와 무관)", fontsize=8.5, color=P.INK2, va="bottom")
    a.set_ylim(1.5e-3, 30)
    a.legend(loc="upper right")
    b = ax[1]
    pp = np.array([r["p_Pa"] for r in rows])
    tpul = np.array([r["t_pulse_ms"] for r in rows])
    tpur = np.array([r["t_purge_ms"] for r in rows])
    tbad = np.array([r["half_cycle_pumpdeg_ms"] for r in rows])
    b.plot(pp, tpul, color=P.BLUE, marker="o", ms=5, mec="white", mew=1.2, label="펄스 (단차 피복 Ppk 1.33)")
    b.plot(pp, tpur, color=P.AQUA, marker="o", ms=5, mec="white", mew=1.2, label="퍼지 (기생 CVD Ppk 1.33)")
    b.plot(pp, tpul + tpur, color=P.INK, lw=2.4, label="반주기 합계, 정상 펌프")
    b.plot(pp, tbad, color=P.ORANGE, lw=2.0, ls="--", label="반주기 합계, 펌프 30 % 저하 대비")
    for r_, c in ((best, P.INK), (best_bad, P.ORANGE)):
        y = r_["half_cycle_ms"] if r_ is best else r_["half_cycle_pumpdeg_ms"]
        b.plot(r_["p_Pa"], y, "o", ms=10, mfc="white", mec=c, mew=2)
    b.annotate(f"최적 {best['p_Pa']:.0f} Pa, {best['half_cycle_ms']:.0f} ms", (best["p_Pa"], best["half_cycle_ms"]),
               xytext=(12, 240), fontsize=9, ha="center", arrowprops=dict(arrowstyle="-", color=P.INK2))
    b.annotate(f"{best_bad['p_Pa']:.0f} Pa, {best_bad['half_cycle_pumpdeg_ms']:.0f} ms", (best_bad["p_Pa"], best_bad["half_cycle_pumpdeg_ms"]),
               textcoords="offset points", xytext=(0, 14), fontsize=9, ha="center", color=P.ORANGE)
    b.set_xscale("log")
    b.set_xticks([5, 10, 20, 40, 100]); b.set_xticklabels(["5", "10", "20", "40", "100"]); b.minorticks_off()
    b.set_ylim(0, max(tbad.max(), (tpul + tpur).max()) * 1.08)
    b.set_xlabel("TMA 분압 설정 [Pa]"); b.set_ylabel("시간 [ms]")
    b.set_title("분압을 올리면 펄스는 짧아지고 퍼지는 길어진다")
    b.legend(loc="upper center", fontsize=8.3)
    P.note(fig, f"모델 기반 가상 데이터 (실측 아님) · 웨이퍼 {N_WAFER:,}장 · 퍼지 매개변수와 CVD 규격은 가정값")
    P.save(fig, "fig11_purge.png")

    save_json("purge.json", res)
    for r in rows:
        print(f"{r['p_Pa']:5.1f} Pa  펄스 {r['t_pulse_ms']:6.1f}  퍼지 {r['t_purge_ms']:6.1f} (펌프저하 {r['t_purge_pumpdeg_ms']:6.1f})  "
              f"합 {r['half_cycle_ms']:6.1f} / {r['half_cycle_pumpdeg_ms']:6.1f} ms")
    print("최적(정상):", best["p_Pa"], round(best["half_cycle_ms"], 1), " 최적(펌프저하 대비):", best_bad["p_Pa"], round(best_bad["half_cycle_pumpdeg_ms"], 1))
    print("정상 기준 최적 레시피의 CVD 불량률: 정상", res["cvd_fail_rate_healthy_recipe_healthy"], " 펌프 -30%", res["cvd_fail_rate_healthy_recipe_pump_-30%"])


if __name__ == "__main__":
    main()
