"""vt4_montecarlo.py — 장비가 흔들릴 때 레시피는 얼마나 버티나 (몬테카를로).

정상 장비의 웨이퍼 간 변동(vtool/equipment.py 의 SIGMA)을 넣어 웨이퍼 40,000장을 만들고,
가장 불리한 위치(웨이퍼 가장자리 홀)의 바닥 커버리지가 규격 0.95 를 지키는지 본다.

계산 요령: 웨이퍼마다 '필요한 노출량' D_req 를 공정 모델로 한 번만 구해 두면,
어떤 레시피든 전달 노출량 D 와 비교만 하면 합격 여부가 정확히 나온다 (커버리지는 노출량의 단조 증가 함수).
    마진 = ln(D / D_req),  불량 ⇔ 마진 < 0

출력
    results/montecarlo.json
    figures/fig6_robust_window.png   분압-펄스 시간 평면의 Robust 공정 윈도우
    figures/fig7_margin.png          마진에 따른 불량률, 변동 기여도
"""
import numpy as np
import pandas as pd

from vtool import DATA, NOTE, SPEC, save_json
from vtool import plotting as P
from vtool.equipment import (NOMINAL, SIGMA, coverage, delivered, nominal_required_exposure, pulse_waveform,
                             required_exposure, sample_state)
from vtool.stats import cpk_lower, ppk_percentile_lower, skew_kurt

N_WAFER = 40_000
PRESSURES = (10.0, 20.0, 40.0)
CPK_TARGET = 1.33


def margins(p_set, t_set, st, d_req):
    d = delivered(p_set, t_set, st)
    return np.log(np.maximum(d["dose_edge"], 1e-300) / d_req), d


def summarize(m):
    return {"fail_rate": float(np.mean(m < 0)), "cpk": cpk_lower(m, 0.0), "mean": float(m.mean()), "sigma": float(m.std(ddof=1))}


def one_factor_var(name, rng, n=4000):
    """필요한 노출량의 분산 가운데 변수 하나(AR, s0, q, T_wafer)가 만드는 몫."""
    st = sample_state(n, rng)
    for k in ("AR", "s0", "q", "T_wafer"):
        if k != name:
            st[k] = np.full(n, NOMINAL[k])
    return float(np.var(np.log(required_exposure(st))))


def main():
    P.setup()
    rng = np.random.default_rng(2027)
    st = sample_state(N_WAFER, rng)
    d_req = required_exposure(st)                 # 웨이퍼별 필요한 노출량 [Pa s]
    d_nom = nominal_required_exposure()           # 기준 조건의 필요한 노출량
    res = {"note": NOTE, "n_wafer": N_WAFER, "spec": SPEC, "target": {k: NOMINAL[k] for k in ("AR", "d_nm", "s0", "q")},
           "required_exposure_nominal_Pa_s": d_nom, "sigma_assumed": SIGMA}

    # 1) 마진 x 분압 격자
    rows = []
    for p in PRESSURES:
        for mg in np.round(np.arange(0.0, 0.501, 0.01), 2):
            t = (1.0 + mg) * d_nom / p
            m, _ = margins(p, t, st, d_req)
            rows.append({"p_Pa": p, "margin": float(mg), "t_ms": 1e3 * t, **summarize(m)})
    sweep = pd.DataFrame(rows)
    sweep.to_csv(f"{DATA}/mc_margin_sweep.csv", index=False, float_format="%.6g")

    def need(p, cpk):
        g = sweep[sweep["p_Pa"] == p]
        return float(g.loc[g["cpk"] >= cpk, "margin"].min())

    res["required_margin"] = {f"{p:g}Pa": {"cpk_1.00": need(p, 1.0), "cpk_1.33": need(p, CPK_TARGET)} for p in PRESSURES}

    # 2) 대표 레시피
    m_rec = need(20.0, CPK_TARGET)
    recipes = {
        "R0 최소 노출 (20 Pa)": (20.0, 0.0),
        "R1 +10 % (20 Pa)": (20.0, 0.10),
        "R2 권장 마진 (20 Pa)": (20.0, m_rec),
        "R3 같은 노출량, 고압·단펄스 (40 Pa)": (40.0, m_rec),
        "R4 같은 노출량, 저압·장펄스 (10 Pa)": (10.0, m_rec),
    }
    rec_out, sub = {}, slice(0, 10_000)
    st_sub = {k: v[sub] for k, v in st.items()}
    for name, (p, mg) in recipes.items():
        t = (1.0 + mg) * d_nom / p
        m, d = margins(p, t, st, d_req)
        cov = coverage(st_sub, d["dose_edge"][sub])        # 커버리지 분포는 10,000장만 직접 계산
        sk, ku = skew_kurt(m)
        rec_out[name] = {"p_Pa": p, "t_ms": 1e3 * t, "nominal_margin": mg, **summarize(m),
                         "margin_skew": sk, "margin_excess_kurtosis": ku,
                         "coverage_p0135": float(np.percentile(cov, 0.135)), "coverage_median": float(np.median(cov)),
                         "coverage_fail_rate_direct": float(np.mean(cov < SPEC)),
                         "coverage_ppk_percentile": ppk_percentile_lower(cov, SPEC),
                         "coverage_cpk_normal": cpk_lower(cov, SPEC)}
    res["recipes"] = rec_out
    res["recommended_margin"] = m_rec

    # 3) 마진 예산: 평균 이동(체계적 손실)과 분산 기여 (권장 레시피)
    p, t = 20.0, (1.0 + m_rec) * d_nom / 20.0
    m, d = margins(p, t, st, d_req)
    var_terms = {
        "입고 구조 종횡비": one_factor_var("AR", rng),
        "부착계수": one_factor_var("s0", rng),
        "사이트 밀도": one_factor_var("q", rng),
        "웨이퍼 온도": one_factor_var("T_wafer", rng),
        "가장자리 분압 저하": float(np.var(np.log1p(-st["edge_drop"]))),
        "밸브 타이밍": float(np.var(np.log(d["T_on"]))),
        "소스 온도(증기압)": float(np.var(np.log(d["f_source"]))),
        "챔버 압력": float(np.var(np.log(d["f_press"]))),
        "캐리어 유량": float(np.var(np.log(d["f_flow"]))),
    }
    tot = float(np.var(m))
    res["budget"] = {
        "recipe": {"p_Pa": p, "t_ms": 1e3 * t},
        "variance_share": {k: v / tot for k, v in var_terms.items()},
        "variance_sum_over_total": sum(var_terms.values()) / tot,
        "sigma_total": float(np.sqrt(tot)),
        "shift_valve": float(np.mean(np.log(d["T_on"] / t))),
        "shift_edge": float(np.mean(np.log1p(-st["edge_drop"]))),
        "shift_required": float(-np.mean(np.log(d_req / d_nom))),
        "mean_margin": float(m.mean()), "nominal_log_margin": float(np.log1p(m_rec)),
    }
    # 밸브 평균 지연이 펄스 길이에 따라 얼마나 마진을 깎는가
    res["valve_shift_by_pressure"] = {f"{pp:g}Pa": float(np.mean(np.log(margins(pp, (1 + m_rec) * d_nom / pp, st, d_req)[1]["T_on"]
                                                                        / ((1 + m_rec) * d_nom / pp)))) for pp in PRESSURES}

    # 그림 0: 펄스 파형으로 보는 '노출량 = 정상상태 분압 x 실제 열림 시간'
    t_set = (1.0 + m_rec) * d_nom / 20.0
    fig, a = P.plt.subplots(figsize=(7.2, 3.5))
    areas = {}
    for lab, t_open, c in (("정상 밸브 (열림 응답 12 ms)", 12.0, P.BLUE), ("열화 밸브 (열림 응답 42 ms)", 42.0, P.ORANGE)):
        T_on = t_set - (t_open - NOMINAL["t_close_ms"]) * 1e-3
        tt, pp = pulse_waveform(20.0, T_on, t_open, t_end=0.36)
        a.plot(tt * 1e3, pp, color=c, label=lab)
        a.fill_between(tt * 1e3, pp, color=c, alpha=0.10, lw=0)
        areas[lab] = float(np.sum(pp) * (tt[1] - tt[0]))
    a.axvline(1e3 * t_set, color=P.AXIS, lw=1)
    a.text(1e3 * t_set + 3, 21.3, "밸브 닫힘 명령", fontsize=8.5, color=P.INK2)
    a.text(3, 21.3, "열림 명령", fontsize=8.5, color=P.INK2)
    v = list(areas.values())
    a.text(118, 9.5, f"면적(노출량)\n정상 {v[0]:.2f} Pa·s\n열화 {v[1]:.2f} Pa·s ({100 * (v[1] / v[0] - 1):+.0f} %)", fontsize=9, ha="center")
    a.set_xlim(0, 360); a.set_ylim(0, 23)
    a.set_xlabel("밸브 열림 명령 뒤 시간 [ms]"); a.set_ylabel("웨이퍼 위 전구체 분압 [Pa]")
    a.set_title("같은 레시피라도 밸브가 느려지면 노출량이 줄어든다")
    a.legend(loc="lower right", bbox_to_anchor=(1.0, 0.16))
    P.note(fig, "모델 기반 가상 데이터 (실측 아님) · 권장 레시피 20 Pa", )
    P.save(fig, "fig0_pulse.png")
    res["pulse_example"] = {"t_set_ms": 1e3 * t_set, "area_normal_Pa_s": v[0], "area_slow_Pa_s": v[1]}

    # 4) Robust 공정 윈도우 지도: 펄스 시간 x 노출량 마진
    #    같은 마진(같은 노출량)이라도 펄스가 짧으면(= 분압이 높으면) 밸브 지연이 차지하는 비중이 커진다.
    k = 8000
    F = (delivered(1.0, 1.0, st)["p_ss"] * (1.0 - st["edge_drop"]))[:k]          # 분압 1 Pa 당 가장자리 정상상태 분압
    delay = ((st["t_open_ms"] - st["t_close_ms"]) * 1e-3)[:k]
    need_k = d_req[:k]
    tg = np.logspace(np.log10(0.03), np.log10(1.0), 160)
    mg = np.linspace(-0.10, 0.50, 121)
    fail = np.empty((mg.size, tg.size))
    for i, m_ in enumerate(mg):
        p_grid = (1.0 + m_) * d_nom / tg                                          # 그 마진을 주는 분압
        dose = p_grid[:, None] * F[None, :] * np.clip(tg[:, None] - delay[None, :], 0, None)
        fail[i] = np.mean(dose < need_k[None, :], axis=1)
    edge_01 = [float(np.interp(0.001, fail[::-1, j], mg[::-1])) for j in (np.abs(tg - 0.05).argmin(), np.abs(tg - 0.1).argmin(),
                                                                         np.abs(tg - 0.2).argmin(), np.abs(tg - 0.5).argmin())]
    res["window_margin_for_0.1pct_fail"] = dict(zip(["50ms", "100ms", "200ms", "500ms"], edge_01))

    fig, a = P.plt.subplots(figsize=(7.4, 4.4))
    levels = [0, 0.001, 0.01, 0.1, 0.5, 0.9, 1.0]
    cf = a.contourf(tg * 1e3, 100 * mg, fail, levels=levels, cmap=P.SEQ, norm=P.matplotlib.colors.BoundaryNorm(levels, 256))
    a.axhline(0.0, color=P.INK, lw=2)
    a.contour(tg * 1e3, 100 * mg, fail, levels=[0.001], colors=[P.CRIT], linewidths=2)
    a.set_xscale("log")
    a.set_xticks([30, 50, 100, 200, 500, 1000]); a.set_xticklabels(["30", "50", "100", "200", "500", "1000"])
    a.minorticks_off()
    a.set_xlim(30, 1000); a.set_ylim(-10, 50)
    a.set_xlabel("펄스 시간 설정 [ms]  (같은 마진이면 왼쪽일수록 분압이 높다)")
    a.set_ylabel("최소 노출량 대비 마진 [%]")
    a.set_title(f"Robust 공정 윈도우 (TMA, 종횡비 {NOMINAL['AR']:.0f})")
    a.grid(False)
    for name, mk in (("R0 최소 노출 (20 Pa)", "o"), ("R2 권장 마진 (20 Pa)", "s"),
                     ("R3 같은 노출량, 고압·단펄스 (40 Pa)", "^"), ("R4 같은 노출량, 저압·장펄스 (10 Pa)", "v")):
        r = rec_out[name]
        a.plot(r["t_ms"], 100 * r["nominal_margin"], mk, ms=9, color="white", mec=P.INK, mew=1.6, zorder=5)
        a.annotate(f"{name.split(' ')[0]} ({r['p_Pa']:.0f} Pa)", (r["t_ms"], 100 * r["nominal_margin"]),
                   textcoords="offset points", xytext=(0, 10), fontsize=9, ha="center",
                   color="white" if r["nominal_margin"] < 0.05 else P.INK)
    a.text(960, 1.2, "계산상 합격 경계 (장비 변동 없음)", fontsize=8.5, ha="right", va="bottom", color="white")
    a.text(960, 100 * edge_01[3] + 1.5, "불량률 0.1 % 경계 (장비 변동 포함)", fontsize=8.5, ha="right", va="bottom", color=P.CRIT)
    a.text(600, 42, "Robust 윈도우", fontsize=10, ha="center", weight="bold")
    cb = fig.colorbar(cf, ax=a, pad=0.02, ticks=levels)
    cb.ax.set_yticklabels(["0", "0.1 %", "1 %", "10 %", "50 %", "90 %", "100 %"])
    cb.set_label("가장자리 홀 불량률")
    cb.outline.set_visible(False)
    P.note(fig, "모델 기반 가상 데이터 (실측 아님) · 변동 크기는 가정값")
    P.save(fig, "fig6_robust_window.png")

    # ---------------- 그림 7
    fig, ax = P.plt.subplots(1, 2, figsize=(10.0, 3.8), gridspec_kw=dict(wspace=0.42, width_ratios=[1.05, 1]))
    a = ax[0]
    floor = 1.0 / N_WAFER
    for p, c, lab in ((40.0, P.ORANGE, "40 Pa (단펄스)"), (20.0, P.BLUE, "20 Pa"), (10.0, P.AQUA, "10 Pa (장펄스)")):
        g = sweep[(sweep["p_Pa"] == p) & (sweep["fail_rate"] > 0)]
        a.plot(100 * g["margin"], np.maximum(g["fail_rate"], floor), color=c, label=lab)
    a.axhline(0.001, color=P.CRIT, lw=1.2)
    a.text(0.5, 0.0012, "불량률 0.1 %", color=P.CRIT, fontsize=8.5, va="bottom")
    a.set_yscale("log"); a.set_ylim(floor, 1.5); a.set_xlim(0, 40)
    a.set_xlabel("최소 노출량 대비 마진 [%]"); a.set_ylabel("가장자리 홀 불량률")
    a.set_title("마진을 늘리면 불량률이 얼마나 줄어드나")
    a.legend(loc="upper right", title="분압 설정")
    b = ax[1]
    share = sorted(res["budget"]["variance_share"].items(), key=lambda kv: kv[1])
    y = np.arange(len(share))
    b.barh(y, [100 * v for _, v in share], height=0.5, color=P.BLUE)
    for yi, (_, v) in zip(y, share):
        b.text(100 * v + 1.0, yi, f"{100 * v:.0f} %" if v >= 0.005 else "<1 %", va="center", fontsize=9)
    b.set_yticks(y); b.set_yticklabels([k for k, _ in share])
    b.set_xlim(0, 100 * share[-1][1] * 1.25)
    b.set_xlabel("마진 분산에서 차지하는 몫 [%]")
    b.set_title("마진을 흔드는 요인 (권장 레시피)")
    b.grid(axis="y", visible=False)
    P.note(fig, f"모델 기반 가상 데이터 (실측 아님) · 웨이퍼 {N_WAFER:,}장 · 변동 크기는 가정값")
    P.save(fig, "fig7_margin.png")

    save_json("montecarlo.json", res)
    print(f"기준 조건의 필요한 노출량: {d_nom:.3f} Pa·s  (20 Pa 에서 {1e3 * d_nom / 20:.0f} ms)")
    print("필요한 마진:", res["required_margin"])
    for name, r in rec_out.items():
        print(f"  {name:34s} t={r['t_ms']:6.1f} ms  불량률 {r['fail_rate']:.4%}  Cpk {r['cpk']:.2f}  "
              f"직접계산 불량률 {r['coverage_fail_rate_direct']:.4%}  cov Ppk {r['coverage_ppk_percentile']:.2f} / 정규 Cpk {r['coverage_cpk_normal']:.2f}")
    print("예산:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["budget"].items() if k != "variance_share"})
    print("분산 몫:", {k: round(v, 3) for k, v in res["budget"]["variance_share"].items()})
    print("밸브 평균 이동:", res["valve_shift_by_pressure"])
    print("마진 왜도/첨도:", rec_out["R2 권장 마진 (20 Pa)"]["margin_skew"], rec_out["R2 권장 마진 (20 Pa)"]["margin_excess_kurtosis"])


if __name__ == "__main__":
    main()
