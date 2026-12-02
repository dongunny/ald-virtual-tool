"""vt9_r2r_pm.py — 감지 다음 단계: 자동 보정(R2R)과 정비(PM) 시점 정하기.

A. R2R 보정. 웨이퍼마다 로그의 펄스 폭 W(실제 열림 시간)와 펄스 면적 A(노출량)를 받아
       분압 추정  p_hat <- EWMA(A / W)         지연 추정  delay_hat <- EWMA(t_set - W)
       다음 펄스  t_set = A_target / p_hat + delay_hat   (상한 t_max = 1.5 x 기준)
   로 노출량을 목표에 맞춘다. 서서히 진행하는 고장 세 가지에서 보정 전후의 불량 수를 같은 웨이퍼로 비교한다.
B. PM 정책. 가장 흔한 마모 부품인 ALD 밸브가 도구마다 다른 속도로 느려진다(평균 6,000장에 +60 ms).
   네 가지 정책을 도구 200대 x 웨이퍼 30,000장으로 비교하고, 비용(가정)이 가장 낮은 설정을 찾는다.
       사후 정비      : 25장마다 한 장 단면 계측, 불량이 나오면 PM
       주기 정비      : N 장마다 PM
       상태 기반      : 밸브 열림 응답 EWMA 가 한계를 넘으면 PM
       상태 기반+R2R  : R2R 로 보정하면서, 밸브 열림 응답 EWMA 가 한계를 넘거나 펄스가 상한에 닿으면 PM
   웨이퍼별 필요한 노출량은 공정 모델로 만든 표본(2만 장)의 로그 정규 근사에서 뽑는다.
결과: results/r2r_pm.json, figures/fig14_r2r.png, figures/fig15_pm.png
"""
import numpy as np
import pandas as pd

from vt5_fdc import recipe
from vtool import NOTE, save_json
from vtool import plotting as P
from vtool.equipment import NOMINAL, SENSOR, SIGMA, delivered, make_log, required_exposure, sample_state

W, ONSET, N_REP = 1000, 200, 20
LAM_R2R = 0.2
T_MAX_FACTOR = 1.5

# PM 비용 가정 (웨이퍼 1장 가치 = 1)
COST = dict(scrap=1.0, pm=40.0, slot=0.3)     # PM 1회 = 웨이퍼 40장, 처리량 손실 1장분 = 0.3
WAFER_TIME_S, N_CYCLES = 90.0, 100            # 웨이퍼 1장 공정 시간, ALD 사이클 수 (가정)
N_TOOLS, HORIZON = 200, 30_000
WEAR_MEAN_MS, WEAR_SD_LOG = 60.0 / 6000.0, 0.5   # 밸브 마모 속도 [ms/장], 도구 간 로그 편차
SAMPLE_EVERY = 25


class R2R:
    """펄스 면적·폭 피드백으로 펄스 시간을 고치는 EWMA 제어기 (도구 여러 대를 벡터로 처리)."""

    def __init__(self, p_set, t_nom, n=1, lam=LAM_R2R):
        self.p_set, self.t_nom, self.lam = p_set, t_nom, lam
        self.delay0 = (NOMINAL["t_open_ms"] - NOMINAL["t_close_ms"]) * 1e-3
        self.target = p_set * (t_nom - self.delay0)          # 정상 장비의 평균 노출량
        self.reset(np.ones(n, bool), n)

    def reset(self, mask, n=None):
        if n is not None:
            self.p_hat, self.d_hat = np.full(n, self.p_set), np.full(n, self.delay0)
        self.p_hat[mask], self.d_hat[mask] = self.p_set, self.delay0

    def t_next(self):
        return np.minimum(self.target / self.p_hat + self.d_hat, T_MAX_FACTOR * self.t_nom)

    def update(self, t_set, width_s, area):
        ok = width_s > 1e-3
        self.p_hat = np.where(ok, (1 - self.lam) * self.p_hat + self.lam * area / np.maximum(width_s, 1e-3), self.p_hat)
        self.d_hat = np.where(ok, (1 - self.lam) * self.d_hat + self.lam * (t_set - width_s), self.d_hat)


def part_a(p, t_nom):
    out, example = {}, None
    for fault in ("valve", "source", "gauge"):
        fails_off, fails_on, extra, first_off, first_on = [], [], [], [], []
        for r in range(N_REP):
            rng = np.random.default_rng(7000 + 37 * ["valve", "source", "gauge"].index(fault) + r)
            st = sample_state(W, rng, fault=fault, onset=ONSET)
            d_req = required_exposure(st)
            # 보정 없음
            off = delivered(p, t_nom, st)["dose_edge"] < d_req
            # 보정 있음: 웨이퍼마다 순서대로
            ctl = R2R(p, t_nom)
            t_seq, dose = np.empty(W), np.empty(W)
            log_rng = np.random.default_rng(99 + r)
            for i in range(W):
                ti = float(ctl.t_next()[0])
                sti = {k: v[i:i + 1] for k, v in st.items()}
                lg, d = make_log(p, ti, sti, log_rng)
                ctl.update(np.array([ti]), lg["pulse_width_ms"].to_numpy() * 1e-3, lg["pulse_area_Pa_s"].to_numpy())
                t_seq[i], dose[i] = ti, d["dose_edge"][0]
            on = dose < d_req
            fails_off.append(int(off.sum())); fails_on.append(int(on.sum()))
            first_off.append(int(np.argmax(off)) - ONSET + 1 if off.any() else np.nan)
            first_on.append(int(np.argmax(on)) - ONSET + 1 if on.any() else np.nan)
            extra.append(float(np.mean(t_seq[ONSET:]) / t_nom - 1.0))
            if fault == "valve" and r == 0:
                example = dict(t_seq=t_seq, ratio_off=delivered(p, t_nom, st)["dose_edge"] / d_req, ratio_on=dose / d_req)
        out[fault] = {"fails_no_r2r_mean": float(np.mean(fails_off)), "fails_r2r_mean": float(np.mean(fails_on)),
                      "first_fail_no_r2r_median": float(np.nanmedian(first_off)) if not np.all(np.isnan(first_off)) else None,
                      "first_fail_r2r_median": float(np.nanmedian(first_on)) if not np.all(np.isnan(first_on)) else None,
                      "runs_with_fail_r2r": int(np.sum(np.array(fails_on) > 0)),
                      "pulse_increase_after_onset": float(np.mean(extra))}
        print(f"  {fault:6s} 불량 {np.mean(fails_off):6.1f} → {np.mean(fails_on):6.1f} 장/1000장, 펄스 평균 +{100 * np.mean(extra):.1f} %", flush=True)
    return out, example


def d_req_lognormal(n=20_000):
    rng = np.random.default_rng(404)
    st = sample_state(n, rng)
    x = np.log(required_exposure(st))
    return float(x.mean()), float(x.std()), float(((x - x.mean()) ** 3).mean() / x.std() ** 3)


def simulate_policy(policy, param, p, t_nom, ln_mu, ln_sd, seed=1):
    """도구 N_TOOLS 대를 HORIZON 장 동안 돌린다. 반환: 불량 수, PM 횟수, 처리량 손실(장), 정상 웨이퍼 수."""
    rng = np.random.default_rng(seed)
    n = N_TOOLS
    wear = WEAR_MEAN_MS * np.exp(rng.normal(0, WEAR_SD_LOG, n) - 0.5 * WEAR_SD_LOG ** 2)
    since = np.zeros(n)
    ew = np.zeros(n)
    ctl = R2R(p, t_nom, n) if policy == "cbm_r2r" else None
    sn, sg = SENSOR, SIGMA
    lam = 0.1
    mu0, sd0 = NOMINAL["t_open_ms"], np.hypot(sg["t_open_ms"], sn["valve_open_ms"])
    scrap = pm = 0
    lost_s = 0.0
    for i in range(HORIZON):
        level = np.minimum(wear * since / 60.0, 2.0)                   # 밸브 진행도 (60 ms = 1)
        t_open = NOMINAL["t_open_ms"] + 60.0 * level + rng.normal(0, 1, n) * sg["t_open_ms"] * (1 + 2 * level)
        t_close = NOMINAL["t_close_ms"] + rng.normal(0, sg["t_close_ms"], n)
        f_src = 1.0 + rng.normal(0, 0.006, n)                          # 소스 증기압 편차
        f_p = 1.0 + rng.normal(0, sg["P_total_rel"], n)
        f_q = 1.0 / (1.0 + rng.normal(0, sg["Q_carrier_rel"], n))
        edge = np.clip(NOMINAL["edge_drop"] + rng.normal(0, sg["edge_drop"], n), 0, None)
        t_set = ctl.t_next() if ctl is not None else np.full(n, t_nom)
        T_on = np.clip(t_set - (t_open - t_close) * 1e-3, 0, None)
        p_ss = p * f_src * f_p * f_q
        dose = p_ss * T_on * (1 - edge)
        fail = np.log(dose + 1e-300) < rng.normal(ln_mu, ln_sd, n)
        scrap += int(fail.sum())
        lost_s += float(np.sum(t_set - t_nom)) * N_CYCLES
        meas_open = t_open + rng.normal(0, sn["valve_open_ms"], n)
        ew = lam * (meas_open - mu0) / sd0 + (1 - lam) * ew
        if ctl is not None:
            width = T_on + rng.normal(0, sn["pulse_width_ms"] * 1e-3, n)
            area = p_ss * T_on * (1 + rng.normal(0, sn["pulse_area_rel"], n))
            ctl.update(t_set, width, area)
        if policy == "run_to_failure":
            do_pm = fail & ((i % SAMPLE_EVERY) == 0)
        elif policy == "fixed":
            do_pm = since + 1 >= param
        elif policy == "cbm":
            do_pm = ew > param
        elif policy == "cbm_r2r":
            do_pm = (ew > param) | (t_set >= T_MAX_FACTOR * t_nom - 1e-9)
        else:
            raise ValueError(policy)
        pm += int(do_pm.sum())
        since = np.where(do_pm, 0, since + 1)
        ew = np.where(do_pm, 0.0, ew)
        if ctl is not None and do_pm.any():
            ctl.reset(do_pm)
    total = n * HORIZON
    lost_slots = lost_s / WAFER_TIME_S
    cost = COST["scrap"] * scrap + COST["pm"] * pm + COST["slot"] * lost_slots
    return {"scrap": scrap, "pm": pm, "lost_slots": lost_slots, "good": total - scrap,
            "cost_per_1000_good": 1000 * cost / (total - scrap),
            "scrap_per_1000": 1000 * COST["scrap"] * scrap / (total - scrap),
            "pm_per_1000": 1000 * COST["pm"] * pm / (total - scrap),
            "slot_per_1000": 1000 * COST["slot"] * lost_slots / (total - scrap),
            "wafers_per_pm": total / max(pm, 1)}


def main():
    P.setup()
    p, t_nom, mg = recipe()
    res = {"note": NOTE, "recipe": {"p_Pa": p, "t_ms": 1e3 * t_nom}, "lambda_r2r": LAM_R2R, "t_max_factor": T_MAX_FACTOR,
           "cost_assumptions": COST, "wafer_time_s": WAFER_TIME_S, "n_cycles": N_CYCLES,
           "fleet": {"tools": N_TOOLS, "horizon": HORIZON, "wear_ms_per_wafer": WEAR_MEAN_MS, "wear_sd_log": WEAR_SD_LOG}}

    print("A. R2R 보정", flush=True)
    res["r2r"], ex = part_a(p, t_nom)

    print("B. PM 정책", flush=True)
    ln_mu, ln_sd, sk = d_req_lognormal()
    res["d_req_lognormal"] = {"mu": ln_mu, "sd": ln_sd, "skew": sk}
    sweeps = {"fixed": [600, 800, 1000, 1200, 1400, 1600, 1800, 2200],
              "cbm": [8, 12, 16, 20, 24, 28, 32, 40],
              "cbm_r2r": [20, 30, 40, 60, 80, 100, 120, 150, 200]}
    res["sweeps"] = {}
    best = {"run_to_failure": dict(param=None, **simulate_policy("run_to_failure", None, p, t_nom, ln_mu, ln_sd))}
    for pol, grid in sweeps.items():
        rows = []
        for g in grid:
            r_ = simulate_policy(pol, g, p, t_nom, ln_mu, ln_sd)
            rows.append(dict(param=g, **r_))
            print(f"  {pol:8s} {g:6}  비용 {r_['cost_per_1000_good']:7.1f}  불량 {r_['scrap']:6d}  PM {r_['pm']:5d}  "
                  f"PM 간격 {r_['wafers_per_pm']:6.0f}장", flush=True)
        res["sweeps"][pol] = rows
        best[pol] = min(rows, key=lambda r: r["cost_per_1000_good"])
    res["best"] = best
    for k, v in best.items():
        print(f"최적 {k:15s} param={v['param']}  비용 {v['cost_per_1000_good']:.1f}  (불량 {v['scrap_per_1000']:.1f}, PM {v['pm_per_1000']:.1f}, "
              f"처리량 {v['slot_per_1000']:.1f})  PM 간격 {v['wafers_per_pm']:.0f}장")

    # ---------------- 그림 14: R2R
    fig, ax = P.plt.subplots(1, 2, figsize=(10.2, 3.9), gridspec_kw=dict(wspace=0.3, width_ratios=[1.35, 1]))
    a = ax[0]
    x = np.arange(1, W + 1)
    a.scatter(x, ex["ratio_off"], s=5, color=P.GRAY, lw=0, label="보정 없음")
    a.scatter(x, ex["ratio_on"], s=5, color=P.BLUE, lw=0, label="R2R 보정")
    a.axhline(1.0, color=P.CRIT, lw=1.2)
    a.text(8, 1.01, "합격선 (필요한 노출량)", color=P.CRIT, fontsize=8.5, va="bottom")
    a.axvspan(0, ONSET, color="#f4f4f4", lw=0, zorder=0)
    a.set_xlim(0, W); a.set_ylim(0.6, 1.6)
    a.set_xlabel("웨이퍼 순번 (200번째부터 밸브 응답 지연)"); a.set_ylabel("가장자리 노출량 / 필요한 노출량")
    a.set_title("R2R 는 밸브가 느려진 만큼 펄스를 늘린다")
    leg = a.legend(loc="upper left", markerscale=3)
    a2 = a.twinx()
    a2.plot(x, 1e3 * ex["t_seq"], color=P.ORANGE, lw=1.6)
    a2.set_ylabel("R2R 펄스 시간 설정 [ms]", color=P.ORANGE)
    a2.tick_params(axis="y", colors=P.ORANGE)
    a2.spines["right"].set_visible(True); a2.spines["right"].set_color(P.ORANGE)
    a2.grid(False); a2.set_ylim(150, 400)
    b = ax[1]
    fl = ["valve", "source", "gauge"]
    lab = {"valve": "밸브 지연", "source": "소스 고갈", "gauge": "게이지 드리프트"}
    xx = np.arange(3)
    b.bar(xx - 0.18, [res["r2r"][f]["fails_no_r2r_mean"] for f in fl], width=0.34, color=P.GRAY, label="보정 없음")
    b.bar(xx + 0.18, [res["r2r"][f]["fails_r2r_mean"] for f in fl], width=0.34, color=P.BLUE, label="R2R 보정")
    for i, f in enumerate(fl):
        b.text(i - 0.18, res["r2r"][f]["fails_no_r2r_mean"] + 4, f"{res['r2r'][f]['fails_no_r2r_mean']:.0f}", ha="center", fontsize=9)
        b.text(i + 0.18, res["r2r"][f]["fails_r2r_mean"] + 4, f"{res['r2r'][f]['fails_r2r_mean']:.1f}", ha="center", fontsize=9)
    b.set_xticks(xx); b.set_xticklabels([lab[f] for f in fl])
    b.set_ylabel("불량 웨이퍼 수 (1,000장 중, 평균)")
    b.set_title("고장별 불량 수")
    b.set_ylim(0, 440)
    b.legend(loc="upper center", ncol=2); b.grid(axis="x", visible=False)
    P.note(fig, f"모델 기반 가상 데이터 (실측 아님) · 권장 레시피 20 Pa · 고장 반복 {N_REP}회 · 같은 웨이퍼로 짝지어 비교")
    P.save(fig, "fig14_r2r.png")

    # ---------------- 그림 15: PM 정책
    fig, ax = P.plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw=dict(wspace=0.36, width_ratios=[1, 1.1]))
    a = ax[0]
    order = ["run_to_failure", "fixed", "cbm", "cbm_r2r"]
    names = {"run_to_failure": "사후 정비", "fixed": "주기 정비", "cbm": "상태 기반", "cbm_r2r": "상태 기반\n+ R2R"}
    y = np.arange(len(order))[::-1]
    left = np.zeros(len(order))
    for key, c, lab_ in (("scrap_per_1000", P.CRIT, "불량"), ("pm_per_1000", P.BLUE, "PM"), ("slot_per_1000", P.YELLOW, "처리량 손실")):
        v = np.array([best[o][key] for o in order])
        a.barh(y, v, left=left, height=0.5, color=c, label=lab_, edgecolor="white", linewidth=1)
        left += v
    for yi, o in zip(y, order):
        a.text(left[list(order).index(o)] + 0.5, yi, f"{best[o]['cost_per_1000_good']:.1f}", va="center", fontsize=9)
    a.set_yticks(y); a.set_yticklabels([names[o] for o in order])
    a.set_xlabel("정상 웨이퍼 1,000장당 비용 (웨이퍼 1장 = 1)")
    a.set_title("정책별 최저 비용")
    a.legend(loc="lower right", fontsize=8.5); a.grid(axis="y", visible=False)
    a.set_xlim(0, left.max() * 1.18)
    b = ax[1]
    for pol, c, lab_ in (("fixed", P.GRAY, "주기 정비 (x: PM 간격)"), ("cbm", P.AQUA, "상태 기반"), ("cbm_r2r", P.BLUE, "상태 기반 + R2R")):
        rows = res["sweeps"][pol]
        b.plot([r["wafers_per_pm"] for r in rows], [r["cost_per_1000_good"] for r in rows], color=c, marker="o", ms=5, mec="white", mew=1.2, label=lab_)
    b.axhline(best["run_to_failure"]["cost_per_1000_good"], color=P.CRIT, lw=1, ls="--")
    b.text(0.98, best["run_to_failure"]["cost_per_1000_good"] * 1.04, "사후 정비 (25장마다 계측)", color=P.CRIT, fontsize=8.5, ha="right",
           transform=b.get_yaxis_transform())
    b.set_ylim(0, 70)
    b.set_xlabel("평균 PM 간격 [장]"); b.set_ylabel("정상 웨이퍼 1,000장당 비용")
    b.set_title("PM 을 언제 할까: 한계값에 따른 비용")
    b.legend(loc="upper right", fontsize=8.5)
    P.note(fig, f"모델 기반 가상 데이터 (실측 아님) · 도구 {N_TOOLS}대 x {HORIZON:,}장 · 비용 가정: 불량 1, PM 40, 처리량 손실 1장분 0.3")
    P.save(fig, "fig15_pm.png")

    save_json("r2r_pm.json", res)


if __name__ == "__main__":
    main()
