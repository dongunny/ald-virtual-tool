"""vt8_trace_faults.py — 센서 파형에서 특징 뽑기, 갑작스런 고장, 동시 고장 분해.

A. 샘플링 주파수: 압력 파형을 10 kHz ~ 50 Hz 로 찍었을 때 특징(밸브 열림 응답, 펄스 폭, 면적)의 오차와,
   밸브 응답 지연 고장을 밸브 열림 응답의 EWMA 관리도로 잡는 데 걸리는 웨이퍼 수.
B. 갑작스런 고장: 200번째 웨이퍼에서 밸브 열림 응답이 한 번에 +40 ms (고착).
   개별값 관리도(Shewhart)와 EWMA·MEWMA 의 감지 속도를 비교한다.
C. 동시 고장: 두 고장이 절반 크기로 함께 진행. 마지막 100장의 센서 이동을 고장별 '단위 지문'의
   비음수 결합으로 풀어(NNLS) 어떤 고장이 얼마나 진행됐는지 추정한다.
   기본 센서 10개로 구별되지 않는 조합이 있으면, 기준 압력계(주 게이지와 독립인 정전용량 압력계)를
   하나 더 달았을 때 구별되는지 본다.
결과: results/trace_faults.json, figures/fig12_trace.png, figures/fig13_concurrent.png
"""
import numpy as np
import pandas as pd
from scipy.optimize import nnls

from vt5_fdc import Monitor, recipe
from vtool import NOTE, SPEC, save_json
from vtool import plotting as P
from vtool.equipment import FAULTS, FEATURE_KEYS, coverage, make_log, sample_state
from vtool.stats import calibrate_threshold, ewma, first_sustained
from vtool.trace import extract_features, make_traces

W, ONSET, LAM = 1000, 200, 0.1
FS_LIST = [10000, 2000, 1000, 500, 200, 100, 50]
N_REP_A, N_REP_C = 20, 20
SCEN = {
    "valve_step": dict(label="밸브 고착 (+40 ms 계단)", faults=[dict(name="valve", onset=ONSET, severity=40 / 60, shape="step")]),
    "valve+gauge": dict(label="밸브 지연 + 게이지 드리프트", faults=[dict(name="valve", onset=ONSET, severity=0.5),
                                                       dict(name="gauge", onset=ONSET, severity=0.5)]),
    "source+pump": dict(label="소스 고갈 + 펌프 저하", faults=[dict(name="source", onset=ONSET, severity=0.5),
                                                    dict(name="pump", onset=ONSET, severity=0.5)]),
}
NAMES = list(FAULTS)          # valve, source, gauge, pump


def part_a(p, t):
    """샘플링 주파수별 특징 오차와 밸브 고장 감지 속도."""
    out = []
    for fs in FS_LIST:
        rng = np.random.default_rng(7)
        st = sample_state(4000, rng)
        tt, pp, d = make_traces(p, t, st, rng, fs)
        f = extract_features(tt, pp)
        e_open = f["valve_open_ms"] - st["t_open_ms"]
        e_width = f["pulse_width_ms"] - 1e3 * d["T_on"]
        e_area = f["pulse_area_Pa_s"] / d["dose_center"] - 1.0
        mu, sd = f["valve_open_ms"].mean(), f["valve_open_ms"].std()
        # 정상 자료로 EWMA 한계 보정 (3연속 초과가 1만 장에 1회)
        cal = []
        for r in range(20):
            rr = np.random.default_rng(1000 + r)
            s_ = sample_state(W, rr)
            cal.append(np.abs(ewma((extract_features(*make_traces(p, t, s_, rr, fs)[:2])["valve_open_ms"] - mu) / sd, LAM)))
        h = calibrate_threshold(np.concatenate(cal), 1e-4)
        dets = {}
        for kind, spec in (("ramp", dict(name="valve", onset=ONSET, severity=1.0)),
                           ("step10", dict(name="valve", onset=ONSET, severity=10 / 60, shape="step"))):
            det = []
            for r in range(N_REP_A):
                rr = np.random.default_rng(2000 + r)
                s_ = sample_state(W, rr, fault=[spec])
                z = (extract_features(*make_traces(p, t, s_, rr, fs)[:2])["valve_open_ms"] - mu) / sd
                k = first_sustained(np.abs(ewma(z, LAM)) > h, 0)
                det.append(k - ONSET + 1 if k >= ONSET else np.nan)
            dets[kind] = det
        out.append({"fs_Hz": fs, "open_err_sd_ms": float(e_open.std()), "open_err_bias_ms": float(e_open.mean()),
                    "width_err_sd_ms": float(e_width.std()), "area_err_sd_rel": float(e_area.std()),
                    "detect_ramp_median": float(np.nanmedian(dets["ramp"])), "detect_ramp_missed": int(np.isnan(dets["ramp"]).sum()),
                    "detect_step10_median": float(np.nanmedian(dets["step10"])), "detect_step10_missed": int(np.isnan(dets["step10"]).sum())})
        print(f"  fs {fs:5d} Hz  열림 오차 {e_open.std():.2f} ms  폭 {e_width.std():.2f} ms  면적 {100 * e_area.std():.2f} %  "
              f"감지(서서히) {out[-1]['detect_ramp_median']:.0f}장  감지(+10ms 계단) {out[-1]['detect_step10_median']:.0f}장", flush=True)
    return out


REF_GAUGE_NOISE_PA = 0.15    # 기준 압력계 잡음 (가정)


def log_plus(p, t, st, rng):
    """기본 로그 + 기준 압력계 값. 기준 압력계는 실제 챔버 압력을 읽는다."""
    log, d = make_log(p, t, st, rng)
    log["ref_P_Pa"] = st["P_actual"] + rng.normal(0, REF_GAUGE_NOISE_PA, st["AR"].size)
    return log, d


class Scaler:
    def __init__(self, ref, keys):
        self.keys = keys
        X = ref[keys].to_numpy()
        self.mu, self.sd = X.mean(0), X.std(0, ddof=1)

    def z(self, log):
        return (log[self.keys].to_numpy() - self.mu) / self.sd


def fingerprints(sc, p, t):
    """고장별 단위 지문: 고장 진행도 1 당 센서 z 값의 평균 이동 (열화 마지막 100장, 10회 반복)."""
    B = {}
    for k in NAMES:
        zs, lv = [], []
        for r in range(10):
            rr = np.random.default_rng(3000 + 17 * NAMES.index(k) + r)
            s_ = sample_state(W, rr, fault=k, onset=ONSET)
            log, _ = log_plus(p, t, s_, rr)
            zs.append(sc.z(log)[-100:].mean(0))
            lv.append(s_[f"level_{k}"][-100:].mean())
        B[k] = np.mean(zs, axis=0) / np.mean(lv)
    return np.column_stack([B[k] for k in NAMES])


def main():
    P.setup()
    p, t, mg = recipe()
    res = {"note": NOTE, "recipe": {"p_Pa": p, "t_ms": 1e3 * t}, "onset": ONSET, "lambda": LAM}

    print("A. 샘플링 주파수", flush=True)
    res["sampling"] = part_a(p, t)

    # ---- B, C 준비: vt5 와 같은 기준 자료·한계 보정
    rng = np.random.default_rng(100)
    ref_log, _ = make_log(p, t, sample_state(3000, rng), rng)
    mon = Monitor(ref_log)
    cal_log, _ = make_log(p, t, sample_state(200_000, rng), rng)
    mon.calibrate(cal_log)
    rr = np.random.default_rng(101)
    ref_plus, _ = log_plus(p, t, sample_state(3000, rr), rr)
    sets = {"base": Scaler(ref_plus, FEATURE_KEYS), "plus_ref": Scaler(ref_plus, FEATURE_KEYS + ["ref_P_Pa"])}
    Bm = {k: fingerprints(sc_, p, t) for k, sc_ in sets.items()}
    res["fingerprints_per_unit_severity"] = {k: dict(zip(FEATURE_KEYS, Bm["base"][:, i].round(3).tolist())) for i, k in enumerate(NAMES)}

    print("B·C. 갑작스런 고장과 동시 고장", flush=True)
    scen_out, est_rows = {}, []
    for key, sc in SCEN.items():
        sts, logs, dels = [], [], []
        for r in range(N_REP_C):
            rr = np.random.default_rng(5000 + 101 * list(SCEN).index(key) + r)
            s_ = sample_state(W, rr, fault=sc["faults"])
            lg, d = log_plus(p, t, s_, rr)
            sts.append(s_); logs.append(lg); dels.append(d)
        big = {k: np.concatenate([s[k] for s in sts]) for k in sts[0]}
        cov = coverage(big, np.concatenate([d["dose_edge"] for d in dels])).reshape(N_REP_C, W)
        rows = []
        for r in range(N_REP_C):
            s = mon.stats(logs[r])
            fails = np.flatnonzero(cov[r, ONSET:] < SPEC)
            row = {"first_fail": int(fails[0]) + 1 if fails.size else np.nan}
            for m in ("shewhart", "ewma", "mewma"):
                k = first_sustained(s[m] > mon.h[m], 0)
                row[m] = k - ONSET + 1 if k >= ONSET else np.nan
            # 동시 고장 분해: 마지막 100장의 평균 z 를 단위 지문의 비음수 결합으로
            truth = [sts[r][f"level_{k}"][-100:].mean() for k in NAMES]
            for set_name, sc_ in sets.items():
                coef, _ = nnls(Bm[set_name], sc_.z(logs[r])[-100:].mean(0))
                for k, c_, tr in zip(NAMES, coef, truth):
                    est_rows.append({"scenario": key, "sensors": set_name, "rep": r, "fault": k, "est": c_, "true": tr})
            rows.append(row)
        R = pd.DataFrame(rows)
        scen_out[key] = {"label": sc["label"], "first_fail_median": float(R["first_fail"].median()) if R["first_fail"].notna().any() else None,
                         "runs_with_fail": int(R["first_fail"].notna().sum()),
                         **{f"detect_{m}_median": float(R[m].median()) for m in ("shewhart", "ewma", "mewma")},
                         **{f"detect_{m}_missed": int(R[m].isna().sum()) for m in ("shewhart", "ewma", "mewma")}}
        print(f"  {sc['label']}: 첫 불량 {scen_out[key]['first_fail_median']}  감지 개별값 {scen_out[key]['detect_shewhart_median']} "
              f"EWMA {scen_out[key]['detect_ewma_median']} MEWMA {scen_out[key]['detect_mewma_median']}", flush=True)
    E = pd.DataFrame(est_rows)
    E.to_csv("data/concurrent_estimates.csv", index=False, float_format="%.4f")
    agg = E.groupby(["sensors", "scenario", "fault"]).agg(est=("est", "mean"), est_sd=("est", "std"), true=("true", "mean")).reset_index()
    res["scenarios"] = scen_out
    res["decomposition"] = {ss: {sc: {r.fault: {"est": float(r.est), "est_sd": float(r.est_sd), "true": float(r.true)}
                                      for r in agg[(agg["scenario"] == sc) & (agg["sensors"] == ss)].itertuples()} for sc in SCEN}
                            for ss in sets}
    # 정답 고장(진행도 > 0.1)이 추정 상위에 모두 들어갔고, 나머지 고장 추정이 0.1 미만인가
    ident = {}
    for (ss, sc), g0 in E.groupby(["sensors", "scenario"]):
        hit = []
        for r, g in g0.groupby("rep"):
            true_set = set(g.loc[g["true"] > 0.1, "fault"])
            top = set(g.nlargest(len(true_set), "est")["fault"])
            clean = bool((g.loc[~g["fault"].isin(true_set), "est"] < 0.1).all())
            hit.append(top == true_set and clean)
        ident.setdefault(ss, {})[sc] = float(np.mean(hit))
    res["identified_rate"] = ident

    # ---------------- 그림 12: 샘플링 주파수
    S = pd.DataFrame(res["sampling"])
    fig, ax = P.plt.subplots(1, 2, figsize=(10.0, 3.8), gridspec_kw=dict(wspace=0.32))
    a = ax[0]
    a.plot(S["fs_Hz"], S["open_err_sd_ms"], color=P.BLUE, marker="o", ms=6, mec="white", mew=1.5, label="밸브 열림 응답")
    a.plot(S["fs_Hz"], S["width_err_sd_ms"], color=P.ORANGE, marker="o", ms=6, mec="white", mew=1.5, label="펄스 폭")
    a.axhline(0.7, color=P.INK2, lw=1, ls="--")
    a.text(9500, 0.78, "정상 장비의 밸브 응답 편차 0.7 ms", fontsize=8.5, color=P.INK2, ha="left", va="bottom")
    a.set_xscale("log"); a.set_yscale("log"); a.invert_xaxis()
    a.set_xticks([10000, 1000, 100]); a.set_xticklabels(["10 k", "1 k", "100"]); a.minorticks_off()
    a.set_xlabel("압력 샘플링 주파수 [Hz]"); a.set_ylabel("파형에서 뽑은 값의 오차 (1σ) [ms]")
    a.set_title("느리게 찍으면 특징 자체가 흐려진다")
    a.legend(loc="upper left")
    b = ax[1]
    b.plot(S["fs_Hz"], S["detect_ramp_median"], color=P.BLUE, marker="o", ms=6, mec="white", mew=1.5, label="서서히 지연 (800장에 +60 ms)")
    b.plot(S["fs_Hz"], S["detect_step10_median"], color=P.AQUA, marker="s", ms=6, mec="white", mew=1.5, label="한 번에 +10 ms")
    b.set_xscale("log"); b.invert_xaxis(); b.set_ylim(0, None)
    b.set_xticks([10000, 1000, 100]); b.set_xticklabels(["10 k", "1 k", "100"]); b.minorticks_off()
    b.set_xlabel("압력 샘플링 주파수 [Hz]"); b.set_ylabel("감지까지 걸린 웨이퍼 수 (중앙값)")
    b.set_title("밸브 열림 응답 EWMA 의 감지 속도")
    b.legend(loc="upper left")
    P.note(fig, "모델 기반 가상 데이터 (실측 아님) · 압력계 잡음 0.05 Pa + 0.3 %는 가정값 · 오경보 기준은 주파수마다 같게 보정")
    P.save(fig, "fig12_trace.png")

    # ---------------- 그림 13: 동시 고장 분해
    panels = [("base", "valve+gauge", "밸브 지연 + 게이지 드리프트\n기본 센서 10개"),
              ("base", "source+pump", "소스 고갈 + 펌프 저하\n기본 센서 10개"),
              ("plus_ref", "source+pump", "소스 고갈 + 펌프 저하\n+ 기준 압력계 1개")]
    fig, ax = P.plt.subplots(1, 3, figsize=(10.6, 3.8), sharey=True, gridspec_kw=dict(wspace=0.08))
    lab = {"valve": "밸브", "source": "소스", "gauge": "게이지", "pump": "펌프"}
    col = {"valve": P.BLUE, "source": P.ORANGE, "gauge": P.AQUA, "pump": P.YELLOW}
    for a, (ss, sc, title) in zip(ax, panels):
        g = agg[(agg["scenario"] == sc) & (agg["sensors"] == ss)].set_index("fault").reindex(NAMES)
        x = np.arange(len(NAMES))
        a.bar(x, g["est"], width=0.55, color=[col[k] for k in NAMES], yerr=g["est_sd"], ecolor=P.INK2, capsize=3)
        a.scatter(x, g["true"], marker="_", s=900, color=P.INK, linewidths=2.2, zorder=5)
        a.set_xticks(x); a.set_xticklabels([lab[k] for k in NAMES])
        a.set_title(title, fontsize=10)
        a.text(0.03, 0.97, f"정확히 식별 {100 * ident[ss][sc]:.0f} %", transform=a.transAxes, fontsize=9, va="top")
        a.grid(axis="x", visible=False)
    ax[0].set_ylabel("고장 진행도 (최대 열화 = 1)")
    ax[2].text(3.45, 0.70, "검은 선: 실제\n막대: 추정 (±1σ)", fontsize=8.5, ha="right", va="top")
    ax[0].set_ylim(0, 0.8)
    P.note(fig, f"모델 기반 가상 데이터 (실측 아님) · 마지막 100장의 센서 이동을 고장별 단위 지문의 비음수 결합(NNLS)으로 분해 · 반복 {N_REP_C}회")
    P.save(fig, "fig13_concurrent.png")

    save_json("trace_faults.json", res)
    print(agg.round(3).to_string())
    print("식별 비율:", ident)


if __name__ == "__main__":
    main()
