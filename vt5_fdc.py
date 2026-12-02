"""vt5_fdc.py — 장비 로그만 보고 불량을 먼저 알아챌 수 있나 (이상 감지와 원인 추정).

상황: 권장 레시피로 양산 중인 가상 장비가 200번째 웨이퍼부터 서서히 열화한다 (웨이퍼 1,000장, 30회 반복).
    valve  ALD 밸브 응답 지연        → 밸브가 실제로 열려 있는 시간이 줄어든다
    source 소스 공급 저하(잔량 감소)  → 정상상태 분압이 낮아진다 (직접 보는 센서 없음)
    gauge  압력 게이지 영점 드리프트   → 지시값은 정상인데 실제 압력이 낮아진다 (숨은 고장)
    pump   펌프 배기 성능 저하        → APC 가 더 열릴 뿐 공정에는 영향 없음 (공정 무해 경보)
단차 피복(바닥 커버리지)은 단면을 잘라야 볼 수 있어 모든 웨이퍼를 계측할 수 없다. 그래서 로그로 먼저 잡아야 한다.

비교하는 감지 방법 (오경보 기준은 모두 같게 보정: 정상 상태에서 '3연속 초과'가 1만 장에 1회)
    shewhart  펄스 면적 개별값 관리도
    ewma      펄스 면적 EWMA 관리도 (lambda 0.1)
    mewma     전 센서 다변량 EWMA (T2)
    iforest   전 센서 Isolation Forest
결과: results/fdc.json, data/fdc_log_*.csv, figures/fig8~fig10
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest

from vtool import DATA, NOTE, SPEC, load_json, save_json
from vtool import plotting as P
from vtool.equipment import (FAULTS, FEATURE_KEYS, FEATURES, coverage, make_log, nominal_required_exposure,
                             sample_state)
from vtool.stats import calibrate_threshold, count_runs, ewma, first_sustained, mewma_t2

W, ONSET, N_REP, LAM = 1000, 200, 30, 0.1
METHODS = [("shewhart", "펄스 면적 개별값"), ("ewma", "펄스 면적 EWMA"), ("mewma", "전 센서 MEWMA"), ("iforest", "전 센서 Isolation Forest")]
SCEN = ["valve", "source", "gauge", "pump"]


def recipe():
    try:
        mg = load_json("montecarlo.json")["recommended_margin"]
    except FileNotFoundError:
        mg = 0.27
    p = 20.0
    return p, (1.0 + mg) * nominal_required_exposure() / p, mg


class Monitor:
    """정상 자료로 기준(평균·표준편차·상관)을 잡고 네 가지 감지 통계량을 계산한다."""

    def __init__(self, ref_log, seed=0):
        X = ref_log[FEATURE_KEYS].to_numpy()
        self.mu, self.sd = X.mean(0), X.std(0, ddof=1)
        Z = (X - self.mu) / self.sd
        self.cov_inv = np.linalg.inv(np.corrcoef(Z, rowvar=False))
        self.forest = IsolationForest(n_estimators=200, random_state=seed).fit(Z)
        self.i_area = FEATURE_KEYS.index("pulse_area_Pa_s")
        self.h = {}

    def z(self, log):
        return (log[FEATURE_KEYS].to_numpy() - self.mu) / self.sd

    def stats(self, log):
        Z = self.z(log)
        return {"shewhart": np.abs(Z[:, self.i_area]),
                "ewma": np.abs(ewma(Z[:, self.i_area], LAM)),
                "mewma": mewma_t2(Z, self.cov_inv, LAM),
                "iforest": -self.forest.score_samples(Z)}

    def calibrate(self, healthy_log, rate=1e-4):
        s = self.stats(healthy_log)
        self.h = {k: calibrate_threshold(v, rate) for k, v in s.items()}
        return {k: {"threshold": self.h[k], "false_runs": count_runs(v > self.h[k])} for k, v in s.items()}


def simulate_run(fault, seed, p, t):
    rng = np.random.default_rng(seed)
    st = sample_state(W, rng, fault=fault, onset=ONSET)
    log, d = make_log(p, t, st, rng)
    return st, log, d


def main():
    P.setup()
    p, t, mg = recipe()
    res = {"note": NOTE, "recipe": {"p_Pa": p, "t_ms": 1e3 * t, "nominal_margin": mg}, "n_wafer": W, "onset": ONSET,
           "n_rep": N_REP, "lambda": LAM, "faults": {k: {"label": v["label"], "max": v["max"], "unit": v["unit"]} for k, v in FAULTS.items()}}

    # ---- 기준 설정(Phase I)과 한계 보정: 정상 장비 자료만 사용 (공정 모델 호출 없음)
    rng = np.random.default_rng(100)
    ref_log, _ = make_log(p, t, sample_state(3000, rng), rng)
    mon = Monitor(ref_log)
    cal_log, _ = make_log(p, t, sample_state(200_000, rng), rng)
    res["calibration"] = {"n_healthy": len(cal_log), "target_false_runs_per_wafer": 1e-4, **mon.calibrate(cal_log)}

    # ---- 시나리오 반복
    recs, sig_rows, vm_rows, examples = [], [], [], {}
    for fault in [None] + SCEN:
        name = fault or "healthy"
        states, logs, dels = zip(*[simulate_run(fault, 1000 * (SCEN.index(fault) + 1 if fault else 0) + r, p, t) for r in range(N_REP)])
        big = {k: np.concatenate([s[k] for s in states]) for k in states[0]}
        cov = coverage(big, np.concatenate([d["dose_edge"] for d in dels])).reshape(N_REP, W)
        for r in range(N_REP):
            st, log, d = states[r], logs[r], dels[r]
            s = mon.stats(log)
            fails = np.flatnonzero(cov[r, ONSET:] < SPEC)
            first_fail = int(ONSET + fails[0]) if fails.size else -1
            loss = 1.0 - d["dose_center"] / (p * (t - 0.005))            # 정상 평균 대비 노출량 손실
            row = {"scenario": name, "rep": r, "first_fail": first_fail,
                   "fail_before_onset": int(np.sum(cov[r, :ONSET] < SPEC)), "n_fail": int(np.sum(cov[r] < SPEC))}
            for m, _ in METHODS:
                det = first_sustained(s[m] > mon.h[m], 0)
                row[f"det_{m}"] = det
                row[f"loss_at_det_{m}"] = float(np.mean(loss[det:det + 10])) if det >= 0 else np.nan
            row["loss_at_first_fail"] = float(np.mean(loss[max(first_fail - 5, 0):first_fail + 5])) if first_fail >= 0 else np.nan
            recs.append(row)
            E = ewma(mon.z(log), LAM)
            det = row["det_mewma"]
            if fault and det >= ONSET:
                for lag in (0, 50):
                    i = min(det + lag, W - 1)
                    sig_rows.append({"scenario": name, "rep": r, "lag": lag, **dict(zip(FEATURE_KEYS, E[i]))})
            if fault != "pump":      # 가상 계측용 자료 (공정에 영향을 주는 시나리오와 정상)
                v = log.copy()
                v["AR_meas"] = st["AR"] * (1.0 + np.random.default_rng(r).normal(0, 0.005, W))
                v["cov"], v["rep"] = cov[r], r
                vm_rows.append(v)
            if r == 0:
                ex = log.copy()
                ex.insert(0, "wafer", np.arange(1, W + 1))
                ex["bottom_coverage_edge_TRUE"] = cov[r]
                ex.round(5).to_csv(f"{DATA}/fdc_log_{name}.csv", index=False)
                examples[name] = (log, cov[r], s, row)
    R = pd.DataFrame(recs)
    R.to_csv(f"{DATA}/fdc_detection.csv", index=False)

    # ---- 감지 성능 요약
    summ = {}
    for name in ["healthy"] + SCEN:
        g = R[R["scenario"] == name]
        out = {"first_fail_median": float(g.loc[g["first_fail"] >= 0, "first_fail"].median()) if (g["first_fail"] >= 0).any() else None,
               "runs_with_fail": int((g["first_fail"] >= 0).sum()), "methods": {}}
        if (g["first_fail"] >= 0).any():
            out["loss_at_first_fail_median"] = float(g["loss_at_first_fail"].median())
        for m, _ in METHODS:
            det = g[f"det_{m}"]
            valid = det >= ONSET
            lead = (g["first_fail"] - det)[valid & (g["first_fail"] >= 0)]
            out["methods"][m] = {
                "false_before_onset": int(((det >= 0) & (det < ONSET)).sum()),
                "detected": int(valid.sum()),
                "det_median": float(det[valid].median()) if valid.any() else None,
                "det_q25": float(det[valid].quantile(0.25)) if valid.any() else None,
                "det_q75": float(det[valid].quantile(0.75)) if valid.any() else None,
                "lead_median": float(lead.median()) if len(lead) else None,
                "lead_min": float(lead.min()) if len(lead) else None,
                "alarm_before_fail": int((lead > 0).sum()), "n_lead": int(len(lead)),
                "loss_at_det_median": float(g.loc[valid, f"loss_at_det_{m}"].median()) if valid.any() else None}
        summ[name] = out
    res["detection"] = summ

    # ---- 원인 추정: 경보 시점의 EWMA 벡터 방향을 고장별 '지문'과 비교 (코사인 유사도)
    S = pd.DataFrame(sig_rows)
    diag = {}
    for lag in (0, 50):
        g = S[S["lag"] == lag]
        train, test = g[g["rep"] < N_REP // 2], g[g["rep"] >= N_REP // 2]
        unit = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)  # noqa: E731
        cent = {f: unit(unit(train.loc[train["scenario"] == f, FEATURE_KEYS].to_numpy()).mean(0)) for f in SCEN}
        V = unit(test[FEATURE_KEYS].to_numpy())
        pred = np.array(SCEN)[np.argmax(np.column_stack([V @ cent[f] for f in SCEN]), axis=1)]
        conf = pd.crosstab(test["scenario"].to_numpy(), pred).reindex(index=SCEN, columns=SCEN, fill_value=0)
        diag[f"lag_{lag}"] = {"accuracy": float(np.mean(pred == test["scenario"].to_numpy())), "n_test": int(len(test)),
                              "confusion": {a: {b: int(conf.loc[a, b]) for b in SCEN} for a in SCEN}}
    sig50 = S[S["lag"] == 50].groupby("scenario")[FEATURE_KEYS].mean().reindex(SCEN) / np.sqrt(LAM / (2 - LAM))
    res["diagnosis"] = diag
    res["signature_sigma_at_det_plus_50"] = {f: {k: float(sig50.loc[f, k]) for k in FEATURE_KEYS} for f in SCEN}

    # ---- 가상 계측(VM): 로그로 바닥 커버리지 예측. 입고 종횡비 계측을 더하면 얼마나 나아지나
    V = pd.concat(vm_rows, ignore_index=True)
    tr, te = V[V["rep"] % 2 == 0], V[V["rep"] % 2 == 1]
    vm = {}
    for key, cols in (("log_only", FEATURE_KEYS), ("log_plus_AR", FEATURE_KEYS + ["AR_meas"])):
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=0).fit(tr[cols], tr["cov"])
        yh = np.clip(m.predict(te[cols]), 0, 1)
        y = te["cov"].to_numpy()
        bad, flag = y < SPEC, yh < SPEC
        vm[key] = {"rmse": float(np.sqrt(np.mean((yh - y) ** 2))), "r2": float(1 - np.sum((yh - y) ** 2) / np.sum((y - y.mean()) ** 2)),
                   "fail_recall": float(np.sum(bad & flag) / max(bad.sum(), 1)), "fail_precision": float(np.sum(bad & flag) / max(flag.sum(), 1)),
                   "n_test": int(len(te)), "n_fail_test": int(bad.sum())}
    res["virtual_metrology"] = vm

    # ---------------- 그림 8: 숨은 고장(게이지) 시간 흐름
    log, cov0, s0, row0 = examples["gauge"]
    x = np.arange(1, W + 1)
    fig, ax = P.plt.subplots(3, 1, figsize=(8.6, 6.6), sharex=True, gridspec_kw=dict(hspace=0.28, height_ratios=[1, 1.15, 1.15]))
    a = ax[0]
    a.plot(x, log["chamber_P_Pa"], color=P.GRAY, lw=0.8)
    a.set_ylabel("챔버 압력\n지시값 [Pa]")
    a.set_title("게이지 영점 드리프트: 압력 지시값은 끝까지 정상으로 보인다")
    a.set_ylim(131.3, 135.3)
    b = ax[1]
    b.plot(x, s0["mewma"], color=P.BLUE, lw=1.2)
    b.axhline(mon.h["mewma"], color=P.INK2, lw=1)
    b.set_yscale("log")
    b.set_ylabel("전 센서 MEWMA\n통계량 T²")
    det = row0["det_mewma"]
    b.axvline(det + 1, color=P.BLUE, lw=1.2)
    b.text(det + 12, b.get_ylim()[1] * 0.35, f"경보: {det + 1}번째 웨이퍼", fontsize=9, va="top")
    b.text(W - 5, mon.h["mewma"] * 1.25, "관리 한계", fontsize=8.5, ha="right", color=P.INK2)
    c = ax[2]
    ok = cov0 >= SPEC
    c.scatter(x[ok], cov0[ok], s=5, color=P.GRAY, lw=0)
    c.scatter(x[~ok], cov0[~ok], s=9, color=P.CRIT, lw=0)
    c.axhline(SPEC, color=P.CRIT, lw=1.2)
    ff = row0["first_fail"]
    c.axvline(ff + 1, color=P.CRIT, lw=1.2)
    c.text(ff - 10, 0.895, f"첫 불량: {ff + 1}번째 웨이퍼\n(경보보다 {ff - det}장 뒤)", fontsize=9, color=P.CRIT, va="bottom", ha="right")
    c.text(8, SPEC + 0.002, "규격 0.95", fontsize=8.5, color=P.CRIT, va="bottom")
    c.set_ylabel("가장자리 홀\n바닥 커버리지 (실제)")
    c.set_xlabel("웨이퍼 순번")
    c.set_ylim(0.88, 1.005)
    for a_ in ax:
        a_.axvspan(0, ONSET, color="#f4f4f4", lw=0, zorder=0)
        a_.set_xlim(0, W)
    ax[0].text(ONSET / 2, 135.0, "정상 구간", fontsize=8.5, ha="center", color=P.INK2, va="top")
    ax[0].text(ONSET + 10, 135.0, "열화 진행 →", fontsize=8.5, color=P.INK2, va="top")
    P.note(fig, "모델 기반 가상 데이터 (실측 아님) · 반복 1회의 예 · 바닥 커버리지는 실제 라인에서는 전수 계측할 수 없는 값")
    P.save(fig, "fig8_fdc_timeline.png")

    # ---------------- 그림 9: 경보와 첫 불량의 순서 (시나리오 x 방법)
    fig, a = P.plt.subplots(figsize=(8.6, 4.3))
    style = {"shewhart": (P.YELLOW, "D"), "ewma": (P.AQUA, "s"), "mewma": (P.BLUE, "o"), "iforest": (P.ORANGE, "^")}
    rows_ = [f for f in SCEN]
    for yi, f in enumerate(rows_):
        base = len(rows_) - 1 - yi
        for k, (m, _) in enumerate(METHODS):
            d_ = summ[f]["methods"][m]
            if d_["detected"] < 0.8 * N_REP:        # 대부분의 반복에서 감지하지 못한 방법은 그리지 않는다
                continue
            yy = base + 0.27 - 0.18 * k
            c_, mk = style[m]
            a.plot([d_["det_q25"] + 1 - ONSET, d_["det_q75"] + 1 - ONSET], [yy, yy], color=c_, lw=2)
            a.plot(d_["det_median"] + 1 - ONSET, yy, mk, color=c_, ms=8, mec="white", mew=1.5)
        if summ[f]["first_fail_median"] is not None:
            g = R[(R["scenario"] == f) & (R["first_fail"] >= 0)]["first_fail"] + 1 - ONSET
            a.plot([g.quantile(0.25), g.quantile(0.75)], [base - 0.38, base - 0.38], color=P.CRIT, lw=2)
            a.plot(g.median(), base - 0.38, "X", color=P.CRIT, ms=9, mec="white", mew=1.2)
            a.text(g.quantile(0.75) + 12, base - 0.38, f"첫 불량 {g.median():.0f}장째", fontsize=8.5, va="center", color=P.CRIT)
        else:
            a.text(40, base - 0.38, "불량 없음 (공정 무해)", fontsize=8.5, va="center", color=P.INK2)
    a.set_yticks(range(len(rows_)))
    a.set_yticklabels([FAULTS[f]["label"] for f in rows_][::-1])
    a.set_xlabel("열화가 시작된 뒤 지난 웨이퍼 수")
    a.set_xlim(0, 520); a.set_ylim(-0.7, len(rows_) - 0.45)
    a.set_title("경보는 첫 불량보다 얼마나 먼저 울리나 (30회 반복의 중앙값과 사분위 범위)")
    a.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker=style[m][1], color=style[m][0], ls="", ms=8, mec="white", mew=1.5, label=lab) for m, lab in METHODS]
    hs.append(Line2D([], [], marker="X", color=P.CRIT, ls="", ms=9, mec="white", mew=1.2, label="첫 불량 웨이퍼"))
    a.legend(handles=hs, loc="upper right", ncol=1, fontsize=8.5)
    P.note(fig, "모델 기반 가상 데이터 (실측 아님) · 열화 속도는 가정값 · 표식이 없는 방법은 30회 중 24회 미만 감지")
    P.save(fig, "fig9_fdc_lead.png")

    # ---------------- 그림 10: 고장별 센서 지문
    Mx = sig50.to_numpy().T                                   # (센서, 고장)
    fig, a = P.plt.subplots(figsize=(7.4, 4.6))
    lim = 8.0
    im = a.imshow(np.clip(Mx, -lim, lim), cmap=P.DIV, vmin=-lim, vmax=lim, aspect="auto")
    a.set_xticks(range(len(SCEN))); a.set_xticklabels([FAULTS[f]["label"].replace(" (", "\n(") for f in SCEN], fontsize=8.5)
    a.set_yticks(range(len(FEATURES))); a.set_yticklabels([lab for _, lab in FEATURES])
    a.xaxis.tick_top()
    a.grid(False)
    for sp in a.spines.values():
        sp.set_visible(False)
    a.set_xticks(np.arange(-0.5, len(SCEN)), minor=True); a.set_yticks(np.arange(-0.5, len(FEATURES)), minor=True)
    a.grid(which="minor", color="white", lw=2)
    a.tick_params(which="minor", length=0)
    for i in range(Mx.shape[0]):
        for j in range(Mx.shape[1]):
            v = Mx[i, j]
            if abs(v) >= 1.5:
                a.text(j, i, ("▲ " if v > 0 else "▼ ") + f"{abs(v):.0f}σ", ha="center", va="center", fontsize=9,
                       color="white" if abs(v) > 5 else P.INK)
    cb = fig.colorbar(im, ax=a, pad=0.02)
    cb.set_label("정상 대비 이동 (EWMA 표준편차 배수, ±8 에서 색 고정)")
    cb.outline.set_visible(False)
    a.set_title("고장마다 움직이는 센서가 다르다 (경보 50장 뒤)", pad=38)
    P.note(fig, "모델 기반 가상 데이터 (실측 아님) · 1.5σ 미만은 표시 생략")
    P.save(fig, "fig10_signature.png")

    save_json("fdc.json", res)
    print("보정:", {k: (round(v["threshold"], 3), v["false_runs"]) for k, v in res["calibration"].items() if isinstance(v, dict)})
    for name in ["healthy"] + SCEN:
        o = summ[name]
        print(f"[{name}] 첫 불량 중앙값 {o['first_fail_median']}  (불량 발생 {o['runs_with_fail']}/{N_REP})  손실 {o.get('loss_at_first_fail_median')}")
        for m, _ in METHODS:
            d_ = o["methods"][m]
            print(f"    {m:9s} 감지 {d_['detected']:2d}/{N_REP}  중앙값 {d_['det_median']}  선행 {d_['lead_median']} (최소 {d_['lead_min']})  "
                  f"손실@경보 {d_['loss_at_det_median']}  오경보 {d_['false_before_onset']}")
    print("원인 추정:", {k: (v["accuracy"], v["n_test"]) for k, v in diag.items()})
    print(pd.DataFrame(diag["lag_0"]["confusion"]).T)
    print("가상 계측:", vm)
    print(sig50.round(1).T)


if __name__ == "__main__":
    main()
