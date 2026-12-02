"""vt3_surrogate.py — 대리모델: 시뮬레이션 결과를 흉내 내는 빠른 예측 모델.

같은 DOE 3,000건으로 세 가지 입력 방식을 비교한다.
    A) 원시 변수 6개 (AR, 지름, 분압, 시간, 부착계수, 사이트 밀도)
    B) 무차원 수 3개 (무차원 노출량 tau, 확산-반응 지수 phi2, 종횡비)  ← 지배 방정식의 무차원화
    C) 설계식 특징 2개 (노출량 / 설계식의 필요한 노출량, phi2)          ← vt2 에서 확인한 근사 설계식
평가: 따로 떼어 둔 600건(시험 자료)에서 오차와 합격/불합격 판정 일치율, 학습 자료 수에 따른 오차.
활용: 종횡비-노출량 평면의 공정 윈도우 지도를 즉시 그린다.
결과: results/surrogate.json, figures/fig4_surrogate.png, figures/fig5_window_by_AR.png
"""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

import ald_model_fast as M
from vtool import DATA, NOTE, SPEC, save_json
from vtool import plotting as P


def feats_raw(d):
    return np.column_stack([d["AR"], d["d_nm"], d["p_Pa"], np.log10(d["t_s"]), np.log10(d["s0"]), d["q"] / 1e18,
                            (d["precursor"] == "TMA").astype(float)])


def feats_phys(d):
    return np.column_stack([np.log10(d["tau"]), np.log10(d["phi2"]), np.log10(d["AR"])])


def feats_formula(d):
    unit = d["q"] * d["precursor"].map(lambda p: float(M.impingement_factor(M.PRECURSORS[p]["M"])))
    need = unit * (np.log(20.0) / d["s0"] + 1.5 * d["AR"] ** 2)       # 반응 항 + 확산 항
    return np.column_stack([np.log10(d["exposure_Pa_s"] / need), np.log10(d["phi2"])])


FEATS = (("raw", feats_raw), ("physics", feats_phys), ("formula", feats_formula))


def make_model():
    return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.06, max_leaf_nodes=31, random_state=0)


def score(y, yhat):
    yhat = np.clip(yhat, 0.0, 1.0)
    err = yhat - y
    truth, pred = y >= SPEC, yhat >= SPEC
    return {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))), "max_abs": float(np.abs(err).max()),
            "pass_fail_agreement": float(np.mean(truth == pred)),
            "false_pass": int(np.sum(pred & ~truth)), "false_fail": int(np.sum(~pred & truth)), "n": int(y.size)}


def main():
    P.setup()
    d = pd.read_csv(f"{DATA}/doe_runs.csv")
    tr, te = train_test_split(d, test_size=0.2, random_state=0, stratify=d["precursor"])
    res = {"note": NOTE, "n_train": len(tr), "n_test": len(te), "model": "HistGradientBoostingRegressor"}
    fitted, pred = {}, {}
    for key, ff in FEATS:
        m = make_model().fit(ff(tr), tr["cov_bottom"])
        fitted[key], pred[key] = m, np.clip(m.predict(ff(te)), 0, 1)
        res[key] = score(te["cov_bottom"].to_numpy(), pred[key])

    # 학습 자료 수에 따른 오차 (무작위 부분집합 5회 평균)
    sizes = [100, 200, 400, 800, 1600, len(tr)]
    curve = {k: [] for k, _ in FEATS}
    rng = np.random.default_rng(1)
    for n in sizes:
        for key, ff in FEATS:
            r = []
            for _ in range(5):
                sub = tr.iloc[rng.choice(len(tr), n, replace=False)]
                r.append(score(te["cov_bottom"].to_numpy(), make_model().fit(ff(sub), sub["cov_bottom"]).predict(ff(te)))["rmse"])
            curve[key].append(float(np.mean(r)))
    res["learning_curve"] = {"n_train": sizes, **curve}

    # 공정 윈도우 지도: 종횡비 x 노출량 (TMA 기준 조건)
    Mt, s0, q = M.PRECURSORS["TMA"]["M"], 1.0e-3, 4.0e18
    ARg, EXg = np.linspace(10, 100, 181), np.logspace(np.log10(0.3), np.log10(20), 201)
    A, E = np.meshgrid(ARg, EXg)
    grid = pd.DataFrame({"precursor": "TMA", "AR": A.ravel(), "exposure_Pa_s": E.ravel(), "s0": s0, "q": q,
                         "phi2": 3 * s0 * A.ravel() ** 2})
    t0 = time.time()
    Z = np.clip(fitted["formula"].predict(feats_formula(grid)), 0, 1).reshape(A.shape)
    t_sur = time.time() - t0
    t0 = time.time()
    Zsim = M.simulate_batch(A.ravel(), E.ravel(), s0, q, Mt)["cov_bottom"].reshape(A.shape)
    t_sim = time.time() - t0
    res["window_map"] = {"n_points": int(A.size), "surrogate_s": round(t_sur, 3), "simulation_s": round(t_sim, 1),
                         "map_rmse": float(np.sqrt(np.mean((Z - Zsim) ** 2))),
                         "pass_fail_agreement": float(np.mean((Z >= SPEC) == (Zsim >= SPEC)))}

    # ---------------- 그림 4
    fig, ax = P.plt.subplots(1, 3, figsize=(10.4, 3.6), gridspec_kw=dict(wspace=0.34))
    y = te["cov_bottom"].to_numpy()
    for a, key, title, c in ((ax[0], "raw", "A. 원시 변수 6개", P.ORANGE), (ax[1], "formula", "C. 설계식 특징 2개", P.BLUE)):
        a.plot([0, 1], [0, 1], color=P.AXIS, lw=1)
        a.scatter(y, pred[key], s=9, color=c, alpha=0.6, lw=0)
        a.set_xlabel("시뮬레이션 바닥 커버리지")
        a.set_title(title)
        a.text(0.04, 0.9, f"RMSE {res[key]['rmse']:.4f}\n판정 일치 {res[key]['pass_fail_agreement']:.1%}", fontsize=9, va="top")
        a.set_xlim(0, 1.02); a.set_ylim(0, 1.02); a.set_box_aspect(1)
    ax[0].set_ylabel("대리모델 예측")
    c = ax[2]
    c.plot(sizes, curve["raw"], color=P.ORANGE, marker="o", ms=6, mec="white", mew=1.5)
    c.plot(sizes, curve["physics"], color=P.AQUA, marker="o", ms=6, mec="white", mew=1.5)
    c.plot(sizes, curve["formula"], color=P.BLUE, marker="o", ms=6, mec="white", mew=1.5)
    c.set_xscale("log"); c.set_yscale("log")
    c.set_xlabel("학습에 쓴 시뮬레이션 수"); c.set_ylabel("시험 자료 RMSE")
    c.set_title("자료 수에 따른 오차")
    c.set_xlim(80, 30000); c.set_box_aspect(1)
    for key, name in (("raw", "A 원시 변수"), ("physics", "B 무차원 수"), ("formula", "C 설계식")):
        c.text(sizes[-1] * 1.12, curve[key][-1], name, ha="left", va="center", fontsize=9)
    P.note(fig, "모델 기반 가상 데이터 (실측 아님) · 시험 자료 600건")
    P.save(fig, "fig4_surrogate.png")

    # ---------------- 그림 5
    fig, a = P.plt.subplots(figsize=(6.4, 4.2))
    cf = a.contourf(A, E, Z, levels=np.linspace(0, 1, 11), cmap=P.SEQ)
    a.contour(A, E, Zsim, levels=[SPEC], colors=[P.INK], linewidths=2)
    a.contour(A, E, Z, levels=[SPEC], colors=["white"], linewidths=1, linestyles="--")
    a.set_yscale("log")
    a.set_xlabel("종횡비 AR"); a.set_ylabel("노출량 [Pa·s]")
    a.set_title("종횡비별 공정 윈도우 (TMA, 대리모델로 즉시 계산)")
    a.grid(False)
    a.text(52, 11, "합격 (바닥 커버리지 0.95 이상)", fontsize=9, color="white", ha="center")
    a.text(99, 0.33, "불합격\n검은 선: 시뮬레이션의 0.95 경계\n흰 점선: 대리모델의 0.95 경계", fontsize=8.5, color=P.INK,
           ha="right", va="bottom")
    cb = fig.colorbar(cf, ax=a, pad=0.02)
    cb.set_label("바닥 커버리지")
    cb.outline.set_visible(False)
    P.note(fig)
    P.save(fig, "fig5_window_by_AR.png")

    save_json("surrogate.json", res)
    for key in ("raw", "physics", "formula"):
        print(f"{key:8s}:", res[key])
    print("학습 곡선:", res["learning_curve"])
    print("지도:", res["window_map"])


if __name__ == "__main__":
    main()
