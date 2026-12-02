"""물리·통계 점검 (pytest). 저장소 최상위 폴더에서 `pytest -q` 로 실행한다."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ald_model_fast as M  # noqa: E402
from vtool import equipment as E  # noqa: E402
from vtool import stats as S  # noqa: E402

MT = M.PRECURSORS["TMA"]["M"]


# ---------------------------------------------------------------- 공정 모델
def test_planar_limit_matches_langmuir():
    ex = np.logspace(-2, 1, 20)
    cov = M.simulate_batch(1e-3, ex, 1e-3, 4e18, MT)["cov_bottom"]
    tau = M.tau_from_exposure(ex, 1e-3, 4e18, MT)
    assert np.abs(cov - (1 - np.exp(-tau))).max() < 1e-5


def test_coverage_increases_with_exposure_and_decreases_with_depth():
    ex = np.linspace(0.5, 6.0, 12)
    r = M.simulate_batch(80.0, ex, 1e-3, 4e18, MT, return_profile=True)
    assert np.all(np.diff(r["cov_bottom"]) > 0)
    assert np.all(np.diff(r["profile"], axis=1) <= 1e-9)        # 입구 → 바닥으로 갈수록 낮다
    assert np.all((r["profile"] >= 0) & (r["profile"] <= 1))


def test_pressure_time_equivalence_and_diameter_independence():
    a = M.HoleALD(d=60e-9, AR=70).bottom_coverage(10.0, 0.30)
    b = M.HoleALD(d=140e-9, AR=70).bottom_coverage(30.0, 0.10)
    assert abs(a - b) < 1e-9                                    # 같은 AR, 같은 p*t 면 결과가 같다


def test_required_exposure_is_consistent_with_simulation():
    AR = np.array([20.0, 50.0, 80.0, 100.0])
    need = M.required_exposure(AR, 1e-3, 4e18, MT)
    cov = M.simulate_batch(AR, need, 1e-3, 4e18, MT)["cov_bottom"]
    assert np.abs(cov - 0.95).max() < 1e-3


def test_gordon_limit_at_high_sticking():
    need = M.required_exposure(200.0, 0.1, 4e18, MT)[0]
    assert abs(need / M.gordon_exposure(200.0, 4e18, MT) - 1.0) < 0.03


def test_design_formula_within_two_percent():
    rng = np.random.default_rng(0)
    AR, s0, q = rng.uniform(10, 100, 50), np.exp(rng.uniform(np.log(5e-4), np.log(2e-3), 50)), rng.uniform(3e18, 5e18, 50)
    need = M.required_exposure(AR, s0, q, MT)
    approx = q * M.impingement_factor(MT) * (np.log(20) / s0 + 1.5 * AR ** 2)
    assert np.abs(approx / need - 1).max() < 0.02


# ---------------------------------------------------------------- 장비 계층
def test_dose_equals_area_under_pulse():
    p_ss, T_on = 20.0, 0.2
    t, p = E.pulse_waveform(p_ss, T_on, 12.0, fs=20000.0)
    assert abs(np.sum(p) * (t[1] - t[0]) / (p_ss * T_on) - 1.0) < 0.01


def test_healthy_state_is_centred_on_nominal():
    st = E.sample_state(20000, np.random.default_rng(1))
    d = E.delivered(20.0, 0.2, st)
    assert abs(np.mean(d["p_ss"]) / 20.0 - 1.0) < 0.002
    assert abs(np.mean(d["T_on"]) - (0.2 - 0.005)) < 1e-4       # 순 지연 5 ms
    assert all(v.shape == (20000,) for v in st.values())


def test_faults_reduce_dose_only_when_they_should():
    for fault, harms in (("valve", True), ("source", True), ("gauge", True), ("pump", False)):
        st = E.sample_state(400, np.random.default_rng(2), fault=fault, onset=100)
        dose = E.delivered(20.0, 0.2, st)["dose_center"]
        drop = 1.0 - dose[-50:].mean() / dose[:100].mean()
        assert (drop > 0.15) if harms else (abs(drop) < 0.01)


def test_gauge_fault_is_hidden_in_pressure_reading_but_visible_in_apc():
    rng = np.random.default_rng(3)
    st = E.sample_state(600, rng, fault="gauge", onset=100)
    log, _ = E.make_log(20.0, 0.2, st, rng)
    assert abs(log["chamber_P_Pa"][-100:].mean() - log["chamber_P_Pa"][:100].mean()) < 0.1
    assert log["apc_pos_pct"][-100:].mean() > log["apc_pos_pct"][:100].mean() + 5.0


def test_tma_vapor_pressure_fit_reproduces_datasheet():
    assert abs(E.tma_vapor_pressure(20.0) / 9.05 - 1) < 0.03
    assert abs(E.tma_vapor_pressure(60.0) / 69.22 - 1) < 0.03


# ---------------------------------------------------------------- 통계 도구
def test_sobol_on_additive_function():
    # y = x1 + 2 x2 (x ~ U[0,1]) → S1 = 0.2, 0.8, 교호작용 없음
    r = S.sobol_indices(lambda X: X[:, 0] + 2 * X[:, 1] + 0 * X[:, 2],
                        [("a", 0, 1, "lin"), ("b", 0, 1, "lin"), ("c", 0, 1, "lin")], n_base=4096, n_boot=20)
    assert np.allclose(r["S1"], [0.2, 0.8, 0.0], atol=0.03)
    assert np.allclose(r["ST"], [0.2, 0.8, 0.0], atol=0.03)


def test_cpk_and_percentile_ppk_agree_for_normal_data():
    x = np.random.default_rng(4).normal(1.0, 0.1, 200000)
    assert abs(S.cpk_lower(x, 0.6) - 4 / 3) < 0.02
    assert abs(S.ppk_percentile_lower(x, 0.6) - 4 / 3) < 0.05


def test_ewma_recursion_and_run_rules():
    z = np.array([1.0, 0.0, 0.0])
    assert np.allclose(S.ewma(z, 0.1), [0.1, 0.09, 0.081])
    flags = np.array([0, 1, 1, 0, 1, 1, 1, 1, 0], bool)
    assert S.first_sustained(flags, 0, run=3) == 4
    assert S.count_runs(flags, run=3) == 1


def test_threshold_calibration_hits_target_false_run_rate():
    z = np.abs(np.random.default_rng(5).normal(size=100000))
    h = S.calibrate_threshold(z, rate=1e-4, run=3)
    assert S.count_runs(z > h, 3) <= 10
    assert S.count_runs(z > 0.95 * h, 3) > 10


# ---------------------------------------------------------------- 확장: 퍼지, 파형, 동시 고장, R2R
def test_purge_residual_decays_and_pump_slows_it():
    from vtool import purge as PG
    st = E.sample_state(2000, np.random.default_rng(6))
    r1 = PG.residual_pressure(0.15, st, 20.0)
    r2 = PG.residual_pressure(0.25, st, 20.0)
    assert np.all(r2 < r1)
    bad = dict(st, pump_eff=np.full(2000, 0.7))
    assert np.median(PG.residual_pressure(0.15, bad, 20.0)) > 1.5 * np.median(r1)
    assert PG.min_purge_nominal(40.0) > PG.min_purge_nominal(20.0)


def test_trace_features_recover_truth_at_1khz():
    from vtool.trace import extract_features, make_traces
    rng = np.random.default_rng(8)
    st = E.sample_state(500, rng)
    t, p, d = make_traces(20.0, 0.226, st, rng, 1000)
    f = extract_features(t, p)
    assert np.abs(f["valve_open_ms"] - st["t_open_ms"]).std() < 0.1
    assert np.abs(f["pulse_area_Pa_s"] / d["dose_center"] - 1).max() < 0.01


def test_multi_fault_levels_and_single_fault_backward_compatible():
    a = E.sample_state(300, np.random.default_rng(9), fault="valve", onset=100)
    b = E.sample_state(300, np.random.default_rng(9), fault=[dict(name="valve", onset=100)])
    assert np.allclose(a["t_open_ms"], b["t_open_ms"])
    c = E.sample_state(300, np.random.default_rng(9), fault=[dict(name="valve", onset=100, severity=0.5, shape="step"),
                                                               dict(name="gauge", onset=100, severity=0.5)])
    assert c["level_valve"][150] == 0.5 and c["level_gauge"][-1] == 0.5 and c["level_source"].max() == 0


def test_r2r_restores_dose_under_valve_drift():
    import vt9_r2r_pm as V
    ctl = V.R2R(20.0, 0.226)
    rng = np.random.default_rng(10)
    st = E.sample_state(400, rng, fault=[dict(name="valve", onset=0, severity=0.5, shape="step")])
    doses = []
    for i in range(400):
        t = float(ctl.t_next()[0])
        sti = {k: v[i:i + 1] for k, v in st.items()}
        lg, d = E.make_log(20.0, t, sti, rng)
        ctl.update(np.array([t]), lg["pulse_width_ms"].to_numpy() * 1e-3, lg["pulse_area_Pa_s"].to_numpy())
        doses.append(d["dose_center"][0])
    assert abs(np.mean(doses[-100:]) / ctl.target - 1) < 0.01
