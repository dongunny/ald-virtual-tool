"""가상 ALD 장비 계층: 장비 상태 → 전구체 노출량 → 홀 바닥 커버리지, 그리고 장비 로그.

공정 모델(ald_model_fast)은 "홀 입구에 분압 p 가 t 초 동안 걸린다"고만 가정한다.
이 모듈은 그 앞단, 즉 장비가 실제로 웨이퍼에 얼마의 노출량을 전달하는지를 계산한다.

    레시피(p_set, t_set)
      └ 장비 상태: 밸브 열림/닫힘 응답, 소스 공급량, 챔버 압력, 캐리어 유량, 히터 온도
          └ 웨이퍼 중심 노출량 = p_ss x T_on
              p_ss = p_set x f_source x f_press x f_flow      (정상상태 전구체 분압)
              T_on = t_set - (열림 응답 - 닫힘 응답)            (밸브가 실제로 열려 있던 시간)
          └ 웨이퍼 가장자리 노출량 = 중심 노출량 x (1 - edge_drop)
              └ 공정 모델 → 가장자리 홀의 바닥 커버리지 (가장 불리한 위치)

노출량이 p_ss x T_on 인 이유: 챔버를 1차 지연계(채움 시정수 = 비움 시정수 = tau_fill)로 보면
상승 구간에서 모자란 면적과 밸브가 닫힌 뒤 꼬리 면적이 정확히 상쇄된다. 시정수는 파형의
모양(피크)만 바꾸고 적분값(노출량)은 바꾸지 않는다. 퍼지가 충분하다는 가정이 깔려 있다.

모든 변동 크기는 가정값이다. 근거는 README 의 '가정값' 표에 적었다.
"""
import numpy as np
import pandas as pd

import ald_model_fast as M

# ------------------------------------------------------------------ 기준 조건
NOMINAL = dict(
    precursor="TMA",
    AR=80.0, d_nm=100.0,          # 대상 구조: 지름 100 nm, 종횡비 80 원통 홀
    s0=1.0e-3, q=4.0e18,          # TMA 부착계수, 표면 사이트 밀도 [m^-2]
    T_wafer=493.15,               # 웨이퍼 온도 [K] (220 °C)
    P_total=133.3,                # 챔버 압력 설정 [Pa] (1 Torr)
    Q_carrier=200.0,              # 캐리어 유량 설정 [sccm]
    T_can=25.0,                   # 캐니스터 온도 설정 [°C]
    t_open_ms=12.0,               # ALD 밸브 열림 응답 [ms] (명령 → 열림)
    t_close_ms=7.0,               # ALD 밸브 닫힘 응답 [ms]
    tau_fill_ms=15.0,             # 챔버 채움/비움 시정수 [ms]
    edge_drop=0.03,               # 웨이퍼 가장자리의 분압 저하 비율
    apc_pos=35.0,                 # APC(스로틀) 밸브 개도 [%]
    heater_pwr=60.0,              # 히터 출력 [%]
)

# 정상 장비의 웨이퍼 간 변동 (1 sigma)
SIGMA = dict(
    t_open_ms=0.7, t_close_ms=0.7,   # 밸브 응답 편차 → 순 지연 편차 약 1 ms
    T_can=0.1,                       # 캐니스터 온도 [°C] → 증기압 약 0.6 %
    P_total_rel=0.004,               # 챔버 압력 제어 오차
    Q_carrier_rel=0.004,             # 캐리어 유량 오차
    T_wafer=1.5,                     # 웨이퍼 온도 [K]
    edge_drop=0.01,                  # 가장자리 분압 저하의 웨이퍼 간 편차
    AR_rel=0.02,                     # 입고 구조 종횡비 편차 (식각 깊이·지름 변동)
    s0_log=0.10,                     # 부착계수 편차 (표면 상태·온도, 로그 정규)
    q_rel=0.02,                      # 사이트 밀도 편차
)

# 센서(로그) 잡음 (1 sigma)
SENSOR = dict(
    valve_open_ms=0.2, pulse_width_ms=0.3, pulse_peak_rel=0.004, pulse_area_rel=0.004,
    chamber_P_Pa=0.15, apc_pos_pct=0.15, canister_T_C=0.02, carrier_rel=0.001,
    heater_T_C=0.2, heater_pwr_pct=0.5,
)

FEATURES = [
    ("valve_open_ms", "밸브 열림 응답 [ms]"),
    ("pulse_width_ms", "펄스 폭 [ms]"),
    ("pulse_peak_Pa", "펄스 피크 압력 [Pa]"),
    ("pulse_area_Pa_s", "펄스 면적 [Pa·s]"),
    ("chamber_P_Pa", "챔버 압력 지시값 [Pa]"),
    ("apc_pos_pct", "APC 밸브 개도 [%]"),
    ("canister_T_C", "캐니스터 온도 [°C]"),
    ("carrier_sccm", "캐리어 유량 [sccm]"),
    ("heater_T_C", "히터 온도 [°C]"),
    ("heater_pwr_pct", "히터 출력 [%]"),
]
FEATURE_KEYS = [k for k, _ in FEATURES]

# 열화 시나리오: 고장 시작 뒤 끝까지 선형으로 진행한다. max 는 마지막 웨이퍼에서의 크기.
FAULTS = {
    "valve": dict(label="ALD 밸브 응답 지연", max=60.0, unit="ms 열림 응답 증가", harms_process=True),
    "source": dict(label="소스 공급 저하 (잔량 감소)", max=0.30, unit="공급량 감소 비율", harms_process=True),
    "gauge": dict(label="압력 게이지 영점 드리프트", max=0.30, unit="실제 압력 저하 비율", harms_process=True),
    "pump": dict(label="펌프 배기 성능 저하", max=0.30, unit="배기 속도 저하 비율", harms_process=False),
}

# ------------------------------------------------------------------ 소스 증기압
# TMA 증기압 [mmHg]: Albemarle TMA Technical Data Sheet 의 표 (20~60 °C)
_VP_T = np.array([20.0, 30.0, 40.0, 50.0, 60.0]) + 273.15
_VP_P = np.array([9.05, 15.97, 27.01, 43.98, 69.22])
_VP_B, _VP_A = np.polyfit(1.0 / _VP_T, np.log(_VP_P), 1)   # ln P = A + B / T


def tma_vapor_pressure(T_C):
    """TMA 증기압 [mmHg]. Clausius-Clapeyron 꼴 ln P = A + B/T 을 위 표에 맞춘 식."""
    return np.exp(_VP_A + _VP_B / (np.asarray(T_C, float) + 273.15))


# ------------------------------------------------------------------ 장비·웨이퍼 상태
def _fault_specs(fault, onset, severity, shape):
    if fault is None:
        return []
    if isinstance(fault, str):
        return [dict(name=fault, onset=onset, severity=severity, shape=shape)]
    return [dict(dict(onset=0, severity=1.0, shape="ramp"), **f) for f in fault]


def sample_state(n, rng, fault=None, onset=0, severity=1.0, shape="ramp"):
    """웨이퍼 n 장의 (숨은) 실제 상태를 만든다.

    fault  : None, FAULTS 의 키 하나, 또는 여러 고장의 목록
             [dict(name="valve", onset=200, severity=0.5, shape="ramp"|"step"), ...]
             ramp: onset 부터 끝까지 선형으로 열화, step: onset 에서 한 번에 severity 만큼 변함.
    반환   : 길이 n 배열들의 dict. ramp 는 가장 많이 진행된 고장의 진행도(0~1), level_<고장> 은 고장별 진행도.
    """
    nom, sg = NOMINAL, SIGMA
    idx = np.arange(n)
    lv = {k: np.zeros(n) for k in FAULTS}
    for f in _fault_specs(fault, onset, severity, shape):
        if f["name"] not in FAULTS:
            raise KeyError(f["name"])
        if f["shape"] == "step":
            prog = (idx >= f["onset"]).astype(float)
        else:
            prog = np.clip((idx - f["onset"]) / max(n - 1 - f["onset"], 1), 0.0, 1.0)
        lv[f["name"]] = lv[f["name"]] + prog * f["severity"]
    amt = {k: FAULTS[k]["max"] * lv[k] for k in FAULTS}

    st = dict(
        ramp=np.max(np.vstack(list(lv.values()))
                    , axis=0),
        t_open_ms=nom["t_open_ms"] + amt["valve"] + rng.normal(0, 1, n) * sg["t_open_ms"] * (1.0 + 2.0 * lv["valve"]),
        t_close_ms=nom["t_close_ms"] + rng.normal(0, sg["t_close_ms"], n),
        T_can=nom["T_can"] + rng.normal(0, sg["T_can"], n),
        f_fill=1.0 - amt["source"],
        P_actual=nom["P_total"] * (1.0 - amt["gauge"] + rng.normal(0, sg["P_total_rel"], n)),
        Q_actual=nom["Q_carrier"] * (1.0 + rng.normal(0, sg["Q_carrier_rel"], n)),
        pump_eff=1.0 - amt["pump"],
        T_wafer=nom["T_wafer"] + rng.normal(0, sg["T_wafer"], n),
        edge_drop=np.clip(nom["edge_drop"] + rng.normal(0, sg["edge_drop"], n), 0.0, None),
        AR=nom["AR"] * (1.0 + rng.normal(0, sg["AR_rel"], n)),
        s0=nom["s0"] * np.exp(rng.normal(0, sg["s0_log"], n)),
        q=nom["q"] * (1.0 + rng.normal(0, sg["q_rel"], n)),
    )
    for k in FAULTS:
        st[f"level_{k}"] = lv[k]
    return st


def delivered(p_set, t_set, st):
    """레시피와 장비 상태에서 실제 전달된 노출량을 계산한다."""
    nom = NOMINAL
    T_on = np.clip(t_set - (st["t_open_ms"] - st["t_close_ms"]) * 1e-3, 0.0, None)
    f_source = tma_vapor_pressure(st["T_can"]) / tma_vapor_pressure(nom["T_can"]) * st["f_fill"]
    f_press = st["P_actual"] / nom["P_total"]
    f_flow = nom["Q_carrier"] / st["Q_actual"]            # 캐리어가 많으면 전구체가 묽어진다
    p_ss = p_set * f_source * f_press * f_flow
    dose_c = p_ss * T_on
    return dict(T_on=T_on, p_ss=p_ss, f_source=f_source, f_press=f_press, f_flow=f_flow,
                dose_center=dose_c, dose_edge=dose_c * (1.0 - st["edge_drop"]),
                peak=p_ss * (1.0 - np.exp(-T_on / (nom["tau_fill_ms"] * 1e-3))))


def molar_mass(precursor=None):
    return M.PRECURSORS[precursor or NOMINAL["precursor"]]["M"]


def required_exposure(st, target=0.95):
    """각 웨이퍼의 구조·표면 상태에서 바닥 커버리지 target 에 필요한 노출량 [Pa s]."""
    return M.required_exposure(st["AR"], st["s0"], st["q"], molar_mass(), st["T_wafer"], target)


def nominal_required_exposure(target=0.95):
    nom = NOMINAL
    return float(M.required_exposure(nom["AR"], nom["s0"], nom["q"], molar_mass(), nom["T_wafer"], target)[0])


def coverage(st, dose):
    """노출량 dose 에서의 홀 바닥 커버리지 (공정 모델 호출)."""
    return M.simulate_batch(st["AR"], dose, st["s0"], st["q"], molar_mass(), st["T_wafer"])["cov_bottom"]


# ------------------------------------------------------------------ 장비 로그
def make_log(p_set, t_set, st, rng):
    """웨이퍼별 장비 로그(센서 요약값)를 만든다. 센서가 보는 값만 담고 숨은 상태는 담지 않는다.

    주의: 챔버 압력 지시값은 제어 루프가 설정값에 맞추므로, 게이지가 틀어져도 정상으로 보인다.
    펄스 피크·면적은 기저선을 뺀 값이라 게이지 영점과 무관하게 실제 분압 변화를 따른다.
    """
    nom, sn = NOMINAL, SENSOR
    n = st["AR"].size
    d = delivered(p_set, t_set, st)
    g = lambda s: rng.normal(0, s, n)  # noqa: E731
    apc = nom["apc_pos"] * (nom["P_total"] / st["P_actual"]) * (st["Q_actual"] / nom["Q_carrier"]) / st["pump_eff"]
    log = pd.DataFrame({
        "valve_open_ms": st["t_open_ms"] + g(sn["valve_open_ms"]),
        "pulse_width_ms": d["T_on"] * 1e3 + g(sn["pulse_width_ms"]),
        "pulse_peak_Pa": d["peak"] * (1.0 + g(sn["pulse_peak_rel"])),
        "pulse_area_Pa_s": d["dose_center"] * (1.0 + g(sn["pulse_area_rel"])),
        "chamber_P_Pa": nom["P_total"] + g(sn["chamber_P_Pa"]),
        "apc_pos_pct": apc + g(sn["apc_pos_pct"]),
        "canister_T_C": st["T_can"] + g(sn["canister_T_C"]),
        "carrier_sccm": st["Q_actual"] * (1.0 + g(sn["carrier_rel"])),
        "heater_T_C": st["T_wafer"] - 273.15 + g(sn["heater_T_C"]),
        "heater_pwr_pct": nom["heater_pwr"] + 0.8 * (st["T_wafer"] - nom["T_wafer"]) + g(sn["heater_pwr_pct"]),
    })
    return log, d


def pulse_waveform(p_ss, T_on, t_open_ms, fs=5000.0, t_end=None):
    """그림용 펄스 파형 p(t). t=0 이 밸브 열림 명령."""
    tau = NOMINAL["tau_fill_ms"] * 1e-3
    t0 = t_open_ms * 1e-3
    t_end = t_end or (t0 + T_on + 8 * tau)
    t = np.arange(0.0, t_end, 1.0 / fs)
    p = np.zeros_like(t)
    on = (t >= t0) & (t <= t0 + T_on)
    p[on] = p_ss * (1.0 - np.exp(-(t[on] - t0) / tau))
    off = t > t0 + T_on
    p[off] = p_ss * (1.0 - np.exp(-T_on / tau)) * np.exp(-(t[off] - t0 - T_on) / tau)
    return t, p
