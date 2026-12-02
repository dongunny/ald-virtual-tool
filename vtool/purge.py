"""퍼지 계층: TMA 펄스가 끝난 뒤 챔버에 남은 전구체가 H2O 펄스와 만나 기생 CVD 를 일으키는 위험.

ALD 가 ALD 로 남으려면 두 전구체가 기체 상태에서 만나면 안 된다. TMA 밸브가 닫힌 뒤 남은 분압은
두 경로로 줄어든다고 본다 (가정).
    빠른 성분: 챔버 기체가 펌프로 빠져나감. 시정수 tau_f = tau_fill / pump_eff (펌프가 약해지면 느려진다)
    느린 성분: 벽에 물리흡착했던 TMA 가 다시 떨어져 나옴. 시정수 tau_s, 비율 a
        p_res(t) / p_end = (1 - a) exp(-t / tau_f) + a exp(-t / tau_s)
H2O 밸브가 열리는 순간의 잔류 TMA 분압 p_res [Pa] 를 기생 CVD 지표로 쓴다.
규격(가정): p_res <= P_RES_SPEC (0.02 Pa, 20 Pa 펄스의 0.1 %). 분압을 높이면 펄스는 짧아지지만 퍼지는 길어진다. 홀 내부의 잔류 기체는 Knudsen 확산 시간이 수 us 로 짧아 무시한다.

모든 매개변수는 가정값이며 README '가정값' 표에 적었다.
"""
import numpy as np

from .equipment import NOMINAL

TAU_SLOW_S = 0.12       # 벽 탈착 꼬리 시정수 [s]
A_SLOW = 2.0e-3         # 벽 탈착 꼬리 비율
P_RES_SPEC = 0.02       # 기생 CVD 규격: H2O 도입 시 잔류 TMA 분압 [Pa]
TAU_JITTER = 0.03       # 웨이퍼 간 배기 시정수 편차 (상대 1 sigma)


def residual_pressure(t_purge, st, p_end, rng=None):
    """퍼지 t_purge [s] 뒤의 잔류 TMA 분압 [Pa] (웨이퍼별 배열). p_end: 펄스 끝의 분압 [Pa] (배열 가능).

    퍼지 시간은 TMA 닫힘 명령부터 H2O 열림 명령까지로 정의한다.
    실제 TMA 가 닫힌 시각은 닫힘 응답만큼 늦고, H2O 가 열린 시각은 열림 응답만큼 늦다(같은 밸브 사양 가정).
    """
    n = st["AR"].size
    jit = np.exp(rng.normal(0, TAU_JITTER, n)) if rng is not None else 1.0
    tau_f = NOMINAL["tau_fill_ms"] * 1e-3 / st["pump_eff"] * jit
    t_eff = np.clip(t_purge - st["t_close_ms"] * 1e-3 + st["t_open_ms"] * 1e-3, 0.0, None)
    return p_end * ((1.0 - A_SLOW) * np.exp(-t_eff / tau_f) + A_SLOW * np.exp(-t_eff / TAU_SLOW_S))


def min_purge_nominal(p_set, pump_eff=1.0, p_spec=P_RES_SPEC):
    """기준 장비(편차 없음)에서 잔류 분압이 p_spec 에 닿는 퍼지 시간 [s]."""
    r_spec = p_spec / p_set
    tau_f = NOMINAL["tau_fill_ms"] * 1e-3 / pump_eff
    t = np.linspace(0, 1.0, 200001)
    r = (1 - A_SLOW) * np.exp(-t / tau_f) + A_SLOW * np.exp(-t / TAU_SLOW_S)
    t_eff = float(t[np.argmax(r <= r_spec)])
    return t_eff + (NOMINAL["t_close_ms"] - NOMINAL["t_open_ms"]) * 1e-3
