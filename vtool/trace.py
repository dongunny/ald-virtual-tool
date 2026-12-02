"""센서 트레이스: 웨이퍼마다 압력 파형을 샘플링하고, 그 파형에서 요약 특징을 뽑는다.

vt5 의 장비 로그는 '밸브 열림 응답', '펄스 폭' 같은 요약값이 이미 있다고 가정했다.
실제 장비에서는 압력계가 일정 간격으로 찍은 파형에서 이 값을 계산해야 한다. 이 모듈은
    1) 파형 생성: 밸브 열림 명령을 t = 0 으로 한 1차 지연 응답 + 센서 잡음, 샘플링 주파수 fs
    2) 특징 추출: 10 % 문턱 교차 시각(선형 보간), 고원 압력, 면적(사다리꼴), 피크
를 구현해, 샘플링 주파수가 특징 정확도와 고장 감지 속도에 주는 영향을 본다.
"""
import numpy as np
import pandas as pd

from .equipment import NOMINAL, delivered

NOISE_ABS_PA = 0.05      # 압력계 잡음 [Pa] (가정)
NOISE_REL = 0.003        # 상대 잡음 (가정)
LEVEL = 0.10             # 교차 문턱 (고원 압력의 10 %)


def make_traces(p_set, t_set, st, rng, fs):
    """웨이퍼별 압력 파형 (n, m) 과 시간축을 만든다. 첫 샘플 시각은 웨이퍼마다 [0, 1/fs) 에서 무작위."""
    d = delivered(p_set, t_set, st)
    n = st["AR"].size
    tau = NOMINAL["tau_fill_ms"] * 1e-3
    dt = 1.0 / fs
    t_end = t_set + 0.12
    m = int(np.ceil(t_end / dt)) + 1
    t = rng.uniform(0, dt, (n, 1)) + dt * np.arange(m)[None, :]
    t0 = (st["t_open_ms"] * 1e-3)[:, None]
    T_on = d["T_on"][:, None]
    p_ss = d["p_ss"][:, None]
    rise = p_ss * (1.0 - np.exp(-np.clip(t - t0, 0, None) / tau))
    p_end = p_ss * (1.0 - np.exp(-T_on / tau))
    fall = p_end * np.exp(-np.clip(t - t0 - T_on, 0, None) / tau)
    p = np.where(t < t0, 0.0, np.where(t <= t0 + T_on, rise, fall))
    p = p * (1.0 + rng.normal(0, NOISE_REL, p.shape)) + rng.normal(0, NOISE_ABS_PA, p.shape)
    return t, p, d


def _cross(t, p, thr, rising=True):
    """각 행에서 thr 를 처음(rising) 또는 마지막(falling)으로 건너는 시각, 선형 보간."""
    above = p >= thr[:, None]
    n, m = p.shape
    rows = np.arange(n)
    if rising:
        j = np.argmax(above, axis=1)                         # 처음 문턱 위
        j = np.clip(j, 1, m - 1)
        i0, i1 = j - 1, j
    else:
        j = m - 1 - np.argmax(above[:, ::-1], axis=1)        # 마지막 문턱 위
        j = np.clip(j, 0, m - 2)
        i0, i1 = j, j + 1
    p0, p1 = p[rows, i0], p[rows, i1]
    t0, t1 = t[rows, i0], t[rows, i1]
    f = np.clip((thr - p0) / np.where(np.abs(p1 - p0) < 1e-12, 1e-12, p1 - p0), 0, 1)
    return t0 + f * (t1 - t0)


def extract_features(t, p):
    """파형에서 밸브 열림 응답 [ms], 펄스 폭 [ms], 피크 [Pa], 면적 [Pa s] 를 추정한다.

    1차 지연 응답이라 문턱 교차 시각은 실제 열림·닫힘보다 늦다. 그 몫(tau ln 10/9, tau ln 10)을 뺀다.
    """
    tau = NOMINAL["tau_fill_ms"] * 1e-3
    peak = p.max(axis=1)
    plateau = np.array([np.median(row[row >= 0.9 * pk]) for row, pk in zip(p, peak)])
    thr = LEVEL * plateau
    t_up = _cross(t, p, thr, rising=True) - tau * np.log(1.0 / (1.0 - LEVEL))
    t_dn = _cross(t, p, thr, rising=False) - tau * np.log(1.0 / LEVEL)
    dt = np.diff(t, axis=1)
    area = np.sum(0.5 * (p[:, 1:] + p[:, :-1]) * dt, axis=1)
    return pd.DataFrame({"valve_open_ms": 1e3 * t_up, "pulse_width_ms": 1e3 * (t_dn - t_up),
                         "pulse_peak_Pa": peak, "pulse_area_Pa_s": area})
