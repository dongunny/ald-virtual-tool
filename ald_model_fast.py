"""ald_model_fast.py — 고종횡비 홀 ALD 반주기(half-cycle) 모델, 배치 계산판

경진대회 v7 패키지의 ald_model.HoleALD 가 푸는 반주기 문제(원통 홀 안의 Knudsen 확산 +
비가역 Langmuir 흡착)를 같은 지배 방정식으로 다시 구현하되, 조건 수천 개를 한꺼번에
계산하도록 무차원화·벡터화했다. 호출 방식(HoleALD, PRECURSORS, T_DEFAULT)은 v7과 맞췄다.

지배 방정식 (z: 입구 0 → 바닥 L, n: 전구체 수밀도, theta: 표면 커버리지)
    기체   D_K d2n/dz2 = (v/d) s0 (1 - theta) n          D_K = d v / 3  (Knudsen 확산)
    입구   n(0) = p / (k T)
    바닥   -D_K dn/dz = (v/4) s0 (1 - theta_b) n          (바닥 면도 전구체를 소모)
    표면   q dtheta/dt = s0 (1 - theta) n v / 4           (비가역 Langmuir 흡착)

무차원화 (zeta = z/L, u = n/n0)
    d2u/dzeta2 = phi2 (1 - theta) u          phi2 = 3 s0 AR^2
    -du/dzeta|_1 = beta (1 - theta_b) u      beta = (3/4) s0 AR
    dtheta/dtau = (1 - theta) u              tau  = s0 p t / (q sqrt(2 pi m k T))
결과적으로 커버리지 분포는 (tau, phi2, beta) 세 수만으로 정해진다. 홀 지름 d 는 AR 을 통해서만
들어오고, 압력 p 와 시간 t 는 곱(노출량 p*t)으로만 들어온다.

수치 해법
    공간: 균일 격자 N 구간(절점 N+1개), 2차 중심차분. 바닥 절점은 반(半) 격자 수지식.
    시간: theta 는 지수 적분(예측-수정, 2차), 한 스텝의 최대 변화량이 dtheta_max 가 되도록
          조건마다 스텝을 자동 조절. u 는 매 스텝 준정상 삼중대각 연립방정식(SPD)을 푼다.
    배치: 서로 독립인 조건 B개를 하나의 큰 삼중대각 계로 이어 붙여 LAPACK(dptsv)으로 한 번에 푼다.

주의: 이 모델이 내는 값은 모두 계산값이며 실제 장비 측정값이 아니다.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import lapack

KB = 1.380649e-23          # J/K
NA = 6.02214076e23         # 1/mol
T_DEFAULT = 493.15         # K (220 °C: Arts 2019 부착계수 추출 시 기판 온도 추정값)
N_DEFAULT = 200            # 격자 구간 수 (vt0_validate.py 의 수렴 확인 값)
DTHETA_DEFAULT = 0.02      # 한 스텝 최대 커버리지 변화 (vt0_validate.py 의 수렴 확인 값)

# 부착계수 범위: Arts et al., J. Vac. Sci. Technol. A 37, 030908 (2019)
PRECURSORS = {
    "TMA": {"M": 72.09e-3, "s0": 1.0e-3, "s0_range": (0.5e-3, 2.0e-3)},   # Al(CH3)3 단량체, kg/mol
    "H2O": {"M": 18.015e-3, "s0": 1.26e-4, "s0_range": (0.8e-4, 2.0e-4)},
}


# ------------------------------------------------------------------ 물리량
def impingement_factor(M, T=T_DEFAULT):
    """sqrt(2 pi m k T) [Pa s m^2]. 압력 p 에서 표면 충돌 유속은 p / 이 값."""
    m = np.asarray(M, float) / NA
    return np.sqrt(2.0 * np.pi * m * KB * np.asarray(T, float))


def tau_from_exposure(exposure, s0, q, M, T=T_DEFAULT):
    """노출량 [Pa s] → 무차원 시간 tau."""
    return np.asarray(s0, float) * np.asarray(exposure, float) / (np.asarray(q, float) * impingement_factor(M, T))


def exposure_from_tau(tau, s0, q, M, T=T_DEFAULT):
    """무차원 시간 tau → 노출량 [Pa s]."""
    return np.asarray(tau, float) * np.asarray(q, float) * impingement_factor(M, T) / np.asarray(s0, float)


def gordon_exposure(AR, q, M, T=T_DEFAULT):
    """Gordon(2003) 의 홀 전체 피복 노출량 [Pa s]: S sqrt(2 pi m k T) (1 + 19a/4 + 3a^2/2)."""
    a = np.asarray(AR, float)
    return np.asarray(q, float) * impingement_factor(M, T) * (1.0 + 4.75 * a + 1.5 * a * a)


# ------------------------------------------------------------------ 무차원 풀이
def _solve_u(theta, phi2, beta, h):
    """theta (B, N+1) 가 주어졌을 때 준정상 농도 u (B, N+1) 를 구한다."""
    B, n1 = theta.shape
    N = n1 - 1
    sink = 1.0 - theta[:, 1:]                                   # 절점 1..N
    diag = 2.0 + (h * h) * phi2[:, None] * sink
    diag[:, -1] = 1.0 + h * (0.5 * h * phi2 + beta) * sink[:, -1]   # 바닥 절점
    off = np.full((B, N), -1.0)
    off[:, -1] = 0.0                                            # 조건 사이 결합 없음
    rhs = np.zeros((B, N))
    rhs[:, 0] = 1.0                                             # u(0) = 1
    _, _, x, info = lapack.dptsv(diag.ravel(), off.ravel()[:-1], rhs.ravel())
    if info != 0:
        raise RuntimeError(f"삼중대각 풀이 실패 (info={info})")
    u = np.empty_like(theta)
    u[:, 0] = 1.0
    u[:, 1:] = x.reshape(B, N)
    return u


def solve_dimensionless(phi2, beta, tau_end, N=N_DEFAULT, dtheta_max=DTHETA_DEFAULT,
                        target=None, max_steps=200_000):
    """무차원 문제를 배치로 적분한다.

    phi2, beta, tau_end : 길이 B 배열
    target : None 이면 tau_end 까지 적분해 커버리지 분포를 돌려준다.
             값(예: 0.95)을 주면 바닥 커버리지가 target 에 닿는 tau 를 함께 구한다
             (tau_end 안에 닿지 못하면 nan).
    반환 : theta (B, N+1) [입구→바닥],  tau_hit (B,) 또는 None
    """
    phi2 = np.atleast_1d(np.asarray(phi2, float))
    beta = np.atleast_1d(np.asarray(beta, float))
    tau_end = np.broadcast_to(np.atleast_1d(np.asarray(tau_end, float)), phi2.shape).copy()
    B = phi2.size
    h = 1.0 / N
    theta = np.zeros((B, N + 1))
    tau = np.zeros(B)
    tau_hit = np.full(B, np.nan) if target is not None else None
    active = np.flatnonzero(tau_end > 0)
    for _ in range(max_steps):
        if active.size == 0:
            break
        th = theta[active]
        p2, be = phi2[active], beta[active]
        u0 = _solve_u(th, p2, be, h)
        rate = (1.0 - th) * u0
        dt = dtheta_max / np.maximum(rate.max(axis=1), 1e-300)
        dt = np.minimum(dt, tau_end[active] - tau[active])
        th_pred = 1.0 - (1.0 - th) * np.exp(-u0 * dt[:, None])            # 예측
        u1 = _solve_u(th_pred, p2, be, h)
        th_new = 1.0 - (1.0 - th) * np.exp(-0.5 * (u0 + u1) * dt[:, None])  # 수정
        done = np.zeros(active.size, bool)
        if target is not None:
            b0, b1 = th[:, -1], th_new[:, -1]
            hit = (b1 >= target) & (b0 < target)
            if hit.any():
                # 스텝 안에서 ln(1-theta_b) 가 선형이라고 보고 도달 시각을 보간
                f = (np.log1p(-b0[hit]) - np.log1p(-target)) / (np.log1p(-b0[hit]) - np.log1p(-b1[hit]))
                tau_hit[active[hit]] = tau[active[hit]] + f * dt[hit]
                done |= hit
        theta[active] = th_new
        tau[active] += dt
        done |= tau[active] >= tau_end[active] * (1.0 - 1e-12)
        active = active[~done]
    else:
        raise RuntimeError("max_steps 초과: dtheta_max 또는 tau_end 를 확인하세요")
    return theta, tau_hit


# ------------------------------------------------------------------ 물리 단위 인터페이스
def simulate_batch(AR, exposure, s0, q, M, T=T_DEFAULT, N=N_DEFAULT, dtheta_max=DTHETA_DEFAULT,
                   return_profile=False):
    """조건 B개를 한 번에 계산한다. exposure = 분압 x 시간 [Pa s].

    반환 dict: cov_bottom, cov_top, cov_mean (각 길이 B), 선택적으로 profile (B, N+1)
    """
    AR, exposure, s0, q, M, T = np.broadcast_arrays(*[np.atleast_1d(np.asarray(x, float))
                                                      for x in (AR, exposure, s0, q, M, T)])
    phi2 = 3.0 * s0 * AR * AR
    beta = 0.75 * s0 * AR
    tau = tau_from_exposure(exposure, s0, q, M, T)
    theta, _ = solve_dimensionless(phi2, beta, tau, N=N, dtheta_max=dtheta_max)
    w = np.full(N + 1, 1.0 / N)
    w[0] = w[-1] = 0.5 / N                                       # 사다리꼴 평균
    out = dict(cov_bottom=theta[:, -1].copy(), cov_top=theta[:, 0].copy(), cov_mean=theta @ w)
    if return_profile:
        out["profile"] = theta
    return out


def required_exposure(AR, s0, q, M, T=T_DEFAULT, target=0.95, N=N_DEFAULT, dtheta_max=DTHETA_DEFAULT):
    """바닥 커버리지가 target 에 닿는 최소 노출량 [Pa s] (배치)."""
    AR, s0, q, M, T = np.broadcast_arrays(*[np.atleast_1d(np.asarray(x, float)) for x in (AR, s0, q, M, T)])
    phi2 = 3.0 * s0 * AR * AR
    beta = 0.75 * s0 * AR
    # 상한: 반응 한계(-ln(1-target)) + 확산 한계(phi2/2) 를 넉넉히 덮는 tau
    tau_max = 4.0 * (-np.log1p(-target) + 0.5 * phi2 + beta) + 5.0
    _, tau_hit = solve_dimensionless(phi2, beta, tau_max, N=N, dtheta_max=dtheta_max, target=target)
    if np.isnan(tau_hit).any():
        raise RuntimeError("target 에 닿지 못한 조건이 있습니다 (tau_max 부족)")
    return exposure_from_tau(tau_hit, s0, q, M, T)


class HoleALD:
    """v7 ald_model.HoleALD 와 같은 방식으로 부르는 단일 조건용 래퍼."""

    def __init__(self, shape="cylinder", d=100e-9, AR=50.0, T=T_DEFAULT, M=PRECURSORS["TMA"]["M"],
                 s0=1.0e-3, q=4.0e18, N=N_DEFAULT):
        if shape != "cylinder":
            raise NotImplementedError("이 배치판은 원통 홀(cylinder)만 다룬다")
        self.shape, self.d, self.AR, self.T, self.M, self.s0, self.q, self.N = shape, d, AR, T, M, s0, q, N

    @property
    def alpha(self):
        """확산-반응 지수 phi2 = 3 s0 AR^2 (클수록 확산 지배)."""
        return 3.0 * self.s0 * self.AR ** 2

    def coverage_profile(self, p, t):
        """분압 p [Pa], 펄스 시간 t [s] 뒤의 커버리지 분포 (입구 → 바닥)."""
        r = simulate_batch(self.AR, p * t, self.s0, self.q, self.M, self.T, N=self.N, return_profile=True)
        return r["profile"][0]

    def bottom_coverage(self, p, t):
        return float(self.coverage_profile(p, t)[-1])

    def min_exposure(self, target=0.95):
        """바닥 커버리지 target 에 필요한 최소 노출량 [Pa s]."""
        return float(required_exposure(self.AR, self.s0, self.q, self.M, self.T, target, N=self.N)[0])
