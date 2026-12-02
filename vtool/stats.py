"""통계 도구: Sobol 전역 민감도, 공정능력지수, EWMA / MEWMA 관리도.

외부 패키지 없이 numpy·scipy 만으로 짧게 구현했다. 각 함수 머리말에 정의와 출처를 적었다.
"""
import numpy as np
from scipy.signal import lfilter
from scipy.stats import qmc


# ------------------------------------------------------------------ Sobol 전역 민감도
def scale_unit(u, bounds):
    """[0,1) 표본 u (n, k) 를 실제 범위로 바꾼다. bounds: [(이름, 최소, 최대, 'lin'|'log'), ...]"""
    x = np.empty_like(u)
    for j, (_, lo, hi, sc) in enumerate(bounds):
        if sc == "log":
            x[:, j] = np.exp(np.log(lo) + u[:, j] * (np.log(hi) - np.log(lo)))
        else:
            x[:, j] = lo + u[:, j] * (hi - lo)
    return x


def sobol_indices(func, bounds, n_base=2048, seed=0, n_boot=300):
    """1차 지수 S1 과 총 지수 ST 를 구한다.

    S1_j : 변수 j 혼자서 설명하는 출력 분산의 비율
    ST_j : 변수 j 가 다른 변수와의 교호작용까지 포함해 관여하는 분산의 비율
    표본: Sobol 수열로 행렬 A, B 를 만들고 j 열만 바꾼 AB_j 를 평가 (모델 호출 n_base x (k+2) 회)
    추정식: S1 은 Saltelli(2010), ST 는 Jansen(1999). 신뢰구간은 행 재표본(bootstrap) 95%.
    func : (n, k) 배열을 받아 길이 n 출력을 돌려주는 함수
    """
    k = len(bounds)
    u = qmc.Sobol(d=2 * k, scramble=True, seed=seed).random(n_base)
    A, B = scale_unit(u[:, :k], bounds), scale_unit(u[:, k:], bounds)
    X = [A, B]
    for j in range(k):
        ABj = A.copy()
        ABj[:, j] = B[:, j]
        X.append(ABj)
    y = np.asarray(func(np.vstack(X)), float).reshape(k + 2, n_base)
    fA, fB, fAB = y[0], y[1], y[2:]

    def est(idx):
        a, b, ab = fA[idx], fB[idx], fAB[:, idx]
        var = np.var(np.concatenate([a, b]))
        s1 = np.mean(b * (ab - a), axis=1) / var
        st = 0.5 * np.mean((a - ab) ** 2, axis=1) / var
        return s1, st

    s1, st = est(np.arange(n_base))
    rng = np.random.default_rng(seed + 1)
    boot = np.array([np.concatenate(est(rng.integers(0, n_base, n_base))) for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    names = [b[0] for b in bounds]
    return {"names": names, "S1": s1, "ST": st, "S1_lo": lo[:k], "S1_hi": hi[:k], "ST_lo": lo[k:], "ST_hi": hi[k:],
            "n_eval": int(n_base * (k + 2)), "y_mean": float(np.mean(y)), "y_var": float(np.var(y[:2]))}


# ------------------------------------------------------------------ 공정능력
def cpk_lower(x, lsl):
    """하한 규격만 있을 때의 공정능력지수 (mean - LSL) / (3 sigma). 정규분포를 가정한다."""
    x = np.asarray(x, float)
    return float((x.mean() - lsl) / (3.0 * x.std(ddof=1)))


def ppk_percentile_lower(x, lsl):
    """정규분포가 아닐 때 쓰는 백분위 방식(ISO 22514-2): (중앙값 - LSL) / (중앙값 - 0.135 백분위)."""
    x = np.asarray(x, float)
    med, p = np.median(x), np.percentile(x, 0.135)
    return float((med - lsl) / (med - p)) if med > p else float("inf")


def skew_kurt(x):
    x = np.asarray(x, float)
    z = (x - x.mean()) / x.std()
    return float(np.mean(z ** 3)), float(np.mean(z ** 4) - 3.0)


# ------------------------------------------------------------------ 관리도
def ewma(z, lam=0.1):
    """EWMA 통계량 E_i = lam z_i + (1 - lam) E_{i-1}, E_0 = 0. z 는 (n,) 또는 (n, p)."""
    return lfilter([lam], [1.0, -(1.0 - lam)], np.asarray(z, float), axis=0)


def mewma_t2(z, cov_inv, lam=0.1):
    """다변량 EWMA(Lowry 1992)의 T2 = E' (lam/(2-lam) Sigma)^-1 E. z 는 표준화된 (n, p)."""
    e = ewma(z, lam)
    return np.einsum("ij,jk,ik->i", e, cov_inv, e) * (2.0 - lam) / lam


def first_sustained(flags, start=0, run=3):
    """start 이후 처음으로 run 개 연속 True 가 시작되는 위치. 없으면 -1."""
    flags = np.asarray(flags, bool)
    c = 0
    for i in range(start, flags.size):
        c = c + 1 if flags[i] else 0
        if c >= run:
            return i - run + 1
    return -1


def count_runs(flags, run=3):
    """run 개 이상 연속 True 인 구간의 개수."""
    f = np.asarray(flags, bool).astype(np.int8)
    d = np.diff(np.concatenate([[0], f, [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return int(np.sum(ends - starts >= run))


def calibrate_threshold(stat, rate=1e-4, run=3):
    """정상 자료의 통계량 stat 에서, 'run 연속 초과'가 웨이퍼 1장당 rate 회 이하가 되는 가장 낮은 한계."""
    stat = np.asarray(stat, float)
    allowed = int(np.floor(rate * stat.size))
    lo, hi = np.quantile(stat, 0.90), stat.max()
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if count_runs(stat > mid, run) > allowed:
            lo = mid
        else:
            hi = mid
    return float(hi)
