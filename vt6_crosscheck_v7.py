"""vt6_crosscheck_v7.py — (선택) 경진대회 v7 패키지와 배치판(ald_model_fast)을 같은 조건에서 비교한다.

v7 의 ald_model.py 가 들어 있는 폴더를 알려 주면, 무작위 조건 n 개에서 두 구현의 바닥 커버리지를 비교한다.
    python vt6_crosscheck_v7.py --v7 "C:/Users/.../ald_sim_v7" --n 200
v7 호출 방식은 run6_doe.py 와 같다:
    HoleALD("cylinder", d=, AR=, T=T_DEFAULT, M=PRECURSORS[전구체]["M"], s0=, q=, N=300).coverage_profile(p, t)
결과: results/crosscheck_v7.json
"""
import argparse
import importlib.util
import os
import time

import numpy as np

import ald_model_fast as M
from vt1_doe import sample
from vtool import SPEC, save_json


def load_v7(folder):
    path = os.path.join(folder, "ald_model.py")
    if not os.path.exists(path):
        raise SystemExit(f"ald_model.py 를 찾을 수 없습니다: {path}")
    spec = importlib.util.spec_from_file_location("ald_model_v7", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description="v7 과 배치판 비교")
    ap.add_argument("--v7", required=True, help="v7 의 ald_model.py 가 있는 폴더")
    ap.add_argument("--n", type=int, default=200, help="전구체별 비교 조건 수")
    ap.add_argument("--grid", type=int, default=300, help="v7 격자 수 N")
    args = ap.parse_args()
    v7 = load_v7(args.v7)
    out = {"n_per_precursor": args.n, "v7_folder": os.path.abspath(args.v7)}
    for prec in ("TMA", "H2O"):
        df = sample(prec, args.n, seed=7)
        t0 = time.time()
        slow = np.array([v7.HoleALD("cylinder", d=r.d_nm * 1e-9, AR=r.AR, T=v7.T_DEFAULT, M=v7.PRECURSORS[prec]["M"],
                                    s0=r.s0, q=r.q, N=args.grid).coverage_profile(r.p_Pa, r.t_s)[-1] for r in df.itertuples()])
        t_slow = time.time() - t0
        t0 = time.time()
        fast = M.simulate_batch(df["AR"], df["p_Pa"] * df["t_s"], df["s0"], df["q"], M.PRECURSORS[prec]["M"])["cov_bottom"]
        t_fast = time.time() - t0
        diff = np.abs(fast - slow)
        out[prec] = {"max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
                     "pass_fail_agreement": float(np.mean((fast >= SPEC) == (slow >= SPEC))),
                     "v7_s_per_run": t_slow / args.n, "fast_s_per_run": t_fast / args.n,
                     "speedup": t_slow / max(t_fast, 1e-9)}
        print(f"{prec}: 최대 차이 {diff.max():.2e}, 평균 차이 {diff.mean():.2e}, 판정 일치 {out[prec]['pass_fail_agreement']:.1%}, "
              f"속도 {out[prec]['speedup']:.0f}배")
    save_json("crosscheck_v7.json", out)


if __name__ == "__main__":
    main()
