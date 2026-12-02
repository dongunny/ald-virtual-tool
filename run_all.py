"""run_all.py — 전체 분석을 순서대로 다시 실행한다 (2코어 노트북 기준 25분 안팎).

    python run_all.py            # 전부
    python run_all.py 0 1 2      # 일부 단계만
같은 코드를 다시 돌리면 같은 숫자가 나온다 (난수 씨앗 고정).
"""
import importlib
import sys
import time

STEPS = {
    "0": ("vt0_validate", "모델 검증"),
    "1": ("vt1_doe", "가상 실험계획 3,000회"),
    "2": ("vt2_sensitivity", "민감도와 무차원화"),
    "3": ("vt3_surrogate", "대리모델"),
    "4": ("vt4_montecarlo", "장비 변동 몬테카를로"),
    "5": ("vt5_fdc", "이상 감지와 원인 추정"),
    "6": ("vt7_purge", "펄스·퍼지 함께 정하기 (기생 CVD)"),
    "7": ("vt8_trace_faults", "센서 파형, 갑작스런·동시 고장"),
    "8": ("vt9_r2r_pm", "R2R 자동 보정과 PM 정책"),
    "9": ("make_summary", "요약표 만들기"),
    "10": ("web.build_simulator", "웹 시뮬레이터 만들기 (docs/index.html)"),
}


def main():
    keys = [a for a in sys.argv[1:] if a in STEPS] or list(STEPS)
    argv0, t_all = sys.argv[:1], time.time()
    for k in keys:
        mod, title = STEPS[k]
        print(f"\n===== [{k}] {title} ({mod}.py) =====", flush=True)
        t0 = time.time()
        sys.argv = argv0                      # 각 단계는 기본 설정으로 실행
        importlib.import_module(mod).main()
        print(f"----- {time.time() - t0:.0f}초", flush=True)
    print(f"\n전체 {time.time() - t_all:.0f}초. 수치는 results/, 그림은 figures/, 표 자료는 data/ 에 있습니다.")


if __name__ == "__main__":
    main()
