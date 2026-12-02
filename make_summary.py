"""make_summary.py — results/*.json 에서 핵심 수치만 뽑아 results/summary.md 로 정리한다.

README 와 보고서에 적는 숫자는 모두 이 표에서 가져온다. 분석을 다시 돌리면 이 파일도 다시 만들어진다.
"""
import os

from vtool import RES, load_json
from vtool.equipment import FAULTS

METHOD = {"shewhart": "펄스 면적 개별값", "ewma": "펄스 면적 EWMA", "mewma": "전 센서 MEWMA", "iforest": "전 센서 Isolation Forest"}
VAR = {"t_s": "펄스 시간", "AR": "종횡비", "p_Pa": "분압", "s0": "부착계수", "q": "사이트 밀도", "d_nm": "홀 지름"}


def pct(x, n=1):
    return f"{100 * x:.{n}f} %"


def main():
    v, doe, sen = load_json("validation.json"), load_json("doe.json"), load_json("sensitivity.json")
    sur, mc, fdc = load_json("surrogate.json"), load_json("montecarlo.json"), load_json("fdc.json")
    L = ["# 핵심 수치 요약 (자동 생성)", "", "모든 값은 모델 기반 가상 데이터에서 나왔다. 실측값이 아니다.", ""]

    L += ["## 1. 모델 검증", "", "| 항목 | 결과 |", "| --- | --- |",
          f"| 평면 한계(해석해)와의 최대 오차 | {v['planar_max_abs_err']:.1e} |",
          f"| 독립 구현(BDF 적분)과의 최대 차이, {v['independent_solver']['n_cases']}개 조건 | {v['independent_solver']['max_abs_diff']:.1e} |",
          f"| 침투 깊이의 노출량 지수 (이론 0.5) | {v['penetration_slope']:.3f} |",
          f"| Gordon 식 대비 필요한 노출량, 종횡비 100 / 200 | {v['gordon']['ratio_AR100']:.3f} / {v['gordon']['ratio_AR200']:.3f} |",
          f"| 기본 격자·시간 스텝의 최대 오차 (바닥 커버리지) | {v['default_max_abs_err']:.1e} |",
          f"| DOE 95 % 통과율 TMA / H2O (v7 보고값 62 % / 44 %) | {pct(doe['pass_rate']['TMA'])} / {pct(doe['pass_rate']['H2O'])} |", ""]

    L += ["## 2. 민감도 (Sobol 총 지수, TMA)", "", "| 변수 | 탐색 범위 전체 | 운전점 ±10 % |", "| --- | --- | --- |"]
    wide, loc = sen["sobol_wide"]["TMA"], sen["sobol_local"]["indices"]
    for k in sorted(wide, key=lambda k: -wide[k]["ST"]):
        L.append(f"| {VAR[k]} | {wide[k]['ST']:.2f} | {loc[k]['ST']:.2f} |")
    e = sen["collapse"]["design_formula_rel_err"]
    L += ["", f"근사 설계식 `D95 = q·sqrt(2πmkT)·(ln20/s0 + 1.5·AR²)` 의 오차: {pct(e['min'])} ~ {pct(e['max'])} (DOE 3,000건).", ""]

    L += ["## 3. 대리모델 (시험 자료 600건)", "", "| 입력 | RMSE | 합격/불합격 판정 일치 | 불합격을 합격으로 본 건수 |", "| --- | --- | --- | --- |"]
    for k, name in (("raw", "A 원시 변수 6개"), ("physics", "B 무차원 수 3개"), ("formula", "C 설계식 특징 2개")):
        L.append(f"| {name} | {sur[k]['rmse']:.4f} | {pct(sur[k]['pass_fail_agreement'])} | {sur[k]['false_pass']} |")
    w = sur["window_map"]
    L += ["", f"공정 윈도우 지도 {w['n_points']:,}점: 대리모델 {w['surrogate_s']} 초, 시뮬레이션 {w['simulation_s']} 초.", ""]

    L += ["## 4. 장비 변동 몬테카를로 (TMA, 종횡비 80, 웨이퍼 {:,}장)".format(mc["n_wafer"]), "",
          f"기준 조건의 필요한 노출량 {mc['required_exposure_nominal_Pa_s']:.2f} Pa·s (20 Pa 에서 {1e3 * mc['required_exposure_nominal_Pa_s'] / 20:.0f} ms).", "",
          "| 레시피 | 분압 [Pa] | 펄스 [ms] | 불량률 | 마진 Cpk |", "| --- | --- | --- | --- | --- |"]
    for name, r in mc["recipes"].items():
        fr = "0 / {:,}".format(mc["n_wafer"]) if r["fail_rate"] == 0 else pct(r["fail_rate"], 3 if r["fail_rate"] < 0.001 else 1)
        L.append(f"| {name} | {r['p_Pa']:.0f} | {r['t_ms']:.0f} | {fr} | {r['cpk']:.2f} |")
    rm, b = mc["required_margin"], mc["budget"]
    L += ["", "Cpk 1.33 에 필요한 마진: " + ", ".join(f"{k.replace('Pa', ' Pa')} {pct(val['cpk_1.33'], 0)}" for k, val in rm.items()) + ".",
          f"권장 레시피의 마진 예산: 설정 마진 {pct(b['nominal_log_margin'])}(로그) 가운데 밸브 지연 {pct(-b['shift_valve'])}, "
          f"가장자리 분압 저하 {pct(-b['shift_edge'])} 를 잃고 평균 {pct(b['mean_margin'])} 가 남는다. 웨이퍼 간 표준편차 {pct(b['sigma_total'])}.", "",
          "| 마진 분산 기여 | 몫 |", "| --- | --- |"]
    for k, val in sorted(b["variance_share"].items(), key=lambda kv: -kv[1]):
        L.append(f"| {k} | {pct(val)} |")
    r2 = mc["recipes"]["R2 권장 마진 (20 Pa)"]
    L += ["", f"커버리지에 정규 가정 Cpk 를 쓰면 {r2['coverage_cpk_normal']:.2f}, 백분위 방식 Ppk 는 {r2['coverage_ppk_percentile']:.2f}, "
          f"로그 마진 Cpk 는 {r2['cpk']:.2f} (왜도 {r2['margin_skew']:.2f}).", ""]

    d = fdc["detection"]
    L += ["## 5. 이상 감지 (권장 레시피, 열화 시작 {}번째 웨이퍼, {}회 반복)".format(fdc["onset"], fdc["n_rep"]), "",
          "| 시나리오 | 첫 불량 (열화 시작 뒤) | 방법 | 경보 (열화 시작 뒤) | 선행 웨이퍼 수 | 경보가 먼저인 반복 |", "| --- | --- | --- | --- | --- | --- |"]
    for f in ("valve", "source", "gauge", "pump"):
        ff = d[f]["first_fail_median"]
        for m, name in METHOD.items():
            x = d[f]["methods"][m]
            if x["detected"] < 0.8 * fdc["n_rep"]:
                det, lead, cnt = f"감지 {x['detected']}/{fdc['n_rep']}", "-", "-"
            else:
                det = f"{x['det_median'] + 1 - fdc['onset']:.0f}장째"
                lead = f"{x['lead_median']:.0f}" if x["lead_median"] is not None else "-"
                cnt = f"{x['alarm_before_fail']}/{x['n_lead']}" if x["n_lead"] else "-"
            L.append(f"| {FAULTS[f]['label']} | {'불량 없음' if ff is None else f'{ff + 1 - fdc['onset']:.0f}장째'} | {name} | {det} | {lead} | {cnt} |")
    g, vm = fdc["diagnosis"], fdc["virtual_metrology"]
    L += ["", f"경보 시점의 노출량 손실(MEWMA, 밸브 시나리오) {pct(d['valve']['methods']['mewma']['loss_at_det_median'])}, "
          f"첫 불량 시점 {pct(d['valve']['loss_at_first_fail_median'])}.",
          f"원인 추정 정확도: 경보 시점 {pct(g['lag_0']['accuracy'])} ({g['lag_0']['n_test']}건), 50장 뒤 {pct(g['lag_50']['accuracy'])}.",
          f"가상 계측 R²: 로그만 {vm['log_only']['r2']:.2f}, 입고 종횡비 계측 추가 {vm['log_plus_AR']['r2']:.2f}. "
          f"불량 재현율 {pct(vm['log_only']['fail_recall'], 0)} → {pct(vm['log_plus_AR']['fail_recall'], 0)}.", ""]

    pg, tf, rp = load_json("purge.json"), load_json("trace_faults.json"), load_json("r2r_pm.json")
    o, ob = pg["optimum_healthy"], pg["optimum_pumpdeg"]
    r20 = next(r for r in pg["rows"] if r["p_Pa"] == 20.0)
    L += ["## 6. 펄스·퍼지 함께 정하기 (기생 CVD, 웨이퍼 {:,}장)".format(pg["n_wafer"]), "",
          "| 분압 | 펄스 | 퍼지 | 반주기 | 펌프 30 % 저하 대비 퍼지 |", "| --- | --- | --- | --- | --- |"]
    for r in pg["rows"]:
        if r["p_Pa"] in (10.0, 20.0, 30.0, 40.0, 60.0, 100.0):
            L.append(f"| {r['p_Pa']:.0f} Pa | {r['t_pulse_ms']:.0f} ms | {r['t_purge_ms']:.0f} ms | {r['half_cycle_ms']:.0f} ms | {r['t_purge_pumpdeg_ms']:.0f} ms |")
    L += ["", f"반주기 최단: 정상 펌프 {o['p_Pa']:.0f} Pa · {o['half_cycle_ms']:.0f} ms (20 Pa {r20['half_cycle_ms']:.0f} ms 대비 "
          f"{pct(1 - o['half_cycle_ms'] / r20['half_cycle_ms'], 0)} 단축), 펌프 저하 대비 {ob['p_Pa']:.0f} Pa · {ob['half_cycle_pumpdeg_ms']:.0f} ms.",
          f"정상 펌프로 최적화한 레시피를 펌프가 30 % 약해진 장비에서 쓰면 기생 CVD 불량률 {pct(pg['cvd_fail_rate_healthy_recipe_pump_-30%'], 0)}.",
          f"같은 퍼지 시간에서 정규분포 Cpk {pg['cvd_20Pa_normal_cpk_at_ppk_design']:.2f} 대 백분위 Ppk 1.33 (분포가 한쪽으로 기울어 정규 가정이 과대평가).", ""]
    L += ["## 7. 센서 파형 · 갑작스런 고장 · 동시 고장", "", "| 샘플링 | 밸브 열림 응답 오차 | 펄스 폭 오차 | 서서히 지연 감지 |", "| --- | --- | --- | --- |"]
    for r in tf["sampling"]:
        L.append(f"| {r['fs_Hz']:,} Hz | {r['open_err_sd_ms']:.2f} ms | {r['width_err_sd_ms']:.2f} ms | {r['detect_ramp_median']:.0f}장 |")
    sc = tf["scenarios"]
    L += ["", "| 시나리오 | 첫 불량 | 개별값 | EWMA | MEWMA |", "| --- | --- | --- | --- | --- |"]
    for k, v in sc.items():
        L.append(f"| {v['label']} | {v['first_fail_median']:.0f}장째 | {v['detect_shewhart_median']:.0f}장째 | {v['detect_ewma_median']:.0f}장째 | {v['detect_mewma_median']:.0f}장째 |")
    idr = tf["identified_rate"]
    L += ["", "동시 고장을 정확히 식별한 비율 (기본 센서 10개 → 기준 압력계 추가): " +
          ", ".join(f"{sc[k]['label']} {pct(idr['base'][k], 0)} → {pct(idr['plus_ref'][k], 0)}" for k in sc) + ".", ""]
    rr, best = rp["r2r"], rp["best"]
    L += ["## 8. R2R 자동 보정과 PM 정책", "", "| 고장 | 불량 (보정 없음) | 불량 (R2R) | 펄스 증가 |", "| --- | --- | --- | --- |"]
    for k, lab in (("valve", "밸브 지연"), ("source", "소스 고갈"), ("gauge", "게이지 드리프트")):
        L.append(f"| {lab} | {rr[k]['fails_no_r2r_mean']:.0f} / 1,000 | {rr[k]['fails_r2r_mean']:.1f} / 1,000 | +{pct(rr[k]['pulse_increase_after_onset'], 0)} |")
    names = {"run_to_failure": "사후 정비", "fixed": "주기 정비", "cbm": "상태 기반", "cbm_r2r": "상태 기반 + R2R"}
    L += ["", "| PM 정책 | 최적 설정 | 1,000장당 비용 | 평균 PM 간격 |", "| --- | --- | --- | --- |"]
    for k, v in best.items():
        L.append(f"| {names[k]} | {v['param'] if v['param'] is not None else '-'} | {v['cost_per_1000_good']:.1f} | {v['wafers_per_pm']:,.0f}장 |")
    L.append("")

    with open(os.path.join(RES, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
