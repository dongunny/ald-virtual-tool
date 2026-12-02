# ALD 가상 장비: 장비 변동에서 단차 피복 불량, 그리고 보정과 정비까지

[![tests](https://github.com/dongunny/ald-virtual-tool/actions/workflows/tests.yml/badge.svg)](https://github.com/dongunny/ald-virtual-tool/actions/workflows/tests.yml)
&nbsp;[English summary](README.en.md)
&nbsp;·&nbsp;**[웹 시뮬레이터 열기](https://dongunny.github.io/ald-virtual-tool/)**

> 이 저장소의 모든 데이터는 **모델이 만든 가상 데이터**다. 실제 장비나 팹의 측정값이 아니다.

고종횡비 구조의 Al2O3 열 ALD(TMA/H2O) 확산-반응 모델 앞에 **가상 장비 계층**을 붙였다.
밸브, 소스, 압력 게이지, 유량, 히터, 펌프가 흔들리거나 열화할 때 홀 바닥 커버리지와 기생 CVD가 어떻게 변하는지 계산하고,
장비 엔지니어의 일을 순서대로 따라간다: **레시피 설계 → 감지 → 원인 진단 → 자동 보정 → 정비 시점 결정**.

2026 한국 대학생 반도체 설계 경진대회에 낸 공정 모델(v7)을 확장한 개인 프로젝트다.

![가상 장비 구성](figures/fig_pipeline.png)

## 답한 질문

대상은 TMA 반주기, 지름 100 nm·종횡비 80 원통 홀, 220 °C이다. 규격은 웨이퍼 가장자리 홀의 바닥 커버리지 0.95 이상, 기생 CVD는 H2O 도입 시 잔류 TMA 0.02 Pa 이하(가정)다.

| 단계 | 질문 | 답 |
| --- | --- | --- |
| 설계 | 무엇이 바닥 커버리지를 흔드나 | 양산 범위(운전점 ±10 %)에서는 종횡비가 1위(Sobol 총 지수 0.50)이고 홀 지름은 0이다. 필요한 노출량은 `q·sqrt(2πmkT)·(ln20/s0 + 1.5·AR²)`로 1.5 % 안에서 맞는다. |
| 설계 | 장비가 흔들릴 때 레시피는 얼마나 버티나 | 계산상 최소 노출량 그대로면 가장자리 홀의 90 %가 불량이다. Cpk 1.33에는 20 Pa에서 +27 % 마진(펄스 226 ms)이 필요하다. 마진을 흔드는 변동의 90 %는 장비가 아니라 입고 웨이퍼에서 온다. |
| 설계 | 펄스와 퍼지를 어떻게 함께 정하나 | 분압을 올리면 펄스는 짧아지고 퍼지는 길어진다. 반주기(펄스+퍼지)는 40 Pa에서 285 ms로 가장 짧다(20 Pa보다 19 % 단축). 그런데 이 레시피로 펌프가 30 % 약해지면 기생 CVD 규격을 전부 벗어난다. |
| 감지 | 장비 로그로 불량을 먼저 알아챌 수 있나 | 서서히 진행하는 고장 세 가지에서 다변량 EWMA 경보가 첫 불량보다 약 200장 먼저 울렸다(89회 중 89회). 압력 파형을 100 Hz로 찍으면 밸브 응답 추정 오차(1.3 ms)가 정상 편차(0.7 ms)보다 커지므로 1 kHz 이상이 필요하다. |
| 진단 | 고장이 겹치면 원인을 가를 수 있나 | 센서 이동을 고장별 단위 지문으로 분해(NNLS)하면 밸브+게이지 동시 고장은 100 % 맞힌다. 소스+펌프 동시 고장은 게이지 고장과 지문이 겹쳐 70 %에 그치지만, 기준 압력계 하나를 더하면 100 %가 된다. |
| 보정·정비 | 고치기 전까지 버틸 수 있나, PM은 언제 하나 | 펄스 면적·폭을 피드백하는 R2R 보정을 켜면 세 고장의 불량이 1,000장당 300장대에서 0.1장 이하로 줄었다. 도구 200대 시뮬레이션에서 상태 기반 PM + R2R의 비용이 가장 낮았다(사후 정비의 56 %, PM 간격 약 2배). |

전체 수치는 [`results/summary.md`](results/summary.md)에 있다 (분석을 돌리면 자동으로 다시 만들어진다).

## 웹 시뮬레이터

[dongunny.github.io/ald-virtual-tool](https://dongunny.github.io/ald-virtual-tool/)에서 레시피와 고장 크기를 슬라이더로 바꾸면
단차 피복 불량, 기생 CVD, MEWMA 경보, 원인 추정이 바로 다시 계산된다. R2R 보정과 기준 압력계도 켜고 끌 수 있다.
장비 계층과 퍼지 계산은 파이썬과 같은 식이고, 무거운 홀 내부 계산만 파이썬 결과(필요한 노출량 분포)로 대신한다.

## 대표 그림

| | |
| --- | --- |
| ![Robust 공정 윈도우](figures/fig6_robust_window.png) | ![펄스와 퍼지](figures/fig11_purge.png) |
| 장비 변동을 넣은 불량률 0.1 % 경계. 펄스가 짧을수록 필요한 마진이 커진다. | 분압을 올리면 펄스는 짧아지고 퍼지는 길어진다. 반주기 최단은 40 Pa. |
| ![경보와 첫 불량](figures/fig9_fdc_lead.png) | ![동시 고장 분해](figures/fig13_concurrent.png) |
| 고장별 경보 시점과 첫 불량 시점. | 소스+펌프 동시 고장은 기준 압력계를 더해야 가려진다. |
| ![R2R](figures/fig14_r2r.png) | ![PM 정책](figures/fig15_pm.png) |
| R2R은 밸브가 느려진 만큼 펄스를 늘려 노출량을 지킨다. | 정책별 최저 비용과 PM 한계값에 따른 비용. |

## 실행 방법

Python 3.11 이상.

```bash
pip install -r requirements.txt
python run_all.py          # 전체 분석 (2코어 노트북 기준 25분 안팎)
python run_all.py 0 1 6    # 일부 단계만
pytest -q                  # 물리·통계 점검 19개
python web/build_simulator.py   # 웹 시뮬레이터 다시 만들기 (docs/index.html)
```

난수 씨앗을 고정해 두어 다시 돌려도 같은 숫자가 나온다. GitHub Actions가 푸시마다 점검과 빠른 재현을 돌린다.

## 폴더 구성

```
ald_model_fast.py     홀 내부 반주기 모델 (Knudsen 확산 + Langmuir 흡착), 배치 계산
vtool/
  equipment.py        장비 계층: 장비 상태 → 노출량 → 바닥 커버리지, 장비 로그, 고장(서서히·계단·동시)
  purge.py            퍼지: 잔류 TMA와 기생 CVD
  trace.py            압력 파형 생성과 특징 추출
  stats.py            Sobol 민감도, 공정능력지수, EWMA / MEWMA 관리도
  plotting.py         그림 공통 스타일
vt0_validate.py       모델 검증
vt1_doe.py            가상 실험계획 3,000회 (라틴 하이퍼큐브)
vt2_sensitivity.py    Sobol 민감도, 설계식 확인
vt3_surrogate.py      대리모델 학습과 평가
vt4_montecarlo.py     장비 변동 몬테카를로, Robust 공정 윈도우
vt5_fdc.py            열화 시나리오, 이상 감지, 원인 추정, 가상 계측
vt7_purge.py          펄스·퍼지 함께 정하기 (기생 CVD)
vt8_trace_faults.py   샘플링 주파수, 갑작스런 고장, 동시 고장 분해
vt9_r2r_pm.py         R2R 자동 보정, PM 정책 비교
vt6_crosscheck_v7.py  (선택) 경진대회 v7 코드와 값 비교
make_summary.py       핵심 수치 요약표
web/                  웹 시뮬레이터 빌드 스크립트와 틀
docs/index.html       웹 시뮬레이터 (GitHub Pages)
run_all.py            전체 실행
tests/                pytest 점검
data/ figures/ results/   결과물
```

## 모델

**공정 모델.** 원통 홀 안에서 전구체가 Knudsen 확산으로 들어가며 벽에 비가역 Langmuir 흡착한다.

```
기체   D_K d²n/dz² = (v/d) s0 (1-θ) n        D_K = d·v/3
표면   q dθ/dt = s0 (1-θ) n v / 4
```

무차원화하면 커버리지 분포는 세 수 `τ = s0·p·t / (q·sqrt(2πmkT))`, `φ² = 3·s0·AR²`, `β = (3/4)·s0·AR`만으로 정해진다.
그래서 홀 지름은 종횡비를 통해서만, 분압과 시간은 곱(노출량)으로만 영향을 준다.

**장비 계층.** 웨이퍼에 전달되는 노출량은 정상상태 분압과 밸브가 실제로 열려 있던 시간의 곱이다.

```
D = p_ss · T_on
p_ss = p_set · f_source · f_press · f_flow
T_on = t_set − (t_open − t_close)
```

챔버를 1차 지연계로 보면 채움 구간에서 모자란 면적과 밸브가 닫힌 뒤 꼬리 면적이 상쇄된다.

**퍼지.** TMA 밸브가 닫힌 뒤 잔류 분압은 펌프로 빠지는 빠른 성분(시정수 = 챔버 시정수 / 펌프 성능)과
벽 탈착에서 오는 느린 꼬리(0.12 s, 0.2 %)의 합으로 줄어든다. H2O가 들어올 때 남은 TMA를 기생 CVD 지표로 쓴다.

**R2R.** 웨이퍼마다 펄스 폭 W와 면적 A로 분압(A/W)과 밸브 지연(t_set − W)을 EWMA로 추정하고,
다음 펄스를 `t = A_target / p̂ + delaŷ`로 정한다(상한 1.5배).

**검증.**

| 항목 | 결과 |
| --- | --- |
| 평면 한계(해석해)와의 최대 오차 | 1.9e-07 |
| 독립 구현(BDF 적분)과의 최대 차이 | 3.6e-04 |
| 침투 깊이의 노출량 지수 (이론 0.5) | 0.511 |
| Gordon(2003) 식 대비 필요한 노출량, 종횡비 100 / 200 | 0.974 / 0.987 |
| 경진대회 v7과 같은 조건표 3,000건의 95 % 통과율 | TMA 62.3 %, H2O 43.6 % (v7: 62 %, 44 %) |
| 1 kHz 압력 파형에서 뽑은 밸브 응답의 오차 | 0.03 ms |

## 가정값

장비 변동, 고장, 퍼지, 비용의 크기는 가정값이다. 결론은 "무엇을 먼저 관리할지"의 순서로 읽어야 한다.

| 가정 | 값 | 근거 |
| --- | --- | --- |
| ALD 밸브 응답 | 열림 12 ms, 닫힘 7 ms, 편차 각 0.7 ms | 밸브 자체의 개폐는 5 ms 미만 (Swagelok ALD 밸브 카탈로그 MS-02-301). 공압 지연을 더해 잡은 가정값 |
| 소스 온도 | 25 °C, 편차 0.1 °C (증기압 약 0.6 %) | TMA 증기압 20 °C 9.05 mmHg, 30 °C 15.97 mmHg (Albemarle TMA Technical Data Sheet) |
| 챔버 압력 제어 | 편차 0.4 % | 정전용량 압력계 정확도 지시값의 0.25 % (MKS DA03B) |
| 캐리어 유량 | 편차 0.4 % | 유량 제어기 정확도 설정값의 ±0.8 % 수준 (MKS) |
| 부착계수 | TMA 1.0e-3, 편차 10 % | 측정 범위 (0.5~2)e-3 (Arts 2019) |
| 입고 구조 종횡비 | 80, 편차 2 % | 가정 |
| 사이트 밀도 | 4e18 m⁻², 편차 2 % | 가정 |
| 가장자리 분압 저하 | 평균 3 %, 편차 1 % | 가정 |
| 열화 속도 | 800장에 걸쳐 밸브 응답 +60 ms, 공급량·실제 압력·배기 −30 % | 가정 |
| 퍼지 | 벽 탈착 꼬리 0.12 s·0.2 %, 배기 시정수 편차 3 %, CVD 규격 0.02 Pa | 가정 |
| 압력 파형 잡음 | 0.05 Pa + 0.3 % | 가정 |
| 밸브 마모 (PM 분석) | 평균 6,000장에 +60 ms, 도구 간 로그 편차 0.5 | 가정 |
| 비용 (PM 분석) | 불량 1장 = 1, PM 1회 = 40, 처리량 손실 1장분 = 0.3, 웨이퍼 90 s·100 사이클 | 가정 |

## 한계

- TMA 반주기만 다룬다. H2O 반주기와 사이클이 쌓이며 홀이 좁아지는 효과는 경진대회 v7 모델에만 있다.
- 기생 CVD는 잔류 분압 문턱으로만 판정한다. 기생 성장의 두께나 입자는 계산하지 않는다.
- 온도는 기체의 열속도로만 반영한다. 곧은 원통 홀, 자유분자 영역만 다룬다.
- R2R은 노출량의 평균을 맞출 뿐, 밸브 응답의 흔들림이 커지는 것은 막지 못한다. 그래서 PM이 여전히 필요하다.
- 동시 고장 분해는 센서 반응이 고장 크기에 거의 비례한다고 본다. 크게 진행된 게이지·펌프 고장은 과소 추정된다.
- R2R을 켜면 센서 상관이 바뀌므로, 관리도 기준은 R2R 상태의 정상 자료로 다시 잡아야 한다(시뮬레이터는 그렇게 한다).

## 경진대회 v7 코드와의 관계

`ald_model_fast.py`는 v7의 반주기 계산과 같은 방정식을 배치 계산용으로 다시 구현한 것이다.
같은 조건표 3,000건에서 95 % 통과율이 일치하는 것은 확인했다.
값 대 값 비교는 v7 폴더를 알려 주고 아래를 실행하면 `results/crosscheck_v7.json`에 남는다.

```bash
python vt6_crosscheck_v7.py --v7 "경로/ald_sim_v7"
```

## 작성 방식

분석 코드는 AI 코딩 도구(Claude)를 활용해 작성했다. 모든 수치는 `run_all.py`로 재현된다.

## 출처

- R. G. Gordon, D. Hausmann, E. Kim, J. Shepard, Chem. Vap. Deposition 9, 73 (2003).
- K. Arts 외, J. Vac. Sci. Technol. A 37, 030908 (2019).
- A. Saltelli 외, Comput. Phys. Commun. 181, 259 (2010); M. J. W. Jansen, Comput. Phys. Commun. 117, 35 (1999).
- C. A. Lowry 외, Technometrics 34, 46 (1992).
- C. L. Lawson, R. J. Hanson, Solving Least Squares Problems (1974) — 비음수 최소제곱(NNLS).
- ISO 22514-2 — 정규분포가 아닌 공정의 공정능력 (백분위 방식).
- Swagelok, Atomic Layer Deposition (ALD) Valves, MS-02-301.
- MKS Instruments, DA03B Baratron 압력계 사양, Mass Flow Controllers & Meters 자료.
- Albemarle, TMA Technical Data Sheet.

## 라이선스

MIT
