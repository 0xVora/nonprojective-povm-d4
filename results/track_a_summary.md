# Track A (Phase 2) 최종 보고서: $d=4$ Rank-1 사각지대 규명, 비-Eq.(3) 전역 반례 탐색 및 비제약 10-결과 공간에서 $\mathbf{E}_{\mathrm{fSIC3}}$의 엄밀 국소 최적성 증명

기준 논문: Cobucci et al., *Phys. Rev. Lett.* **136**, 060201 (2026), [arXiv:2508.03652](https://arxiv.org/abs/2508.03652) (Open Quantum Problems N22).

---

## 0. 핵심 결과 요약 (엄밀 증명 vs 수치 탐색 엄격 구분)

### [엄밀히 증명된 정리 — `mpmath.iv` 구간 연산 / 해석적 증명 / 전 행렬 PVM 검증]

1. **정리 A (전체 비제약 144차원 10-결과 $d=4$ POVM 원뿔에서 $\mathbf{E}_{\mathrm{fSIC3}}$의 참 $v^*(\mathbf{E})$ 엄밀 국소 최적성):**
   - 대칭성 가정, 플래그(flag) 구조 가정, **심지어 rank-1 가정조차 전혀 없는** 전체 144차원 비제약 10-결과 $d=4$ POVM 원뿔 $\mathcal{P}_{10,4} = \{\mathbf{E} = (E_0,\dots,E_9) : E_a \succeq 0,\; \sum_{a=0}^9 E_a = I_4\}$에서, 명시적 인증 반경
     $$\varepsilon_0 := \frac{1}{50{,}000{,}000} = 2 \times 10^{-8}$$
     내의 **모든** 비자명 근방 원소 $0 < \operatorname{dist}_{U(4)}(\mathbf{E}, \mathbf{E}_{\mathrm{fSIC3}}) \le \varepsilon_0$에 대하여 **참 사영 시뮬레이션 임계값(true projective simulability threshold)**이 엄밀히
     $$v^*(\mathbf{E}) \ge \frac{v_4^*}{1 - \lambda_{\mathrm{iso}}(\mathbf{E})} > v_4^* = 0.782330022833055619223\dots$$
     을 만족함을 **SDP/LP 솔버 0개, 엄밀 판정 `float()` 캐스트 0개**인 순수 `mpmath.iv` 구간 연산(50자리 기본 상수 + 25자리 432-군 궤도 및 Banach 축소 사상 인증)으로 증명하였습니다.
   - 구현 및 실행 검증: [certify_unrestricted_local_fsic3_d4.py](../proofs/certify_unrestricted_local_fsic3_d4.py) — 처음부터 끝까지 실행하여 **exit code 0** (소요 시간 `393.5s`)을 직접 확인하였습니다.

2. **정리 B (`SIC2 (x) I_2`의 1-결과 분할에서 혼합 랭크 사각지대 및 Level-2 부분 폐쇄):**
   - $\mathrm{SIC}_2 \otimes I_2$ (ranks $[2,2,2,2]$, $v_{\mathrm{SDP}} = 1.0$, $v^* = \sqrt{3}/2 \approx 0.86602540$)의 4개 rank-2 효과 중 정확히 1개만 rank-1 쌍으로 분할한 5-결과 혼합 랭크 POVM (`split=1`, ranks $[1,1,2,2,2]$)은:
     - $v_{\mathrm{SDP}} = 0.888798$,
     - 조대화(coarse-graining) 단조성에 의해 해석적으로 $v^* \le v^*(\mathrm{SIC}_2 \otimes I_2) = \sqrt{3}/2 = 0.86602540$,
     - 따라서 **엄밀한 사각지대 격차 $v_{\mathrm{SDP}} - v^* \ge +0.022773$**이 존재합니다.
   - 집계 Level-2 Moment-SDP는 $v_{\mathrm{L2}} = 0.878982$ ($v_{\mathrm{SDP}} - v_{\mathrm{L2}} = +0.009816$)를 주어 격차를 부분적으로만 축소하며, Level-2 단계에서도 잔여 격차($\ge +0.012957$)가 남음을 확인하였습니다.

3. **직접 사영 해 검증(`is_exact_projective=True`, `err_P <= 1e-7`) 및 대칭 축소 $P_4$ 오라클에 의한 rank-1 무격차($v^* = v_{\mathrm{SDP}}$) 확인:**
   - 다수의 구조적 $d=4$ rank-1 POVM(정 4-단순체 $n=5$, Paley Complex ETF(4,8) $n=8$, twisted $\mathrm{SIC}_2\otimes I_2$ rank-1 세분 $n=8$, Clifford 4/5-단순체 rank-1 세분 $n=10,12$, $S_5$ $A_4$-근 10-선 프레임 $n=10$, 24-cell $n=12$, Zauner `4a` $\mathrm{SIC}_4$ $n=16$, 2-큐비트 Pauli 공변 $n=16$, $\mathrm{SIC}_2 \otimes \mathrm{SIC}_2$ $n=16$)에서 Cobucci Eq. (3) 프라이멀 해 자체가 오차 $10^{-13}\sim 10^{-7}$로 정확한 PVM 혼합임을 확인하여 $v^* = v_{\mathrm{SDP}}$가 성립합니다.
   - 내부점 분석 중심이 비사영(`err_P ~ 0.11..0.29`)으로 출력된 대표적 대칭 rank-1 사례 3종(`Trine2 (+) Trine2` $n=6$, `Flagged Icosahedron d=3` $n=7$, `Flagged Norrell SIC` $n=10$)에 대해 대칭 축소 $P_4$ 열 생성(`sym_projective_oracle.py`)을 수행한 결과 모두 $|v_{\mathrm{SDP}} - v^*| < 4 \times 10^{-7}$로 실질적 무격차임을 확인하였습니다.

### [수치 탐색 결과 및 추측 — 엄밀 정리와 명확히 구분]

- **목표 A1(rank-1 사각지대):** $n=5\dots 16$에 걸친 총 **271개**의 다양한 $d=4$ rank-1 POVM(구조적 71종 + 무작위 실수/복소수/비대칭/편향 트레이스 200종) 및 8종의 3-결과 rank-(2,1,1) POVM을 스크리닝한 결과, **확증된 $d=4$ rank-1 사각지대는 0건**이었습니다. 특히 $n=5$ 비사영 프라이멀 17건 및 $n=6$ 3건 전부에 대해 집계 Level-2 Moment-SDP가 $v_{\mathrm{SDP}}$와 소수점 6자리 이상 일치하였습니다. 단, $n \ge 7$의 비대칭 `proj=False` 사례에서 짧은 비대칭 FCFW(45~60회)의 미검출은 격차 0의 엄밀 증명이 아니라 수치적 상계/미검출로만 해석해야 합니다(아래 방법론적 주의 참조).
- **목표 A1(비-Eq.(3) 전역 반례 탐색):** 두 비직교 3차원 부분공간 결합, 4D MUB 부분집합, 유한 부분군 공변 POVM($A_4$, $Q_8/\mathrm{PSU}(2)$, $D_6$, $S_5$ 4차원 기약표현, $\mathrm{WH}_4$, 2-큐비트 Pauli), 플래그 분할 $\mathbf{E}_{\mathrm{fSIC3}}$, 비균등 트레이스 극단 프레임, 기울임/증강 $\mathrm{SIC}_2 \oplus \mathrm{SIC}_2$, 그리고 Eq. (3)를 완전히 우회하는 Direct-$P_4$ 분리 증인 seesaw(8개 시드)까지 집요하게 탐색했으나, **$v^*(\mathbf{E}) < v_4^* = 0.7823300228\dots$인 반례는 발견되지 않았습니다.** 모든 강한 국소 최적화 분지는 $\mathbf{E}_{\mathrm{fSIC3}}$($0.78233002$, $n=10$) 또는 $\mathrm{SIC}_2 \oplus \mathrm{SIC}_2$($0.78558331$, $n=8$)로 수렴하였습니다.

---

## 1. 목표 A1 — $d=4$ Rank-1 사각지대 규명 결과

탐색 스크립트: [track_a_d4_blindspot_search.py](../src/track_a_d4_blindspot_search.py)

### 1.1 혼합 랭크에서 Rank-1으로의 전이: `SIC2 (x) I_2` 분할 실험

기존 Theorem 2의 rank-2 사각지대 $\mathrm{SIC}_2 \otimes I_2$ ($v_{\mathrm{SDP}}=1.0$, $v^*=\sqrt{3}/2=0.86602540$)의 4개 rank-2 효과를 하나씩 rank-1 쌍으로 분할(직교 ancilla 기저 및 각 효과별 SIC-방향 twisted ancilla 기저)한 결과는 다음과 같습니다. 모든 분할은 조대화(coarse-graining)에 의해 $v^*(\mathbf{E}) \le \sqrt{3}/2 = 0.86602540$을 만족합니다.

| 분할 수 (`split`) | 결과 수 $n$ | 랭크 프로파일 | $v_{\mathrm{SDP}}$ (직교 분할) | $v_{\mathrm{SDP}}$ (twisted 분할) | $v_{\mathrm{L2}}$ (직교) | Direct $P_4$ 상계 (twisted) | 엄밀 조대화 격차 $v_{\mathrm{SDP}} - \sqrt{3}/2$ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `split=0` ($\mathrm{SIC}_2 \otimes I_2$) | 4 | `[2,2,2,2]` | `1.000000` (`False`) | — | `0.866025` | `0.966400` (직교) | **$\ge +0.133975$ (엄밀)** |
| `split=1` | 5 | `[1,1,2,2,2]` | `0.888798` (`False`) | `0.888798` (`False`) | **`0.878982`** | **`0.878910`** | **$\ge +0.022773$ (엄밀)** |
| `split=2` | 6 | `[1,1,1,1,2,2]` | `0.846797` (`False`) | `0.862782` (`False`) | — | `0.862782` | $0$ ($v_{\mathrm{SDP}} < \sqrt{3}/2$) |
| `split=3` | 7 | `[1,1,1,1,1,1,2]` | `0.814284` (`False`) | `0.846978` (`False`) | — | `0.846978` | $0$ ($v_{\mathrm{SDP}} < \sqrt{3}/2$) |
| `split=4` (전부 rank-1) | 8 | `[1^8]` | `0.785583` (`False`) | `0.841660` (`True`, `1.2e-10`) | — | `0.841660` | $0$ ($v^* = v_{\mathrm{SDP}}$ 확인) |

- **ancilla 기저 최적화 검증:** $\mathrm{SIC}_2 \otimes I_2$의 8-결과 및 12-결과 rank-1 세분($M_k \otimes |\alpha_{k,j}\rangle\langle\alpha_{k,j}|$)에 대해 Nelder–Mead로 $v_{\mathrm{SDP}}$를 최대화하더라도 $n=8$ 최대 `0.841660` (`proj=True`), $n=12$ trine 세분 `0.836802` (`proj=True`)에 머물러 $\sqrt{3}/2 = 0.866025$를 넘지 못했습니다.
- **방법론적 주의:** 직교 `split=1`은 해석적 격차가 $\ge 0.022773$임에도 45~50회 비대칭 FCFW(`check_true_p4_gap`)에서는 분리에 실패(`P4_ub = 0.888798`)한 반면, twisted `split=1`에서는 FCFW가 `0.878910` (격차 `+0.009888`)까지 분리했고 Level-2 Moment-SDP는 직교 `split=1`을 `0.878982` (격차 `+0.009816`)까지 분리했습니다. 따라서 비대칭 FCFW의 미검출은 수치적 상계일 뿐 무격차 증명으로 과장할 수 없습니다.

### 1.2 체계적 $d=4$ Rank-1 카탈로그 ($n=5\dots 16$) 및 정밀 검증

| POVM 족 | $n$ | $v_{\mathrm{SDP}}$ | `err_P` | `proj?` | 정밀 검증 방법 및 결과 | 격차 $v_{\mathrm{SDP}} - v^*$ |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| 3-결과 rank-(2,1,1) unit-trace (8종) | 3 | — | — | — | Eq. (3) vs Direct $P_4$ | `0.000000` (최대 미검출) |
| Regular 4-Simplex ETF | 5 | `0.904508` | `1.4e-10` | `True` | Eq. (3) 직접 PVM 해 | **0 (엄밀)** |
| Skewed / Asym / Random rank-1 (17종) | 5 | `0.845..0.969` | `0.13..0.385` | `False` | 집계 Level-2 Moment-SDP 전부 일치 | `0.000000` (6자리 일치) |
| `Trine2 (+) Trine2` (orth) | 6 | `0.83191836` | `1.09e-01` | `False` | Level-2 `0.83191837` + 대칭 $P_4$ `[0.83191803, 0.83191842]` | **$< 4 \times 10^{-7}$** |
| `Trine2 (+) Trine2` (tilt=0.4) | 6 | `0.83191836` | `1.09e-01` | `False` | 집계 Level-2 `0.83191900` | `0.000000` |
| Random rank-1 (`seed=777`) | 6 | `0.86850498` | `2.36e-01` | `False` | 집계 Level-2 `0.86850521` | `0.000000` |
| Flagged Icosahedron $d=3$ | 7 | `0.84510395` | `2.87e-01` | `False` | 대칭 $P_4$ `[0.84510395, 0.84510396]` | **$< 10^{-7}$** |
| Complex ETF(4,8) Paley | 8 | `0.837286` | `2.3e-10` | `True` | Eq. (3) 직접 PVM 해 | **0 (엄밀)** |
| `SIC2 (+) SIC2` (orth) | 8 | `0.785583` | `1.4e-01` | `False` | 기존 해석적 최적 PVM 분해 존재 | **0 (엄밀)** |
| `SIC2 (x) I_2` ref (SIC basis / entangled) | 8 | `0.841660 / 0.834685` | `1.2e-10 / 1.4e-07` | `True` | Eq. (3) 직접 PVM 해 | **0 (엄밀)** |
| Flagged Hesse SIC ($\mathbf{E}_{\mathrm{fSIC3}}$) | 10 | `0.78233002` | `1.9e-01` | `False` | 50자리 432-PVM 명시적 분해 | **0 (엄밀)** |
| Flagged Norrell SIC | 10 | `0.79300653` | `2.49e-01` | `False` | 대칭 $P_4$ `[0.79300653, 0.79300683]` | **$< 4 \times 10^{-7}$** |
| Clifford 4-Simplex rk-1 ref | 10 | `0.839537` | `3.3e-10` | `True` | Eq. (3) 직접 PVM 해 | **0 (엄밀)** |
| $S_5$ 4D 기약표현 $A_4$-근 10-선 | 10 | `0.843750` (`27/32`) | `< 1e-8` | `True` | Eq. (3) 직접 PVM 해 | **0 (엄밀)** |
| 24-cell tight frame | 12 | `1.000000` | `1.5e-12` | `True` | Eq. (3) 직접 PVM 해 | **0 (엄밀)** |
| Clifford 5-Simplex rk-1 ref | 12 | `0.849504` | `2.9e-08` | `True` | Eq. (3) 직접 PVM 해 | **0 (엄밀)** |
| $\mathrm{SIC}_4$ (Zauner `4a`) | 16 | `0.825493` | `2.4e-08` | `True` | Eq. (3) 직접 PVM 해 | **0 (엄밀)** |
| Pauli2 `(1+i,0,1,-1)` / magic $|T\rangle|T\rangle$ | 16 | `1.000000` | `2.1e-13 / 9.7e-12` | `True` | Eq. (3) 직접 PVM 해 | **0 (엄밀)** |
| $\mathrm{SIC}_2 \otimes \mathrm{SIC}_2$ | 16 | `0.843426` | `1.6e-10` | `True` | Eq. (3) 직접 PVM 해 | **0 (엄밀)** |
| 200-인스턴스 무작위/실수/편향 스크리닝 ($n=5..12$) | 5..12 | `0.845..0.969` | `148/200 > 1e-4` | 혼재 | 상위 10개(`err_P <= 0.385`): $n=5$ 6건 Level-2 일치, 10건 FCFW 미검출 | 미검출 (0건) |

*(참고: Hoggar SIC는 2-큐비트 $d=4$가 아닌 3-큐비트 $d=8$의 64-선 구조이므로, $d=4$에서는 Zauner `4a` $\mathrm{WH}_4$ SIC와 2-큐비트 Pauli 군 공변 POVM으로 대체하여 검증하였습니다.)*

**물리적·기하학적 해석:** MOSEK 내부점 솔버가 rank-1 POVM에서 `is_exact_projective=False` (`err_P ~ 0.1..0.38`)를 자주 반환하는 현상은 Cobucci Eq. (3) 완화의 부정이 아니라, **동일한 rank 벡터를 공유하는 복수의 최적 PVM 해가 존재할 때 내부점 분석 중심이 그들의 볼록 평균을 선택하기 때문**으로 나타났습니다. 실제로 확인된 모든 $d=4$ 사각지대($\mathrm{SIC}_2 \otimes I_2$, `split=1`)는 **rank $\ge 2$ 효과(고랭크 부분공간 중복)**를 포함하고 있었습니다.

---

## 2. 목표 A1 — 비-Eq.(3) 전역 반례 탐색 결과 ($v^* < 0.7823300228$ 시도)

| 탐색 영역 | 테스트 인스턴스 / 결과 수 $n$ | 초기 $v_0$ | Seesaw / 최적화 결과 | Direct $P_4$ 상계 | $\mathbf{E}_{\mathrm{fSIC3}}$ 대비 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **2A.** 두 비직교 3D Hesse 부분공간 ($\theta \in \{0.25, 0.55, 0.90, 1.25\}$) | $n=12, 14, 16$ (12종) | `0.807..0.844` | $n=12 \to 10$: **`0.78233002`** (4종 전부) | `0.782330` | 동률 ($\mathbf{E}_{\mathrm{fSIC3}}$로 붕괴) |
| **2B.** 4D MUB 부분집합 (균등 & 편향 가중) | $n=10, 12, 14, 16$ (8종) | `0.835..0.874` | $n=12 \to 8$: `0.78574103` (최저) | `0.785741` | $+0.003411$ |
| **2C.** 유한 부분군 공변 POVM ($A_4$, $Q_8/\mathrm{PSU}(2)$, $D_6$; 각 12개 fiducial 최적) | $n=12$ (3군) | `0.845..0.856` | $Q_8$: $12 \to 8$ `0.78558342` | `0.785583` | $+0.003253$ ($\mathrm{SIC}_2\oplus\mathrm{SIC}_2$) |
| **2C+. ** $S_5$ 4D 기약표현 궤도 / 플래그 3D MUB | $n=7,10,13,20$ (6종) | `0.844..1.000` | $A_4$-근: `0.843750` (`proj=True`) | `0.843750` | $+0.061420$ |
| **2D.** 플래그 분할 $\mathbf{E}_{\mathrm{fSIC3}}$ ($n=11, 12, 13$) | $n=11, 12, 13$ | `0.7938..0.7944` | $n=11,12 \to 10$: **`0.78233002`** | `0.782330` | 동률 ($\mathbf{E}_{\mathrm{fSIC3}}$로 붕괴) |
| **2D.** `Hesse3 + SIC2` 중첩 ($\theta=0, 0.4, 0.8$) | $n=13$ | `0.827909` | `0.82790856` | — | $+0.045579$ |
| **2D.** 비균등 트레이스 극단 프레임 ($n=10, 11, 12, 14$) | $n=10, 11, 12, 14$ | `0.863..0.873` | $n=12 \to 10$: `0.78234814`; $n=11 \to 7$: `0.785585` | `0.782348` | $+0.000018$ |
| **2D+.** 기울임/증강 `SIC2 (+) SIC2` ($+0..4$ 벡터, 각 3시행) | $n=8, 9, 10, 11, 12$ | — | 전부 `0.78558331`로 수렴 | — | $+0.003253$ |
| **2D+.** 기존 `results/best_vworst_d4.npy` | $n=10$ | `0.820006` (`proj=True`) | `0.82000599` | `0.820006` | $+0.037676$ |
| **2E.** **Direct-$P_4$ 분리 증인 Seesaw** (Eq. (3) 완전 우회, FCFW + Charnes–Cooper) | 8개 시드 ($n=8..11$, rank-1 & mixed) | `0.7856..0.8975` | 최저 `0.78558331` (`SIC2(+)SIC2`) | `0.785583` | $+0.003253$ |

- **수치 탐색 결론:** Eq. (3) 기반 seesaw와 Eq. (3)를 완전히 우회한 Direct-$P_4$ 분리 증인 seesaw 모두에서 $v^*(\mathbf{E}) < v_4^* = 0.7823300228\dots$인 반례는 발견되지 않았습니다.

---

## 3. 목표 A2 — 전체 비제약 10-결과 $d=4$ 공간에서 $\mathbf{E}_{\mathrm{fSIC3}}$의 엄밀 국소 최적성 증명

엄밀 인증 스크립트: [certify_unrestricted_local_fsic3_d4.py](../proofs/certify_unrestricted_local_fsic3_d4.py)

### 3.1 정리의 정확한 진술

> **정리 (전체 144차원 비제약 10-결과 $d=4$ POVM 원뿔에서 $\mathbf{E}_{\mathrm{fSIC3}}$의 엄밀 국소 최적성).**
> $\mathbf{E}^* = \mathbf{E}_{\mathrm{fSIC3}} = \{E_0^*, \dots, E_9^*\}$를 $d=4$ 플래그 Hesse SIC POVM이라 하고, 그 정확한 사영 시뮬레이션 임계값을
> $$v^*(\mathbf{E}^*) = v_4^* \in [0.782330022833055619223,\; 0.782330022833055619223]$$
> 라 하자. 명시적 양의 반경
> $$\varepsilon_0 := \frac{1}{50{,}000{,}000} = 2 \times 10^{-8}$$
> 에 대하여, **임의의 랭크, 대칭성 가정 없음, 플래그 가정 없음, rank-1 가정 없음**의 임의 10-결과 $d=4$ POVM $\mathbf{E} = \{E_0, \dots, E_9\}$ ($E_a \succeq 0$, $\sum_{a=0}^9 E_a = I_4$)가
> $$0 < \operatorname{dist}_{U(4)}(\mathbf{E}, \mathbf{E}^*) := \min_{U \in U(4)} \sqrt{\sum_{a=0}^9 \|U E_a U^\dagger - E_a^*\|_F^2} \le \varepsilon_0$$
> 를 만족하면, 그 **참 사영 시뮬레이션 임계값**은 엄밀히
> $$v^*(\mathbf{E}) \ge \frac{v_4^*}{1 - \lambda_{\mathrm{iso}}(\mathbf{E})} > v_4^*$$
> 를 만족한다. 더 구체적으로, $U(4)$-정렬된 $\tilde{\mathbf{E}} = U_{\min}\mathbf{E}U_{\min}^\dagger$의 스펙트럼 분해 $\tilde{E}_a = |v_a\rangle\langle v_a| + R_a$ ($R_a \succeq 0$, $R_a|v_a\rangle = 0$)와 40차원 게이지 고정 횡단 접공간 사영 $r = \|\delta v_\parallel\|_2$, 초과 랭크 트레이스 $\rho = \sum_{a=0}^9 \operatorname{Tr}(R_a) \ge 0$에 대해, $\Phi_{v_4^*}(\tilde{\mathbf{E}})$는 432개의 매끄럽게 섭동된 Cobucci rank-1 PVM, 2개의 경계 플래그-트레이스 PVM 혼합 $M^{(0)}, M^{(2)} \in \mathrm{conv}(\mathrm{PVM}_4)$, 그리고 등방 잡음 $S_{\mathrm{iso}}(\tilde{\mathbf{E}})$의 명시적 볼록 결합으로 표현되며, 등방 잡음 가중치의 분자가
> $$N(\beta^*, \alpha^*) \ge 0.048087 \, \|\delta v_\parallel\|_2^2 + 0.074052 \sum_{a=0}^9 \operatorname{Tr}(R_a) > 0$$
> 를 만족한다.

*(주의: $v_{\mathrm{SDP}}(\mathbf{E}) \ge v_4^*$만으로는 $v^* \le v_{\mathrm{SDP}}$ 때문에 참 $v^*(\mathbf{E}) > v_4^*$가 증명되지 않습니다. 본 정리는 쌍대 완화가 아닌 **실제 $d=4$ 사영 측정(PVM)들의 명시적 볼록 분해 존재성**을 Banach 축소 사상 정리로 직접 구성하여 참 $v^*(\mathbf{E}) > v_4^*$를 증명합니다.)*

### 3.2 핵심 기하학적 발견 및 증명 구조 (7단계)

1. **50자리 Krawczyk 인증 및 정확한 닫힌형 $4 \times 4$ 유니터리 $U^*$:**
   - Cobucci Eq. (65)의 해 $(\theta^*, \phi^*, v_4^*)$를 50자리 `mpmath.iv` Krawczyk 연산자로 포획하고, $I_4 - G_3 = |z\rangle\langle z|$의 랭크-1 항등식을 이용해 4번째 행 $z_k^* = (I_4 - G_3)_{3,k}/\sqrt{\kappa}$를 닫힌형으로 구성하여 모든 $(j,k)$에서 $0 \in (U^{*\dagger} U^* - I_4)_{jk}$를 50자리 구간 연산으로 인증하였습니다.
2. **정확한 432-원소 $PC(3) \times \mathbb{Z}_2$ PVM 궤도와 접공간 분해 (`103 + 39 = 142 / 144`):**
   - $U^*$의 위수-3 안정화군 $(h_6 V) \oplus \lambda_\alpha$가 $|3\rangle$에 비실수 위상 $\lambda_\alpha = e^{-i 4\pi/9}$를 요구하므로, 단순 72-삼중쌍 $\times \mathbb{Z}_2$ (144개) 선택은 $PC(3)$ 대칭을 깨고 랭크가 퇴화합니다.
   - 반면 전체 **432-원소 군 궤도 $PC(3) \times \mathbb{Z}_2$**는 정확히 $\frac{1}{432}\sum_{j=1}^{432} P_j^* = \Phi_{v_4^*}(\mathbf{E}^*)$를 160개 좌표 전부에서 포함(구간 연산 인증)하며,
     - 고정 PVM 가중치 아핀 차원 $r_q = 103$ ($\sigma_{\min} = 0.353181$, $\|R_q\|_2 \le 2.831407$),
     - 매끄러운 유니터리 섭동 접공간 차원 $r_p = 39$,
     - 합계 **$103 + 39 = 142$차원**을 완전히 덮습니다.
   - 144차원 영합 공간 $\mathcal{A}_{10,4}$에서 남은 **정확히 2차원**은 (i) 최적 지지 초평면 법선 $\Gamma^*$ (1D)와 (ii) 플래그 트레이스 $\operatorname{Tr}(\Delta_9)$ (1D; 모든 Cobucci PVM이 $\operatorname{Tr}(P_{j,9}) \equiv 1$이므로)입니다.
3. **솔버 없는 정확한 5-스칼라 쌍대 선형 범함수 $\Gamma^*$ 및 KKT 양정치성:**
   - $PC(3) \times \mathbb{Z}_2$ 불변 선형 범함수 $\Gamma^*$의 5개 스칼라 $(g_\parallel, g_\perp, g_f, g_{9,3}, g_{9,f})$를 정확한 $5 \times 5$ 선형계(역행렬 잔차 $\rho_5 = 5.77 \times 10^{-49}$, 게이지 $g_f = 1/10$)로 50자리 구간 연산에서 직접 결정하였습니다.
   - 12개 모든 유니터리 1차 미분 $\nabla_{\theta_m} \langle \Gamma^*, P_1^* \rangle$ 및 432개 모든 $\langle \Gamma^*, P_j^* \rangle$이 $0$을 포함함을 확인하였고(최대 폭 $\le 8.73 \times 10^{-25}$), KKT 연산자 $K_a = v_4^* \Gamma_a^* + \frac{1-v_4^*}{4}\operatorname{Tr}(\Gamma_a^*) I_4 \succeq 0$의 정확한 고유값이
     - $a < 9$: $\{0,\; \mu_1 \ge 0.13044791,\; \mu_2 \ge 0.41453815\;(\times 2)\}$,
     - $a = 9$: $\{0,\; \mu_3 \ge 0.083582485\;(\times 3)\}$,
     12×12 PVM 헤시안 $H_{12}$가 1개의 정확한 0 고유값($U(1)$ 플래그 위상 원)과 11개의 엄밀 양수 고유값($\|H_{12}\|_2 \le 2.1666339$)을 가짐을 인증하였습니다.
4. **극분해 포획된 경계 플래그-트레이스 PVM 혼합 $M^{(0)}, M^{(2)} \in \mathrm{conv}(\mathrm{PVM}_4)$:**
   - $\operatorname{Tr}(P_9) = 0$과 $\operatorname{Tr}(P_9) = 2$인 명시적 2개 유니터리 $U_{r_0}, U_{r_2}$를 정확한 Neumann 급수 극분해로 $U(4)$에 포획(오차 $\le 4.39 \times 10^{-31}$)하고 $PC(3) \times \mathbb{Z}_2$로 평균하여 다음 엄밀한 초과 랭크 여유(margin)를 인증하였습니다(이 여유는 $\operatorname{Tr}_9$ 게이지 $g_f$에 불변):
     - $g_0 \le 0.016567152 \implies \mu_1 - g_0 \ge 0.11388075 > 0$,
     - $g_2 \le 0.0094592317 \implies \mu_3 - g_2 \ge 0.074123253 > 0$,
     - 따라서 $c_{\mathrm{rank}} = \min(\mu_1 - g_0, \mu_3 - g_2) \ge 0.074123253 > 0$.
5. **정확한 54차원 Rank-1 곡률 보정 헤시안 스펙트럼 및 40차원 게이지 고정 횡단 단면 $W_{40}$:**
   - 콤팩트군 $U(4)$의 최소 거리 정렬 $\tilde{\mathbf{E}} = U_{\min}\mathbf{E}U_{\min}^\dagger$는 1차 최적성 + 트레이스 순환성에 의해 $\langle \tilde{\mathbf{E}} - \mathbf{E}^*, i[H, \mathbf{E}^*] \rangle_F = 0$을 **근사 오차 0으로 항등적으로** 만족합니다.
   - 54차원 rank-1 다양체 접공간에서 곡률 보정 2차 형식 $Q_{\mathrm{net}} = Q_{\mathrm{POVM}} - Q_{\mathrm{PVM}} - g_0 Q_{\delta_9}$의 정확한 스펙트럼은:
     - **14개의 정확한 0** ($U(4)$ 게이지 궤도; $\dim U(4)/\mathrm{Stab}(\mathbf{E}^*) = 16 - 2 = 14$),
     - **40개의 엄밀한 양의 횡단 고유값**:
       - $+0.10202241$ (중복도 8),
       - $+0.11388075 = \mu_1 - g_0$ (중복도 12),
       - $+0.41453815 = \mu_2$ (중복도 20).
   - 40차원 Frobenius 게이지 단면 $W_{40} = \ker(A_{40})$에서 $\sigma_{\min}(A_{40}) \ge 0.57735027$ ($C_\perp \le 2.44949$), Parseval/Bessel 항등식 $\sum_{a=0}^8 |w_a^*\rangle\langle w_a^*| = I_3$에 의한 $Q_{\delta_9}|_{W_{40}} \succeq 0$, 그리고 $c_{\mathrm{trans}} = \lambda_{\min}(Q_{\mathrm{net},40}^{\mathrm{exact}}) \ge 0.1020224066 > 0$를 순수 `mpmath.iv`로 인증하였습니다.
6. **정확한 역야코비안 $J_{\mathrm{exact}}^{-1}$ 및 $\varepsilon \to 0^+$에서 하한(floor)이 0인 Banach 축소 사상 증명:**
   - 160×160 좌표 사상 $S_{160}$의 비특이성($\|I_{160} - S_{160}^{-1} S_{160}\|_\infty \le 2.68 \times 10^{-14}$)과 정확한 142×142 접야코비안 $J_{\mathrm{exact}} = D(\Pi_{142}\circ\Phi)(0,0)$의 가역성($\rho_J \le 2.85 \times 10^{-15}$, $\|J_{\mathrm{exact}}^{-1}\|_2 \le 2.93712$, $\|[J_{\mathrm{exact}}^{-1}]_\alpha\|_2 \le 1.0$)을 순수 `mpmath.iv`로 인증하였습니다.
   - 축소 사상 $T(z) = z + J_{\mathrm{exact}}^{-1}(W(z) - \Pi_{142}(\Phi(z)-\phi^*))$는 $DT(0) = 0$이고 $DW(z)$에서 $(1 - |\Delta_9|)$가 항등적으로 소거되며, 분리된 축소 공 반경 $r_B = C_{B,\delta^2}\delta^2 + C_{B,\rho}\rho$와 Lie 지수 급수 상계로 $\varepsilon \to 0^+$까지 0이 아닌 오차 하한(floor)이 전혀 발생하지 않습니다.
7. **최종 인증 상수 일람 (`certify_unrestricted_local_fsic3_d4.py`, exit code 0):**

| 인증 항목 | `mpmath.iv` 인증 값 / 경계 | 요구 조건 | 판정 |
| :--- | :--- | :--- | :---: |
| 인증 반경 $\varepsilon_0$ | `1/50000000` ($2.0 \times 10^{-8}$) | $> 0$ | **통과** |
| $S_{160}$ 가역성 잔차 | $\le 2.68 \times 10^{-14}$ | $< 10^{-5}$ | **통과** |
| $J_{\mathrm{exact}}$ 가역성 잔차 $\rho_J$ | $\le 2.85 \times 10^{-15}$ | $< 10^{-8}$ | **통과** |
| $\|J_{\mathrm{exact}}^{-1}\|_2$, $\|[J_{\mathrm{exact}}^{-1}]_\alpha\|_2$, $\|R_q\|_2$ | $\le 2.93712$, $\le 1.0$, $\le 2.831407$ | 유한 상계 | **통과** |
| Banach 축소 상수 $\kappa_T$ | $\le 0.0800821$ | $< 0.5$ | **통과** |
| 432개 PVM 최소 가중치 $q_{\min}$ | $\ge 0.00231405$ (기준 $1/432 = 0.0023148$) | $> 0$ | **통과** |
| 등방 잡음 최대 가중치 $\lambda_{\mathrm{iso},\max}$ | $\le 6.2282 \times 10^{-8}$ | $< 1 - v_4^* = 0.21767$ | **통과** |
| 등방 잡음 분모 $s - h$ | $\ge 0.7823299$ | $> 0.5$ | **통과** |
| Rank-1 횡단 2차 계수 $c_{\mathrm{trans}} - E_r$ | $0.1020224 - 0.0539352 \ge \mathbf{0.04808724}$ | $> 0$ | **통과** |
| 초과 랭크 선형 계수 $c_{\mathrm{rank,eff}} - E_\rho$ | $0.07412325 - 7.11 \times 10^{-5} \ge \mathbf{0.07405216}$ | $> 0$ | **통과** |

### 3.3 유한 섭동에서의 직접 비선형 프라이멀 PVM 분해 수치 교차 검증

[track_a_d4_blindspot_search.py](../src/track_a_d4_blindspot_search.py)의 Part 3에서 실제 $\varepsilon \in \{0.002, 0.005\}$ 크기의 완전 비제약 섭동(rank-1 무작위, rank-1 플래그 파괴, 임의 풀-랭크 혼합)에 대해 432-PVM 비선형 고정점 분해를 직접 풀어 기계 정밀도(`res ~ 7e-16`)로 검증한 결과는 정리 A의 2차(rank-1) 및 1차(초과 랭크) 강성 법칙과 완벽히 일치합니다:

| 섭동 유형 | $\varepsilon$ | 분해 잔차 | $\min_j q_j$ | $\lambda_0$ | $\lambda_{\mathrm{iso}}$ | 인증 하계 $v^*(\mathbf{E}) \ge v_4^*/(1-\lambda_{\mathrm{iso}})$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `rank1_random` | `0.002` | `9.14e-16` | `+0.00202` | `1.67e-05` | `+2.673e-05` | `0.78235093` (`+2.09e-05`, $O(\varepsilon^2)$) |
| `rank1_random` | `0.005` | `7.23e-16` | `+0.00146` | `2.13e-04` | `+2.820e-04` | `0.78255074` (`+2.21e-04`, $O(\varepsilon^2)$) |
| `rank1_flag_break` | `0.002` | `1.09e-15` | `+0.00208` | `5.24e-05` | `+7.623e-06` | `0.78233599` (`+5.96e-06`, $O(\varepsilon^2)$) |
| `rank1_flag_break` | `0.005` | `1.09e-15` | `+0.00183` | `2.71e-04` | `+3.942e-05` | `0.78236086` (`+3.08e-05`, $O(\varepsilon^2)$) |
| `higher_rank_random` | `0.002` | `7.25e-16` | `+0.00213` | `1.20e-03` | `+2.130e-03` | `0.78399962` (`+1.67e-03`, $O(\varepsilon)$) |
| `higher_rank_random` | `0.005` | `8.03e-16` | `+0.00191` | `1.15e-03` | `+5.259e-03` | `0.78646609` (`+4.14e-03`, $O(\varepsilon)$) |

---

## 4. 담당 산출물 및 재현 명령

- **탐색 및 비선형 진단 스크립트:** [src/track_a_d4_blindspot_search.py](../src/track_a_d4_blindspot_search.py)
- **엄밀 `mpmath.iv` 증명 스크립트:** [proofs/certify_unrestricted_local_fsic3_d4.py](../proofs/certify_unrestricted_local_fsic3_d4.py)
  ```bash
  python -u proofs/certify_unrestricted_local_fsic3_d4.py
  # 확인 결과: exit code 0 (393.5s)
  ```
- **최종 요약 보고서:** [results/track_a_summary.md](track_a_summary.md)
