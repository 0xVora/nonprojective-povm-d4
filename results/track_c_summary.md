# Track C — Phase 1 최종 연구 결과 요약 보고서
**Flagged Hesse SIC $E_{\mathrm{fSIC3}}^{(d)}$ 전 차원 완전 해법, 모든 3차원 WH3-SIC의 보편 $2/3$ 극한 및 고차원 공선성 장벽 정리**

- 기준 저장소: `nonprojective-povm-d4`
- 담당 산출물 3개:
  1. 탐색·SDP·대수 분석 스크립트: [track_c_fsic3_alld.py](../src/track_c_fsic3_alld.py)
  2. 100% 독립 재현 가능한 최종 증명·검증 스크립트: [prove_fsic3_alld_and_collinearity.py](../proofs/prove_fsic3_alld_and_collinearity.py) (전체 실행 통과, `exit code 0`, 소요 시간 `46.9s`)
  3. 최종 요약 보고서: [track_c_summary.md](track_c_summary.md)

---

## 1. 핵심 엄밀 증명 정리 요약 (Rigorous Theorems)

아래의 세 정리(Theorem C1, C2, C3)는 모두 **SymPy 기호 증명(잔차 정확히 0)**, **50자리 `mpmath.iv` 구간 연산 증명**(단 한 곳의 `float()` 축소 반올림도 판정·비교에 사용하지 않음; 솔버 결과에 대한 무신뢰 Sylvester 주부분행렬식 인증), 그리고 **전 행렬 명시적 PVM 검증(오차 $< 10^{-13}$)**을 통해 100% 엄밀히 증명되었습니다.

### Theorem C1 — Flagged Hesse SIC $E_{\mathrm{fSIC3}}^{(d)}$의 전 차원($d \ge 4$) 완전 해법 및 2차 상전이

임의의 차원 $d \ge 4$에서 Flagged Hesse SIC $E_{\mathrm{fSIC3}}^{(d)}$의 **단일 플래그 버전(10-결과)**과 **$(d-3)$-플래그 버전($d+6$-결과)**은 모든 $d \ge 4$에서 정확히 동일한 사영 모사 임계값 $v^*(E_{\mathrm{fSIC3}}^{(d)})$을 가지며, 정확한 폐형식은 다음과 같습니다.

1. **정확한 대칭 축약과 13-궤도 분해:**
   $\mathrm{Aut}(\mathrm{Hesse}) = PC(3) \rtimes \mathbb{Z}_2$ (위수 $432 = |\mathrm{AGL}(2,3)|$)와 플래그 대칭 $U(d-3)$에 의해, 임의의 쌍대 증인은 일반성을 잃지 않고 $W_a = \beta I_d + ((\gamma - 1)I_3 + 3|\psi_a\rangle\langle\psi_a|) \oplus 0_{d-3}$ ($a=0,\dots,8$, $W_F=0$) 꼴로 축약되며, 공집합이 아닌 모든 $2^9 - 1 = 511$개 부분집합은 정확히 **13개 궤도**로 분할됩니다.

2. **Regime I ($4 \le d \le 12$) — Cobucci et al. (PRL 2026) Eq. (65)의 완전 정확성:**
   비공선 삼중항 궤도 $(3,0)$에 대한 정확한 $3 \times 3$ PSD 쌍대값은
   $$\widetilde{M}((3,0);\gamma) = \frac{(6 - 3\lambda_3)(1-\gamma)}{1 - \gamma - \lambda_3} - 2(1-\gamma), \qquad \lambda_3 = 1 - \cos\!\left(\frac{2\pi}{9}\right) = 2 - 2\cos^2\!\left(\frac{\pi}{9}\right)$$
   로 주어지며, 그 르장드르 변환(Legendre transform)이 $\mathbb{Q}(\cos(\pi/9))$ 위에서 Cobucci Eq. (65)의 2차 방정식 $A(d,C)v^2 + B(d,C)v + D(d,C) = 0$과 **항등적으로 일치**합니다(SymPy 기호 증명).
   모든 정수 $d \in \{4, 5, \dots, 12\}$에 대해 13개 전 궤도의 50자리 `mpmath.iv` 쌍대 인증(최소 엄밀 슬랙 $\ge 0.002268 > 0$)과 $144(d-3)$개 1-플래그 rank-1 PVM(Cobucci $F^{(ijk)}$)의 전 행렬 검증(오차 $\le 1.17 \times 10^{-14}$)이 일치하므로,
   $$v^*(E_{\mathrm{fSIC3}}^{(d)}) = v_{\mathrm{Cob65}}(d) \qquad \forall d \in \{4, 5, \dots, 12\}.$$

3. **정확한 2차($C^1$) 상전이 차원 $d_3^*$:**
   $$d_3^* = \frac{6\cos(\pi/9) + 5}{2\cos(\pi/9) - 1} = 3 + \frac{4\cos(\pi/9)}{\sin^2(2\pi/9)} = \frac{32\cos^2(\pi/9) + 16\cos(\pi/9) - 7}{3} = 12.09726434082606090270\dots$$
   ($\mathbb{Q}$ 위 기약 3차 최소다항식 $3x^3 - 27x^2 - 111x - 17 = 0$).
   $d = d_3^*$에서 Cobucci 분지 $v_{\mathrm{Cob65}}(d)$는 유리 함수 $v_{\mathrm{II}}(d) = \frac{2d+9}{3(d+3)}$와 **정확한 이중근 접선($C^1$ 상전이)**을 이루며($v^*(d_3^*) = 0.73290383238256\dots$), Cobucci Eq. (65)의 최적 상태각은 $\phi^* = \frac{\pi}{2}$로 극적으로 단순화됩니다.
   $$|\theta^*, \pi/2\rangle = \frac{-\sin(\pi/9)|0\rangle + i(|1\rangle - |2\rangle)}{\sqrt{2 + \sin^2(\pi/9)}}.$$

4. **Regime II (모든 정수 $d \ge 13$) — Cobucci Eq. (65)의 조기 반증($d=13..23$) 및 전 차원 유리 폐형식:**
   $$v^*(E_{\mathrm{fSIC3}}^{(d)}) = \frac{2d + 9}{3(d + 3)} = \frac{2}{3} + \frac{1}{d + 3} \qquad \forall d \ge 13, \qquad \lim_{d \to \infty} v^*(E_{\mathrm{fSIC3}}^{(d)}) = \frac{2}{3}.$$
   특히 Cobucci Eq. (65) 가설은 실해가 사라지는 $d = 24$보다 훨씬 이전인 **$d = 13$부터 이미 최적성을 상실**하며($d=13,\dots,23$ 전 구간에서 엄밀히 반증), 모든 $d \ge 13$에서 다음의 프라이멀-쌍대 일치가 성립합니다.
   - **쌍대 상한(모든 $d \ge 13$ 동시 증명):** $d$-독립 보편 매개변수 $(\gamma, \beta) = (-1, -3/8)$에서,
     - $|S| = 0, 1, 2$: 정확 기호 증명 ($\widetilde{M}(2;-1) = \frac{3\sqrt{3}}{2}-1$).
     - $|S| = 3$: **보편 3-벡터 SIC 보조정리**에 의해 비공선 $(3,0)$과 공선 $(3,1)$ 모두 정확히 $\widetilde{M}(3;-1) = 2$.
     - $|S| = 4$: 2개 궤도 $(4,0)$, $(4,1)$을 50자리 `mpmath.iv`로 $\mathrm{Tr}(Z) < 19/8 = 2.375$ 엄밀 인증.
     - $|S| = 5$: **보편 5-벡터 SIC 보조정리** $Z_S = \frac{11}{20}\sum_{b\in S}|\psi_b\rangle\langle\psi_b|$ ($\mathrm{Tr}(Z_S) = 11/4$, Schur 보완 $(33\delta - 4)^2 + 340 > 0$ 기호 증명).
     - $|S| \ge 6$: $Z_S = I_3$ ($\mathrm{Tr}(Z_S) = 3$, 1줄 기호 증명).
   - **프라이멀 하한(모든 $d \ge 13$ 명시적 2-계열 PVM 혼합):**
     - 가중치 $q_{(3,0)}(d) = \frac{d_3^* + 3}{d + 3}$: $d_3^*$에 동결된 1-플래그 Cobucci $F^{(ijk)}$ PVM ($144(d-3)$개),
     - 가중치 $q_{(3,1)}(d) = \frac{d - d_3^*}{d + 3}$: 12개 공선 삼중항 1-플래그 Naimark PVM ($24(d-3)$개),
     - $(d-3)$-플래그 버전은 정확한 고전적 플래그 재라벨링 확률 $s(d) = \frac{(d-3)(1-v)}{d-3+3v} = \frac{d-3}{3(d+2)} \in (0,1)$로 단일 플래그와 정확히 일치합니다.

#### 대표 차원별 $v^*(E_{\mathrm{fSIC3}}^{(d)})$ 및 Cobucci Eq. (65) 비교표

| $d$ | 영역 | 정확한 $v^*(E_{\mathrm{fSIC3}}^{(d)})$ | Cobucci Eq. (65) | 차이 $v^* - v_{\mathrm{Cob65}}$ | 혼합 가중치 $(q_{(3,0)}, q_{(3,1)})$ | 전 행렬 PVM 오차 |
|---:|:---|---:|---:|---:|:---|---:|
| 4 | Regime I | `0.782330022833` | `0.782330022833` | `0` (정확 일치) | `(1.0000, 0.0000)` | `2.33e-15` |
| 5 | Regime I | `0.773393601577` | `0.773393601577` | `0` (정확 일치) | `(1.0000, 0.0000)` | `2.99e-15` |
| 6 | Regime I | `0.765763016504` | `0.765763016504` | `0` (정확 일치) | `(1.0000, 0.0000)` | `5.86e-16` |
| 10 | Regime I | `0.742573264550` | `0.742573264550` | `0` (정확 일치) | `(1.0000, 0.0000)` | `2.35e-15` |
| 12 | Regime I | `0.733331378983` | `0.733331378983` | `0` (정확 일치) | `(1.0000, 0.0000)` | `1.17e-14` |
| **13** | **Regime II** | **`35/48 = 0.729166666667`** | `0.729005683` | **`+0.000160984`** | `(0.9436, 0.0564)` | `3.19e-15` |
| 14 | Regime II | `37/51 = 0.725490196078` | `0.724801360` | `+0.000688836` | `(0.8881, 0.1119)` | `7.37e-15` |
| 20 | Regime II | `49/69 = 0.710144927536` | `0.698814654` | `+0.011330274` | `(0.6564, 0.3436)` | `6.88e-15` |
| 23 | Regime II | `55/78 = 0.705128205128` | `0.675316337` | `+0.029811868` | `(0.5807, 0.4193)` | `8.46e-15` |
| 24 | Regime II | `19/27 = 0.703703703704` | 실해 없음 | — | `(0.5592, 0.4408)` | `1.02e-15` |
| 30 | Regime II | `23/33 = 0.696969696970` | 실해 없음 | — | `(0.4575, 0.5425)` | `8.09e-15` |
| 50 | Regime II | `109/159 = 0.685534591195` | 실해 없음 | — | `(0.2849, 0.7151)` | `7.70e-16` |
| $\infty$ | 극한 | `2/3 = 0.666666666667` | — | — | `(0.0000, 1.0000)` | — |

---

### Theorem C2 — 모든 3차원 WH3-SIC ($\theta \in [0, \pi/6]$)의 보편 $2/3$ 극한 및 전 차원 보편 상한

임의의 3차원 Weyl-Heisenberg SIC 기준 상태 $|\psi(\theta)\rangle = \frac{1}{\sqrt{2}}(0, 1, -e^{i\theta})^T$ ($\theta \in [0, \pi/6]$)에 대해 다음이 성립합니다.

1. **보편 3-벡터 및 5-벡터 SIC 보조정리 (Bargmann 위상 무관, SymPy 기호 증명):**
   $|\langle\psi_a|\psi_b\rangle|^2 = 1/4$ ($a \ne b$)만을 가정할 때,
   - 임의의 3-벡터 부분집합에 대해 Bargmann 위상 $\phi$에 무관하게 $\widetilde{M}(S; -1) = 2$ (항등식 $4\lambda_1\lambda_2 \equiv (3 - 2\lambda_3)^2$에 기인),
   - 임의의 5-벡터 부분집합에 대해 $Z_S = \frac{11}{20} M_S$로 $\widetilde{M}(S; -1) \le \frac{11}{4}$가 성립합니다.
2. **연속 구간 $\theta \in [0, \pi/6]$ 전역에 대한 보편 유한-$d$ 상한:**
   14개 $WH_3$ 4-원소 궤도 전체에 대해 게이지 변환 $U(\theta)$ + 정확한 Weyl 스펙트럼 노름 패딩을 적용한 1,085개 50자리 `mpmath.iv` 인증(최대 대각합 $\le 2.38377 < 239/100$, $(\gamma, \beta) = (-1, -39/100)$)을 결합하여 다음의 **강한 유한-$d$ 보편 상한**을 증명하였습니다.
   $$v^*\!\left(E_{\mathrm{fSIC3}(\theta)}^{(d)}\right) \le \frac{2d + 9}{3(d + 3)} = \frac{2}{3} + \frac{1}{d + 3} \qquad \forall \theta \in [0, \pi/6], \;\; \forall d \ge 4.$$
3. **보편 하한 및 극한 $= 2/3$:**
   임의의 $\theta$에 대해 $WH_3$-SIC는 항상 3개의 서로소 공선 삼중항 $T_0=\{0,1,2\}$, $T_1=\{3,4,5\}$, $T_2=\{6,7,8\}$로 분할되며, 각 $T_j$의 1-플래그 $4 \times 4$ Naimark 유니터리 $U_j(\theta)$ ($U_j^\dagger U_j \equiv I_4$, SymPy 기호 검증)와 자명 결정적 PVM의 혼합으로
   $$\frac{2(d - 3)}{3(d - 2)} \le v^*\!\left(E_{\mathrm{fSIC3}(\theta)}^{(d)}\right) \le \frac{2d + 9}{3(d + 3)} \implies \lim_{d \to \infty} v^*\!\left(E_{\mathrm{fSIC3}(\theta)}^{(d)}\right) = \frac{2}{3} \qquad \forall \theta \in [0, \pi/6].$$

---

### Theorem C3 — 고차원 공선성 장벽 정리 (Collinearity Barrier Theorem) 및 $2/3$ 장벽의 엄밀한 돌파

#### (a) 일반 군-공변 rank-1 POVM의 $d \to \infty$ 정확 특성화 및 보편 ETF/SIC 장벽

군-공변 동일-대각합 rank-1 POVM $E^{(0)} = \{\frac{d_0}{n}|\psi_a\rangle\langle\psi_a|\}_{a=0}^{n-1}$ (차원 $d_0$)의 플래그 삽입 $E_{\mathrm{f}}^{(d)}$에 대해,
$$f(S) := \max\left\{\sum_{a\in S} c_a : c_a \ge 0,\; \sum_{a\in S} c_a|\psi_a\rangle\langle\psi_a| \preceq I_{d_0}\right\} = \min\left\{\mathrm{Tr}(Z) : Z \succeq 0,\; \langle\psi_a|Z|\psi_a\rangle \ge 1 \;\forall a\in S\right\}$$
라 두면 정확한 극한 공식
$$\lim_{d \to \infty} v^*\!\left(E_{\mathrm{f}}^{(d)}\right) = v_\infty(E^{(0)}) = \frac{1}{d_0}\max\left\{\sum_{s=0}^n q_s f_{\max}(s) : q_s \ge 0,\; \sum_{s=0}^n q_s = 1,\; \sum_{s=0}^n s q_s = d_0\right\}$$
이 성립합니다. 특히 쌍별 내적 $|\langle\psi_a|\psi_b\rangle|^2 = c = \frac{n-d_0}{d_0(n-1)}$인 **임의의 등각 타이트 프레임(ETF)**에 대해 Cauchy-Schwarz + 프로베니우스 노름 부등식으로부터 다음의 **비점근적 유한-$d$ 보편 상한**이 성립합니다(SymPy 기호 증명):
- 임의의 $\mu > \max(2d_0 - 1, \frac{2}{c} - 1)$ 및 모든 $d > d_0$에 대해
  $$v^*\!\left(E_{\mathrm{fETF}}^{(d)}\right) \le \frac{\frac{F_\mu(d_0)}{d_0} + \frac{\mu(d_0 - 1) - 1}{d}}{1 + \frac{\mu(d_0 - 1) - 1}{d}}, \qquad F_\mu(s) = \frac{(1+\mu)s}{\big((1+\mu)c - 2\big)s + (1+\mu)(1-c)},$$
- 극한 $d \to \infty$에서
  $$v_\infty(E_{\mathrm{ETF}}) \le \frac{1}{1 + (d_0 - 1)c},$$
  등호는 $E_{\mathrm{ETF}}$가 차원 $k = \frac{d_0}{1+(d_0-1)c} \in \mathbb{Z}_{>0}$의 진부분공간을 생성하는 $d_0$-원소 부분-ETF(공선/공면 구조)를 포함할 때 **필요충분조건**으로 성립합니다.

**모든 $d_0$-차원 SIC-POVM ($n = d_0^2$, $c = \frac{1}{d_0+1}$)에 대한 따름정리:**
$$\frac{2}{d_0 + 1} \le \lim_{d \to \infty} v^*\!\left(E_{\mathrm{fSIC}_{d_0}}^{(d)}\right) \le \frac{d_0 + 1}{2 d_0} = \frac{1}{2} + \frac{1}{2 d_0} \qquad \forall d_0 \ge 2.$$
이 부등식은 왜 $E_{\mathrm{fSIC2}}$와 $E_{\mathrm{fSIC3}}$가 **둘 다 정확히 $2/3$에 갇히는지**를 완전히 해명합니다:
- $d_0 = 2$: rank-1 + 4D Naimark 하한 $\frac{2}{2+1} = \frac{2}{3}$이 정확히 도달됨.
- $d_0 = 3$: 상한 $\frac{3+1}{6} = \frac{2}{3}$이 **정확히 공선 삼중항($k = \frac{3+1}{2} = 2 \in \mathbb{Z}$)의 존재 때문에** 도달됨.
- **$d_0 \ge 4$:** 상한 $\frac{d_0+1}{2 d_0} \le \frac{5}{8} = 0.625 < \frac{2}{3}$이므로, **모든 $d_0 \ge 4$ 차원 SIC-POVM은 $2/3$ 장벽을 엄밀히 깨고 내려갑니다** (또한 순수 해석적 6줄 공식만으로 $\mu=156$을 대입하면 임의의 4차원 SIC-POVM이 $d \ge 7375$에서 $v^* \le 0.66666656 < 2/3$임을 추가 계산 없이 즉시 증명).

#### (b) Flagged Ququart SIC $E_{\mathrm{fSIC4}}^{(d)}$ (Zauner 4a)의 정확한 $d \to \infty$ 임계값

$E_{\mathrm{fSIC4}}^{(d)}$ (Zauner 4a, $d_0 = 4, n = 16$, 대칭군 $|\mathrm{Aut}(\mathrm{SIC\;4a})| = 96$, 공선 삼중항 0개)에 대해:
- 크기 $s=1..5$의 모든 86개 궤도 중 유일한 최대화 궤도 $(0,1,6,13)$($s=4$, 3-fold 순환 대칭)의 정확한 프라이멀-쌍대(rank-2) 일치를 수체 $\mathbb{Q}(\sqrt{5}, \sqrt{3}, \sqrt{2+2\sqrt{5}})$ 위에서 기호 증명,
- 명시적 $6 \times 6$ 2-플래그 Naimark 유니터리 검증(`||U^H U - I_6|| = 1.12e-15`),
- 나머지 85개 궤도($s=1..5$)를 50자리 `mpmath.iv`로 지지 직선 $L_4(s) = f_{\max}(4) + \frac{19}{50}(s - 4)$ 아래에 엄밀 인증(최소 슬랙 $\ge 0.002353 > 0$), $s = 6..16$은 해석적 ETF 상한 $\frac{5s}{s+4} < L_4(s)$로 마감하여 다음을 **정확히 증명**하였습니다:
$$\lim_{d \to \infty} v^*\!\left(E_{\mathrm{fSIC4}}^{(d)}\right) = \frac{f_{\max}(4)}{4} = \frac{5\big(-3 + 3\sqrt{5} + 4\sqrt{3} + (\sqrt{30} + 3\sqrt{10})\sqrt{1+\sqrt{5}}\big)}{2\big(15 + 10\sqrt{3} + 9\sqrt{5} + 6\sqrt{15} + (4\sqrt{30} + 9\sqrt{10})\sqrt{1+\sqrt{5}}\big)} = 0.56459657986866102093\dots < \frac{5}{8} < \frac{2}{3}$$
($\mathbb{Q}$ 위 기약 8차 최소다항식: $937984 v^8 - 9052160 v^7 + 68177920 v^6 - 329523200 v^5 + 869060800 v^4 - 1256048000 v^3 + 992434000 v^2 - 401270000 v + 64800625 = 0$).

#### (c) $d_0 = 3$ 자체에서의 $2/3$ 장벽 돌파 — $(7,3,1)$ Fano Harmonic Complex ETF

3차원 비공선 7-결과 복소 ETF $|\psi_k\rangle = \frac{1}{\sqrt{3}}(\zeta_7^k, \zeta_7^{2k}, \zeta_7^{4k})^T$ ($k=0,\dots,6$, $c = 2/9$, 대칭군 $\mathbb{Z}_7 \rtimes \mathbb{Z}_3$, 공선 삼중항 **0개**)에 대해:
- 유일한 최적 $s=4$ 궤도 $(0,1,2,4)$ (및 복소켤레 쌍둥이 $(0,3,5,6)$)의 정확한 프라이멀-쌍대 일치 $f_{\max}(4) = \frac{9 - \sqrt{21}}{2}$ (SymPy 기호 증명 + $5 \times 5$ 2-플래그 Naimark 유니터리 `1.31e-15`),
- 11개 전 궤도의 50자리 `mpmath.iv` 인증을 통해 **$d_0 = 3$에서도 $2/3$ 장벽이 엄밀히 깨짐**을 증명하였습니다:
$$\lim_{d \to \infty} v^*\!\left(E_{\mathrm{fFano7}}^{(d)}\right) = \frac{10 - \sqrt{21}}{9} = 0.6019360338937955\dots < \frac{2}{3}.$$
- 더 나아가 **명시적 유한 차원**에서도 50자리 `mpmath.iv`로 다음을 엄밀히 인증하였습니다:
  $$v^*\!\left(E_{\mathrm{fFano7}}^{(120)}\right) \le 0.66654932 < \frac{2}{3}, \qquad v^*\!\left(E_{\mathrm{fFano7}}^{(200)}\right) \le 0.64693709 < \frac{2}{3}.$$

#### (d) 기하학적 대조 — 3차원 정이십면체 실수 ETF ($n=6, c=1/5$)

공선 삼중항이 **0개**인 정이십면체 6-결과 실수 ETF ($c = 1/5 < 1/4$)의 경우, 쌍별 겹침 $c$가 작아 둔각 삼중항이 $f_{\max}(3) = \frac{3(5-\sqrt{5})}{4} > 2$에 도달하므로(SymPy + 50자리 `mpmath.iv` + $4 \times 4$ Naimark 오차 `6.81e-16`),
$$\lim_{d \to \infty} v^*\!\left(E_{\mathrm{fIco3}}^{(d)}\right) = \frac{5 - \sqrt{5}}{4} = 0.6909830056250526\dots > \frac{2}{3}.$$
즉, $2/3$ 장벽은 단순히 공선성 유무만이 아니라 **쌍별 겹침 $c$와 삼중항 Bargmann 위상의 결합 기하학**으로 결정되며, Fano-7 ETF는 $c = 2/9 < 1/4$임에도 복소 Bargmann 위상이 $f_{\max}(3) = 1.7104 < 2$로 억제하여 $2/3$ 아래로 내려가는 반면, $d_0 \ge 4$ SIC-POVM은 Welch/Cauchy-Schwarz 구조만으로 $2/3$ 장벽을 보편적으로 돌파합니다.

---

## 2. 수치 탐색 관찰 사항 (엄밀 증명과 구분되는 참고 결과)

다음 항목들은 [track_c_fsic3_alld.py](../src/track_c_fsic3_alld.py)의 수치 SDP 탐색에서 관찰된 참고 결과이며, 위 Theorem C1–C3의 엄밀 증명과는 별도로 구분됩니다.
- Generic WH3-SIC ($\theta = \pi/12$) 및 Norrell WH3-SIC ($\theta = \pi/6$)의 $3 \times 3$ 쌍대 상한은 이미 $d = 10$에서 유리 곡선 $\frac{2d+9}{3(d+3)}$에 도달함이 수치적으로 관찰되었습니다 (Hesse의 $d_3^* \approx 12.10$보다 더 낮은 상전이 차원; 다만 비-Hesse WH3-SIC의 유한 $d$ 프라이멀 완전 일치는 본 단계에서 증명하지 않았음).
- 수치 최적화로 생성한 비공선 3차원 복소 타이트 프레임 중 $n=7, 8, 9$ 사례들에서 $v_\infty \approx 0.605, 0.662, 0.621 < 2/3$이 관찰되었습니다 (엄밀 증명에는 대수적 닫힌 형태가 있는 Fano-7 ETF 및 Ququart SIC 4a를 채택).
- 3차원 정십이면체 실수 프레임($n=10$)은 수치적으로 $v_\infty \approx 0.7778 > 2/3$, 3차원 4-MUB($n=12$)는 이미 사영 측정($v_\infty = 1$)입니다.
- $E_{\mathrm{fSIC4}}^{(d)}$가 최초로 $2/3$ 아래로 떨어지는 정확한 최소 유한 차원 $d$는 순수 해석적 상한($d \ge 7375$)보다 훨씬 작을 것으로 예상되며, 추후 유한-$d$ $4 \times 4$ SDP 최적화로 정밀화할 수 있습니다.

---

## 3. 재현 실행 방법

```bash
python proofs/prove_fsic3_alld_and_collinearity.py
```
- 최근 검증 결과: `Command exited with code 0` (소요 시간 `46.9s`, 전 5개 섹션 100% 통과).
