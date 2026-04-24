# 01. SGD의 정의와 Robbins–Monro 조건

## 🎯 핵심 질문

- Stochastic gradient descent는 deterministic gradient descent와 수렴 조건이 왜 다른가?
- 학습률 $\eta_t = 1/t$ vs $\eta_t = 1/\sqrt{t}$는 어떤 역할을 하는가?
- Robbins–Monro 1951 조건 $\sum \eta_t = \infty$, $\sum \eta_t^2 < \infty$는 직관적으로 무엇을 의미하는가?
- 확률 1에서의 수렴(almost sure convergence)을 수학적으로 어떻게 증명하는가?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

SGD는 현대 딥러닝의 **최우선 최적화 알고리즘**이지만, 그 수렴 이론은 1951년 Robbins–Monro가 확립한 classical stochastic approximation에서 비롯된다. 이 이론 없이는 SGD가 "왜" 작동하는지, "어떤" 조건에서 작동하는지 설명할 수 없다. 특히 neural network 훈련에서 학습률 schedules (감소, 상수, cyclic 등)은 모두 Robbins–Monro 조건의 실제 적용이다. 이 장의 모든 수렴 결과들(convex, strongly convex, non-convex)은 이 기초 위에 세워진다.

---

## 📐 수학적 선행 조건

- [Probability Theory Deep Dive](https://github.com/iq-ai-lab/probability-theory-deep-dive): 조건부 기댓값, martingale, Doob inequality
- [Convex Optimization Deep Dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive): Convex functions, subgradients, Lipschitz smoothness
- 실함수론: 급수의 수렴, Cauchy–Schwarz 부등식
- 측도론 기초: almost sure convergence, filtration

---

## 📖 직관적 이해

### SGD의 기본 반복식

고정된 목적함수 $f : \mathbb{R}^d \to \mathbb{R}$를 최소화하려 한다:

$$\min_x f(x)$$

GD라면:
$$x_{t+1} = x_t - \eta_t \nabla f(x_t)$$

하지만 $f$의 전체 gradient를 계산할 수 없다. 대신 data의 **mini-batch** 또는 **하나의 샘플**로부터 gradient estimate $g_t$를 얻는다:

$$x_{t+1} = x_t - \eta_t g_t$$

여기서 $\mathbb{E}[g_t | \mathcal{F}_t] = \nabla f(x_t)$ — unbiased estimator.

### 노이즈와 학습률의 균형

$g_t = \nabla f(x_t) + \xi_t$로 쓰면 $\mathbb{E}[\xi_t | \mathcal{F}_t] = 0$. 수렴하려면:

1. **충분한 진전**: $\sum \eta_t \xi_t$ 항이 bounded noise처럼 행동 → $\sum \eta_t = \infty$ 필요
2. **노이즈 억제**: 하지만 $\eta_t$가 너무 천천히 감소하면 noise가 누적 → $\sum \eta_t^2 < \infty$ 필요

예를 들어 $\eta_t = 1/t$이면:
$$\sum_{t=1}^\infty \frac{1}{t} = \infty, \quad \sum_{t=1}^\infty \frac{1}{t^2} < \infty \quad ✓$$

하지만 $\eta_t = c$ (상수)이면:
$$\sum c = \infty, \quad \sum c^2 = \infty \quad ✗$$

---

## ✏️ 엄밀한 정의·정리

### 정의 1.1 — Stochastic Gradient Descent

Filtration $\mathcal{F}_0 \subseteq \mathcal{F}_1 \subseteq \cdots$ (정보 누적)이 주어질 때, SGD는:

$$x_{t+1} = x_t - \eta_t g_t$$

여기서:
- $g_t$는 $\mathcal{F}_t$-measurable
- $\mathbb{E}[g_t | \mathcal{F}_t] = \nabla f(x_t)$ (unbiased)
- $\mathbb{E}[\|g_t\|^2 | \mathcal{F}_t] \leq G^2$ (bounded variance)

### 정의 1.2 — Robbins–Monro Conditions

학습률 수열 $\{\eta_t\}$가 **Robbins–Monro 조건**을 만족한다 $\iff$

$$\sum_{t=0}^\infty \eta_t = \infty, \quad \sum_{t=0}^\infty \eta_t^2 < \infty$$

### 정리 1.3 — Robbins–Monro (1951) Convergence

$f : \mathbb{R}^d \to \mathbb{R}$가 다음을 만족한다고 하자:

1. $\inf_x f(x) = f^* > -\infty$ (bounded below)
2. $\|\nabla f(x)\| \geq \mu > 0$ if $x \neq x^*$ (최적점 유일)
3. Bounded variance: $\mathbb{E}[\|g_t\|^2 | \mathcal{F}_t] \leq G^2$

$\{\eta_t\}$가 Robbins–Monro 조건을 만족하면, **확률 1로**:

$$x_t \to x^* \quad \text{(almost surely)}$$

### 정리 1.4 — Convergence Rate for Decreasing Learning Rates

Convex $f$, $\mu$-strongly convex 불일 필요, 위 가정 하에:

- $\eta_t = c/t$일 때: $\mathbb{E}[f(x_t) - f^*] = O(1/t)$
- $\eta_t = c/\sqrt{t}$일 때: $\mathbb{E}[f(x_t) - f^*] = O(1/\sqrt{t})$

---

## 🔬 수학적 유도 / 증명

### Lemma 1.5 — 기본 부등식

$f$가 $L$-smooth (즉 $\nabla f$가 $L$-Lipschitz)이면:

$$f(x - \eta g) \leq f(x) - \eta \langle \nabla f(x), g \rangle + \frac{\eta^2 L}{2}\|g\|^2$$

**증명**: 평균값 정리 및 $L$-smoothness의 정의에서 직접.

### Lemma 1.6 — Noise 쌓임 제어

$\mathbb{E}[\xi_t | \mathcal{F}_t] = 0$이고 $\mathbb{E}[\|\xi_t\|^2 | \mathcal{F}_t] \leq G^2$일 때:

$$\mathbb{E}\left\|\sum_{t=0}^T \eta_t \xi_t\right\|^2 = \sum_{t=0}^T \eta_t^2 G^2 \leq G^2 \sum_{t=0}^\infty \eta_t^2 < \infty$$

**증명**: 독립성 및 Cauchy–Schwarz. $\sum \eta_t^2 < \infty$이므로 RHS finite.

### 정리 1.3의 증명 (스케치)

$g_t = \nabla f(x_t) + \xi_t$로 쓰고, iteration:

$$f(x_{t+1}) \leq f(x_t) - \eta_t \|\nabla f(x_t)\|^2 + \eta_t \langle \nabla f(x_t), \xi_t \rangle + \frac{\eta_t^2 L}{2}(|\nabla f(x_t)| + G)^2$$

양변에 기댓값:

$$\mathbb{E}[f(x_{t+1})] \leq \mathbb{E}[f(x_t)] - c \eta_t \mathbb{E}[\|\nabla f(x_t)\|^2] + O(\eta_t^2)$$

$x_t$가 여전히 최적이 아니면 $\mathbb{E}[\|\nabla f(x_t)\|^2] \geq c > 0$. 양변 합:

$$\mathbb{E}[f(x_T) - f^*] \leq \mathbb{E}[f(x_0) - f^*] - c\sum_{t=0}^{T-1} \eta_t \mathbb{E}[\|\nabla f(x_t)\|^2] + \sum_{t=0}^{T-1} O(\eta_t^2)$$

$\sum \eta_t = \infty$이므로 좌변이 음으로 발산 불가 → $\mathbb{E}[\|\nabla f(x_t)\|^2] \to 0$ (또는 subsequence). 중단속성(continuity)과 $\sum \eta_t^2 < \infty$를 결합하면 a.s. 수렴. $\square$

---

## 💻 실험 재현

### 실험 1 — Robbins–Monro 조건의 영향

```python
import numpy as np
import matplotlib.pyplot as plt

# 1D convex 함수: f(x) = (x-3)^2
def f(x):
    return (x - 3)**2

def grad_f(x):
    return 2*(x - 3)

# SGD 훈련 (noise 포함)
def run_sgd(eta_schedule, T=1000, noise_scale=0.5):
    x = np.random.randn()
    trajectory = [x]
    for t in range(T):
        g = grad_f(x) + noise_scale * np.random.randn()
        eta_t = eta_schedule(t)
        x = x - eta_t * g
        trajectory.append(x)
    return np.array(trajectory)

# 세 가지 학습률
eta_1_t = lambda t: 1.0 / (t + 1)                    # Robbins–Monro OK
eta_2_t = lambda t: 1.0 / (np.sqrt(t + 1))          # Robbins–Monro OK
eta_3_t = lambda t: 0.01                             # 상수 (Robbins–Monro 실패)

T = 2000
traj1 = run_sgd(eta_1_t, T)
traj2 = run_sgd(eta_2_t, T)
traj3 = run_sgd(eta_3_t, T)

plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1)
plt.plot(traj1, alpha=0.7)
plt.axhline(3, color='r', linestyle='--', label='optimal')
plt.title(r'$\eta_t = 1/t$ (RM OK)')
plt.ylabel('x_t'); plt.xlabel('t')
plt.legend()

plt.subplot(1, 3, 2)
plt.plot(traj2, alpha=0.7)
plt.axhline(3, color='r', linestyle='--', label='optimal')
plt.title(r'$\eta_t = 1/\sqrt{t}$ (RM OK)')
plt.xlabel('t')
plt.legend()

plt.subplot(1, 3, 3)
plt.plot(traj3, alpha=0.7, color='red')
plt.axhline(3, color='r', linestyle='--', label='optimal')
plt.title(r'$\eta_t = 0.01$ (RM 실패)')
plt.xlabel('t')
plt.legend()

plt.tight_layout()
plt.savefig('robbins_monro_comparison.png', dpi=150)
plt.show()

print(f"Convergence status:")
print(f"η_t=1/t:    final x = {traj1[-1]:.4f}")
print(f"η_t=1/√t:   final x = {traj2[-1]:.4f}")
print(f"η_t=const:  final x = {traj3[-1]:.4f} (발산)")
```

**예상 동작**: 첫 두 방식은 수렴, 상수 학습률은 최적점 근처에서 진동.

### 실험 2 — 조건 위반의 영향

```python
# Robbins–Monro 조건들을 개별 위반
def test_rm_condition():
    T = 1000
    
    # 1. ∑ η_t = ∞ 위반
    eta_fast_decay = lambda t: 1.0 / (t**1.5)  # ∑ 1/t^1.5 < ∞
    traj_fail1 = run_sgd(eta_fast_decay, T)
    
    # 2. ∑ η_t² < ∞ 만족, ∑ η_t = ∞ 만족 (양쪽 OK)
    eta_ok = lambda t: 1.0 / (t + 1)
    traj_ok = run_sgd(eta_ok, T)
    
    print(f"Fast decay (∑η_t < ∞): final error = {abs(traj_fail1[-1] - 3):.4f}")
    print(f"Proper decay (∑η_t=∞, ∑η_t²<∞): final error = {abs(traj_ok[-1] - 3):.4f}")

test_rm_condition()
```

---

## 🔗 이론과 실전의 간격

### 실전 학습률 스케줄의 다양성

Robbins–Monro는 충분조건이지만 필요조건은 아니다. 실제로:
- **Step decay**: $\eta_t = \eta_0 \cdot \gamma^{\lfloor t/S \rfloor}$ (epoch 마다 지수 감소)
- **Cosine annealing**: $\eta_t = \eta_{\min} + 0.5(\eta_{\max} - \eta_{\min})(1 + \cos(\pi t/T))$
- **Constant + 마지막만 감소**: ResNet training의 standard

이들은 Robbins–Monro 정확히 만족 안 할 수 있어도 작동. 왜? **Strongly convex** 문제나 **non-convex neural networks**에서는 조건이 완화됨 (Ch2-03, 04 참고).

### 미니배치의 역할

실전 SGD는 mini-batch 사용. $B$ 크기 배치라면:
$$g_t = \frac{1}{B}\sum_{i=1}^B \nabla f_i(x_t)$$

Variance $\mathbb{E}[\|g_t - \nabla f\|^2] \propto 1/B$ → 배치 크기가 noise를 줄임 → 더 큰 상수 학습률도 가능 (Linear Scaling Rule, Ch2-05 참고).

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Unbiased gradient $\mathbb{E}[g_t] = \nabla f(x_t)$ | Mini-batch sampling이 exact randomness 필요 |
| Bounded variance $\mathbb{E}\|\|g_t\|\|^2 \leq G^2$ | Heterogeneous data에서 variance 매우 클 수 있음 |
| $f$가 최소값을 가짐 | Non-convex에서는 임계점으로만 수렴 |
| 스칼라 학습률 | Adaptive methods (Adam, RMSprop)은 다른 이론 필요 |

---

## 📌 핵심 정리

$$\boxed{\eta_{t+1} = x_t - \eta_t g_t, \quad \sum \eta_t = \infty, \quad \sum \eta_t^2 < \infty \implies x_t \to x^* \text{ a.s.}}$$

| 개념 | 의미 |
|------|------|
| **Unbiased noise** | $\mathbb{E}[g_t \|\mathcal{F}_t] = \nabla f(x_t)$ — 평균적으로 올바른 방향 |
| **$\sum \eta_t = \infty$** | 충분한 진전 — asymptotic learning 불가 방지 |
| **$\sum \eta_t^2 < \infty$** | 노이즈 억제 — 누적 무작위 편차 수렴 |
| **Rate** | $\eta_t = 1/t \Rightarrow O(1/t)$, $\eta_t = 1/\sqrt{t} \Rightarrow O(1/\sqrt{t})$ |

---

## 🤔 생각해볼 문제

**문제 1** (기초): 다음 중 Robbins–Monro 조건을 만족하는 학습률 수열은?

- (a) $\eta_t = 1/(t + 1)$
- (b) $\eta_t = 1/\log(t+2)$
- (c) $\eta_t = e^{-t}$
- (d) $\eta_t = 1/(t^{0.4})$

<details>
<summary>힌트 및 해설</summary>

**(a)**: $\sum 1/t = \infty$ (harmonic), $\sum 1/t^2 < \infty$ (p-series $p=2$). **만족**.

**(b)**: $\sum 1/\log t$ is borderline (Cauchy condensation) — actually diverges. $\sum 1/\log^2 t$ converges. **만족**.

**(c)**: $\sum e^{-t} < \infty$. **불만족** ($\sum \eta_t < \infty$).

**(d)**: $\sum 1/t^{0.4}$ diverges (p-series $p = 0.4 < 1$). $\sum 1/t^{0.8} < \infty$. **만족**.

</details>

**문제 2** (심화): Unbiased noise 가정이 위반되면 수렴이 보장되지 않음을 보이라. 반례를 제시하라.

<details>
<summary>힌트 및 해설</summary>

Biased gradient $\mathbb{E}[g_t | \mathcal{F}_t] = \nabla f(x_t) + b_t$ (bias $b_t \neq 0$)이면:

$$x_{t+1} = x_t - \eta_t (\nabla f(x_t) + b_t + \xi_t)$$

합산하면 bias 항이 누적: $\sum \eta_t b_t$. 만약 $b_t = c > 0$ (constant bias)이고 $\sum \eta_t = \infty$이면 최적점을 "초과해서" 발산 가능.

**구체적 반례**: $f(x) = x^2$, true gradient는 $2x$인데 $g_t = 2x_t + 1$ (항상 1 과대평가). SGD는 $x^* = -1/2$ 근처에서 진동하거나 발산.

</details>

**문제 3** (이론-실전): ResNet 훈련의 표준 스케줄 (처음 몇 epoch은 상수, 마지막 epoch에 10배 감소)이 Robbins–Monro를 정확히 위반하는데도 왜 작동하는가?

<details>
<summary>힌트 및 해설</summary>

Robbins–Monro는 **충분조건**. Neural networks는:

1. **Strongly convex 구조**: 실무에서 대규모 네트워크는 초기화 근방에서 locally strongly convex 거동 → 조건 완화 가능
2. **Early stopping**: Overfit 직전에 멈추므로 "정확한" 수렴 필요 없음
3. **Momentum의 effect**: SGD + momentum에서 학습률 감소 조건이 다름 (Ch3 참고)

결론: Robbins–Monro는 theoretical guarantee지만 practical ResNet은 더 robust. 다만 **학습률이 너무 빨리 감소하면 underfitting**, **상수면 overfitting** — 경험적 절충점이 step decay.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ ../ch1-gradient-descent/05-projected-proximal.md](../ch1-gradient-descent/05-projected-proximal.md) | [📚 README로 돌아가기](../README.md) | [02. Convex SGD의 O(1/√T) 증명 ▶](./02-convex-sgd-sqrtT.md) |

</div>
