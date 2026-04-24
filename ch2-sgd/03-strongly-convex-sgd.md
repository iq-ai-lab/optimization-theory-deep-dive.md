# 03. Strongly Convex SGD

## 🎯 핵심 질문

- $\mu$-strongly convex 함수에서 SGD의 수렴 속도는 어떻게 개선되는가?
- 학습률 $\eta_t = 1/(\mu t)$를 사용할 때 무엇이 달라지는가?
- Polyak–Ruppert averaging의 asymptotic optimality란 무엇인가?
- Last iterate vs averaged iterate — 언제 어느 것이 나을까?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

Strongly convex 함수는 convex 함수보다 **exponential convergence**를 허용한다. 신경망은 non-convex이지만, **초기화 근방**에서 locally strongly convex 거동을 보인다 (2차 도함수 큼). 따라서:

1. 초기화를 잘 하면 "로컬 강한 볼록성"을 활용 가능
2. 논문들이 "strongly convex 환경에서는 이론이 이렇고, 신경망에서도 similar behavior"라고 주장하는 근거
3. **Condition number** $\kappa = L/\mu$가 수렴 속도를 좌우 — distributed SGD에서 critical

---

## 📐 수학적 선행 조건

- [Ch2-02: Convex SGD의 O(1/√T) 증명](./02-convex-sgd-sqrtT.md): Descent lemmas, Polyak–Ruppert basics
- [Convex Optimization Deep Dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive): Strong convexity, condition number
- [Probability Theory Deep Dive](https://github.com/iq-ai-lab/probability-theory-deep-dive): Martingale concentration bounds

---

## 📖 직観적 이해

### Strong Convexity의 효과

Strongly convex 함수는 **곡률 하한**을 갖는다:

$$f(y) \geq f(x) + \langle \nabla f(x), y - x \rangle + \frac{\mu}{2}\|y - x\|^2$$

이는 최적점 $x^*$에서:

$$f(x) - f^* \geq \frac{\mu}{2}\|x - x^*\|^2$$

즉, **loss가 작을수록 최적점에 가깝다**. Convex와 달리, 이제 $f(x)$만으로도 distance $\|x - x^*\|$를 하한할 수 있다.

### 학습률의 역할

Convex: $\eta_t = D/(G\sqrt{t})$ → $\Theta(1/\sqrt t)$ 감소 필요

Strongly convex: $\eta_t = 1/(\mu(t+1))$ → $\Theta(1/t)$ 감소 가능
- 더 빠른 감소 → loss가 충분히 작으면 noise가 덜 문제
- Exponential error decay $\sim (1 - \mu\eta)^t$

### Polyak–Ruppert의 극한 거동

$\mu$-strongly convex에서, averaging이 **점근 최적성**을 달성:

$$\sqrt{T} \mathbb{E}[\|x_T - x^*\|^2] \to \sigma^2 / (2\mu^2)$$

즉, 정규화된 에러가 **수렴함수**가 된다. 이는 $O(1/T)$ rate가 에러 상에서 보장됨을 뜻한다.

---

## ✏️ 엄밀한 정의·정리

### 정의 3.1 — $\mu$-strongly Convex Function

$f : \mathbb{R}^d \to \mathbb{R}$가 $\mu$-strongly convex $\iff$

$$f(y) \geq f(x) + \langle \nabla f(x), y - x \rangle + \frac{\mu}{2}\|y - x\|^2, \quad \forall x, y$$

또는 동치적으로, $\nabla^2 f(x) \succeq \mu I$ (Hessian 반정부호 행렬).

### 정리 3.2 — Strongly Convex SGD Convergence

$f$가 $\mu$-strongly convex, $L$-smooth, bounded variance $\sigma^2$일 때, $\eta_t = 1/(\mu(t+1))$으로:

$$\mathbb{E}[\|x_t - x^*\|^2] \leq \left(1 - \frac{\mu}{L}\right)^t \|x_0 - x^*\|^2 + \frac{\sigma^2}{\mu^2 t}$$

따라서:
- **초기항**: Linear rate $(1 - \kappa^{-1})^t$ where $\kappa = L/\mu$ (condition number)
- **Final term**: $O(1/t)$ — noise floor

### 정리 3.3 — Averaged SGD의 점근 최적성 (Moulines–Bach 2011)

$\bar x_t = \frac{1}{t}\sum_{s=0}^{t-1} x_s$일 때:

$$\mathbb{E}[\||\bar x_t - x^*\|^2] \leq \frac{\sigma^2}{2\mu^2 t} + O(1/t^2)$$

이는 **점근적으로 $1/(2\mu)^2$ variance를 달성** — 이론적 최소값.

### 정의 3.4 — Condition Number

$$\kappa = \frac{L}{\mu}$$

Large $\kappa$ (L ≫ μ) → slow convergence. 분산 최적화에서 $\kappa$를 통제하는 것이 핵심.

---

## 🔬 수학적 유도 / 증명

### Lemma 3.5 — Strong Convexity로부터의 거리 추정

$f$가 $\mu$-strongly convex이면:

$$\|x - x^*\|^2 \leq \frac{2}{\mu}(f(x) - f^*)$$

**증명**: Strong convexity 정의에서

$$f(x^*) \geq f(x) + \langle \nabla f(x), x^* - x \rangle + \frac{\mu}{2}\|x^* - x\|^2$$

재정렬하면:

$$\frac{\mu}{2}\|x^* - x\|^2 \leq f(x) - f^* - \langle \nabla f(x), x^* - x \rangle \leq f(x) - f^*$$

여기서 마지막 부등식은 convexity에서 나옴. $\square$

### 정리 3.2의 증명 (스케치)

Update:
$$x_{t+1} = x_t - \eta_t g_t, \quad \eta_t = \frac{1}{\mu(t+1)}$$

$g_t = \nabla f(x_t) + \xi_t$로 분해하면:

$$\|x_{t+1} - x^*\|^2 = \|x_t - \eta_t \nabla f(x_t) - \eta_t \xi_t - x^*\|^2$$

$$= \|(1 - \eta_t L)(x_t - x^*)\|^2 - 2\eta_t \langle \nabla f(x_t), \xi_t \rangle + \eta_t^2 \|\xi_t\|^2$$

Strong convexity: $\langle \nabla f(x_t), x_t - x^* \rangle \geq \mu \|x_t - x^*\|^2$

Descent lemma의 강화된 형태로:

$$\|(x_t - \eta_t \nabla f(x_t)) - x^*\|^2 \leq (1 - \mu \eta_t(2 - \eta_t L))\|x_t - x^*\|^2$$

$\eta_t = 1/(\mu(t+1))$, $L \sim \mu$인 경우:

$$\leq (1 - c/t)\|x_t - x^*\|^2$$

양변 기댓값 및 noise 항 추가:

$$\mathbb{E}[\|x_{t+1} - x^*\|^2] \leq (1 - c/t)\mathbb{E}[\|x_t - x^*\|^2] + O(\sigma^2/t^2)$$

재귀 풀이:

$$\mathbb{E}[\|x_t - x^*\|^2] \leq \prod_{s=1}^t (1 - c/s) \cdot C + \sigma^2 \sum_{s=t}^\infty O(1/s^2)$$

$$\leq \frac{C}{t^c} + O(\sigma^2/t)$$

초기항은 $(1 - \mu/L)^t$ exponential (condition number 의존), final term은 $\sigma^2/(\mu^2 t)$. $\square$

### 정리 3.3의 증명 (핵심 아이디어)

Averaging breaks variance into:

$$\mathbb{E}[\|\bar x_t - x^*\|^2] = \mathbb{E}\left\|\frac{1}{t}\sum_{s=0}^{t-1} (x_s - x^*)\right\|^2$$

Strong convexity 하에서:

$$\sum_s (x_s - x^*)는 martingale-like structure를 가짐$$

Doob inequality를 써서:

$$\mathbb{E}\left\|\sum_s (x_s - x^*)\right\|^2 \leq \sum_s \mathbb{E}[\|x_s - x^*\|^2]$$

위 정리 3.2로부터:

$$\leq C\sum_{s=0}^{t-1} (1 - \mu/L)^s + \sigma^2 \sum_s \frac{1}{s^2} \leq C + \sigma^2/\mu^2$$

Averaging하면:

$$\mathbb{E}[\|\bar x_t - x^*\|^2] \leq \frac{1}{t^2}(C + O(\sigma^2/\mu^2)) = O(1/t^2)$$

fine analysis로 정확한 상수 도출. $\square$

---

## 💻 실험 재현

### 실험 1 — Strong Convexity의 효과

```python
import numpy as np
import matplotlib.pyplot as plt

# 강볼록 함수: f(x) = (1/2)||Ax||^2 + (μ/2)||x||^2
np.random.seed(42)
d = 20
L = 10.0
mu = 1.0  # Strong convexity parameter
kappa = L / mu  # Condition number

def f(x):
    return 0.5 * np.sum(x**2 * L) + 0.5 * mu * np.sum(x**2)

def grad_f(x):
    return L * x + mu * x

x_star = np.zeros(d)
f_star = 0.0

# 두 가지 학습률
def run_sgd_strongly_convex(eta_schedule, T=1000, sigma=0.1):
    x = np.ones(d)
    errors_dist = []
    errors_loss = []
    for t in range(T):
        grad_noisy = grad_f(x) + sigma * np.random.randn(d)
        eta_t = eta_schedule(t)
        x = x - eta_t * grad_noisy
        errors_dist.append(np.sum((x - x_star)**2))
        errors_loss.append(f(x) - f_star)
    return np.array(errors_dist), np.array(errors_loss)

T = 1000

# Strongly convex용 학습률
eta_sc = lambda t: 1.0 / (mu * (t + 1))

# Convex용 학습률 (비교)
eta_convex = lambda t: 1.0 / (np.sqrt(t + 1))

dist_sc, loss_sc = run_sgd_strongly_convex(eta_sc, T)
dist_cvx, loss_cvx = run_sgd_strongly_convex(eta_convex, T)

# Polyak–Ruppert averaging
bar_dist_sc = np.cumsum(dist_sc) / (np.arange(1, T+1) + 1)
bar_dist_cvx = np.cumsum(dist_cvx) / (np.arange(1, T+1) + 1)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Distance (non-averaged)
axes[0, 0].semilogy(dist_sc, label=f'Strongly convex (η=1/(μt))', alpha=0.7)
axes[0, 0].semilogy(dist_cvx, label=f'Convex (η=1/√t)', alpha=0.7)
axes[0, 0].set_ylabel(r'$\|x_t - x^*\|^2$')
axes[0, 0].set_xlabel('Iteration')
axes[0, 0].legend()
axes[0, 0].set_title('Distance (Last iterate)')

# Distance (averaged)
axes[0, 1].semilogy(bar_dist_sc, label=f'Strongly convex (η=1/(μt))', alpha=0.7)
axes[0, 1].semilogy(bar_dist_cvx, label=f'Convex (η=1/√t)', alpha=0.7)
axes[0, 1].set_ylabel(r'Averaged $\|\bar x_t - x^*\|^2$')
axes[0, 1].set_xlabel('Iteration')
axes[0, 1].legend()
axes[0, 1].set_title('Distance (Averaged)')

# Loss
axes[1, 0].semilogy(loss_sc, label=f'Strongly convex', alpha=0.7)
axes[1, 0].semilogy(loss_cvx, label=f'Convex', alpha=0.7)
axes[1, 0].set_ylabel('$f(x_t) - f^*$')
axes[1, 0].set_xlabel('Iteration')
axes[1, 0].legend()
axes[1, 0].set_title('Loss')

# Rate verification (log-log)
t_range = np.arange(100, T, 50)
rate_linear = 1.0 / (t_range + 1)
rate_sqrt = 1.0 / np.sqrt(t_range + 1)

axes[1, 1].loglog(t_range, bar_dist_sc[t_range], 'o-', label='Strongly convex empirical')
axes[1, 1].loglog(t_range, rate_linear, 'k--', label=r'Theoretical $O(1/t)$')
axes[1, 1].loglog(t_range, bar_dist_cvx[t_range], 's-', label='Convex empirical')
axes[1, 1].loglog(t_range, rate_sqrt, 'k-.', label=r'Theoretical $O(1/\sqrt{t})$')
axes[1, 1].set_xlabel('Iteration $T$')
axes[1, 1].set_ylabel('Averaged Distance')
axes[1, 1].legend()
axes[1, 1].set_title('Rate Verification (log-log)')

plt.tight_layout()
plt.savefig('strongly_convex_sgd.png', dpi=150)
plt.show()

print(f"Final distance (SC, last):     {dist_sc[-1]:.6e}")
print(f"Final distance (SC, averaged): {bar_dist_sc[-1]:.6e}")
print(f"Final distance (CVX, averaged): {bar_dist_cvx[-1]:.6e}")
print(f"\nCondition number κ = L/μ = {kappa:.2f}")
print(f"Theoretical (1-1/κ)^T at T=100: {(1 - 1/kappa)**100:.6e}")
```

### 실험 2 — Condition Number의 영향

```python
# 조건수를 변화시켜 수렴 속도 비교
kappas = [1.0, 10.0, 100.0, 1000.0]
T = 500

for kappa in kappas:
    mu = 1.0
    L = kappa * mu
    
    f_local = lambda x: 0.5 * np.sum(x**2 * L) + 0.5 * mu * np.sum(x**2)
    grad_local = lambda x: L * x + mu * x
    
    eta = lambda t: 1.0 / (mu * (t + 1))
    
    x = np.ones(d)
    errors = []
    for t in range(T):
        g = grad_local(x) + 0.1 * np.random.randn(d)
        x = x - eta(t) * g
        errors.append(np.sum((x - x_star)**2))
    
    bar_errors = np.cumsum(errors) / (np.arange(1, T+1) + 1)
    print(f"κ={kappa:7.1f}: final error = {bar_errors[-1]:.6e}, " +
          f"decay (1-1/κ)^T ≈ {(1-1/kappa)**T:.6e}")
```

---

## 🔗 이론과 실전의 간극

### Locally Strongly Convex Neural Networks

신경망은 globally non-convex이지만, **초기화 $\theta_0$ 근처에서**:

$$\nabla^2 f(\theta) \approx 2X^T X + \lambda I \succ 0$$

여기서 $X$는 feature matrix, $\lambda$는 추가 정규화. 따라서 충분히 작은 ball에서 strong convexity가 성립 (locally).

이를 이용한 training:
- Gradient descent를 최적점 근처로 인도
- 근처에서 exponential convergence (Ch2-04 참고)

### Averaged Weights in Practice

실제로는 EMA checkpoints가 Polyak–Ruppert의 proxy로 사용:

$$w_{\text{ema}} = \alpha w_{\text{ema}} + (1-\alpha) w_t$$

이는 exponential moving average — 최근 iterate에 더 큰 가중치. 완전 averaging보다 계산 비용 적음.

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| **Global strong convexity** | 신경망은 local에만 성립; 초기화 의존 |
| **$\eta_t = 1/(\mu t)$ 정확한 감소** | Practical schedule은 다름 (step decay) |
| **정확한 $\mu, L$ 지식** | 신경망에서 $\mu, L$ 모름; adaptive methods 필요 |
| **Bounded variance 가정** | 신경망에서 variance explosion 가능 |

---

## 📌 핵심 정리

$$\boxed{\text{Strongly convex:} \quad \mathbb{E}[\|x_t - x^*\|^2] \leq (1-\mu/L)^t C + \sigma^2/(\mu^2 t)}$$

| 개념 | 특성 |
|------|------|
| **Linear rate (초기)** | $(1 - 1/\kappa)^t$ exponential decay |
| **Noise floor** | $\sigma^2/(\mu^2 t) \to 0$ as $t \to \infty$ |
| **Averaging의 역할** | $O(1/t)$ final rate, asymptotic optimality |
| **Condition number** | $\kappa$ 클수록 초기 convergence 느림 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): Convex vs Strongly Convex에서 학습률 감소 패턴의 차이를 설명하라.

<details>
<summary>힌트 및 해설</summary>

**Convex**: Loss 값만으로는 최적점까지 거리 보장 안 함 → 천천히 감소 필요 ($1/\sqrt{t}$).

**Strongly convex**: $f(x) - f^* \geq \mu/2 \cdot \|x - x^*\|^2$ → loss 값에서 distance 추정 가능 → 빠르게 감소 가능 ($1/t$).

강한 곡률이 "지도" 역할 → 학습률이 빨리 떨어져도 OK.

</details>

**문제 2** (심화): Last iterate $x_T$와 averaged iterate $\bar x_T$ 중 어느 것이 더 나은가? 조건은?

<details>
<summary>힌트 및 해설</summary>

**Last iterate**: 비용 저렴 (저장 불필요), 초기 convergence 빠름 (initial exponential decay 최대활용).

**Averaged**: 점근적 최적 ($\sim \sigma^2/(2\mu^2 t)$), 최종 noise floor 더 낮음.

**실전**: Noise가 크면 averaging, 작으면 last iterate. 또는 EMA checkpoint — best-of-both-worlds.

</details>

**問題3** (이론-실전): Condition number $\kappa$가 매우 크면 (예: 1000), 분산 최적화에서 어떤 전략을 써야 하는가?

<details>
<summary>힌트 및 해설</summary>

1. **Precondition**: 2차 도함수 정보로 $\kappa$ 추정 후, adaptive step size (Newton-like methods).
2. **Data parallelism**: 배치 크기 $\kappa$배 증가 → variance $\sigma^2/B \sim \sigma^2/\kappa$ → effective $\kappa' = 1$.
3. **Momentum**: 다음 장(Ch3)에서 — momentum은 implicit preconditioning, $\kappa$의 제곱근까지 개선 가능.

결론: Large $\kappa$는 주요 병목. 여러 이론-기반 전략이 있음.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ 02. Convex SGD의 O(1/√T) 증명](./02-convex-sgd-sqrtT.md) | [📚 README로 돌아가기](../README.md) | [04. Non-convex SGD와 Saddle Points ▶](./04-nonconvex-sgd-saddle.md) |

</div>
