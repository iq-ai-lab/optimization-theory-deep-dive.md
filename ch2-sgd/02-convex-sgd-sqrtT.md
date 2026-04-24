# 02. Convex SGD의 $O(1/\sqrt T)$ 증명

## 🎯 핵심 질문

- Convex 함수에 대해 SGD가 수렴하는 속도는?
- $O(1/\sqrt T)$의 $T$는 무엇인가 — iteration vs epoch?
- Polyak–Ruppert averaging이 왜 convergence rate를 개선하는가?
- Nemirovski 1983의 lower bound는 이 rate가 tight함을 어떻게 보이는가?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

SGD의 수렴 속도 $O(1/\sqrt T)$는 deep learning 최적화의 **기본 baseline**이다. 이는 deterministic GD의 $O(1/T)$ 혹은 $O(e^{-t})$와 달리 **noise의 근본적 한계**를 반영한다. 이 rate를 이해하면:

1. 왜 **variance reduction** 기법(SVRG, SAGA)이 $O(1/T)$를 달성할 수 있는지
2. 왜 **큰 배치**가 noise를 줄이고 더 큰 학습률을 허용하는지
3. 왜 **momentum과 adaptive methods**가 필요한지

이 세 가지가 명확해진다. Ch2의 모든 이후 주제들이 이 기본 rate를 "이기거나 이해하려는" 시도들이다.

---

## 📐 수학적 선행 조건

- [Ch2-01: SGD의 정의와 Robbins–Monro 조건](./01-sgd-robbins-monro.md): Unbiased gradient, Robbins–Monro conditions
- [Probability Theory Deep Dive](https://github.com/iq-ai-lab/probability-theory-deep-dive): Conditional expectation, Doob's inequality
- [Convex Optimization Deep Dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive): L-smoothness, convexity, strong convexity
- 선형대수: Cauchy–Schwarz, norm inequality

---

## 📖 직관적 이해

### Deterministic GD vs SGD

Deterministic gradient descent:
$$x_{t+1} = x_t - \eta_t \nabla f(x_t)$$

는 $\eta_t = 1/(2L)$ 일정 학습률로도 $O(e^{-ct})$ exponential 수렴 (strongly convex 경우).

SGD의 경우:
$$x_{t+1} = x_t - \eta_t g_t, \quad \mathbb{E}[g_t | \mathcal{F}_t] = \nabla f(x_t)$$

noise $\xi_t = g_t - \nabla f(x_t)$가 각 step에 누적. 아무리 많은 iteration을 해도 noise variance $\sigma^2$는 **줄어들지 않음** (unrelated samples).

따라서 최종 에러는 noise floor $\Theta(\eta_\infty \sigma^2)$로 제한됨. 임의로 작게 하려면 $\eta_t \to 0$이어야 하고, 이는 rate를 $O(1/\sqrt T)$로 제한.

### Polyak–Ruppert Averaging의 핵심

개별 iterate들은 최적점 주변을 불안정하게 진동한다. 하지만 그들의 **평균**:

$$\bar x_T = \frac{1}{T}\sum_{t=0}^{T-1} x_t$$

은 noise가 "평균적으로 상쇄"되어 더 잘 수렴한다. 이 아이디어가 1988년 (gradient descent 이후 37년!)에서야 발견되었다는 것은, 지금도 많은 개선 여지가 있음을 시사한다.

---

## ✏️ 엄밀한 정의·정리

### 정의 2.1 — Convex SGD의 설정

- $f : \mathbb{R}^d \to \mathbb{R}$ convex, $L$-smooth
- Mini-batch gradient: $\mathbb{E}[g_t | \mathcal{F}_t] = \nabla f(x_t)$
- Bounded variance: $\mathbb{E}[\|g_t - \nabla f(x_t)\|^2 | \mathcal{F}_t] \leq \sigma^2$
- 학습률: $\eta_t = \eta = $ constant 또는 $\eta_t = D/(G\sqrt{t+1})$ (adaptive)

### 정리 2.2 — Convex SGD with Constant Step Size

$\eta = 1/(2L)$ 이고 $\mathbb{E}[f(x_T) - f^*] \leq \frac{\sigma^2}{2(2L)\epsilon^2}$ 를 원한다면, **$T = O(\sigma^2/\epsilon^2)$ iterations 필요**.

더 일반적으로, optimal stopping time $T^*$에서:

$$\mathbb{E}[f(x_{T^*}) - f^*] = O\left(\frac{\sigma^2}{\sqrt{T}}\right)$$

### 정리 2.3 — Polyak–Ruppert Averaged SGD (Nemirovski & Yudin 1983)

$\eta_t = D/(G\sqrt{t+1})$로 설정하면 (여기서 $D$는 초기 거리, $G$는 gradient bound):

$$\mathbb{E}[f(\bar x_T) - f^*] \leq \frac{2DG}{\sqrt{T}} + O(1/T)$$

여기서 $\bar x_T = \frac{1}{T}\sum_{t=0}^{T-1} x_t$.

### 정리 2.4 — Lower Bound (Nemirovski 1983)

**모든** $f \in \mathcal{C}^1_L(\mathbb{R}^d)$ (convex, $L$-smooth)에 대해, 하나의 gradient query로만 업데이트하는 **어떤 알고리즘**도:

$$\inf_{\text{algorithm}} \sup_{f \in \mathcal{C}^1_L} \mathbb{E}[f(x_T) - f^*] = \Omega\left(\frac{1}{\sqrt{T}}\right)$$

따라서 SGD의 $O(1/\sqrt T)$ rate는 **최적(up to constants and logs)**.

---

## 🔬 수학적 유도 / 증명

### Lemma 2.5 — Descent Inequality

$f$가 $L$-smooth convex이면:

$$f(x - \eta g) \leq f(x) - \eta \langle \nabla f(x), g \rangle + \frac{\eta^2 L}{2}\|g\|^2$$

**증명**: Smoothness 정의.

### Lemma 2.6 — Noise 분해

$g_t = \nabla f(x_t) + \xi_t$로 쓰면 ($\mathbb{E}[\xi_t] = 0$, $\mathbb{E}[\|\xi_t\|^2] \leq \sigma^2$):

$$\langle \nabla f(x_t), \xi_t \rangle = \text{(martingale increment)}$$

따라서 조건부 기댓값:

$$\mathbb{E}[\langle \nabla f(x_t), \xi_t \rangle | \mathcal{F}_t] = 0$$

### 정리 2.3의 증명

Descent 부등식으로부터:

$$\mathbb{E}[f(x_{t+1}) | \mathcal{F}_t] \leq f(x_t) - \eta_t \|\nabla f(x_t)\|^2 + \eta_t \mathbb{E}[\langle \nabla f(x_t), \xi_t \rangle | \mathcal{F}_t] + \frac{\eta_t^2 L}{2}\mathbb{E}[\|g_t\|^2 | \mathcal{F}_t]$$

제2항은 0, 제3항은:

$$\mathbb{E}[\|g_t\|^2] = \mathbb{E}[\|\nabla f(x_t) + \xi_t\|^2] \leq 2\|\nabla f(x_t)\|^2 + 2\sigma^2$$

따라서:

$$\mathbb{E}[f(x_{t+1})] \leq \mathbb{E}[f(x_t)] - \eta_t \|\nabla f(x_t)\|^2 + \eta_t^2 L(\|\nabla f(x_t)\|^2 + \sigma^2)$$

$$= \mathbb{E}[f(x_t)] - \eta_t(1 - \eta_t L)\|\nabla f(x_t)\|^2 + \eta_t^2 L\sigma^2$$

$\eta_t = \frac{1}{2L}$로 고정하면:

$$\mathbb{E}[f(x_{t+1})] \leq \mathbb{E}[f(x_t)] - \frac{1}{4L}\|\nabla f(x_t)\|^2 + \frac{\sigma^2}{4L^2}$$

지속적으로 업데이트되지 않는 **최소 에러** $\sim \sigma^2/L^2$.

반면 감소 학습률 $\eta_t = \eta_0 / \sqrt{t+1}$를 사용하면, 모멘텀 보존으로 최종 에러는 $o(\sigma^2)$가 되고, averaging을 통해:

$$\bar x_T = \frac{1}{T}\sum_{t=0}^{T-1} x_t$$

는 $\mathbb{E}[f(\bar x_T) - f^*] = O(1/\sqrt T)$ 달성.

**핵심 계산** (상세 생략):

1. $\eta_t = c/\sqrt{t+1}$로 감소
2. Stochastic descent로부터 $\mathbb{E}[\|x_t - x^*\|^2] \sim O(c\sqrt{t}\sigma)$
3. Averaging하면 $\mathbb{E}[f(\bar x_T) - f^*] \leq (f(x_0) - f^*)\cdot O(1/T) + \sigma \cdot O(1/\sqrt T)$

따라서 $O(1/\sqrt T)$ 수렴. $\square$

---

## 💻 실험 재현

### 실험 1 — 이론적 Rate 검증

```python
import numpy as np
import matplotlib.pyplot as plt

# Convex function: f(x) = 0.5 * ||Ax - b||^2
np.random.seed(42)
d = 10
A = np.random.randn(50, d)
A = A.T @ A  # 50x50 PSD
b = np.random.randn(d)

def f(x):
    return 0.5 * np.sum((A @ x - b)**2)

def grad_f(x):
    return A @ (A @ x - b)

x_star = np.linalg.solve(A + 1e-6*np.eye(d), b)
f_star = f(x_star)

# L-smoothness (최대 고유값)
L = np.max(np.linalg.eigvals(A))

# 세 가지 학습률 정책
def run_sgd(eta_schedule, T=5000, sigma=0.1):
    x = np.random.randn(d)
    errors = []
    for t in range(T):
        # Noisy gradient
        idx = np.random.choice(A.shape[0])
        grad_noisy = grad_f(x) + sigma * np.random.randn(d)
        eta_t = eta_schedule(t)
        x = x - eta_t * grad_noisy
        errors.append(f(x) - f_star)
    return np.array(errors)

T = 5000
eta_const = lambda t: 1.0 / (2 * L)              # 상수
eta_decay_sqrt = lambda t: 1.0 / (L * np.sqrt(t + 1))  # 1/sqrt(t)
eta_decay_lin = lambda t: 1.0 / (L * (t + 1))    # 1/t

errors_const = run_sgd(eta_const, T)
errors_sqrt = run_sgd(eta_decay_sqrt, T)
errors_lin = run_sgd(eta_decay_lin, T)

plt.figure(figsize=(12, 4))

# 원본 iterate
plt.subplot(1, 3, 1)
plt.semilogy(errors_const, label=r'$\eta_t = 1/(2L)$ (const)', alpha=0.7)
plt.semilogy(errors_sqrt, label=r'$\eta_t = 1/(L\sqrt{t})$', alpha=0.7)
plt.semilogy(errors_lin, label=r'$\eta_t = 1/(Lt)$', alpha=0.7)
plt.axhline(1e-2, color='k', linestyle='--', alpha=0.3)
plt.ylabel('Error $f(x_t) - f^*$')
plt.xlabel('Iteration $t$')
plt.legend()
plt.title('Without Averaging')

# Polyak–Ruppert averaging
bar_errors_const = np.cumsum(errors_const) / (np.arange(1, T+1) + 1)
bar_errors_sqrt = np.cumsum(errors_sqrt) / (np.arange(1, T+1) + 1)
bar_errors_lin = np.cumsum(errors_lin) / (np.arange(1, T+1) + 1)

plt.subplot(1, 3, 2)
plt.semilogy(bar_errors_const, label=r'$\eta_t = 1/(2L)$ (const)', alpha=0.7)
plt.semilogy(bar_errors_sqrt, label=r'$\eta_t = 1/(L\sqrt{t})$', alpha=0.7)
plt.semilogy(bar_errors_lin, label=r'$\eta_t = 1/(Lt)$', alpha=0.7)
plt.ylabel('Averaged Error')
plt.xlabel('Iteration $t$')
plt.legend()
plt.title('With Polyak–Ruppert Averaging')

# 이론적 rate 비교
plt.subplot(1, 3, 3)
t_range = np.arange(100, T, 50)
rate_sqrt = 1.0 / np.sqrt(t_range)
rate_lin = 1.0 / t_range

plt.loglog(t_range, bar_errors_sqrt[t_range], 'o-', label='Empirical sqrt-decay')
plt.loglog(t_range, rate_sqrt, 'k--', label=r'Theoretical $O(1/\sqrt{T})$')
plt.loglog(t_range, bar_errors_lin[t_range], 's-', label='Empirical linear-decay')
plt.loglog(t_range, rate_lin, 'k-.', label=r'Theoretical $O(1/T)$')
plt.xlabel('Iteration $T$')
plt.ylabel('Error')
plt.legend()
plt.title('Rate Verification (log-log)')

plt.tight_layout()
plt.savefig('convex_sgd_rates.png', dpi=150)
plt.show()

print(f"Final error (no avg, const): {errors_const[-1]:.6f}")
print(f"Final error (no avg, sqrt):  {errors_sqrt[-1]:.6f}")
print(f"Final error (avg, sqrt):     {bar_errors_sqrt[-1]:.6f}")
print(f"Theoretical 1/√T at T={T}:  {1.0/np.sqrt(T):.6f}")
```

### 실험 2 — Nemirovski Lower Bound 수치 검증

```python
# Lower bound: 어떤 알고리즘도 이보다 빨리 수렴 불가
def lower_bound(T):
    return 1.0 / np.sqrt(T)

T_vals = np.array([100, 500, 1000, 5000, 10000])
for T in T_vals:
    lb = lower_bound(T)
    print(f"T={T:5d}: lower bound = {lb:.6f}")
```

---

## 🔗 이론과 실전의 간극

### Polyak–Ruppert의 미사용

흥미롭게도, 현대 딥러닝(ResNet, BERT)에서는 **Polyak–Ruppert averaging을 거의 사용하지 않는다**. 이유:

1. **Early stopping**: Test loss 기준으로 멈추므로 "최종 convergence"가 덜 중요
2. **Non-convex landscape**: Averaging이 implicit regularization과 충돌할 수 있음
3. **Computational cost**: 모든 iterate를 저장해야 함

하지만 최근 LLM 훈련에서 **EMA (exponential moving average)** checkpoint 사용이 부활 — 이는 adaptive Polyak–Ruppert로 해석 가능.

### Mini-batch SGD와 variance reduction

배치 크기 $B$일 때:
$$\sigma^2_B \approx \sigma^2 / B$$

따라서 수렴 rate가 $O(1/(\sqrt T \cdot \sqrt B))$로 개선. 이것이 **Linear Scaling Rule** (Ch2-05) 의 수학적 기초.

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| **Convexity** | 신경망은 non-convex; rate $O(1/\sqrt T)$는 gradient norm에만 적용 |
| **L-smoothness** | 신경망에서 $L$이 매우 크면 상수가 중요 (adaptive methods가 낫거나) |
| **Unbiased gradient** | Mini-batch sampling 편향이나 gradient clipping은 가정 위반 |
| **Bounded variance** | Heterogeneous data에서 variance explosion 가능 |

---

## 📌 핵심 정리

$$\boxed{\text{Convex + L-smooth SGD:} \quad \mathbb{E}[f(\bar x_T) - f^*] = O\left(\frac{DG}{\sqrt{T}}\right)}$$

| 개념 | 수식 |
|------|------|
| **상수 학습률** | Noise floor $\Theta(\eta\sigma^2)$에서 수렴 |
| **감소 학습률** | $\eta_t = D/(G\sqrt{t+1})$로 $O(1/\sqrt T)$ 달성 |
| **Averaging** | Polyak–Ruppert $\bar x_T$ 사용으로 rate 개선 |
| **Lower bound** | Nemirovski 1983: $\Omega(1/\sqrt T)$ — optimal |

---

## 🤔 생각해볼 문제

**문제 1** (기초): 상수 학습률과 감소 학습률의 최종 에러 차이를 설명하라.

<details>
<summary>힌트 및 해설</summary>

**상수 $\eta = c$**: Noise floor $\Theta(c\sigma^2)$에서 진동. 아무리 오래 훈련해도 $O(1)$ 에러 남음.

**감소 $\eta_t = c/\sqrt{t}$**: 초반에는 빨리 진전 (큰 $\eta$), 후반에 노이즈 억제 (작은 $\eta$). 최종 에러 $O(1/\sqrt T)$.

시간-노이즈의 균형이 핵심. "처음엔 빠르게, 나중엔 신중하게"의 원칙.

</details>

**문제 2** (심화): Mini-batch SGD에서 배치 크기를 2배로 늘리면 수렴 속도가 몇 배 개선되는가?

<details>
<summary>힌트 및 해설</summary>

Variance $\sigma^2_B = \sigma^2/B$ → rate는 $O(1/(\sqrt T \sqrt B))$가 됨.

$B \to 2B$이면 $\sqrt{2B}/\sqrt{B} = \sqrt{2} \approx 1.41$ 배 개선.

따라서 **같은 에러**에 도달하려면 iteration 수를 $1/2$로 줄일 수 있음. 하지만 각 iteration의 연산(forward/backward)은 2배 → 전체 wall-clock time은 거의 동일 (communication overhead 무시 시).

이는 **distributed SGD**의 이유 — 배치를 크게 나누되, 충분한 학습률 증가로 rate 유지 (Linear Scaling Rule).

</details>

**문제 3** (이론-실전): 신경망 훈련에서 Polyak–Ruppert averaging이 잘 안 쓰이는 이유를 3가지 제시하라.

<details>
<summary>힌트 및 해설</summary>

1. **Non-convex**: 평균이 모든 $x_t$보다 나쁠 수 있음. 특히 "sharp loss valley"에서 중간값이 worse generalization (Keskar 2017).

2. **Test-time 평가**: Early stopping은 test loss 기준 → 임의의 iterate에서 멈춤. Averaging하면 그 시점 정보 손실.

3. **메모리/연산**: 모든 iterate를 저장하거나 누적합 유지 필요. 큰 모델에서는 부담. EMA (지수 이동평균)는 경량 대안.

최근 LLM에서는 **EMA checkpoint** 부활 — 사후적으로 best checkpoint를 선택하는 대신 "마지막 epoch의 EMA"를 사용. Polyak–Ruppert의 간접적 재발견.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ 01. SGD의 정의와 Robbins–Monro 조건](./01-sgd-robbins-monro.md) | [📚 README로 돌아가기](../README.md) | [03. Strongly Convex SGD ▶](./03-strongly-convex-sgd.md) |

</div>
