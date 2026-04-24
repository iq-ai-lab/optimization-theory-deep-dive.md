# 03. Strongly Convex Case 수렴

## 🎯 핵심 질문

- $\mu$-strongly convex + $L$-smooth 함수에서 선형 수렴 $\|x_T - x^*\|^2 \leq (1-\mu/L)^T \|x_0-x^*\|^2$는 어떻게 유도되는가?
- Condition number $\kappa = L/\mu$가 수렴 속도를 어떻게 제어하는가?
- Polyak–Łojasiewicz 조건 $\frac{1}{2}\|\nabla f\|^2 \geq \mu(f - f^*)$의 의미는?
- Ridge regression에서 Hessian eigenvalue를 측정하고 $\kappa$의 영향을 확인할 수 있는가?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

**Strongly convex 함수는 곡률 하한을 가집니다.** 이는 "모든 방향에서 충분히 curved"라는 뜻으로, gradient flow가 exponentially fast로 수렴합니다. 신경망 훈련에서는:

1. 정확한 강볼록성 없음 — 그러나 local strong convexity (Hessian 최소 eigenvalue > 0)는 부분적 성립
2. **Condition number $\kappa$의 중요성** — 큰 $\kappa$이면 slow convergence, momentum/preconditioning 필요
3. **Non-convex로의 확장** — Saddle point 근처에서 locally strongly convex; fast escape이 가능한 이유

이 문서를 이해해야 이후 momentum (Ch3), adaptive methods (Ch4), edge-of-stability (Ch7)이 의미를 갖습니다.

---

## 📐 수학적 선행 조건

- [Ch1-02 Convex Smooth Case](./02-convex-smooth.md): Descent Lemma, $L$-smoothness, $O(1/T)$ rate
- [Convex Optimization Deep Dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive): Strong convexity 정의, equivalent characterizations
- 선형대수: Positive definite matrix, eigenvalue, condition number

---

## 📖 직관적 이해

### Strong Convexity의 의미

함수 $f$가 **$\mu$-strongly convex**이면:

$$f(\lambda x + (1-\lambda) y) \leq \lambda f(x) + (1-\lambda) f(y) - \frac{\mu}{2}\lambda(1-\lambda)\|x-y\|^2$$

또는 동등하게, Hessian의 최소 eigenvalue가 $\mu$:

$$\lambda_{\min}(\nabla^2 f(x)) \geq \mu, \quad \forall x$$

**기하학적 해석**: 함수의 "바닥"이 porabolic — 어느 방향에서든 최소한 이차 곡률이 있습니다.

### 선형 수렴의 직관

Convex (Ch2)에서는 $O(1/T)$ — 각 step마다 감소량이 선형적으로 줄어듦.

Strongly convex에서는 **exponential decay** — 남은 거리가 매번 $(1-\mu/L)$배 줄어듦.

이유: 최적점 근처에서 $f(x) \approx f^* + \frac{\mu}{2}\|x-x^*\|^2$ (국소적 quadratic behavior). Gradient flow $\dot x = -\nabla f$는 $\nabla f \approx \mu(x-x^*)$이므로 지수 수렴.

### Condition Number의 역할

$\kappa = L/\mu$는 "가장 curved 방향"과 "가장 flat 방향"의 비율. 

- $\kappa = 1$ — 모든 방향 동일 곡률, 원형 level set, 최고 성능
- $\kappa = 100$ — 타원 길쭉함, 한 방향은 100배 flat
- $\kappa = 10^6$ — 거의 지그재그 같은 valley, 매우 느림

Convergence time: $T \approx \kappa \log(1/\epsilon)$ — condition number가 지배적.

### Polyak–Łojasiewicz 조건

**PL 조건**: $\frac{1}{2}\|\nabla f(x)\|^2 \geq \mu(f(x) - f^*)$

이는 "gradient norm이 최적점까지의 거리를 lower bound"한다는 뜻. Strongly convex에서는 자동 만족하지만, non-convex 함수 중에도 PL 만족하는 경우 있습니다. (Implicit bias 분석에 유용)

---

## ✏️ 엄밀한 정의·정리

### 정의 3.1 — Strongly Convex

함수 $f: \mathbb{R}^d \to \mathbb{R}$이 **$\mu$-strongly convex** ($\mu > 0$)이면:

$$f(y) \geq f(x) + \nabla f(x)^\top(y-x) + \frac{\mu}{2}\|y-x\|^2, \quad \forall x, y$$

동등 조건: $f(x) - \frac{\mu}{2}\|x\|^2$가 convex.

### 정의 3.2 — Condition Number

$\mu$-strongly convex이고 $L$-smooth인 함수에 대해:

$$\kappa := \frac{L}{\mu}$$

### 정리 3.3 — Strongly Convex + Smooth의 GD 수렴

$f$가 $\mu$-strongly convex이고 $L$-smooth이며, $\eta = 1/L$이면:

$$\|x_{t+1} - x^*\|^2 \leq (1 - \mu/L) \|x_t - x^*\|^2$$

따라서:

$$\|x_T - x^*\|^2 \leq (1 - \mu/L)^T \|x_0 - x^*\|^2$$

**증명**:

1. **강볼록성으로부터**: $f(x^*) \geq f(x) + \nabla f(x)^\top(x^*-x) + \frac{\mu}{2}\|x^*-x\|^2$
   
   따라서: $\nabla f(x)^\top(x-x^*) \geq \mu \|x-x^*\|^2 + f(x) - f(x^*)$

2. **한 step 분석**: Descent Lemma에서
   $$\|x_{t+1} - x^*\|^2 = \|x_t - \eta \nabla f(x_t) - x^*\|^2$$
   
   전개하면:
   $$= \|x_t - x^*\|^2 - 2\eta \nabla f(x_t)^\top(x_t - x^*) + \eta^2 \|\nabla f(x_t)\|^2$$

3. **강볼록성 대입**: 
   $$\leq \|x_t - x^*\|^2 - 2\eta[\mu \|x_t-x^*\|^2 + f(x_t) - f(x^*)] + \eta^2 \|\nabla f(x_t)\|^2$$

4. **부드러움 활용**: $\|\nabla f(x_t)\|^2 \leq 2L[f(x_t) - f(x^*)]$ (강볼록이므로)
   
   대입 후 정리하면 (자세히는 생략):
   $$\|x_{t+1} - x^*\|^2 \leq (1 - 2\eta\mu + \eta^2 L \cdot 2L) \|x_t - x^*\|^2$$
   
   $\eta = 1/L$이면:
   $$= (1 - 2\mu/L + 2\mu^2/L^2) \|x_t - x^*\|^2 = (1 - \mu/L)^2 \|x_t - x^*\|^2$$

   따라서 $\|x_{t+1} - x^*\| \leq (1-\mu/L) \|x_t - x^*\|$. $\square$

### 정리 3.4 — 함수값 수렴

위 조건에서:

$$f(x_T) - f^* \leq \frac{L}{2}(1 - \mu/L)^T \|x_0 - x^*\|^2$$

### 정리 3.5 — Polyak–Łojasiewicz 조건

$f$가 $\mu$-strongly convex이면 자동으로 만족:

$$\frac{1}{2}\|\nabla f(x)\|^2 \geq \mu(f(x) - f^*)$$

**증명**: 강볼록성에서 $f(x^*) \geq f(x) + \nabla f(x)^\top(x^*-x) + \frac{\mu}{2}\|x-x^*\|^2$, 따라서:

$$f(x) - f^* \leq -\nabla f(x)^\top(x-x^*) + \frac{1}{2\mu}\|\nabla f(x)\|^2$$

... (Cauchy–Schwarz와 정리하면) 성립. $\square$

---

## 🔬 수학적 유도

### 선형 수렴 상수의 정확한 계산

$f$가 $\mu$-strongly convex, $L$-smooth일 때, optimal step size $\eta = 2/(L+\mu)$:

$$x_{t+1} = x_t - \frac{2}{L+\mu} \nabla f(x_t)$$

이 경우:

$$\rho = 1 - \frac{2\mu}{L+\mu} = \frac{L-\mu}{L+\mu} = \frac{\kappa-1}{\kappa+1}$$

따라서:

$$\|x_T - x^*\|^2 \leq \rho^T \|x_0 - x^*\|^2, \quad \rho = \frac{\kappa-1}{\kappa+1}$$

큰 $\kappa$에서 $\rho \approx 1 - 2/\kappa \Rightarrow T_\epsilon \approx \frac{\kappa}{2}\log(1/\epsilon)$.

### Ridge Regression에서의 조건수

Ridge regression: $\min_\theta \|\mathcal{X}\theta - \mathcal{y}\|^2 + \lambda \|\theta\|^2$

손실함수: $f(\theta) = \|X\theta - y\|^2/n + \lambda \|\theta\|^2$

Hessian: $\nabla^2 f = (2/n) X^\top X + 2\lambda I$

Eigenvalue: $(2/n) \sigma_i^2 + 2\lambda$ (where $\sigma_i$ is singular value of $X$)

따라서:

- $\mu = 2\lambda$ (최소 eigenvalue)
- $L = (2/n) \|X\|_2^2 + 2\lambda \approx (2/n) \sigma_{\max}^2 + 2\lambda$

Condition number:

$$\kappa \approx \frac{\sigma_{\max}^2 / n + 2\lambda}{2\lambda}$$

$\lambda$ 증가 → $\kappa$ 감소 → 수렴 빨라짐. (Regularization의 side effect!)

---

## 💻 실험 재현

### 실험 1 — 선형 수렴 비교 (Convex vs Strongly Convex)

```python
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# Strongly convex: f(x) = 0.5*x^T*Q*x, Q = diag(mu, ..., L)
d = 100
mu = 0.1
L = 10
kappa = L / mu

# 두 함수 생성
Q_convex = np.diag(np.linspace(0.1, L, d))  # [0.1, L] — only smooth, not strongly convex
Q_strongly = np.diag(np.full(d, L))  # 모든 eigenvalue = L — 실제로는 mu*I + (L-mu) 부분도 있음
# 정확한 strongly convex:
Q_strongly = np.diag(np.concatenate([np.full(d//2, mu), np.linspace(mu, L, d - d//2)]))

def gd_run(x0, Q, eta, T):
    x = x0.copy()
    losses = [0.5 * x @ Q @ x]
    for t in range(T):
        x = x - eta * (Q @ x)
        losses.append(0.5 * x @ Q @ x)
    return losses

# 초기값
x0 = np.ones(d)
eta = 1 / L
T = 300

losses_smooth = gd_run(x0, Q_convex, eta, T)
losses_strongly = gd_run(x0, Q_strongly, eta, T)

# 플롯
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Linear scale
ax1.plot(losses_smooth, 'b-', label='Smooth (only)', linewidth=2)
ax1.plot(losses_strongly, 'r-', label=f'Strongly convex (κ={kappa:.1f})', linewidth=2)
ax1.set_xlabel('Iteration')
ax1.set_ylabel('$f(x_t)$')
ax1.set_title('Convergence: Smooth vs Strongly Convex')
ax1.legend()
ax1.grid()

# Log scale
ax2.semilogy(losses_smooth, 'b-', label='Smooth (O(1/T))', linewidth=2)
ax2.semilogy(losses_strongly, 'r-', label=f'Strongly convex (exponential)', linewidth=2)

# 이론적 선형 수렴
t_theory = np.arange(T+1)
rate = 1 - mu/L
theory_linear = losses_strongly[0] * (rate ** t_theory)
ax2.semilogy(t_theory, theory_linear, 'r--', alpha=0.5, label='Theory: $(1-\mu/L)^T$')

ax2.set_xlabel('Iteration')
ax2.set_ylabel('$f(x_t)$ (log)')
ax2.set_title('Convergence Rate Comparison (Log Scale)')
ax2.legend()
ax2.grid()

plt.tight_layout()
plt.show()

print(f"Smooth: loss after 300 steps = {losses_smooth[-1]:.2e}")
print(f"Strongly convex: loss after 300 steps = {losses_strongly[-1]:.2e}")
```

**관찰**: Strongly convex는 exponential decay, smooth는 algebraic decay.

### 실험 2 — Condition Number의 영향

```python
# 다양한 condition number에서 수렴 비교
kappas = [1, 10, 100, 1000]
colors = ['blue', 'orange', 'green', 'red']

fig, ax = plt.subplots(figsize=(10, 6))

for kappa, color in zip(kappas, colors):
    mu = 1
    L = kappa
    
    # Q = diag(mu, ..., L)로 interpolate
    eigs = np.linspace(mu, L, d)
    Q = np.diag(eigs)
    
    eta = 1/L
    losses = gd_run(x0, Q, eta, 500)
    
    ax.semilogy(losses, label=f'κ={kappa}', color=color, linewidth=2)

ax.set_xlabel('Iteration')
ax.set_ylabel('$f(x_t)$')
ax.set_title('Effect of Condition Number on Convergence')
ax.legend()
ax.grid()
plt.show()

# 수렴에 필요한 iteration 수
print("\n=== Iterations to reach ε=1e-6 ===")
for kappa in kappas:
    mu = 1
    L = kappa
    rate = (L - mu) / (L + mu)  # optimal step size의 rate
    T_needed = np.ceil(np.log(1e-6) / np.log(rate))
    T_approx = kappa / 2 * np.log(1e-6)
    print(f"κ={kappa:4d}: T ≈ {T_needed:6.0f} (approx: κ log(1/ε) = {T_approx:7.0f})")
```

**결과**: $T \approx \kappa \log(1/\epsilon)$ 확인. $\kappa$ 10배 증가 → $T$ 10배 증가.

### 실험 3 — Ridge Regression에서의 조건수

```python
from scipy import stats

# 데이터 생성
n_samples, n_features = 500, 100
X = np.random.randn(n_samples, n_features)
y = np.random.randn(n_samples)

# 정규화
X_norm = X / np.sqrt(np.sum(X**2, axis=0, keepdims=True))
Xtx = X_norm.T @ X_norm / n_samples

# 다양한 regularization strength
lambdas = [1e-4, 1e-3, 1e-2, 0.1, 1]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Condition number vs lambda
kappas_ridge = []
for lam in lambdas:
    # Hessian eigenvalues
    eigs_hessian = 2/n_samples * np.linalg.eigvalsh(X_norm.T @ X_norm) + 2*lam
    mu_ridge = np.min(eigs_hessian)
    L_ridge = np.max(eigs_hessian)
    kappas_ridge.append(L_ridge / mu_ridge)

axes[0].loglog(lambdas, kappas_ridge, 'bo-', markersize=8, linewidth=2)
axes[0].set_xlabel('Regularization λ')
axes[0].set_ylabel('Condition number κ')
axes[0].set_title('Ridge Regression: κ vs λ')
axes[0].grid()

# Convergence with varying lambda
for i, lam in enumerate([lambdas[0], lambdas[2], lambdas[-1]]):
    # Ridge 손실
    def f_ridge(w):
        return np.linalg.norm(X_norm @ w - y)**2 / (2*n_samples) + lam * np.linalg.norm(w)**2
    
    # GD 실행
    w = np.zeros(n_features)
    eigs = np.linalg.eigvalsh(2/n_samples * X_norm.T @ X_norm + 2*lam * np.eye(n_features))
    L_ridge = np.max(eigs)
    eta = 1/L_ridge
    
    losses_ridge = [f_ridge(w)]
    for t in range(200):
        grad = 2/n_samples * X_norm.T @ (X_norm @ w - y) + 2*lam*w
        w = w - eta * grad
        losses_ridge.append(f_ridge(w))
    
    axes[1].semilogy(losses_ridge, label=f'λ={lam:.0e} (κ={kappas_ridge[i]:.1f})', linewidth=2)

axes[1].set_xlabel('Iteration')
axes[1].set_ylabel('$f(w)$')
axes[1].set_title('Ridge Regression: GD Convergence')
axes[1].legend()
axes[1].grid()

plt.tight_layout()
plt.show()
```

**관찰**: Regularization 증가 → $\kappa$ 감소 → 수렴 가속. 하지만 bias-variance tradeoff 고려 필요.

---

## 🔗 이론과 실전의 간극

### Local Strong Convexity in Non-Convex Problems

신경망은 globally non-convex이지만, **최적점 근처에서는 locally strongly convex**일 수 있습니다.

- Hessian 최소 eigenvalue가 양수 → locally strongly convex
- 만약 전체 trajectory가 이 영역 안 → exponential convergence
- 현실: saddle, plateau 등으로 인해 이 가정 위배

이것이 **edge-of-stability (Ch7)**의 동기 — "이차 곡률의 temporal dynamics"를 이해.

### Condition Number in Practice

실전 신경망에서:

- Data augmentation, BatchNorm → 함수 landscape 변형, effective $\kappa$ 변화
- Momentum (Ch3), adaptive methods (Ch4) → condition number 영향 완화
- Preconditioning (K-FAC, natural gradient Ch7) → $\kappa$를 개선하는 변수 변환

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| $\mu$-strongly convex | 신경망은 non-convex; local strong convexity만 가능 |
| 정확한 $\mu, L$ | 미리 모를 수 없음; adaptive methods로 우회 |
| 고정 step size $\eta = 1/L$ | Adaptive learning rate scheduling 더 효율적 |
| Unconstrained | Projected GD 필요한 경우 있음 (Ch5-05) |

---

## 📌 핵심 정리

$$\boxed{\|x_T - x^*\|^2 \leq (1 - \mu/L)^T \|x_0 - x^*\|^2, \quad \text{rate} = \rho = \frac{\kappa-1}{\kappa+1}}$$

| 개념 | 역할 |
|------|------|
| **Strong convexity** | Hessian 최소 eigenvalue $\mu > 0$ |
| **Linear rate** | Exponential decay with rate $(1-\mu/L)$ |
| **Condition number** | $\kappa = L/\mu$ — 수렴 속도 제어 |
| **$T_\epsilon$** | $\approx \kappa \log(1/\epsilon)$ — iteration 수 |
| **PL condition** | $\frac{1}{2}\|\nabla f\|^2 \geq \mu(f-f^*)$ 약화 버전 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): $\kappa = 100$일 때, $\epsilon = 10^{-6}$ precision에 도달하려면 대략 몇 iteration? ($T \approx \kappa \log(1/\epsilon)$)

<details>
<summary>힌트 및 해설</summary>

$T \approx 100 \cdot \log(10^6) = 100 \cdot 14 = 1400$ iterations.

$\kappa = 10$이면 $T \approx 140$. 즉 condition number 10배 증가 → iteration 10배 증가.

이것이 momentum/preconditioning의 동기 — condition number를 "적응적으로" 개선하려는 시도.

</details>

**문제 2** (심화): Ridge regression $\min_w \|Xw - y\|^2 + \lambda\|w\|^2$에서, $\lambda$를 증가시키면 조건수가 감소하는 이유를 eigenvalue로 설명하라.

<details>
<summary>힌트 및 해설</summary>

Ridge의 Hessian eigenvalues: $2\sigma_i^2/n + 2\lambda$ (where $\sigma_i$ are singular values of $X$).

- $\lambda \to 0$: $\sigma_{\min}^2 \approx 0$, $\sigma_{\max}^2$는 고정 → $\kappa \to \infty$ (ill-conditioned)
- $\lambda$ 커짐: 모든 eigenvalue에 $2\lambda$ 추가 → 최소값 상향, 최대값 상대적 하향 → $\kappa$ 감소

따라서 "작은 regularization이 conditioning을 개선"하는 수학적 이유. 하지만 bias는 증가 (bias-variance tradeoff).

</details>

**문제 3** (이론-실전): Non-convex 신경망에서 "local strong convexity"를 어떻게 측정할 수 있는가? Hessian 최소 eigenvalue의 sign이 왜 중요한가?

<details>
<summary>힌트 및 해설</summary>

**측정 방법**:
1. Hessian power iteration — 최소 eigenvalue $\lambda_{\min}(H)$ 계산
2. Loss landscape visualization (Li et al. 2018) — mode connectivity
3. Stochastic trace estimation — unbiased estimate of $\text{tr}(H)$

**최소 eigenvalue의 의미**:
- $\lambda_{\min} > 0$ — locally strongly convex, saddle 아님, exponential convergence 가능
- $\lambda_{\min} = 0$ — flat direction 존재, plateau
- $\lambda_{\min} < 0$ — saddle point, negative curvature (escape 가능)

이것이 "saddle 회피 메커니즘" (Ch5) — large random perturbation으로 negative curvature 방향 찾기.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ 02. Convex Smooth Case](./02-convex-smooth.md) | [📚 README로 돌아가기](../README.md) | [04. Non-Convex Smooth Case ▶](./04-non-convex-smooth.md) |

</div>
