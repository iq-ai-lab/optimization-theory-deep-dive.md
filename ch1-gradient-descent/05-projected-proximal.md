# 05. Projected와 Proximal Gradient

## 🎯 핵심 질문

- 제약 최적화 $\min_{x \in C} f(x)$에서 projected GD $x_{t+1} = \Pi_C(x_t - \eta \nabla f(x_t))$는 왜 작동하는가?
- Proximal operator $\text{prox}_g(x) := \arg\min_z \{g(z) + \frac{1}{2}\|z-x\|^2\}$의 정의와 의미는?
- Proximal Gradient $x_{t+1} = \text{prox}_{\eta g}(x_t - \eta \nabla f)$가 $\ell_1$ 정규화(Lasso)를 어떻게 최적화하는가?
- ISTA (Iterative Soft Thresholding Algorithm)와 FISTA의 $O(1/T)$ vs $O(1/T^2)$ 가속은 어떻게 달성되는가?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

Projected와 proximal gradient는:

1. **제약된 최적화** — 신경망 weight에 L-infinity 제약, projection layer (Layer norm, Group norm) 등에서 발생
2. **정규화 항 처리** — L1/L2 regularization을 **명시적으로** 최적화 (implicit regularization과 구분)
3. **Sparse 학습** — Lasso, sparse coding에서 정확한 solution 가능
4. **모듈화** — $f$ (smooth)와 $g$ (possibly non-smooth)를 분리 → 유연한 알고리즘 설계

이 문서는 Ch1의 마지막으로, **smooth + non-smooth의 합**을 다루며, 이후 Ch2의 SGD, Ch4의 adaptive methods로 확장됩니다.

---

## 📐 수학적 선행 조건

- [Ch1-02 Convex Smooth Case](./02-convex-smooth.md): Descent Lemma, $L$-smoothness
- [Ch1-03 Strongly Convex Case](./03-strongly-convex.md): Linear rate, condition number
- [Convex Optimization Deep Dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive): Projection, proximal operator, subdifferential
- 최적화: Lagrange duality, constraint qualifications

---

## 📖 직관적 이해

### Projection Operator

제약 집합 $C$에 대한 projection:

$$\Pi_C(x) := \arg\min_{z \in C} \|z - x\|^2$$

기하학적: $x$에서 $C$에 가장 가까운 점 (euclidean distance).

**예시**:
- $C = \mathbb{R}_+^d$ (non-negative orthant) → element-wise max with 0
- $C = \{x : \|x\| \leq 1\}$ (unit ball) → normalize if $\|x\| > 1$
- $C = \{x : A x = b\}$ (linear subspace) → closed-form 투영

### Projected Gradient Descent

$$x_{t+1} = \Pi_C(x_t - \eta \nabla f(x_t))$$

해석: unconstrained GD step 후 제약 위반 부분을 다시 projection.

**수렴 성질**: $f$가 convex, smooth이고 $C$가 convex이면, $\eta \leq 1/L$일 때 $O(1/T)$ 수렴 보장 (convex unconstrained와 동일).

### Proximal Operator

Non-smooth 함수 $g$ (예: $g(x) = \|x\|_1$)를 처리하기 위해:

$$\text{prox}_\lambda g(x) := \arg\min_z \left\{g(z) + \frac{1}{2\lambda}\|z - x\|^2\right\}$$

**의미**: $x$에 대한 "regularized minimization". 
- $g = \mathbb{1}_C$ (indicator function, $= 0$ if $x \in C$, else $\infty$) → $\text{prox}_\lambda g = \Pi_C(x)$ (projection의 일반화)
- $g(x) = \|x\|_1$ → **soft thresholding** $\text{prox}_\lambda g(x_i) = \text{sign}(x_i) \max(|x_i| - \lambda, 0)$

### Proximal Gradient Method (Forward-Backward Splitting)

$$\min_x [f(x) + g(x)]$$

where $f$ smooth, $g$ possibly non-smooth.

**업데이트**:
$$x_{t+1} = \text{prox}_{\eta g}(x_t - \eta \nabla f(x_t))$$

**분해**: "Forward" step ($x_t - \eta \nabla f$) then "backward" step (proximal).

### ISTA와 FISTA

**ISTA (Iterative Soft Thresholding Algorithm)**:

Lasso: $\min_\beta \frac{1}{2}\|X\beta - y\|^2 + \lambda\|\beta\|_1$

$$\beta_{t+1} = \text{prox}_{\eta\lambda}(\beta_t - \eta X^\top(X\beta_t - y))$$

수렴: $O(1/T)$ (smooth convex 일반 rate)

**FISTA (Fast ISTA, Nesterov 1983 acceleration)**:

$$z_t = \beta_t + \frac{t-1}{t+2}(\beta_t - \beta_{t-1})$$
$$\beta_{t+1} = \text{prox}_{\eta\lambda}(z_t - \eta X^\top(Xz_t - y))$$

수렴: $O(1/T^2)$ — Nesterov acceleration (Ch3) proximal 버전.

---

## ✏️ 엄밀한 정의·정리

### 정의 5.1 — 제약 최적화 문제

$$\min_{x \in C} f(x)$$

where $C \subseteq \mathbb{R}^d$ convex, $f: \mathbb{R}^d \to \mathbb{R}$ convex smooth.

### 정의 5.2 — Projection Operator

$$\Pi_C(x) := \arg\min_{z \in C} \|z - x\|^2$$

Convex set에 대해서는 unique.

### 정리 5.3 — Projected GD의 $O(1/T)$ 수렴

$f$ convex, $L$-smooth, $C$ convex이고 $\eta = 1/L$이면:

$$f(x_T) - f^* \leq \frac{\|x_0 - \Pi_C(x^*)\|^2}{2T}$$

**증명**: Descent Lemma를 projection으로 확장:

$$f(\Pi_C(y)) \leq f(y) + \nabla f(y)^\top(\Pi_C(y) - y) + \frac{L}{2}\|\Pi_C(y) - y\|^2$$

Optimality of projection: $\|\Pi_C(y) - y\|^2 = -2\nabla f(y)^\top(y - \Pi_C(y)) + \text{higher order}$ → 비슷한 전개.

### 정의 5.4 — Proximal Operator

함수 $g: \mathbb{R}^d \to \mathbb{R} \cup \{\infty\}$에 대해:

$$\text{prox}_\lambda g(x) := \arg\min_z \left\{g(z) + \frac{1}{2\lambda}\|z-x\|^2\right\}$$

### 정의 5.5 — Proximal Gradient

$f$ convex smooth, $g$ convex (possibly non-smooth)일 때:

$$x_{t+1} = \text{prox}_{\eta g}(x_t - \eta \nabla f(x_t))$$

### 정리 5.6 — Proximal Gradient의 O(1/T) 수렴

$f$ convex, $L$-smooth, $g$ convex이고 $\eta = 1/L$이면:

$$f(x_T) + g(x_T) - (f^* + g^*) \leq \frac{\|x_0 - x^*\|^2}{2T}$$

**증명 아이디어**: Fixed point characterization과 descent analysis.

- $x^* = \text{prox}_{\eta g}(x^* - \eta \nabla f(x^*))$ (optimality)
- $x_{t+1} = \text{prox}_{\eta g}(x_t - \eta \nabla f(x_t))$
- 거리: $\|x_{t+1} - x^*\|^2 \leq (1 - 2\eta\mu + L^2\eta^2)\|x_t - x^*\|^2 + \ldots$

(자세한 증명은 생략, Moreau envelope 또는 gradient tracking 기법 사용)

### 정리 5.7 — Soft Thresholding (L1 Proximal)

$g(x) = \|x\|_1$이면:

$$\text{prox}_\lambda g(x) = \begin{cases} x_i - \lambda & \text{if } x_i > \lambda \\ 0 & \text{if } |x_i| \leq \lambda \\ x_i + \lambda & \text{if } x_i < -\lambda \end{cases}$$

또는 compactly: $\text{prox}_\lambda g(x) = \text{sign}(x) \odot \max(|x| - \lambda, 0)$ (element-wise).

### 정리 5.8 — FISTA의 O(1/T²) 수렴

Proximal gradient + Nesterov acceleration:

$$f(x_T) + g(x_T) - (f^* + g^*) \leq \frac{2\|x_0 - x^*\|^2}{(T+1)^2}$$

(증명은 Ch3의 Nesterov 분석과 유사)

---

## 🔬 수학적 유도

### Soft Thresholding의 유도

$g(x) = |x|$인 1D case:

$$\text{prox}_\lambda g(x) = \arg\min_z \left\{|z| + \frac{1}{2\lambda}(z-x)^2\right\}$$

**Case 1**: $x > 0$. 최소화:
$$\frac{\partial}{\partial z}\left[z + \frac{1}{2\lambda}(z-x)^2\right] = 1 + \frac{1}{\lambda}(z-x) = 0$$
$$z = x - \lambda$$

$z > 0$이려면 $x > \lambda$ (otherwise $z = 0$).

**Case 2**: $x < 0$. 대칭적으로 $z = x + \lambda$ (if $|x| > \lambda$), else 0.

따라서: $z = \text{sign}(x) \max(|x| - \lambda, 0)$.

### Projected GD와 Proximal Gradient의 관계

Indicator function $g(x) = \mathbb{1}_C(x)$ (= 0 if $x \in C$, else $\infty$):

$$\text{prox}_\lambda g(x) = \arg\min_z \left\{\mathbb{1}_C(z) + \frac{1}{2\lambda}\|z-x\|^2\right\} = \Pi_C(x)$$

따라서 **projected GD는 proximal gradient의 특수 경우** (when $g = \mathbb{1}_C$).

### ISTA의 수렴 분석

Lasso: $h(\beta) = \frac{1}{2}\|X\beta - y\|^2 + \lambda\|\beta\|_1$

Smooth part: $f(\beta) = \frac{1}{2}\|X\beta - y\|^2$, $L = \|X\|_2^2/n$

Non-smooth: $g(\beta) = \lambda\|\beta\|_1$

ISTA: $\beta_{t+1} = \text{prox}_{\eta\lambda}(\beta_t - \eta \nabla f(\beta_t))$

Descent lemma 응용:

$$h(\beta_{t+1}) \leq f(\beta_{t+1}) + g(\beta_{t+1}) \leq [f(\beta_t) + \nabla f(\beta_t)^\top(\beta_{t+1} - \beta_t) + \frac{L}{2}\|\beta_{t+1} - \beta_t\|^2] + g(\beta_{t+1})$$

Optimality of $\beta_{t+1}$ under proximal:

$$0 \in \partial g(\beta_{t+1}) + \frac{1}{\eta}(\beta_{t+1} - (\beta_t - \eta \nabla f(\beta_t)))$$

telescoping을 통해:

$$h(\beta_T) - h^* \leq \frac{\|\beta_0 - \beta^*\|^2}{2\eta T}$$

---

## 💻 실험 재현

### 실험 1 — Projected GD: L2-constrained Ridge Regression

```python
import numpy as np
import matplotlib.pyplot as plt

# Ridge with L2-constraint: min_w 0.5*||Xw-y||^2 s.t. ||w|| <= R
np.random.seed(42)
n, d = 100, 20
X = np.random.randn(n, d)
w_true = np.random.randn(d) * 0.5
y = X @ w_true + 0.1*np.random.randn(n)

R = 1.0  # constraint radius
L = np.linalg.norm(X)**2 / n  # smoothness
eta = 1/L

def f(w):
    return 0.5 * np.linalg.norm(X @ w - y)**2

def grad_f(w):
    return X.T @ (X @ w - y) / n

def project_ball(w, radius):
    norm_w = np.linalg.norm(w)
    if norm_w > radius:
        return w * radius / norm_w
    return w

# Projected GD
w = np.zeros(d)
losses = [f(w)]
w_norms = [np.linalg.norm(w)]

for t in range(500):
    w = project_ball(w - eta * grad_f(w), R)
    losses.append(f(w))
    w_norms.append(np.linalg.norm(w))

# 비교: unconstrained GD
w_uncons = np.zeros(d)
losses_uncons = [f(w_uncons)]
for t in range(500):
    w_uncons = w_uncons - eta * grad_f(w_uncons)
    losses_uncons.append(f(w_uncons))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Loss
axes[0].semilogy(losses, 'b-', label='Projected GD', linewidth=2)
axes[0].semilogy(losses_uncons, 'r--', label='Unconstrained GD', linewidth=2, alpha=0.7)
axes[0].set_xlabel('Iteration')
axes[0].set_ylabel('$f(w)$')
axes[0].set_title('Loss Convergence')
axes[0].legend()
axes[0].grid()

# Weight norm
axes[1].plot(w_norms, 'b-', linewidth=2)
axes[1].axhline(y=R, color='r', linestyle='--', label=f'Constraint: ||w||<={R}')
axes[1].set_xlabel('Iteration')
axes[1].set_ylabel('$||w||$')
axes[1].set_title('Weight Norm')
axes[1].legend()
axes[1].grid()

# 최종 solution 비교
axes[2].scatter(w_true, label='True weights', alpha=0.5)
axes[2].scatter(w, label='Projected GD', alpha=0.7)
axes[2].scatter(w_uncons, label='Unconstrained', alpha=0.5)
axes[2].set_xlabel('Dimension')
axes[2].set_ylabel('Weight value')
axes[2].set_title('Final Weights')
axes[2].legend()
axes[2].grid()

plt.tight_layout()
plt.show()

print(f"||w|| after projection = {w_norms[-1]:.4f}")
print(f"||w|| unconstrained = {np.linalg.norm(w_uncons):.4f}")
print(f"Final loss (proj) = {losses[-1]:.6f}")
print(f"Final loss (uncons) = {losses_uncons[-1]:.6f}")
```

**관찰**: 제약이 binding되면 (||w|| 도달) unconstrained와 다른 path.

### 실험 2 — ISTA & FISTA for Lasso

```python
# Lasso: min_beta 0.5*||X*beta - y||^2 + lambda*||beta||_1
lambda_reg = 0.1
T = 300

def soft_threshold(x, lam):
    return np.sign(x) * np.maximum(np.abs(x) - lam, 0)

def f_lasso(beta):
    return 0.5 * np.linalg.norm(X @ beta - y)**2 + lambda_reg * np.linalg.norm(beta, 1)

# ISTA
beta_ista = np.zeros(d)
losses_ista = [f_lasso(beta_ista)]

for t in range(T):
    grad = X.T @ (X @ beta_ista - y) / n
    beta_ista = soft_threshold(beta_ista - eta * grad, eta * lambda_reg)
    losses_ista.append(f_lasso(beta_ista))

# FISTA
beta_fista = np.zeros(d)
z_fista = beta_fista.copy()
losses_fista = [f_lasso(beta_fista)]

for t in range(T):
    # Momentum coefficient
    momentum = (t - 1) / (t + 2)
    z_fista = beta_fista + momentum * (beta_fista - (beta_fista if t == 0 else beta_fista_old))
    beta_fista_old = beta_fista.copy()
    
    grad = X.T @ (X @ z_fista - y) / n
    beta_fista = soft_threshold(z_fista - eta * grad, eta * lambda_reg)
    losses_fista.append(f_lasso(beta_fista))

# 플롯
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.semilogy(losses_ista, 'b-', label='ISTA', linewidth=2)
ax1.semilogy(losses_fista, 'r-', label='FISTA', linewidth=2)
ax1.set_xlabel('Iteration')
ax1.set_ylabel('$f(\\beta)$')
ax1.set_title('Lasso Convergence: ISTA vs FISTA')
ax1.legend()
ax1.grid()

# 수렴 속도 비교
t_array = np.arange(1, len(losses_ista))
ax2.loglog(t_array, np.array(losses_ista[1:]) - losses_ista[-1], 'b-', label='ISTA (O(1/T))', linewidth=2)
ax2.loglog(t_array, np.array(losses_fista[1:]) - losses_fista[-1], 'r-', label='FISTA (O(1/T²))', linewidth=2)

# 이론적 reference
ax2.loglog(t_array, 1.0 / t_array, 'b--', alpha=0.5, label='1/T')
ax2.loglog(t_array, 1.0 / (t_array**2), 'r--', alpha=0.5, label='1/T²')

ax2.set_xlabel('T')
ax2.set_ylabel('Suboptimality (log scale)')
ax2.set_title('Rate Comparison')
ax2.legend()
ax2.grid()

plt.tight_layout()
plt.show()

print(f"ISTA final loss = {losses_ista[-1]:.8f}")
print(f"FISTA final loss = {losses_fista[-1]:.8f}")
print(f"ISTA sparsity = {np.sum(beta_ista == 0)} / {d}")
print(f"FISTA sparsity = {np.sum(beta_fista == 0)} / {d}")
```

**관찰**: FISTA가 더 빠른 $O(1/T^2)$ 수렴. Momentum의 가속 효과.

### 실험 3 — Soft Thresholding의 효과

```python
# 1D soft thresholding 시각화
x_vals = np.linspace(-3, 3, 1000)
lambda_vals = [0.2, 0.5, 1.0]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Proximal function
for lam in lambda_vals:
    y_vals = soft_threshold(x_vals, lam)
    axes[0].plot(x_vals, y_vals, label=f'λ={lam}', linewidth=2)

axes[0].plot(x_vals, x_vals, 'k--', alpha=0.3, label='Identity')
axes[0].set_xlabel('$x$')
axes[0].set_ylabel('$\\text{prox}_{λ}(x)$')
axes[0].set_title('Soft Thresholding Operator')
axes[0].legend()
axes[0].grid()
axes[0].set_xlim(-3, 3)
axes[0].set_ylim(-3, 3)

# L1 regularization effect in Lasso
# Compare different lambda values
lambdas_compare = [0, 0.05, 0.1, 0.2]
colors = plt.cm.viridis(np.linspace(0, 1, len(lambdas_compare)))

for lam, color in zip(lambdas_compare, colors):
    beta = np.zeros(d)
    for t in range(200):
        grad = X.T @ (X @ beta - y) / n
        if lam > 0:
            beta = soft_threshold(beta - eta * grad, eta * lam)
        else:
            beta = beta - eta * grad
    
    sparsity = np.sum(np.abs(beta) < 1e-6)
    loss_val = 0.5 * np.linalg.norm(X @ beta - y)**2
    axes[1].scatter(sparsity, loss_val, s=100, color=color, label=f'λ={lam}', zorder=5)

axes[1].set_xlabel('Sparsity (# zeros)')
axes[1].set_ylabel('Loss value')
axes[1].set_title('Trade-off: Sparsity vs Loss')
axes[1].legend()
axes[1].grid()

plt.tight_layout()
plt.show()
```

**관찰**: $\lambda$ 크면 더 sparse하지만 loss 증가 (bias-variance).

---

## 🔗 이론과 실전의 간극

### Proximal Methods in Deep Learning

**이론**: Proximal gradient는 convex + non-smooth 최적화의 표준 도구.

**신경망**: 
- Non-smooth $g$ 드물게 사용 (smooth approximation 선호)
- Projection도 드물게 명시적으로 사용
- 하지만 **layer normalization**, **weight clipping** 등이 implicit projection
- $\ell_1$ regularization → sparse networks (lottery ticket hypothesis 연결)

### Acceleration과 Variance Reduction

FISTA의 $O(1/T^2)$는 **deterministic** convex에서의 하한. SGD에서는 noise 때문에 이 가속이 약화 (Ch2-05).

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Convexity | 신경망은 non-convex; proximal 개념 일부만 적용 |
| Closed-form proximal | 많은 $g$는 closed-form 없음; numerical solver 필요 |
| Separable $g$ | Block structure 있는 경우만 효율적 |

---

## 📌 핵심 정리

$$\boxed{x_{t+1} = \text{prox}_{\eta g}(x_t - \eta \nabla f(x_t)), \quad O(1/T) \text{ or } O(1/T^2) \text{ with acceleration}}$$

| 개념 | 정의 |
|------|------|
| **Projection** | $\Pi_C(x) = \arg\min_{z \in C} \|z-x\|^2$ |
| **Proximal** | $\text{prox}_\lambda g(x) = \arg\min_z \{g(z) + \frac{1}{2\lambda}\|z-x\|^2\}$ |
| **Proximal Gradient** | Forward step ($\nabla f$) + backward step (prox of $g$) |
| **Soft Thresholding** | $\text{prox}_\lambda \|\cdot\|_1(x) = \text{sign}(x) \max(\|x\|-\lambda, 0)$ |
| **ISTA/FISTA** | Iterative soft thresholding, with/without Nesterov accel |

---

## 🤔 생각해볼 문제

**문제 1** (기초): $g(x) = 0$ (no non-smooth part)인 경우 proximal gradient는 어떻게 되는가? 이전 GD와의 관계를 설명하라.

<details>
<summary>힌트 및 해설</summary>

$g(x) = 0$이면:

$$x_{t+1} = \text{prox}_{\eta \cdot 0}(x_t - \eta \nabla f(x_t)) = \arg\min_z \left\{0 + \frac{1}{2\eta}\|z - (x_t - \eta \nabla f(x_t))\|^2\right\} = x_t - \eta \nabla f(x_t)$$

즉 일반 gradient descent. Proximal gradient의 특수 경우.

</details>

**문제 2** (심화): FISTA의 momentum 계수 $\frac{t-1}{t+2}$의 정확한 값이 중요한가? 다른 값 (예: 상수)이면?

<details>
<summary>힌트 및 해설</summary>

Nesterov의 정확한 분석에서 $\frac{t-1}{t+2}$는 **$O(1/T^2)$ rate를 달성하는 critical한 값**.

다른 상수 momentum (예: 0.9):
- 수렴은 하지만 rate가 degraded
- 약 $O(1/T^{1.5})$ 정도로 떨어질 수 있음

정확한 계수는 **continuous ODE 분석 (Ch3-02의 Su–Boyd–Candes 2014)** 에서 나옴.

</details>

**문제 3** (이론-실전): 신경망에서 L1 regularization (sparse weights)를 원하면, proximal L1이 왜 실전에서 덜 쓰이는가? 대안은?

<details>
<summary>힌트 및 해설</summary>

**이유**:

1. 신경망은 non-convex → proximal의 이론적 보장 불가
2. Mini-batch SGD + L1의 정확한 soft thresholding 어려움 (gradient noise 때문)
3. 연산 비용 — Proximal operator 계산 추가

**대안**:

1. **L1 정규화 항을 단순히 더하기** (implicit soft thresholding, slow)
2. **Magnitude pruning** — training 후 작은 weight 제거
3. **Sparse training** (structured pruning, 이론 연구 중)
4. **Lottery Ticket Hypothesis** — 처음부터 sparse structure 찾기

실전 sparse neural network는 주로 정책 기반 (pruning) 또는 structured sparsity (group L1).

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ 04. Non-Convex Smooth Case](./04-non-convex-smooth.md) | [📚 README로 돌아가기](../README.md) | [Ch2-01. SGD와 Robbins–Monro ▶](../ch2-sgd/01-sgd-robbins-monro.md) |

</div>
