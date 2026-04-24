# 01. Gradient Descent의 정의와 기하학적 직관

## 🎯 핵심 질문

- Gradient descent 업데이트 $x_{t+1} = x_t - \eta \nabla f(x_t)$는 왜 steepest descent 방향인가?
- 방향도함수 $\nabla_u f(x) = \nabla f(x)^\top u$가 $u = -\nabla f(x) / \|\nabla f(x)\|$에서 최소인 이유는?
- 연속시간 극한 gradient flow $\dot x(t) = -\nabla f(x(t))$와 Euler discretization의 관계는?
- Level set과 gradient 벡터의 기하학적 관계를 2D quadratic에서 시각화할 수 있는가?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

Gradient descent는 딥러닝의 기초가 되는 가장 단순한 최적화 알고리즘입니다. 단순하지만 "왜 gradient 방향인가", "왜 그 크기인가"를 정확히 이해하지 못하면, 이후 SGD·Momentum·Adam·Natural Gradient 같은 변형들의 동기와 차이를 구분할 수 없습니다. 이 문서에서는 **방향도함수와 inner product의 최적화** 관점에서 GD의 설계를 엄밀히 유도합니다.

---

## 📐 수학적 선행 조건

- [Calculus & Optimization Deep Dive](https://github.com/iq-ai-lab/calculus-optimization-deep-dive): Gradient, Jacobian, directional derivative, chain rule
- [Convex Optimization Deep Dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive): Convexity, Lipschitz smooth, descent lemma (다음 문서)
- 선형대수: Inner product, norm, orthogonality, eigenvalue

---

## 📖 직관적 이해

### Steepest Descent의 기하학적 의미

함수 $f: \mathbb{R}^d \to \mathbb{R}$에서 현재 위치 $x_t$로부터 작은 step $\eta > 0$을 거리 제약 $\|s\| \leq \eta$ 하에서 이동할 때, $f$를 가장 빠르게 감소시키려면 어느 방향 $s$로 가야 할까요?

이는 다음 최적화 문제로 공식화됩니다:

$$\min_{\|s\| \leq \eta} f(x_t + s)$$

1차 Taylor 근사하면:

$$f(x_t + s) \approx f(x_t) + \nabla f(x_t)^\top s + \frac{1}{2} s^\top H s$$

distance constraint $\|s\| \leq \eta$에서는 1차 항 $\nabla f(x_t)^\top s$가 주요 역할. 이를 최소화하려면:

$$\min_{\|s\| \leq \eta} \nabla f(x_t)^\top s$$

Cauchy–Schwarz 부등식에 의해 $\nabla f^\top s = \|s\| \|\nabla f\| \cos \theta$이고, 이는 $\theta = \pi$ (반대 방향)일 때 최소. 따라서 최적 방향은:

$$s^* = -\eta \frac{\nabla f(x_t)}{\|\nabla f(x_t)\|}$$

이를 적분으로 표현하면 $x_{t+1} = x_t + s^* = x_t - \eta \frac{\nabla f(x_t)}{\|\nabla f(x_t)\|}$인데, 편의상 보통 정규화를 생략하고:

$$x_{t+1} = x_t - \eta \nabla f(x_t)$$

로 쓰며, 여기서 $\eta$가 step size 역할을 합니다.

### Gradient Flow의 연속시간 극한

스텝 크기를 미분하면 연속시간 동역학:

$$\dot x(t) = -\nabla f(x(t))$$

를 얻습니다. 이를 **gradient flow**라 하며, discrete GD는 이것의 Euler 전진 근사입니다:

$$x_{t+1} = x_t - \eta \nabla f(x_t) \approx x(t + \eta)$$

따라서 GD는 gradient flow를 시간 간격 $\eta$로 샘플링한 것으로 해석할 수 있습니다.

### 2D Quadratic에서의 기하학

$f(x) = \frac{1}{2} x^\top Q x$이고 $Q = \text{diag}(\lambda_1, \lambda_2)$, $\lambda_1 > \lambda_2 > 0$인 경우를 보겠습니다.

Gradient: $\nabla f(x) = Qx$

GD 업데이트: $x_{t+1} = (I - \eta Q) x_t$

Level set은 타원 $x_1^2/a^2 + x_2^2/b^2 = c$ 형태이고, gradient $\nabla f = (2\lambda_1 x_1, 2\lambda_2 x_2)$는 항상 level set의 법선 방향입니다. GD는 이 법선을 따라 내려가므로 "지그재그 패턴"을 그립니다. $\eta$가 크면 overshooting, 작으면 느린 수렴.

---

## ✏️ 엄밀한 정의·정리

### 정의 1.1 — Directional Derivative

$f: \mathbb{R}^d \to \mathbb{R}$이고 $u \in \mathbb{R}^d$가 $\|u\| = 1$인 단위 벡터일 때, $x$에서의 방향도함수는:

$$\nabla_u f(x) := \lim_{h \to 0^+} \frac{f(x + hu) - f(x)}{h}$$

$f$가 미분가능하면:

$$\nabla_u f(x) = \nabla f(x)^\top u$$

### 정의 1.2 — Gradient Descent

초기값 $x_0 \in \mathbb{R}^d$, step size (학습률) $\eta > 0$, 반복 횟수 $T$에 대해:

$$x_{t+1} := x_t - \eta \nabla f(x_t), \quad t = 0, 1, \ldots, T-1$$

### 정리 1.3 — Steepest Descent 특성화

$\nabla f(x) \neq 0$일 때, 제약 $\|u\| = 1$ 하에서:

$$\arg\min_{\|u\|=1} \nabla_u f(x) = \arg\min_{\|u\|=1} \nabla f(x)^\top u = -\frac{\nabla f(x)}{\|\nabla f(x)\|}$$

증명: Cauchy–Schwarz에 의해 $\nabla f(x)^\top u \geq -\|\nabla f(x)\| \|u\| = -\|\nabla f(x)\|$. 등호는 $u = -\nabla f(x) / \|\nabla f(x)\|$일 때만 성립. $\square$

### 정의 1.4 — Gradient Flow (연속시간 극한)

$$\dot x(t) = -\nabla f(x(t)), \quad x(0) = x_0$$

### 정리 1.5 — Euler 근사

$x(t)$가 gradient flow의 해이고 $\eta$가 충분히 작으면:

$$x_{t+1} = x_t - \eta \nabla f(x_t)$$

은 Euler 전진 방법(forward Euler)으로서 $x_t \approx x(t \eta)$를 만족합니다. (오차 $O(\eta^2)$)

---

## 🔬 수학적 유도

### Steepest Descent의 유도

현재 위치 $x$에서 작은 perturbation $s$를 가할 때:

$$f(x + s) = f(x) + \nabla f(x)^\top s + O(\|s\|^2)$$

1차 근사 범위에서 $\|s\| \leq \epsilon$인 가장 좋은 $s$는:

$$\min_{\|s\| \leq \epsilon} \nabla f(x)^\top s$$

$\nabla f(x)^\top s = \|\nabla f(x)\| \|s\| \cos \theta$이므로 ($\theta$는 두 벡터 사이 각도), 최소는 $\cos \theta = -1$, 즉 $\theta = \pi$일 때.

따라서 최적 방향은 $-\nabla f(x) / \|\nabla f(x)\|$이고, 크기 $\eta$의 step을 가하면:

$$x_{\text{new}} = x - \eta \frac{\nabla f(x)}{\|\nabla f(x)\|}$$

보통은 정규화를 생략하고 학습률 $\eta$만으로:

$$x_{\text{new}} = x - \eta \nabla f(x)$$

### Gradient Flow 해석

연속시간 ODE $\dot x = -\nabla f(x)$의 Lyapunov 함수:

$$\frac{d}{dt} f(x(t)) = \nabla f(x)^\top \dot x = \nabla f(x)^\top (-\nabla f(x)) = -\|\nabla f(x)\|^2 \leq 0$$

따라서 $f(x(t))$는 단조 감소하며, $\|\nabla f(x(t))\| = 0$ (고정점)에서만 상수.

---

## 💻 실험 재현

### 실험 1 — 2D Quadratic에서의 Gradient Descent 궤적

```python
import numpy as np
import matplotlib.pyplot as plt

# 2D quadratic: f(x) = 0.5 * x^T @ Q @ x
# Q = diag(lambda1, lambda2)
lambda1, lambda2 = 10, 1
Q = np.array([[lambda1, 0], [0, lambda2]])

# GD 실행
def gradient_descent(x0, Q, eta, T):
    trajectory = [x0]
    x = x0.copy()
    for t in range(T):
        grad = Q @ x
        x = x - eta * grad
        trajectory.append(x.copy())
    return np.array(trajectory)

x0 = np.array([1.0, 1.0])
eta = 0.05
T = 100
traj = gradient_descent(x0, Q, eta, T)

# Level set 그리기
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Left: Trajectory
X = np.linspace(-1, 1, 100)
Y = np.linspace(-1, 1, 100)
XX, YY = np.meshgrid(X, Y)
Z = 0.5 * (lambda1 * XX**2 + lambda2 * YY**2)

contour = ax1.contour(X, Y, Z, levels=15, cmap='viridis')
ax1.clabel(contour, inline=True, fontsize=8)
ax1.plot(traj[:, 0], traj[:, 1], 'r.-', label='GD trajectory', markersize=4)
ax1.plot([0], [0], 'g*', markersize=15, label='Optimum')
ax1.set_xlabel('$x_1$')
ax1.set_ylabel('$x_2$')
ax1.legend()
ax1.set_title(f'GD on 2D Quadratic (λ₁={lambda1}, λ₂={lambda2})')

# Right: Function value vs iteration
f_vals = [0.5 * traj[i] @ Q @ traj[i] for i in range(len(traj))]
ax2.semilogy(f_vals, 'b-')
ax2.set_xlabel('Iteration')
ax2.set_ylabel('$f(x_t)$ (log scale)')
ax2.set_title('Convergence curve')
ax2.grid()

plt.tight_layout()
plt.show()
```

**예상 출력**: 타원 level set을 따라 지그재그로 내려오는 궤적. $\lambda_1$이 $\lambda_2$보다 크면 수직 방향에서 더 많이 진동.

### 실험 2 — Step Size의 영향

```python
# 다양한 eta 값에서 수렴 속도 비교
etas = [0.01, 0.05, 0.1, 0.15, 0.2]  # eta_max = 1/lambda1 = 0.1
colors = ['blue', 'orange', 'green', 'red', 'purple']

fig, ax = plt.subplots(figsize=(10, 6))

for eta, color in zip(etas, colors):
    traj = gradient_descent(x0, Q, eta, 200)
    f_vals = [0.5 * traj[i] @ Q @ traj[i] for i in range(len(traj))]
    ax.semilogy(f_vals, label=f'η={eta}', color=color)

ax.axvline(x=1/lambda1, color='gray', linestyle='--', alpha=0.5, label='η_max=1/λ₁')
ax.set_xlabel('Iteration')
ax.set_ylabel('$f(x_t)$')
ax.set_title('GD Convergence for Various Step Sizes')
ax.legend()
ax.grid()
plt.show()
```

**관찰**: $\eta = 0.1 = 1/\lambda_1$ 근처에서 가장 빠른 수렴. $\eta > 0.1$에서는 발산 또는 진동.

### 실험 3 — Gradient Flow vs Discrete GD

```python
from scipy.integrate import odeint

# Gradient flow (연속시간)
def gradient_flow(x, t, Q):
    return -Q @ x

# 초기값
x0 = np.array([1.0, 1.0])
t_cont = np.linspace(0, 5, 1000)
x_cont = odeint(gradient_flow, x0, t_cont, args=(Q,))

# 이산 GD (step size eta)
eta = 0.05
traj_discrete = gradient_descent(x0, Q, eta, int(5 / eta))

fig, ax = plt.subplots(figsize=(10, 6))

# Continuous solution
ax.plot(t_cont, 0.5 * np.sum(x_cont * (Q @ x_cont.T).T, axis=1), 'b-', 
        label='Gradient Flow', linewidth=2)

# Discrete GD
ax.semilogy(np.arange(len(traj_discrete)) * eta, 
            [0.5 * traj_discrete[i] @ Q @ traj_discrete[i] for i in range(len(traj_discrete))],
            'r.-', label=f'GD (η={eta})', markersize=3)

ax.set_xlabel('Time')
ax.set_ylabel('$f(x(t))$')
ax.set_title('Gradient Flow vs Discrete Gradient Descent')
ax.legend()
ax.grid()
plt.show()
```

**관찰**: 작은 $\eta$에서 discrete GD는 continuous gradient flow를 잘 근사합니다.

---

## 🔗 이론과 실전의 간극

### Deep Learning에서의 적용

실제 신경망 훈련에서 gradient descent는 다음과 같이 적용됩니다:

- $f(\theta) = \frac{1}{n} \sum_{i=1}^n \ell(y_i, h_\theta(x_i))$ (경험적 손실)
- $\theta_{t+1} = \theta_t - \eta \nabla f(\theta_t)$ (또는 미니배치에서 $\nabla \hat f(\theta_t)$)

하지만 실전에서는:

1. **정확한 gradient 불가능** — 미니배치 사용, SGD로 넘어감 (Ch2)
2. **Non-convex 함수** — 일반화 불가능한 경우 다수, saddle point 문제 (Ch5)
3. **Adaptive step size 필수** — 모든 파라미터에 같은 $\eta$ 부적절, Adam·RMSprop 등 (Ch4)

이 문서는 **가장 단순한 경우(smooth convex)**만 다루지만, 이후 챕터들의 기초가 됩니다.

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| $f$는 미분가능 | 신경망의 ReLU·step function은 모든 점에서 미분 불가 |
| 정확한 gradient 계산 | 실전에서는 미니배치만 사용 가능 |
| Unconstrained 최적화 | 많은 응용은 제약 있음 (Ch5-05 proximal gradient) |
| 고정된 step size $\eta$ | Adaptive learning rate가 훨씬 좋음 (Ch4) |
| Convex 함수 | 신경망은 high-order non-convex, local minimum도 많음 |

---

## 📌 핵심 정리

$$\boxed{x_{t+1} = x_t - \eta \nabla f(x_t) \text{ — steepest descent, } \nabla_u f = \nabla f^\top u \text{ 최소화}}$$

| 개념 | 정의 |
|------|------|
| **Steepest descent** | $\|u\|=1$ 제약 하에서 $\nabla f^\top u$ 최소 방향 $= -\nabla f / \|\nabla f\|$ |
| **Gradient descent** | 이를 step size $\eta$로 적분, $x_{t+1} = x_t - \eta \nabla f(x_t)$ |
| **Gradient flow** | 연속시간 극한 $\dot x(t) = -\nabla f(x(t))$ |
| **Euler approximation** | GD는 gradient flow의 forward Euler discretization |
| **Level set & gradient** | Gradient는 level set의 법선, GD는 내부로 수직 이동 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): $f(x) = \frac{1}{2}(x_1^2 + 100x_2^2)$에서 $x_0 = (1, 1)$, $\eta = 0.01$일 때, 처음 2 step을 손으로 계산하라.

<details>
<summary>힌트 및 해설</summary>

$\nabla f = (x_1, 100 x_2)$

Step 0: $x_0 = (1, 1)$, $\nabla f(x_0) = (1, 100)$
$$x_1 = (1, 1) - 0.01 \cdot (1, 100) = (0.99, -0.99)$$

Step 1: $\nabla f(x_1) = (0.99, -99)$
$$x_2 = (0.99, -0.99) - 0.01 \cdot (0.99, -99) = (0.9801, 0)$$

큰 Hessian eigenvalue (100)로 인해 $x_2$ 방향에서 과도한 진동 — 이것이 "ill-conditioned" 문제의 전형.

</details>

**문제 2** (심화): Gradient flow $\dot x = -\nabla f(x)$에서 $f(x) = \frac{1}{2}\|x\|^2$이면 해를 명시적으로 구하라. (Hint: $\dot x = -x$)

<details>
<summary>힌트 및 해설</summary>

$\dot x = -x$는 1차 선형 ODE. 해: $x(t) = x_0 e^{-t}$.

따라서 gradient flow는 지수적으로 원점으로 수렴. Discrete GD $x_{t+1} = (1-\eta)x_t$과 비교하면, $e^{-\eta} \approx 1 - \eta$ (1차 근사).

</details>

**문제 3** (이론-실전): 신경망에서 "gradient"를 정의하는 방식과 이 문서의 수학적 gradient의 차이점을 설명하라. Backpropagation은 어떤 의미에서 이 gradient를 계산하는가?

<details>
<summary>힌트 및 해설</summary>

이 문서: $\nabla f(x) = (\partial f/\partial x_1, \ldots, \partial f/\partial x_d)$ — 정확한 미분.

신경망: Chain rule (backprop)를 통해 $\nabla_\theta L(\theta) = \partial L / \partial \theta_1, \ldots$를 **역방향으로 자동 계산**.

의미는 동일하지만, **computation이 다름**. Backprop은 computational graph의 역을 따라 가므로 $O(d \cdot \text{network size})$이 아니라 선형. 이것이 딥러닝 가능하게 한 핵심 기술.

</details>

---

<div align="center">

| | | |
|---|---|---|
| | [📚 README로 돌아가기](../README.md) | [02. Convex Smooth Case ▶](./02-convex-smooth.md) |

</div>
