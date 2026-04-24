# 04. Non-convex SGD와 Saddle Points

## 🎯 핵심 질문

- Non-convex 최적화에서 SGD는 "최적해"가 아니라 "임계점"으로만 수렴할 수 있다는 의미는?
- Ghadimi–Lan 2013의 $O(\sigma/\sqrt T + L/T)$ bound는 무엇인가?
- Saddle point를 탈출하는 SGD의 mechanism은?
- Jin et al. 2017의 perturbed SGD가 $(\epsilon, \sqrt{\epsilon})$-SOSP를 달성하는 이유는?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

신경망은 **non-convex**이고, 따라서 convex 이론의 "최적해 수렴" 보장이 불가능하다. 대신:

1. **1차 임계점** (gradient zero)으로만 수렴 → 극소값뿐만 아니라 saddle points도 포함
2. **Saddle points의 위험**: Loss landscape에 무한히 많으며 escape 시간이 매우 길 수 있음
3. **2차 정보**: Hessian의 고유값 구조로 saddle point 탈출 가능 여부 판단 (Strict Saddle Condition)

최근 대규모 신경망은 saddle point가 실제로 문제가 아니라는 증거도 있지만, 이론적으로는 "왜"를 이해해야 한다.

---

## 📐 수학적 선행 조건

- [Ch2-02, 03: Convex/Strongly Convex SGD](./02-convex-sgd-sqrtT.md): Descent lemmas, variance control
- [Probability Theory Deep Dive](https://github.com/iq-ai-lab/probability-theory-deep-dive): Concentration, Doob inequality
- Linear algebra: Eigenvalues, symmetric matrix properties
- Optimization: Critical points, Hessian

---

## 📖 직观적 이해

### Convex vs Non-convex

**Convex**:
- 모든 임계점이 최적점
- Gradient zero → 완료

**Non-convex**:
- 임계점 중 극소값(local minima), 극대값(local maxima), saddle points 혼재
- Gradient zero ≠ 완료 가능

### Saddle Points의 기하학

2D 함수 $f(x, y) = x^2 - y^2$를 생각해 보자:

$$\nabla f = (2x, -2y) = 0 \implies (0, 0)$$

$\nabla^2 f = \begin{pmatrix} 2 & 0 \\ 0 & -2 \end{pmatrix}$ — 양의 고유값과 음의 고유값 동시 존재.

원점은 $x$ 방향으로는 극소, $y$ 방향으로는 극대 → **saddle point**.

### Strict Saddle Condition (대탈출 조건)

Hessian $\nabla^2 f(x)$의 모든 고유값이 $> \beta > 0$ (또는 $< -\beta < 0$)이면:

임계점 근처의 "음의 고유벡터" 방향으로 충분히 움직이면 escape 가능. **정확히 zero인 고유값이 없어야 함**.

대규모 신경망은 saddle points의 eigenvalue가 대개 유의미하게 크거나 작으므로, random noise(SGD)로도 자연스럽게 escape.

---

## ✏️ 엄밀한 정의·정리

### 정의 4.1 — 임계점과 그 종류

점 $x^*$가 $f$의 **임계점** $\iff$ $\nabla f(x^*) = 0$.

$\nabla^2 f(x^*)$의 고유값으로 분류:
- **모두 $> 0$**: 극소값 (local minimum)
- **모두 $< 0$**: 극대값 (local maximum)
- **혼재**: Saddle point

### 정의 4.2 — $(\epsilon, \delta)$-stationary point

$\|\nabla f(x)\| \leq \epsilon$이고 최소 고유값 $\lambda_{\min}(\nabla^2 f(x)) \geq -\sqrt{\epsilon}$이면, $x$는 $(\epsilon, \sqrt{\epsilon})$-**second-order stationary point (SOSP)**.

직관: Gradient small (1차 조건), 음의 곡률도 small (2차 조건).

### 정리 4.3 — Ghadimi–Lan 2013 (Non-convex SGD)

$f : \mathbb{R}^d \to \mathbb{R}$ smooth (not necessarily convex), bounded variance $\sigma^2$일 때:

$$\min_{t \in [T]} \mathbb{E}[\|\nabla f(x_t)\|^2] = O\left(\frac{\sigma}{\sqrt{T}} + \frac{L}{T}\right)$$

**의미**: Iteration $T$ 후 **어떤** iterate는 1차 임계점에 $O(1/\sqrt{T})$ 정도로 가까움.

### 정리 4.4 — Perturbed SGD (Jin et al. 2017)

**Exploration phase**: Gradient norm이 크면 $\eta_t = \eta_{\text{large}}$ 사용 (빠른 진전)

**Exploitation phase**: Gradient norm이 작으면 perturbation $\xi_t$ 추가:

$$x_{t+1} = x_t - \eta_t g_t + \xi_t, \quad \xi_t \sim \text{Unif}(B_r)$$

이 알고리즘은 $(\epsilon, \sqrt{\epsilon})$-SOSP를 **polynomial time**에 찾음.

---

## 🔬 수학적 유도 / 증명

### Lemma 4.5 — Descent for Smooth Non-convex Function

$f$ being $L$-smooth:

$$f(x - \eta g) \leq f(x) - \eta \langle \nabla f(x), g \rangle + \frac{\eta^2 L}{2}\|g\|^2$$

이는 convex/non-convex 모두에 성립.

### Lemma 4.6 — Gradient Norm의 Expected Decrease

$g_t = \nabla f(x_t) + \xi_t$, $\eta = 1/(2L)$:

$$\mathbb{E}[f(x_{t+1})] \leq \mathbb{E}[f(x_t)] - \frac{1}{4L}\mathbb{E}[\|\nabla f(x_t)\|^2] + O(\sigma^2/L^2)$$

**증명**: Descent lemma + unbiased noise.

### 정리 4.3의 증명 스케치

Total iterations $T$를 두 부분으로 나눔:
- Phase 1: "Large gradient" iterate들
- Phase 2: "Small gradient" iterate들

Lemma 4.6을 누적하면, 만약 모든 iterate에서 gradient가 bounded below면:

$$\sum_t \mathbb{E}[\|\nabla f(x_t)\|^2] \lesssim f(x_0) - f^* / (1/(4L))$$

반대로, 어떤 iterate $x_{t^*}$에서는:

$$\mathbb{E}[\|\nabla f(x_{t^*})\|^2] \leq (f(x_0) - f^*) / T \cdot 4L = O(1/T)$$

또는 noise term이 dominant:

$$O(\sigma^2/L^2) \cdot T = O(\sigma^2 T / L^2)$$

최적 balance: $T \sim (L/\sigma)^2$ iterations → **best iterate가** $O(\sigma/\sqrt T)$ 정도. $\square$

### Saddle Point Escape (직관)

$\nabla^2 f(x^*)$가 eigen-decomposition $V \Lambda V^T$를 가지고, 음의 고유값 $\lambda < 0$이 존재한다고 하자.

해당 고유벡터 $v$에 따른 perturbation $x_t + \delta v$:

$$f(x_t + \delta v) \approx f(x_t) + \frac{\lambda}{2}\delta^2 < f(x_t)$$

SGD의 noise $\xi_t$가 우연히 $v$ 방향을 가지면 escape. 큰 네트워크에서는 random noise가 충분.

**Perturbed SGD**는 이를 **명시적으로** perturbation으로 강제.

---

## 💻 실험 재현

### 실험 1 — Saddle Point 동역학

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# Saddle point 함수: f(x,y) = x^2/2 - y^2/2 + xy
def f_saddle(z):
    x, y = z
    return 0.5*x**2 - 0.5*y**2 + x*y

def grad_f_saddle(z):
    x, y = z
    return np.array([x + y, -y + x])

def hess_f_saddle(z):
    return np.array([[1, 1], [1, -1]])

# SGD with noise
def sgd_saddle(x0, T=500, eta=0.01, noise_scale=0.1):
    x = np.copy(x0)
    trajectory = [x.copy()]
    
    for t in range(T):
        g = grad_f_saddle(x)
        noise = noise_scale * np.random.randn(2)
        x = x - eta * (g + noise)
        trajectory.append(x.copy())
    
    return np.array(trajectory)

# 임계점 (saddle)
z_saddle = np.array([0., 0.])
H_saddle = hess_f_saddle(z_saddle)
eigs_saddle = np.linalg.eigvals(H_saddle)

print(f"Saddle point eigenvalues: {eigs_saddle}")
print(f"(양수, 음수 혼재 → saddle)")

# 여러 초기점에서 실행
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

np.random.seed(42)
colors = plt.cm.Set1(np.linspace(0, 1, 5))

for i, scale in enumerate([0.1, 0.5, 1.0, 2.0, 3.0]):
    x0 = scale * np.array([1., 1.])
    traj = sgd_saddle(x0, T=300, eta=0.01, noise_scale=0.2)
    
    axes[0].plot(traj[:, 0], traj[:, 1], 'o-', alpha=0.6, 
                label=f'init scale={scale}', color=colors[i], markersize=3)

axes[0].plot(0, 0, 'r*', markersize=15, label='saddle (0,0)')
axes[0].set_xlabel('x')
axes[0].set_ylabel('y')
axes[0].set_title('Trajectories Escaping Saddle Point')
axes[0].legend()
axes[0].grid(True, alpha=0.3)
axes[0].set_xlim(-4, 4)
axes[0].set_ylim(-4, 4)

# Gradient norm tracking
for i, scale in enumerate([0.1, 0.5, 1.0, 2.0]):
    x0 = scale * np.array([1., 1.])
    traj = sgd_saddle(x0, T=300, eta=0.01, noise_scale=0.2)
    grad_norms = np.array([np.linalg.norm(grad_f_saddle(z)) for z in traj])
    axes[1].semilogy(grad_norms, alpha=0.7, label=f'init scale={scale}')

axes[1].set_ylabel(r'$\|\nabla f\|$')
axes[1].set_xlabel('Iteration')
axes[1].set_title('Gradient Norm Over Time')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('saddle_point_escape.png', dpi=150)
plt.show()

print("\n=> SGD는 noise에 의해 saddle point를 탈출하고 lower loss로 감")
```

### 실험 2 — Ghadimi–Lan Rate 검증

```python
# Non-convex 함수: f(x) = sum of sin + quadratic terms
def f_nonconvex(x):
    return np.sum(np.sin(x)) + 0.1*np.sum(x**2)

def grad_f_nonconvex(x):
    return np.cos(x) + 0.2*x

def run_sgd_nonconvex(T=2000, sigma=0.1):
    d = 10
    x = np.random.randn(d)
    
    grad_norms = []
    for t in range(T):
        g = grad_f_nonconvex(x) + sigma * np.random.randn(d)
        eta = 1.0 / np.sqrt(t + 1)
        x = x - eta * g
        grad_norms.append(np.linalg.norm(grad_f_nonconvex(x)))
    
    return np.array(grad_norms)

grad_norms = run_sgd_nonconvex(T=2000, sigma=0.1)

# Ghadimi–Lan bound: O(σ/√T + L/T)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# 원본 gradient norm
axes[0].semilogy(grad_norms, alpha=0.7, label='Empirical')
T_range = np.arange(100, 2000, 50)
rate_sqrt = 0.5 / np.sqrt(T_range)
rate_linear = 0.1 / T_range
axes[0].loglog(T_range, rate_sqrt, 'k--', label=r'$O(1/\sqrt{T})$')
axes[0].loglog(T_range, rate_linear, 'r--', label=r'$O(1/T)$')
axes[0].set_ylabel(r'$\|\nabla f\|$')
axes[0].set_xlabel('Iteration')
axes[0].set_title('Gradient Norm Decay')
axes[0].legend()

# Best iterate
best_grad = np.min(grad_norms[:T_range])
axes[1].loglog(T_range, grad_norms[T_range], 'o', alpha=0.5, label='Empirical (any iterate)')
axes[1].loglog(T_range, rate_sqrt, 'k--', label=r'Theoretical $O(1/\sqrt{T})$')
axes[1].set_ylabel(r'$\min_t \|\nabla f(x_t)\|$')
axes[1].set_xlabel('Iteration $T$')
axes[1].set_title('Best Iterate Rate (log-log)')
axes[1].legend()

plt.tight_layout()
plt.savefig('ghadimi_lan_rate.png', dpi=150)
plt.show()

print(f"Final gradient norm: {grad_norms[-1]:.6e}")
print(f"Theoretical O(1/√T) at T=2000: {0.5/np.sqrt(2000):.6e}")
```

---

## 🔗 이론과 실전의 간극

### Saddle Points는 실제로 문제인가?

**이론**: Saddle points 무한 많음, escape 시간 exponential 가능

**실전**: Large-scale 신경망에서:
1. High-dimensional 확률 — random noise가 거의 항상 escape 고속화
2. Implicit regularization — SGD가 sharp minima 회피 (Ch2-06)
3. Early stopping — 최적점 도달 전에 멈추므로 saddle point 위험 감소

따라서 현대 딥러닝에서 saddle point는 **이론적으로만** 중요.

### 2차 정보의 부재

실전 SGD는 gradient만 사용 → Hessian 정보 없음. 따라서 SOSP 달성이 어려움.

Newton-type methods (Cubic Regularization, Trust Region)는 2차 정보로 2차 조건도 만족하지만, 계산 비용이 큼.

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| **Smooth non-convex** | 신경망의 smoothness는 parameter-dependent, 크게 달라짐 |
| **Bounded variance** | Heterogeneous mini-batch에서 variance clipping 필요할 수 있음 |
| **1차 임계점 정의** | Approximate stationary point의 정확한 $\epsilon$ 설정 모호 |
| **Saddle point 위험** | 대규모 네트워크에서 empirically 문제 아님 |

---

## 📌 핵심 정리

$$\boxed{\text{Non-convex SGD:} \quad \min_t \mathbb{E}[\|\nabla f(x_t)\|^2] = O\left(\frac{\sigma}{\sqrt{T}} + \frac{L}{T}\right)}$$

| 개념 | 의미 |
|------|------|
| **1차 임계점** | Gradient zero — 극소값뿐 아니라 saddle point 포함 |
| **Saddle points** | Hessian이 양-음 고유값 동시 → escape 가능 (noise) |
| **SOSP (2차)** | $\|\nabla f\| \leq \epsilon$, $\lambda_{\min} \geq -\sqrt{\epsilon}$ |
| **Perturbed SGD** | Perturbation으로 명시적 escape → SOSP polynomial-time |

---

## 🤔 생각해볼 문제

**문제 1** (기초): Saddle point와 극소값을 Hessian 고유값으로 어떻게 구별하는가?

<details>
<summary>힌트 및 해설</summary>

Hessian의 고유값:
- **모두 양수**: 극소값 (positive definite)
- **모두 음수**: 극대값 (negative definite)
- **혼재**: Saddle point (indefinite)

정확한 판정은 eigenvalue decomposition. 하지만 고차원에서 정확히 계산하기 어려움 → 근사적 판정 필요 (principal eigenvalues만 계산).

</details>

**問題2** (심화): Jin et al. 2017의 perturbed SGD가 **polynomial time**에 SOSP를 찾는다는 것은 무엇을 의미하는가? Non-perturbed는 exponential일까?

<details>
<summary>힌트 및 해설</summary>

**Non-perturbed SGD**: Saddle point 근처에서 gradient norm이 작아 escape가 느리. 최악의 경우 $e^{d}$ 시간 소요 가능 (차원 $d$에 지수).

**Perturbed SGD**: Perturbation이 명시적으로 $v$ 방향(음의 고유벡터)으로 밀어냄 → escape 시간 $\text{poly}(d)$ 보장.

현실 신경망에서는 gradient norm이 대개 작지 않아서 escape가 빠름. 따라서 perturbation 불필요.

</details>

**問題3** (이론-실전): Ghadimi–Lan의 $O(1/\sqrt{T})$ rate가 convex의 $O(1/\sqrt{T})$와 같은데, 왜 non-convex이 덜 좋지 않은가?

<details>
<summary>힌트 및 해설</summary>

**Rate는 같지만 의미가 다름:**

- **Convex**: Gradient zero에서 **최적해**. $O(1/\sqrt{T})$ 에러 보장.
- **Non-convex**: Gradient zero에서 **임계점** (saddle 포함 가능). $O(1/\sqrt{T})$ gradient norm만 보장, loss value 보장 안 함.

즉, non-convex에서 "아무 임계점"을 찾는 것이 convex에서 "최적점"을 찾는 것만큼 어렵다는 뜻. 이후 "임계점이 좋은 극소값인가"를 판정하려면 2차 정보 필요 (Ghadimi–Lan에는 포함 안 됨).

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ 03. Strongly Convex SGD](./03-strongly-convex-sgd.md) | [📚 README로 돌아가기](../README.md) | [05. Mini-batch SGD와 Variance Reduction ▶](./05-minibatch-variance-reduction.md) |

</div>
