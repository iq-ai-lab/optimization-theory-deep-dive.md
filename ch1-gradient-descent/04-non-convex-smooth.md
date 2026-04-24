# 04. Non-Convex Smooth Case

## 🎯 핵심 질문

- Non-convex 함수에서 GD는 어떤 보장을 제공하는가?
- 왜 최적점이 아닌 **stationary point**로의 수렴만 가능한가?
- $\min_{t \leq T} \|\nabla f(x_t)\|^2 \leq \frac{2L(f(x_0)-f^*)}{T}$의 의미는?
- Saddle point에서 탈출할 수 있는가? Perturbed GD가 poly$(d)/\epsilon^2$ step에 탈출하는 메커니즘은?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

신경망 훈련은 **highly non-convex** 문제입니다. 이 장에서는:

1. **수렴 보장의 약화** — Convex에서는 global minimum, strongly convex에서는 linear rate. Non-convex에서는?
   - 보장: stationary point ($\|\nabla f\| = 0$) 도달만 가능
   - **모든 stationary point가 최적이 아님** — local minimum, saddle, plateau, plateau

2. **Saddle point 문제** — 고차원에서는 saddle이 local minimum보다 "더 일반적"
   - 기하학적 직관: 타원형 level set에서 몇 축은 "평평"
   - Random perturbation으로 saddle 탈출 가능 (Ge–Huang–Jin–Yuan 2015)

3. **Non-convex 최적화의 일반적 전략**
   - Gradient 기반만으로는 부족 — 2차 정보 활용 (Newton, natural grad)
   - 또는 implicit bias (SGD의 노이즈가 saddle 회피 유도)

이 문서 이후로 Ch3-Ch6은 모두 "non-convex에서 GD를 개선"하는 기법들입니다.

---

## 📐 수학적 선행 조건

- [Ch1-02 Convex Smooth Case](./02-convex-smooth.md): Descent Lemma, $L$-smoothness
- [Convex Optimization Deep Dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive): Smoothness, saddle points
- [Probability Theory Deep Dive](https://github.com/iq-ai-lab/probability-theory-deep-dive): Concentration, union bound
- Calculus: Critical point, Hessian, eigenvalue

---

## 📖 직관적 이해

### Stationary Point vs Minimum

Convex에서: 모든 stationary point ($\nabla f = 0$)는 global minimum.

Non-convex에서: Stationary point는 여러 종류:
- **Local minimum**: $\nabla^2 f \succ 0$ (positive definite)
- **Local maximum**: $\nabla^2 f \prec 0$ (negative definite)
- **Saddle point**: $\nabla^2 f$ 혼합 부호 (positive/negative eigenvalue 둘 다)
- **Degenerate**: $\nabla^2 f$ singular

GD가 보장할 수 있는 것은 **"gradient norm이 작아진다"** — 즉 stationary point **근처**에 도달. 하지만 어떤 종류인지는 알 수 없습니다.

### 고차원에서의 Saddle 우위

$d$차원 random Hessian (Wigner random matrix):

$$\Pr[\lambda_{\min} > 0] \to 0 \quad \text{as } d \to \infty$$

기하학적으로: $d$개 축 중 하나라도 음수 곡률이 있으면 saddle. $d$가 크면 *거의 모든* critical point가 saddle (strict saddle이 아닌 한).

따라서 "고차원 non-convex는 saddle에 갇히기 쉬움". 이것이 **perturbed GD**의 동기.

### Descent Lemma의 확장 (Non-convex)

$f$가 $L$-smooth이면 (convexity 가정 없이):

$$f(y) \leq f(x) + \nabla f(x)^\top(y-x) + \frac{L}{2}\|y-x\|^2$$

따라서 GD step에서:

$$f(x_{t+1}) \leq f(x_t) - \frac{\eta}{2}\|\nabla f(x_t)\|^2 + O(\eta^2 L \|\nabla f(x_t)\|^2)$$

$\eta = 1/L$이면:

$$f(x_t) - f(x_{t+1}) \geq \frac{1}{2L}\|\nabla f(x_t)\|^2$$

누적하면:

$$\sum_{t=0}^{T-1} \|\nabla f(x_t)\|^2 \leq 2L(f(x_0) - f(x_T))$$

$f(x_T) \geq f^*$ (bounded below)이면:

$$\min_{t \leq T} \|\nabla f(x_t)\|^2 \leq \frac{2L(f(x_0) - f^*)}{T}$$

---

## ✏️ 엄밀한 정의·정리

### 정의 4.1 — Critical Point

$x^*$가 $f$의 **critical point**이면 $\nabla f(x^*) = 0$.

### 정의 4.2 — Strict Saddle

Critical point $x$가 **strict saddle**이면:

$$\lambda_{\min}(\nabla^2 f(x)) < 0$$

즉 Hessian이 최소 하나의 음수 eigenvalue를 가짐.

**대비**: Degenerate saddle — $\lambda_{\min} = 0$ (gradient와 무관하게 움직일 수 있는 방향 있음)

### 정리 4.3 — GD의 Stationary Point 수렴 (Non-Convex Smooth)

$f$가 $L$-smooth이고 bounded below이면, $\eta \leq 1/L$일 때:

$$\min_{t \in \{0, \ldots, T-1\}} \|\nabla f(x_t)\|^2 \leq \frac{2L(f(x_0) - f^*)}{T}$$

**증명**: Descent Lemma에서 (non-convex에도 성립):

$$f(x_{t+1}) - f(x_t) \leq -\frac{\eta}{2}\|\nabla f(x_t)\|^2 + O(\eta^2 L^2 \|\nabla f(x_t)\|^2)$$

$\eta = 1/L$이면:

$$f(x_t) - f(x_{t+1}) \geq \frac{1}{2L}\|\nabla f(x_t)\|^2$$

Summing from $t=0$ to $T-1$:

$$f(x_0) - f(x_T) = \sum_{t=0}^{T-1} [f(x_t) - f(x_{t+1})] \geq \frac{1}{2L} \sum_{t=0}^{T-1} \|\nabla f(x_t)\|^2$$

따라서:

$$\sum_{t=0}^{T-1} \|\nabla f(x_t)\|^2 \leq 2L(f(x_0) - f(x_T)) \leq 2L(f(x_0) - f^*)$$

$T$개 항의 합이 bounded이면, 최소항은:

$$\min_t \|\nabla f(x_t)\|^2 \leq \frac{1}{T} \sum_t \|\nabla f(x_t)\|^2 \leq \frac{2L(f(x_0) - f^*)}{T} \quad \square$$

### 정리 4.4 — Saddle Point 탈출 (Ge–Huang–Jin–Yuan 2015, Jin 2017)

**가정**: $f$는 $L$-smooth, 모든 critical point가 strict saddle 또는 local min.

**알고리즘**: Perturbed GD:
- 매 $\tau = O(\sqrt{d})$ step마다 $\|\xi\| = O(\frac{1}{\text{poly}(d)})$ 크기 perturbation 추가

**결론**: $T = \text{poly}(d) / \epsilon^2$ step 내에 $\epsilon$-approximate local minimum에 도달.

**증명 아이디어** (높은 수준):

1. **Saddle 근처에서**: Hessian이 음수 eigenvalue $\leq -\alpha$ 가짐 → gradient noise가 negative curvature 방향으로 탈출 유도
2. **Local min 근처에서**: Hessian 양수 → locally strongly convex, exponential convergence
3. **전이**: 두 영역을 switching하는 분석으로 overall $\text{poly}(d)/\epsilon^2$ bound 달성

---

## 🔬 수학적 유도

### Non-Convex에서 O(1/T) 유도

**Step 1**: Descent Lemma (convexity 불필요)

$$f(x_{t+1}) \leq f(x_t) + \nabla f(x_t)^\top(x_{t+1} - x_t) + \frac{L}{2}\|x_{t+1} - x_t\|^2$$

$x_{t+1} = x_t - \eta \nabla f(x_t)$이므로:

$$= f(x_t) - \eta\|\nabla f(x_t)\|^2 + \frac{L\eta^2}{2}\|\nabla f(x_t)\|^2$$

**Step 2**: $\eta \leq 1/L$일 때:

$$f(x_{t+1}) \leq f(x_t) - \eta\left(1 - \frac{L\eta}{2}\right)\|\nabla f(x_t)\|^2 \leq f(x_t) - \frac{\eta}{2}\|\nabla f(x_t)\|^2$$

**Step 3**: Telescope over $T$ steps:

$$\sum_{t=0}^{T-1} [f(x_t) - f(x_{t+1})] \geq \frac{\eta}{2} \sum_{t=0}^{T-1} \|\nabla f(x_t)\|^2$$

좌변: $f(x_0) - f(x_T) \leq f(x_0) - f^*$

따라서:

$$\min_{t \leq T} \|\nabla f(x_t)\|^2 \leq \frac{1}{T} \sum_t \|\nabla f(x_t)\|^2 \leq \frac{2(f(x_0)-f^*)}{\eta T} = \frac{2L(f(x_0)-f^*)}{T}$$

### Saddle Point 구조

Strict saddle $x_s$ 근처에서 Taylor:

$$f(x) \approx f(x_s) + \frac{1}{2}(x-x_s)^\top H (x-x_s)$$

$H = \nabla^2 f(x_s)$의 eigendecomposition: $H = \sum_i \lambda_i u_i u_i^\top$

$\lambda_1 < 0 < \lambda_d$ (negative와 positive eigenvalue 섞임).

작은 perturbation $\xi$ in negative eigenvector direction:

$$x = x_s + \epsilon u_1 + \xi, \quad \xi \perp u_1$$

$$\nabla f(x) = H(x - x_s) = H(\epsilon u_1 + \xi) = \lambda_1 \epsilon u_1 + H\xi$$

$\lambda_1 < 0$이고 $\epsilon > 0$이면 $\nabla f(x)$의 $u_1$ 성분이 원래 perturbation $\xi$보다 **음수 방향으로 증폭**.

따라서 GD가 negative curvature를 "따라가면서" saddle에서 탈출.

---

## 💻 실험 재현

### 실험 1 — Non-Convex Smooth 함수에서 GD의 O(1/T)

```python
import numpy as np
import matplotlib.pyplot as plt

# Non-convex: f(x) = x_1^4 - 2*x_1^2 + x_2^2
def f_nonconvex(x):
    return x[0]**4 - 2*x[0]**2 + x[1]**2

def grad_f(x):
    return np.array([4*x[0]**3 - 4*x[0], 2*x[1]])

# Smoothness constant: L = max |d²f/dx_i²|
# d²f/dx_1² = 12*x_1² - 4, d²f/dx_2² = 2
# Conservatively: L = 4 + max(12*r², 2) at distance r from origin
# For bounded domain [−2,2]: L ≈ 60

L = 60
eta = 1/L
x0 = np.array([2.0, 2.0])
T = 2000

# GD 실행
trajectory = [x0.copy()]
x = x0.copy()
for t in range(T):
    g = grad_f(x)
    x = x - eta * g
    trajectory.append(x.copy())

trajectory = np.array(trajectory)
losses = [f_nonconvex(x) for x in trajectory]
grad_norms = [np.linalg.norm(grad_f(x)) for x in trajectory]

# 플롯
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 왼쪽 위: Function value
axes[0, 0].plot(losses, 'b-', linewidth=2)
axes[0, 0].set_xlabel('Iteration')
axes[0, 0].set_ylabel('$f(x_t)$')
axes[0, 0].set_title('Function Value')
axes[0, 0].grid()

# 왼쪽 아래: Gradient norm (log scale)
axes[1, 0].semilogy(grad_norms, 'r-', linewidth=2, label='Empirical')

# 이론적 O(1/T)
T_array = np.arange(1, T+1)
theoretical = np.sqrt(2*L*(losses[0] - min(losses)) / T_array)
axes[1, 0].semilogy(T_array, theoretical, 'g--', linewidth=2, alpha=0.7, label='Theory: O(1/√T)')

axes[1, 0].set_xlabel('Iteration')
axes[1, 0].set_ylabel('$\|\nabla f(x_t)\|$')
axes[1, 0].set_title('Gradient Norm (Log Scale)')
axes[1, 0].legend()
axes[1, 0].grid()

# 오른쪽 위: Trajectory 시각화
x1_range = np.linspace(-2.5, 2.5, 200)
x2_range = np.linspace(-2.5, 2.5, 200)
X1, X2 = np.meshgrid(x1_range, x2_range)
Z = X1**4 - 2*X1**2 + X2**2

levels = np.logspace(-1, 2, 30)
contour = axes[0, 1].contour(X1, X2, Z, levels=levels, cmap='viridis')
axes[0, 1].clabel(contour, inline=True, fontsize=8)
axes[0, 1].plot(trajectory[:, 0], trajectory[:, 1], 'r.-', markersize=2, alpha=0.5, label='GD path')
axes[0, 1].set_xlabel('$x_1$')
axes[0, 1].set_ylabel('$x_2$')
axes[0, 1].set_title('Trajectory in 2D Space')
axes[0, 1].legend()
axes[0, 1].grid()

# 오른쪽 아래: Hessian 최소 eigenvalue (측정 가능한 경우)
def hessian_f(x):
    # H_11 = 12*x_1² - 4, H_22 = 2, H_12 = 0
    return np.array([[12*x[0]**2 - 4, 0], [0, 2]])

hessian_eigs = []
for i in range(0, T+1, 50):
    H = hessian_f(trajectory[i])
    eigs = np.linalg.eigvalsh(H)
    hessian_eigs.append(eigs)

hessian_eigs = np.array(hessian_eigs)
iterations_sampled = np.arange(0, T+1, 50)
axes[1, 1].plot(iterations_sampled, hessian_eigs[:, 0], 'b.-', label='$\lambda_{min}(H)$', markersize=8)
axes[1, 1].plot(iterations_sampled, hessian_eigs[:, 1], 'r.-', label='$\lambda_{max}(H)$', markersize=8)
axes[1, 1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
axes[1, 1].set_xlabel('Iteration')
axes[1, 1].set_ylabel('Hessian Eigenvalue')
axes[1, 1].set_title('Hessian Spectrum Evolution')
axes[1, 1].legend()
axes[1, 1].grid()

plt.tight_layout()
plt.show()

print(f"Initial f(x_0) = {losses[0]:.4f}")
print(f"Final f(x_T) = {losses[-1]:.4f}")
print(f"Initial ||∇f|| = {grad_norms[0]:.4f}")
print(f"Final ||∇f|| = {grad_norms[-1]:.6f}")
```

**관찰**: $\|\nabla f(x_t)\|$가 $O(1/\sqrt{T})$로 감소.

### 실험 2 — Saddle Point와 Escape

```python
# Saddle point 함수: f(x) = x_1^2 - x_2^2
def f_saddle(x):
    return x[0]**2 - x[1]**2

def grad_f_saddle(x):
    return np.array([2*x[0], -2*x[1]])

# Saddle at origin, unstable manifold in x_2 direction

# Perturbation없는 GD (saddle에서 시작)
x0_saddle = np.array([0.01, 0.01])
x = x0_saddle.copy()
traj_plain = [x.copy()]
for t in range(100):
    x = x - 0.1 * grad_f_saddle(x)
    traj_plain.append(x.copy())

# Perturbation 있는 GD (주기적으로 노이즈 추가)
np.random.seed(42)
x = x0_saddle.copy()
traj_pert = [x.copy()]
for t in range(100):
    x = x - 0.1 * grad_f_saddle(x)
    if t % 10 == 0:  # 주기적 perturbation
        x = x + 0.05 * np.random.randn(2)
    traj_pert.append(x.copy())

traj_plain = np.array(traj_plain)
traj_pert = np.array(traj_pert)

fig, ax = plt.subplots(figsize=(10, 8))

# Contour
x1 = np.linspace(-1, 1, 200)
x2 = np.linspace(-1, 1, 200)
X1, X2 = np.meshgrid(x1, x2)
Z = X1**2 - X2**2

contour = ax.contour(X1, X2, Z, levels=20, cmap='RdBu')
ax.clabel(contour, inline=True, fontsize=8)

# 궤적
ax.plot(traj_plain[:, 0], traj_plain[:, 1], 'b.-', label='Plain GD (no escape)', markersize=5)
ax.plot(traj_pert[:, 0], traj_pert[:, 1], 'r.-', label='Perturbed GD (escape)', markersize=5)
ax.plot([0], [0], 'g*', markersize=15, label='Saddle at origin')

ax.set_xlabel('$x_1$')
ax.set_ylabel('$x_2$')
ax.set_title('Saddle Point: Escape with Perturbation')
ax.legend()
ax.grid()
ax.set_aspect('equal')
plt.show()

print("Plain GD final position:", traj_plain[-1])
print("Perturbed GD final position:", traj_pert[-1])
```

**관찰**: Plain GD는 saddle 근처에 갇힘 (불안정 방향은 아주 천천히). Perturbation이 탈출 가속화.

### 실험 3 — 고차원 Hessian Spectrum (Wigner Random Matrix)

```python
# 고차원 random matrix의 eigenvalue 분포
d_list = [10, 50, 100, 500]
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for idx, d in enumerate(d_list):
    # Wigner random matrix (symmetric)
    A = np.random.randn(d, d)
    H = (A + A.T) / (2*np.sqrt(d))  # normalize by sqrt(d)
    
    eigs = np.linalg.eigvalsh(H)
    
    ax = axes[idx]
    ax.hist(eigs, bins=30, density=True, alpha=0.7, color='blue', edgecolor='black')
    ax.set_xlabel('Eigenvalue')
    ax.set_ylabel('Density')
    ax.set_title(f'Dimension d={d}')
    ax.grid()
    
    # Marchenko–Pastur (semi-circle for Wigner)
    x_theory = np.linspace(-2, 2, 100)
    y_theory = np.sqrt(np.maximum(4 - x_theory**2, 0)) / (2*np.pi)
    ax.plot(x_theory, y_theory, 'r-', linewidth=2, label='Semicircle law')
    ax.legend()

plt.tight_layout()
plt.show()

# 음수 eigenvalue 비율
print("\n=== Negative Eigenvalue Ratio ===")
for d in d_list:
    A = np.random.randn(d, d)
    H = (A + A.T) / (2*np.sqrt(d))
    eigs = np.linalg.eigvalsh(H)
    neg_ratio = np.mean(eigs < 0)
    print(f"d={d:3d}: {neg_ratio:.2%} of eigenvalues < 0")
```

**관찰**: $d$가 크면 대부분의 eigenvalue가 음수 → 거의 모든 critical point가 saddle.

---

## 🔗 이론과 실전의 간극

### Strict Saddle 가정의 현실성

**이론**: Strict saddle 가정 (모든 critical point가 strict saddle 또는 local min).

**현실**: Degenerate saddle도 많음 (plateau, flat region). 이 경우:

- Plain GD는 탈출 불가능 (더 복잡한 분석 필요)
- Noisy gradient (SGD)는 자연스럽게 탈출 (noise in flat direction)

따라서 "SGD가 GD보다 non-convex에서 더 잘 작동"하는 한 이유.

### 신경망에서의 Landscape

실제 신경망 손실 함수:

1. **Mode connectivity** — 서로 다른 local minima가 low-loss path로 연결
2. **Lottery ticket** — 스파시티 구조가 landscape를 단순화
3. **Implicit bias** — SGD가 특정 region만 탐색 (Ch2-06)

Pure GD 분석과 실전의 큰 차이.

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Strict saddle | Degenerate saddle 많음 (plateau) |
| Smooth everywhere | ReLU, step functions non-smooth |
| Bounded below | 일부 문제는 unbounded |
| Poly$(d)/\epsilon^2$ | 고차원에서 infeasible, constants hidden |

---

## 📌 핵심 정리

$$\boxed{\min_{t \leq T} \|\nabla f(x_t)\|^2 \leq \frac{2L(f(x_0) - f^*)}{T} \implies O(1/\sqrt{T})}$$

| 개념 | 의미 |
|------|------|
| **Stationary point** | $\nabla f = 0$인 점 (최적이 아닐 수 있음) |
| **Strict saddle** | $\lambda_{\min}(H) < 0$ (escape 가능) |
| **O(1/√T) rate** | Non-convex smooth의 GD bound |
| **Perturbed GD** | Poly$(d)/\epsilon^2$ step에 local min 도달 |
| **High-dim saddle** | Random matrix: 대부분 critical point가 saddle |

---

## 🤔 생각해볼 문제

**문제 1** (기초): $f(x) = x_1^2 - x_2^2$은 $x^* = 0$에서 critical point이다. 이것이 saddle인 이유를 eigenvalue로 설명하라.

<details>
<summary>힌트 및 해설</summary>

Hessian: $H = \text{diag}(2, -2)$

Eigenvalues: $\lambda_1 = 2 > 0$, $\lambda_2 = -2 < 0$ (혼합 부호)

따라서 strict saddle. 기하학적으로: $x_2$ 방향은 "위쪽 곡선" (최대값), $x_1$ 방향은 "아래쪽 곡선" (최소값).

</details>

**문제 2** (심화): Perturbed GD가 poly$(d)/\epsilon^2$ step에 탈출하는 이유를 직관적으로 설명하라. Perturbation 크기는 왜 $1/\text{poly}(d)$여야 하는가?

<details>
<summary>힌트 및 해설</summary>

**Negative curvature 활용**:

1. Saddle 근처에서 perturbation $\xi$를 negative eigenvector 방향에 추가
2. GD의 gradient가 $\lambda_{min} < 0$에 의해 증폭 → exponential move away
3. Perturbation이 너무 크면 saddle 이탈 후에도 "좋은 local min"을 찾기 어려움
4. 너무 작으면 "$\text{poly}(d)$ perturbation을 해야" 함

**$1/\text{poly}(d)$ 이유**:

- Hessian의 negative eigenvalue가 $d$에 dependent (random matrix theory)
- Perturbation이 "감지 가능"하려면 landscape noise와의 balance 필요
- High-dim에서 각 direction의 curvature가 더 많으므로 proportionally 작은 perturbation 충분

</details>

**문제 3** (이론-실전): SGD (stochastic GD)는 왜 plain GD보다 non-convex non-convex에서 saddle 탈출을 더 잘 할까? Noise의 역할을 설명하라.

<details>
<summary>힌트 및 해설</summary>

**SGD = GD + Noise**:

$$\theta_{t+1} = \theta_t - \eta (\nabla f(\theta_t) + \xi_t)$$

여기서 $\xi_t$는 stochastic gradient noise (mini-batch sampling).

**Saddle 탈출**:

1. Plain GD: Saddle에서 Hessian이 negative curvature를 주지만, 정확히 zero에 도달하면 더 이상 진행 불가 (gradient = 0)
2. SGD: Noise $\xi_t$가 negative eigenvalue 방향으로 component를 가질 확률 높음 → 자연스럽게 탈출

즉 SGD의 noise가 **implicit perturbation** 역할. 이것이 "큰 배치(낮은 noise)보다 작은 배치(높은 noise)가 non-convex에서 더 일반화"하는 한 이유 (generalization 쪽의 implicit regularization과는 별개).

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ 03. Strongly Convex Case](./03-strongly-convex.md) | [📚 README로 돌아가기](../README.md) | [05. Projected & Proximal GD ▶](./05-projected-proximal.md) |

</div>
