# 01. High-dimensional Saddle Points (Dauphin 2014)

## 🎯 핵심 질문

- 고차원에서 critical point의 인덱스(index) 분포는 어떻게 되는가?
- Wigner 반원 법칙(semicircle law)과 saddle point의 관계는 무엇인가?
- $p$차원 random smooth function에서 local minimum의 비율은 얼마나 되는가?
- Random matrix theory가 optimization landscape를 설명하는가?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

"왜 SGD가 saddle point에 갇히지 않고 계속 진행하는가?"라는 질문은 딥러닝 최적화의 근본적 난제였다. Dauphin et al. (2014)는 고차원의 통계적 성질을 활용해, saddle point가 실제로는 매우 드물며, 대부분의 critical point가 high Hessian rank를 가진다는 것을 보였다. 이는 **고차원성 자체가 optimization을 돕는다**는 역설적 결론을 이끈다.

이 발견은 후속 연구 (Verma–Woodworth 2019, Jin et al. 2017)의 기초가 되었고, saddle point escape의 이론적 근거를 제공한다.

---

## 📐 수학적 선행 조건

- [Linear Algebra Deep Dive](https://github.com/iq-ai-lab/linear-algebra-deep-dive): Hessian 행렬, eigenvalue, spectral theorem
- [Probability Theory Deep Dive](https://github.com/iq-ai-lab/probability-theory-deep-dive): Random matrix theory, concentration inequalities, Gaussian ensembles
- [Neural Network Theory Deep Dive](https://github.com/iq-ai-lab/neural-network-theory-deep-dive): Random smooth functions, isotropy
- Ch4-01, 02: Gradient descent convergence 기초

---

## 📖 직관적 이해

### Critical Point Index

Critical point $x^*$에서 Hessian $H(x^*) = \nabla^2 f(x^*)$의 **inertia**를 생각하자:
- Negative eigenvalue 개수: index $\text{ind}(x^*) = \lambda_- $
- Positive eigenvalue 개수: $\lambda_+ $
- Zero eigenvalue: $\lambda_0$

Local minimum: $\lambda_- = 0$, all $\lambda_i > 0$.
Saddle: $0 < \lambda_- < p$, some $\lambda_i < 0$.

### Wigner Semicircle Law

Random matrix theory에서, 대칭 matrix $H \in \mathbb{R}^{p \times p}$의 각 독립 entry가 분산 1인 Gaussian이면, eigenvalue들의 경험적 분포(empirical distribution)는:

$$\rho(\lambda) = \frac{1}{2\pi \sigma^2} \sqrt{4\sigma^2 - \lambda^2} \quad \text{for } |\lambda| \leq 2\sigma$$

이를 **반원 법칙**이라 한다. 중요한 성질: Negative eigenvalue의 비율 $\approx 50\%$.

### High-dimensional Generic Case

Random smooth function $f : \mathbb{R}^p \to \mathbb{R}$에서 $\nabla f = 0$인 점 $x$를 생각하면, $\nabla^2 f(x)$는 대략 random Gaussian ensemble처럼 행동한다. Dauphin의 핵심:

$$\Pr[\text{All eigenvalues} > 0 | \nabla f(x) = 0] \approx e^{-cp}$$

즉, **지수적으로 희귀**. 반대로 적어도 하나의 negative eigenvalue를 가질 확률은 $\approx 1 - e^{-cp}$.

---

## ✏️ 엄밀한 정의·정리

### 정의 1.1 — Critical Point Index

$x^*$가 $f$의 critical point이면:
$$\text{ind}(x^*) := \#\{\lambda_i : \lambda_i < 0\}$$
여기서 $\lambda_i = \lambda_i(H(x^*))$.

- $\text{ind} = 0$: local minimum
- $0 < \text{ind} < p$: saddle point
- $\text{ind} = p$: local maximum (혹은 $\text{ind} \approx p$: "deep" saddle)

### 정리 1.2 — Wigner Semicircle Law (Wigner 1955)

$H \in \mathbb{R}^{p \times p}$ symmetric, $H_{ij} = H_{ji} \sim \mathcal{N}(0, \sigma^2 / p)$ independently, then eigenvalues $\lambda_1 \geq \cdots \geq \lambda_p$ satisfy:

$$\frac{1}{p} \sum_{i=1}^p \delta(\lambda - \lambda_i) \to_{\mathrm{weakly}} \rho(\lambda) := \frac{1}{2\pi\sigma^2} \sqrt{4\sigma^2 - \lambda^2}_+$$

as $p \to \infty$ (weakly in probability).

### 정리 1.3 — Local Minimum Rarity (Dauphin et al. 2014)

Random smooth function의 critical point ensemble에서, local minimum의 비율:

$$f_{\min}(p) := \Pr[\text{local min} | \text{critical}] \approx \exp(-cp)$$

여기서 $c > 0$은 상수. Equivalently, negative eigenvalue 비율:

$$f_{\mathrm{saddle}}(p) \approx 1 - e^{-cp} \to 1 \text{ as } p \to \infty$$

### 정리 1.4 — Kac–Rice Formula

$p$-차원 Gaussian random field $f$에 대해, critical point 개수의 기댓값:

$$\mathbb{E}[\#\{\text{critical points}\}] = (2\pi)^{-p/2} \mathbb{E}[|\det H(X)|] $$

여기서 $X \sim \mathcal{N}(0, I)$. 이를 통해 critical point의 typical Hessian rank 유도 가능.

---

## 🔬 수학적 유도

### Wigner's Law 핵심

$H_{ij} \sim \mathcal{N}(0, 1/p)$ (rescaled)일 때, spectral density:

$$\rho(\lambda) = \frac{1}{2\pi} \sqrt{4 - \lambda^2}, \quad \lambda \in [-2, 2]$$

이를 정규화하면 $\int_{-\infty}^\infty \rho(\lambda) d\lambda = 1$.

**Key**: $\lambda < 0$인 부분의 적분:

$$\Pr[\lambda < 0] = \int_{-2}^0 \rho(\lambda) d\lambda = \frac{1}{2\pi} \int_{-2}^0 \sqrt{4 - \lambda^2} d\lambda = \frac{1}{2}$$

즉, 반원의 왼쪽 절반이 음수 영역.

### Local Minimum Rate 계산

Dauphin et al.은 Gaussian random field를 가정하고:

$$\ln P_{\min}(p) \approx -\frac{1}{2} \log(p) - c p$$

로그를 취하면:

$$P_{\min}(p) \approx p^{-1/2} \exp(-cp)$$

$p = 100$일 때: $P_{\min} \approx 10^{-1} \cdot e^{-100} \approx 10^{-45}$ — local minimum이 거의 없다.

### Escape Mechanism

Saddle point $x^*$ 근처에서 $\nabla^2 f(x^*) = H$라 하면, negative eigenvalue의 eigenvector 방향으로 이동하면 loss 감소:

$$f(x^* + \alpha v^-) \approx f(x^*) - \frac{\alpha^2}{2} \lambda^- < f(x^*)$$

고차원에서 거의 모든 saddle이 escape 방향을 가지므로, gradient 노이즈만으로도 탈출 가능. $\square$

---

## 💻 실험 재현

### 실험 1 — Wigner Semicircle Law 검증

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# Random symmetric matrix
p = 500
H = np.random.randn(p, p) / np.sqrt(p)
H = (H + H.T) / 2  # symmetrize

eigenvalues = np.linalg.eigvals(H)
eigenvalues = np.real(eigenvalues)  # floating point

# Wigner semicircle density
lambda_range = np.linspace(-2.5, 2.5, 1000)
wigner_density = lambda_range * 0
for i, lam in enumerate(lambda_range):
    if abs(lam) <= 2:
        wigner_density[i] = np.sqrt(4 - lam**2) / (2 * np.pi)

# Plot histogram vs theory
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram
axes[0].hist(eigenvalues, bins=50, density=True, alpha=0.6, edgecolor='black', label='Empirical')
axes[0].plot(lambda_range, wigner_density, 'r-', linewidth=2, label='Wigner Semicircle')
axes[0].set_xlabel('Eigenvalue $\lambda$')
axes[0].set_ylabel('Density')
axes[0].set_title(f'Wigner Semicircle Law (p={p})')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Negative eigenvalue ratio vs dimension
dimensions = [10, 20, 50, 100, 200]
neg_ratios = []

for p in dimensions:
    H = np.random.randn(p, p) / np.sqrt(p)
    H = (H + H.T) / 2
    evals = np.linalg.eigvals(H)
    ratio = np.sum(evals < 0) / p
    neg_ratios.append(ratio)

axes[1].plot(dimensions, neg_ratios, 'bo-', markersize=8, label='Empirical $f_{saddle}$')
axes[1].axhline(y=0.5, color='r', linestyle='--', linewidth=2, label='Theoretical (≈0.5)')
axes[1].set_xlabel('Dimension p')
axes[1].set_ylabel('Fraction with negative eigenvalues')
axes[1].set_title('Saddle Point Prevalence in High Dimensions')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('wigner_semicircle.png', dpi=150)
plt.show()
```

**예상 출력**:
- p=500: 약 50%가 음수 eigenvalue
- 차원 증가에도 비율은 0.5 근처 유지

### 실험 2 — Kac-Rice: Critical Point Classification

```python
import torch
import torch.nn as nn
from torch.autograd import grad

# Random Gaussian function on ℝ^2
def random_smooth_function(x, seed=0):
    torch.manual_seed(seed)
    H = torch.randn(2, 2)
    H = (H + H.T) / 2
    b = torch.randn(2)
    f = 0.5 * x @ H @ x + b @ x
    return f, H

# Grid 탐색으로 critical point 찾기
device = 'cpu'
x_range = np.linspace(-3, 3, 100)
y_range = np.linspace(-3, 3, 100)
X, Y = np.meshgrid(x_range, y_range)

# Compute loss landscape
torch.manual_seed(42)
H_true = torch.randn(2, 2)
H_true = (H_true + H_true.T) / 2
b_true = torch.randn(2)

loss_map = np.zeros_like(X)
for i in range(len(x_range)):
    for j in range(len(y_range)):
        x = torch.tensor([x_range[i], y_range[j]], dtype=torch.float32)
        x.requires_grad = True
        f = 0.5 * (x @ H_true @ x) + (b_true @ x)
        loss_map[j, i] = f.item()

# Find critical points (where gradient ≈ 0)
grad_map_x = np.gradient(loss_map, axis=1)
grad_map_y = np.gradient(loss_map, axis=0)
grad_norm = np.sqrt(grad_map_x**2 + grad_map_y**2)

# Threshold to find approximate critical points
threshold = np.percentile(grad_norm, 5)
critical_indices = np.where(grad_norm < threshold)

print(f"Found {len(critical_indices[0])} approximate critical points")

# For each, compute Hessian eigenvalue
min_indices, saddle_indices = [], []
for idx in range(len(critical_indices[0])):
    i, j = critical_indices[0][idx], critical_indices[1][idx]
    x = torch.tensor([x_range[j], y_range[i]], dtype=torch.float32, requires_grad=True)
    f = 0.5 * (x @ H_true @ x) + (b_true @ x)
    g = grad(f, x, create_graph=True)[0]
    
    # Hessian (2x2)
    hess = torch.zeros(2, 2)
    for k in range(2):
        if g[k].requires_grad:
            g_k_grad = grad(g[k], x, retain_graph=True)[0]
            hess[k, :] = g_k_grad
    
    evals = np.linalg.eigvals(hess.detach().numpy())
    if np.all(evals > 1e-3):  # All positive
        min_indices.append((x_range[j], y_range[i]))
    elif np.any(evals < -1e-3):  # Some negative
        saddle_indices.append((x_range[j], y_range[i]))

print(f"  Local minima: {len(min_indices)}")
print(f"  Saddle points: {len(saddle_indices)}")

# Visualize
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Contour plot
axes[0].contour(X, Y, loss_map, levels=20, cmap='viridis', alpha=0.6)
if min_indices:
    min_xy = np.array(min_indices)
    axes[0].plot(min_xy[:, 0], min_xy[:, 1], 'r*', markersize=15, label='Local minima')
if saddle_indices:
    saddle_xy = np.array(saddle_indices)
    axes[0].plot(saddle_xy[:, 0], saddle_xy[:, 1], 'bs', markersize=8, label='Saddles')
axes[0].set_xlabel('x₁')
axes[0].set_ylabel('x₂')
axes[0].set_title('2D Loss Landscape with Critical Points')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Gradient norm heatmap
im = axes[1].imshow(grad_norm, extent=[-3, 3, -3, 3], origin='lower', cmap='hot')
axes[1].set_xlabel('x₁')
axes[1].set_ylabel('x₂')
axes[1].set_title('Gradient Norm (log scale)')
axes[1].set_yscale('symlog')
plt.colorbar(im, ax=axes[1])

plt.tight_layout()
plt.savefig('kac_rice_critical_points.png', dpi=150)
plt.show()
```

### 실험 3 — Local Minimum Rarity in Random Fields

```python
# High dimension: 시뮬레이션으로 local minimum 비율 측정
def count_negative_eigenvalues(p, n_trials=100):
    neg_counts = []
    for _ in range(n_trials):
        H = np.random.randn(p, p) / np.sqrt(p)
        H = (H + H.T) / 2
        evals = np.linalg.eigvals(H)
        neg_ratio = np.sum(evals < 0) / p
        neg_counts.append(neg_ratio)
    return np.mean(neg_counts)

dimensions = [5, 10, 20, 50, 100]
neg_fractions = []

for p in dimensions:
    frac = count_negative_eigenvalues(p, n_trials=50)
    neg_fractions.append(frac)
    print(f"p={p:3d}: negative eigenvalue fraction ≈ {frac:.4f}")

# Fit to theoretical trend
theory_curve = 0.5 * np.ones_like(dimensions)  # ~50% in high dim

plt.figure(figsize=(10, 6))
plt.plot(dimensions, neg_fractions, 'bo-', markersize=8, label='Empirical', linewidth=2)
plt.axhline(y=0.5, color='r', linestyle='--', linewidth=2, label='Asymptotic (0.5)')
plt.xlabel('Dimension p')
plt.ylabel('Fraction with negative eigenvalues')
plt.title('Saddle Point Prevalence: Empirical vs Theory')
plt.xscale('log')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('saddle_prevalence.png', dpi=150)
plt.show()
```

---

## 🔗 이론과 실전의 간극

### 이론과 실전의 불일치

1. **Gaussian 가정의 한계**: 실제 neural network landscape는 Gaussian random field가 아니다. ReLU 활성화 함수가 piecewise linear 구조를 만든다.
   
2. **Isotropy 가정**: 이론은 방향별로 균등한 Hessian을 가정하지만, neural network는 특정 방향(low-rank perturbation)에 구조가 있다.

3. **Saddle point escape는 충분조건이 아님**: 음수 eigenvalue 존재만으로는 SGD가 정말 탈출하는지 보장하지 않는다. Noise scale이나 step size에 의존.

### 실전 impact

실제로 ResNet을 훈련하면 saddle point에 오래 머물지 않는다는 것을 경험적으로 확인할 수 있다. Dauphin의 이론은 이것이 "자연스러운 현상"임을 설명한다.

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Random smooth function (Gaussian ensemble) | Real network landscape는 매우 구조화됨 |
| Isotropic Hessian | Layer normalization, skip connection 등이 방향성 도입 |
| High-dim 점근 (p→∞) | 유한한 dimension에서는 편차 가능 |
| Critical point 부근만 분석 | Global landscape의 multi-scale 구조 무시 |
| 0/1 critical point 분류 | Degenerate critical point (rank-deficient Hessian) 미고려 |

---

## 📌 핵심 정리

$$\boxed{\Pr[\text{local min} | \text{critical}] \approx e^{-cp}, \quad f_{\mathrm{saddle}} \approx 1 - e^{-cp} \to 1 \text{ as } p \to \infty}$$

| 개념 | 의미 |
|------|------|
| **Critical Point Index** | Hessian의 음수 eigenvalue 개수 |
| **Wigner Semicircle** | Random matrix eigenvalue 분포 → 약 50% 음수 |
| **High-dim Saddle** | 고차원에서 거의 모든 critical point가 saddle |
| **Escape Direction** | Negative eigenvalue의 eigenvector로 이동하면 loss 감소 |
| **Kac-Rice Formula** | Critical point 개수의 통계적 기댓값 계산 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): $p=10$ 차원에서 Wigner semicircle law에 따르면 음수 eigenvalue의 예상 비율은 얼마인가?

<details>
<summary>힌트 및 해설</summary>

Wigner 법칙: $\rho(\lambda) = \frac{1}{2\pi}\sqrt{4-\lambda^2}$ for $|\lambda| \leq 2$.

$\lambda < 0$인 부분:
$$\int_{-2}^0 \rho(\lambda)d\lambda = \frac{1}{2}$$

따라서 모든 dimension에서 **50%** (asymptotically). $p=10$에서도 대략 50% 정도.

</details>

**문제 2** (심화): Critical point의 typical Hessian rank는 무엇인가? 즉, $\mathbb{E}[\text{rank}(H)]$를 $p$의 함수로 표현하라.

<details>
<summary>힌트 및 해설</summary>

Random Gaussian matrix에서 거의 모든 eigenvalue가 non-zero (measure zero만 제외). 따라서 $\mathbb{E}[\text{rank}(H)] \approx p$ (full rank).

하지만 거의 모든 eigenvalue가 **양수와 음수 섞여** 있으므로, negative eigenvalue의 개수는 약 $p/2$.

따라서 typical Hessian은 full rank이면서 약 $p/2$개의 escape direction을 가진다.

</details>

**문제 3** (이론-실전): Neural network training에서 Dauphin의 이론을 적용할 때 가장 큰 가정 위반은 무엇인가?

<details>
<summary>힌트 및 해설</summary>

**Isotropy 가정의 위반**: 
- Neural network Hessian은 매우 구조화되어 있다. 예를 들어 skip connection이 있으면 Hessian이 특정 방향에서 매우 작은 eigenvalue를 가진다.
- 또한, 초기화 근처에서 훈련되므로 landscape의 특정 부분만 탐색한다.

결론: Gaussian random field 가정이 good approximation인지 empirically validate 필요.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ ../ch4-adaptive/06-lion-sophia.md](../ch4-adaptive/06-lion-sophia.md) | [📚 README로 돌아가기](../README.md) | [02. Flat vs Sharp Minima ▶](./02-flat-vs-sharp.md) |

</div>
