# 04. Natural Gradient Descent (Amari 1998)

## 🎯 핵심 질문

- Fisher Information Matrix는 왜 최적의 메트릭인가?
- Natural gradient $\theta_{t+1} = \theta_t - \eta F(\theta_t)^{-1} \nabla L(\theta_t)$ 는 일반 gradient $-\eta \nabla L$ 와 어떻게 다른가?
- KL divergence와 Fisher metric의 관계는?
- Reparameterization invariance는 왜 중요하고, natural gradient는 어떻게 만족하는가?
- Policy gradient (TRPO), Bayesian inference, K-FAC과의 연결은?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

지금까지 배운 optimizer들(GD, Adam, K-FAC)은 모두 **Euclidean geometry**를 가정합니다. 하지만 확률 모델의 파라미터 공간에서:

- $\theta_1 = (0.5, 0.5)$ 와 $\theta_2 = (0.50001, 0.49999)$는 Euclidean 거리로 매우 가깝지만
- 확률 분포 관점에서는 KL divergence가 작을 수도, 클 수도 있음

**Natural gradient**는 **information geometry**라는 Riemannian manifold에서 정의되는 gradient로, Fisher metric을 이용해:
- KL divergence 최소화 측면에서 **최속하강 방향** 제공
- Reparameterization에 invariant (파라미터 재정의에 불변)
- 신경망 훈련에서 Adam 못지 않게 효율적 (K-FAC과 깊은 연결)

---

## 📐 선행 조건

- [Information Geometry Deep Dive](https://github.com/iq-ai-lab/information-geometry-deep-dive): Fisher metric, KL divergence, Riemannian manifold
- [Ch7-03: Newton, Gauss–Newton, K-FAC](./03-second-order-kfac.md) — Fisher information, Hessian
- 미분기하: Metric tensor, Riemannian gradient, geodesics
- 확률론: 로그 우도, Fisher 정보, 분포의 거리

---

## 📖 직관적 이해

### Euclidean vs Information Geometry

**Euclidean update**: $\theta_{t+1} = \theta_t - \eta \nabla_\theta L(\theta_t)$

파라미터 공간에서 gradient 방향으로 이동. 하지만:
- 모든 파라미터가 같은 "중요도"라 가정
- Reparameterization (예: $\theta \to \log \theta$)에 의존적

**Natural gradient update**: $\theta_{t+1} = \theta_t - \eta F(\theta_t)^{-1} \nabla_\theta L(\theta_t)$

확률 분포 공간에서 최속하강. Fisher metric 하에서:
- 파라미터의 "민감도"를 고려 (Fisher에 의해 가중)
- 분포의 KL divergence 거리 기준 최속하강
- Reparameterization invariant

### Fisher Information Metric

로그 우도 $\ell(\theta) = \log p_\theta(y|x)$에 대해:
$$F(\theta) = \mathbb{E}_{y \sim p_\theta(\cdot|x)}[(\nabla_\theta \ell)(\nabla_\theta \ell)^\top]$$

직관: gradient의 공분산. Fisher가 클수록 파라미터 변화에 더 민감 → 작은 step 필요.

### KL Divergence와의 관계

확률 $p_\theta, p_{\theta + d\theta}$ 사이의 KL divergence:
$$\text{KL}(p_\theta \| p_{\theta+d\theta}) \approx \frac{1}{2} d\theta^\top F(\theta) d\theta$$

2차 테일러: KL divergence는 **locally Fisher-quadratic** → Fisher metric이 KL 기하를 나타냄!

따라서 Fisher metric 하에서 최속하강은 **KL divergence를 가장 빠르게 감소시킴**.

### Reparameterization Invariance

예: $\theta \to \phi = g(\theta)$ (예: log-scale)

일반 gradient는 변환에 의존:
$$\nabla_\phi L = \left(\frac{\partial \theta}{\partial \phi}\right)^\top \nabla_\theta L$$

Natural gradient는:
$$F_\phi(\phi) = \left(\frac{\partial \theta}{\partial \phi}\right)^\top F_\theta(\theta) \left(\frac{\partial \theta}{\partial \phi}\right)$$

따라서 chain rule이 상쇄되어 **동일한 기하학적 방향**을 제시 → invariant!

---

## ✏️ 정의·정리

### 정의 4.1 — Fisher Information Matrix

로그 우도 함수 $\ell(\theta) := \log p_\theta(y|x)$ 에 대해:
$$F(\theta) := \mathbb{E}_{y \sim p_\theta(\cdot|x)}[(\nabla_\theta \ell(\theta))(\nabla_\theta \ell(\theta))^\top]$$

$$= \mathbb{E}[-\nabla_\theta^2 \ell(\theta)] \quad \text{(under regularity conditions)}$$

Positive semi-definite, 관찰된 정보(precision)의 척도.

### 정의 4.2 — Natural Gradient

Fisher metric $g(\theta) := F(\theta)$ 하에서:
$$\nabla^{\text{nat}} L := F(\theta)^{-1} \nabla L(\theta)$$

**Natural gradient update**:
$$\theta_{t+1} = \theta_t - \eta F(\theta_t)^{-1} \nabla L(\theta_t)$$

### 정리 4.3 — Natural Gradient는 KL 최속하강 (Amari 1998)

KL divergence $\text{KL}(p_\theta \| p_{\theta+d\theta})$에 대해, Fisher metric 하에서의 최속하강 방향은:
$$d\theta^* = -F(\theta)^{-1} \nabla L(\theta)$$

즉, **자연 그래디언트가 KL divergence 공간에서 최속하강**.

### 정리 4.4 — Reparameterization Invariance

$\phi = g(\theta)$ (diffeomorphism)로 재파라미터화 시, natural gradient의 기하학적 방향은 불변:
$$F_\phi(\phi)^{-1} \nabla_\phi L = J(\phi)^{-1} [F_\theta(\theta)^{-1} \nabla_\theta L]$$

증명: $J = \frac{\partial \theta}{\partial \phi}$ 에 대해 $F_\phi = J^\top F_\theta J$ 이므로 chain rule 상쇄. $\square$

### 정리 4.5 — Newton Method와의 관계

로그 우도에 기반한 손실 $L = -\ell$ 에서:
$$F(\theta) = \mathbb{E}[\nabla^2 \ell] = -\mathbb{E}[\nabla^2 L]$$

따라서 자연 그래디언트는:
$$\theta_{t+1} = \theta_t - \eta F^{-1} \nabla L \approx \text{Regularized Newton}$$

Fisher가 실제 Hessian의 기대값이므로, natural gradient는 **stochastic Newton**으로 볼 수 있음.

---

## 🔬 증명

### KL Divergence의 2차 테일러

두 분포 $p_\theta, p_{\theta'}$ 사이:
$$\text{KL}(p_\theta \| p_{\theta'}) = \mathbb{E}_\theta[\log p_\theta - \log p_{\theta'}]$$

$\theta' = \theta + d\theta$ 로 전개:
$$\text{KL}(p_\theta \| p_{\theta+d\theta}) = \mathbb{E}_\theta[-d\theta^\top \nabla \log p_\theta + \frac{1}{2}(d\theta)^\top \nabla^2 \log p_\theta \, d\theta + \cdots]$$

첫 항: $-d\theta^\top \mathbb{E}[\nabla \ell] = 0$ (우도 최대화 지점에서)

두 번째 항: 
$$= \frac{1}{2}(d\theta)^\top \mathbb{E}[-\nabla^2 \ell] (d\theta) = \frac{1}{2}(d\theta)^\top F(\theta) (d\theta)$$

따라서:
$$\text{KL}(p_\theta \| p_{\theta+d\theta}) \approx \frac{1}{2}(d\theta)^\top F(\theta) (d\theta)$$

제약 $\|d\theta\|_F \leq \epsilon$ (Fisher metric) 하에서 KL을 최소화:
$$\min_{\|d\theta\|_F \leq \epsilon} \text{KL} \Rightarrow d\theta \propto -F^{-1} \nabla L$$

$\square$

### Reparameterization Invariance 증명

$\phi = g(\theta)$, $\theta = g^{-1}(\phi)$, Jacobian $J = \frac{\partial \theta}{\partial \phi}$ 라 하자.

변환 하에서:
$$\nabla_\phi \ell = J^\top \nabla_\theta \ell$$

$$F_\phi = \mathbb{E}[(\nabla_\phi \ell)(\nabla_\phi \ell)^\top] = J^\top \mathbb{E}[(\nabla_\theta \ell)(\nabla_\theta \ell)^\top] J = J^\top F_\theta J$$

따라서:
$$F_\phi^{-1} \nabla_\phi L = (J^\top F_\theta J)^{-1} J^\top \nabla_\theta L = J^{-\top} F_\theta^{-1} J^{-1} J^\top \nabla_\theta L$$

$$= J^{-\top} F_\theta^{-1} \nabla_\theta L$$

기하학적 방향 $d\theta = J d\phi$ 이므로:
$$d\theta = J \cdot J^{-\top} F_\theta^{-1} \nabla_\theta L = F_\theta^{-1} \nabla_\theta L$$

양쪽 모두 동일한 방향! $\square$

---

## 💻 실험 재현

### 실험 1 — 단순 베르누이 분포에서의 자연 그래디언트

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import expit  # sigmoid

# Bernoulli: p(y=1|θ) = σ(θ), loss = -log p
def bernoulli_loss(theta, y_samples):
    """Negative log-likelihood"""
    p = expit(theta)
    loss = -np.mean(y_samples * np.log(p + 1e-8) + (1 - y_samples) * np.log(1 - p + 1e-8))
    return loss

def bernoulli_gradient(theta, y_samples):
    """Gradient of loss"""
    p = expit(theta)
    grad = -np.mean(y_samples - p)
    return grad

def fisher_information(theta, n_samples=10000):
    """Fisher info for Bernoulli: F = σ(1-σ)"""
    p = expit(theta)
    return p * (1 - p)

# Training data: biased coin (p_true = 0.7)
np.random.seed(42)
y_true = np.random.binomial(1, 0.7, 10000)

# Optimization
theta_init = 0.0
etas = [0.1, 0.05]
names = ['Gradient Descent', 'Natural Gradient']

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for idx, eta in enumerate(etas):
    theta = theta_init
    losses = []
    thetas = [theta]
    
    for t in range(100):
        grad = bernoulli_gradient(theta, y_true)
        
        if idx == 0:  # GD
            theta = theta - eta * grad
        else:  # Natural gradient
            F = fisher_information(theta, len(y_true))
            theta = theta - eta * grad / (F + 1e-8)
        
        loss = bernoulli_loss(theta, y_true)
        losses.append(loss)
        thetas.append(theta)
    
    axes[0].plot(losses, label=names[idx], linewidth=2)
    
    # Trajectory in parameter space
    axes[1].plot(range(len(thetas)), thetas, label=names[idx], marker='o', markersize=3)

axes[0].set_xlabel('Iteration')
axes[0].set_ylabel('Loss')
axes[0].set_title('Convergence: GD vs Natural Gradient')
axes[0].legend()
axes[0].grid()

axes[1].set_xlabel('Iteration')
axes[1].set_ylabel('θ (parameter)')
axes[1].set_title('Parameter Trajectory')
axes[1].axhline(y=np.log(0.7/0.3), color='green', linestyle='--', label='θ_true')
axes[1].legend()
axes[1].grid()

plt.tight_layout()
plt.show()
```

**관찰**: Natural gradient는 Fisher 정규화로 인해 더 안정적이고 빠른 수렴.

### 실험 2 — Multivariate Gaussian과 KL Divergence

```python
# Diagonal Gaussian: p(y|θ) = N(μ, σ^2), θ = [μ, log σ]
def gaussian_loss(theta, y_samples):
    """Negative log-likelihood"""
    mu, log_sigma = theta
    sigma = np.exp(log_sigma)
    nll = -np.mean(-0.5 * ((y_samples - mu) / sigma)**2 - log_sigma - 0.5 * np.log(2 * np.pi))
    return nll

def gaussian_gradient(theta, y_samples):
    """Gradient of loss"""
    mu, log_sigma = theta
    sigma = np.exp(log_sigma)
    
    grad_mu = -np.mean((y_samples - mu) / (sigma**2))
    grad_log_sigma = -np.mean(-((y_samples - mu)**2 / (sigma**2)) + 1)
    
    return np.array([grad_mu, grad_log_sigma])

def fisher_gaussian(theta):
    """Fisher info for Gaussian"""
    mu, log_sigma = theta
    sigma = np.exp(log_sigma)
    
    # F = [[1/sigma^2, 0], [0, 2]]
    F = np.diag([1.0 / (sigma**2), 2.0])
    return F

# Data from N(1.5, 2.0^2)
y_true = np.random.normal(1.5, 2.0, 5000)

theta_init = np.array([0.0, 0.0])  # [mu, log_sigma]

# Natural gradient optimization
theta = theta_init.copy()
losses = []
thetas_ng = []

for t in range(100):
    grad = gaussian_gradient(theta, y_true)
    F = fisher_gaussian(theta)
    
    # Natural gradient step
    theta = theta - 0.1 * np.linalg.solve(F + 1e-8 * np.eye(2), grad)
    
    loss = gaussian_loss(theta, y_true)
    losses.append(loss)
    thetas_ng.append(theta.copy())

# Regular gradient for comparison
theta = theta_init.copy()
losses_gd = []

for t in range(100):
    grad = gaussian_gradient(theta, y_true)
    theta = theta - 0.05 * grad  # smaller LR for stability
    
    loss = gaussian_loss(theta, y_true)
    losses_gd.append(loss)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].semilogy(losses, 'b-', label='Natural Gradient', linewidth=2)
axes[0].semilogy(losses_gd, 'r--', label='Gradient Descent', linewidth=2)
axes[0].set_xlabel('Iteration')
axes[0].set_ylabel('Loss (log scale)')
axes[0].set_title('Convergence: Gaussian MLE')
axes[0].legend()
axes[0].grid()

# Parameter space: trace trajectory
thetas_ng = np.array(thetas_ng)
axes[1].plot(thetas_ng[:, 0], thetas_ng[:, 1], 'b.-', linewidth=1, markersize=3, label='Natural Gradient')
axes[1].plot(theta_init[0], theta_init[1], 'go', markersize=10, label='Start')
axes[1].plot(np.log(1.5), np.log(2.0), 'r*', markersize=15, label='True (μ=1.5, σ=2.0)')
axes[1].set_xlabel('μ')
axes[1].set_ylabel('log σ')
axes[1].set_title('Parameter Trajectory in (μ, log σ) Space')
axes[1].legend()
axes[1].grid()

plt.tight_layout()
plt.show()
```

**기대값**: Natural gradient가 직선적으로 수렴 (기하적 경로); GD는 지그재그.

### 실험 3 — Reparameterization Invariance 검증

```python
# 같은 문제를 두 가지 파라미터화로 풀기
# 표준: θ = [μ, σ]
# 로그 스케일: φ = [μ, log σ]

def test_invariance():
    y_true = np.random.normal(2.0, 3.0, 1000)
    
    # Parameterization 1: [μ, σ]
    theta = np.array([0.0, 1.0])
    
    # Parameterization 2: [μ, log σ]
    phi = np.array([0.0, 0.0])  # log(1) = 0
    
    ng_direction_theta = None
    ng_direction_phi = None
    
    # Natural gradient in param 1
    grad_theta = gaussian_gradient(theta, y_true)
    F_theta = fisher_gaussian(theta)  # for [μ, log σ]
    
    # But we need Fisher for [μ, σ] parameterization
    # F_sigma = [[1/σ^2, 0], [0, 2]]  (for log σ param)
    # Under θ = [μ, σ]: d(phi)/d(theta) = [1, 0; 0, 1/σ]
    
    sigma = theta[1]
    J = np.array([[1.0, 0.0],
                  [0.0, 1.0 / sigma]])
    
    # Transform Fisher
    F_sigma_param = J.T @ fisher_gaussian(phi) @ J
    
    ng_theta = np.linalg.solve(F_sigma_param + 1e-8*np.eye(2), grad_theta)
    
    # Same problem in φ parameterization
    grad_phi = gaussian_gradient(phi, y_true)
    F_phi = fisher_gaussian(phi)
    ng_phi = np.linalg.solve(F_phi + 1e-8*np.eye(2), grad_phi)
    
    print("Natural gradient direction (θ space):", ng_theta)
    print("Natural gradient direction (φ space):", ng_phi)
    print("Should be equivalent (up to parameterization)")
    
    # Transform ng_phi back to θ space via J
    ng_phi_to_theta = J @ ng_phi
    print("φ→θ transformed:", ng_phi_to_theta)
    print("Relative difference:", np.linalg.norm(ng_theta - ng_phi_to_theta) / (np.linalg.norm(ng_theta) + 1e-8))

test_invariance()
```

**예상**: 두 파라미터화에서의 natural gradient를 변환하면 일치 → invariance 확인.

### 실험 4 — TRPO와의 연결 (Policy Gradient)

```python
# Trust Region Policy Optimization (TRPO) is natural gradient on policy
# Simplified: policy π(a|s; θ), loss = -log π_θ(a|s)

def policy_loss(theta, actions, states, advantage):
    """Policy gradient: negative log prob weighted by advantage"""
    # Simplified: π(a|s) = σ(s · θ)
    logits = states @ theta
    probs = expit(logits)
    
    # Loss: -advantage * log π
    loss = -np.mean(advantage * (actions * np.log(probs + 1e-8) + (1-actions) * np.log(1-probs + 1e-8)))
    return loss

def policy_gradient(theta, actions, states, advantage):
    eps = 1e-5
    grad = np.zeros_like(theta)
    for i in range(len(theta)):
        theta_plus = theta.copy()
        theta_plus[i] += eps
        theta_minus = theta.copy()
        theta_minus[i] -= eps
        grad[i] = (policy_loss(theta_plus, actions, states, advantage) - 
                   policy_loss(theta_minus, actions, states, advantage)) / (2 * eps)
    return grad

# Simple gridworld
np.random.seed(42)
states = np.random.randn(100, 5)
actions = np.random.binomial(1, 0.5, 100)
advantage = np.random.randn(100)

theta = np.random.randn(5) * 0.1

# Policy gradient + natural gradient (approximated as TRPO)
losses = []

for t in range(50):
    grad = policy_gradient(theta, actions, states, advantage)
    
    # Natural gradient: use empirical Fisher
    logits = states @ theta
    probs = expit(logits)
    fisher_diag = np.mean((probs * (1 - probs))[:, None] * (states ** 2), axis=0)
    
    theta = theta - 0.01 * grad / (fisher_diag + 1e-8)
    
    loss = policy_loss(theta, actions, states, advantage)
    losses.append(loss)

plt.figure(figsize=(10, 6))
plt.plot(losses, 'b-', linewidth=2)
plt.xlabel('Iteration')
plt.ylabel('Policy Loss')
plt.title('Natural Gradient in Policy Gradient (TRPO-like)')
plt.grid()
plt.show()
```

**관찰**: Natural gradient가 policy 파라미터 공간에서 KL constraint (TRPO의 핵심)를 자연스럽게 만족.

---

## 🔗 이론과 실전의 간극

### Information Geometry의 강점

1. **이론적 우아함**: KL divergence 기준 최속하강 — 확률 모델에 자연스러움
2. **Invariance**: 파라미터 재정의에 무관 — "올바른" 기하학
3. **Deep connection**: K-FAC (Ch7-03), TRPO (정책 경사)와 통합 이론

### 실전 한계

1. **Fisher 계산**: Full Fisher $O(p^2)$ → K-FAC, 대각선 근사로 우회
2. **Hyperparameter**: Damping term $\lambda I$ 도입 필요 → 추가 튜닝
3. **비모수 모델**: Fisher가 rank-deficient 가능 → regularization 필수

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Fisher Information 존재·가역 | Degenerate direction 존재 가능 |
| 로그 우도 기반 손실 | Robust loss, margin-based loss는 Fisher 다름 |
| Quadratic KL 근사 | 파라미터 변화 커지면 비정확 |
| Regularized Fisher | 추가 하이퍼파라미터 |

---

## 📌 핵심 정리

$$\boxed{\theta_{t+1} = \theta_t - \eta F(\theta_t)^{-1} \nabla L(\theta_t) \text{ — KL 공간 최속하강}}$$

$$\boxed{F(\theta) = \mathbb{E}[(\nabla_\theta \log p_\theta)(\nabla_\theta \log p_\theta)^\top] \text{ — Fisher Information}}$$

$$\boxed{\text{KL}(p_\theta \| p_{\theta+d\theta}) \approx \frac{1}{2}(d\theta)^\top F(\theta) (d\theta) \text{ — Local quadraticity}}$$

| 개념 | 설명 | 응용 |
|------|------|------|
| **Fisher metric** | KL 공간의 기하 | 확률 모델, 신경망 |
| **Natural gradient** | Fisher 가중 gradient | TRPO, PPO, Bayesian |
| **K-FAC** | Fisher의 Kronecker 근사 | 대규모 신경망 |
| **Reparameterization invariance** | 파라미터화 무관성 | 해석학적 우아함 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): Bernoulli 분포 $p(y=1|\theta) = \sigma(\theta)$에서 Fisher information은 $F = \sigma(\theta)(1-\sigma(\theta))$이다. 왜 0.5에서 최대인가?

<details>
<summary>힌트 및 해설</summary>

Fisher는 파라미터 변화에 따른 분포의 "민감성"을 나타냄. Bernoulli에서 $\sigma(0.5) = 0.5$일 때 분포가 가장 "확산"되어 있음 (최대 엔트로피). 따라서 파라미터 변화에 가장 민감 → Fisher 최대.

극단 ($\theta \to \pm\infty$)에서는 분포가 결정적 (0 또는 1) → Fisher 작음.

</details>

**문제 2** (심화): Natural gradient $F^{-1} \nabla L$이 Newton step과 다른 이유는?

<details>
<summary>힌트 및 해설</summary>

Newton: $H^{-1} \nabla L$ where $H = \nabla^2 L$ (Hessian of loss)

Natural gradient: $F^{-1} \nabla L$ where $F = \mathbb{E}[-\nabla^2 \ell]$ (expected Hessian of log-likelihood)

- Log-likelihood 기반: $L = -\ell$, 그러면 $H = -\mathbb{E}[\nabla^2 \ell] = F$ (우연히 일치)
- 하지만 일반적으로 loss가 log-likelihood가 아니면 다름
- 또한 natural gradient는 **기대값**, Newton은 **정확값**

</details>

**문제 3** (응용): Policy gradient (RL)에서 TRPO가 importance sampling 문제를 해결하기 위해 KL constraint를 쓰는데, 이것이 어떻게 natural gradient와 연결되는가?

<details>
<summary>힌트 및 해설</summary>

TRPO의 constraint: $\text{KL}(π_{\text{old}} \| π_{\text{new}}) \leq \delta$

KL 공간에서 거리를 제어 = Fisher metric 하에서 step size 제약 = natural gradient의 "신뢰 영역".

따라서 TRPO = natural gradient + constraint → 신뢰 영역 policy optimization.

</details>

---

<div align="center">

**🎉 레포의 마지막 문서입니다! 전체 학습 지도로 돌아가려면**:

| | | |
|---|---|---|
| [◀ 03. Newton, GN, K-FAC](./03-second-order-kfac.md) | [📚 README로 돌아가기](../README.md) | [🔜 다음 레포: Generalization Theory](https://github.com/iq-ai-lab/generalization-theory-deep-dive) |

</div>
