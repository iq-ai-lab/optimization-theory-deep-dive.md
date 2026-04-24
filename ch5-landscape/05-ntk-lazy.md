# 05. Neural Tangent Kernel과 Lazy Regime

## 🎯 핵심 질문

- 무한폭 신경망에서 훈련 중 weight가 얼마나 움직이는가?
- NTK parametrization에서 loss landscape가 어떻게 단순화되는가?
- "Lazy regime"이란 무엇이고, 이것이 언제 성립하는가?
- NTK가 일반화 이론과 loss landscape를 어떻게 연결하는가?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

Neural Tangent Kernel (Jacot et al. 2018)은 현대 딥러닝 이론의 획기적 발견이다. **무한폭 극한**에서 neural network가 kernel method처럼 행동한다는 것을 보였고, 특히 **lazy regime**에서 weight 변화가 무시할 수 있을 정도로 작다는 것을 밝혔다.

이는 Ch5-01~04의 기하학적 landscape 분석과 직관적으로 상충해 보인다: "Saddle point 탈출? Flat minima? Mode connectivity?"가 맞다면, weight가 왜 거의 움직이지 않는가?

답은 **"두 regime의 공존"**: 초기화 근처에서는 NTK 근사가 좋고, training이 진행되면 feature learning이 나타난다. 이를 이해하는 것이 현대 딥러닝 일반화 이론의 핵심이다.

---

## 📐 수학적 선행 조건

- [Kernel Methods Deep Dive](https://github.com/iq-ai-lab/kernel-methods-deep-dive): Kernel trick, RKHS
- [Linear Algebra Deep Dive](https://github.com/iq-ai-lab/linear-algebra-deep-dive): Eigenvalue decomposition, spectral norm
- [Probability Theory Deep Dive](https://github.com/iq-ai-lab/probability-theory-deep-dive): Concentration, Gaussian processes
- Ch2-01, 02: Gradient descent, convergence analysis
- Ch5-01: Loss landscape, critical point

---

## 📖 직관적 이해

### Lazy Regime의 직관

**Full-training regime**: Weight $\theta$가 크게 변함 → 네트워크 함수 $f(x; \theta)$ 형태도 크게 변함 → nonlinear 최적화.

**Lazy regime**: Learning rate이 작거나 width가 크면, 초기화 $\theta_0$ 근처에서:

$$\theta_t = \theta_0 + O(1/\sqrt{n}) \quad \text{(훈련 중)}$$

따라서 함수는:

$$f(x; \theta_t) \approx f(x; \theta_0) + \nabla_\theta f(x; \theta_0)^\top (\theta_t - \theta_0) = \text{linear in } \theta$$

→ **Kernel method와 동일**.

### Neural Tangent Kernel 정의

무한폭 한계 $m \to \infty$에서, layer $\ell$의 넓이 $m_\ell \to \infty$이면:

$$K(x, x') := \lim_{m \to \infty} \frac{\partial f(x; \theta)}{\partial \theta} \frac{\partial f(x'; \theta)}{\partial \theta}^\top$$

이를 **Neural Tangent Kernel matrix**라 한다. Shape: $(n \times n)$.

초기화에서:

$$K(x_i, x_j) = \text{(deterministic, } m \to \infty \text{)}$$

### Lazy Training Dynamics

Lazy regime에서:

$$\dot{\theta}_t = -\eta \nabla_\theta L(\theta_t)$$

$$L(\theta_t) = \frac{1}{2} \|f(X; \theta_t) - y\|^2$$

Taylor expansion:

$$f(x; \theta_t) \approx f(x; \theta_0) + K(x, X)^\top (\theta_t - \theta_0)$$

따라서:

$$\dot{f}_t = -\eta K K^\top (f_t - y)$$

이는 **ODE로서 kernel gradient descent**와 동일.

### Feature Learning vs Lazy

**Lazy regime이 아닐 때** (feature learning):
- Weight change가 크다: $\|\theta_t - \theta_0\| = O(1)$
- Kernel $K(x, x')$도 change
- Neural network = non-linear learner (expressivity ↑)

**Lazy regime일 때**:
- Weight change 작다: $\|\theta_t - \theta_0\| = O(1/\sqrt{n})$
- Kernel $K$ fixed
- Neural network = kernel method (expressivity 제한)

---

## ✏️ 엄밀한 정의·정리

### 정의 5.1 — Neural Tangent Kernel

Network $f(x; \theta) : \mathbb{R}^{d_{\text{in}}} \to \mathbb{R}^{d_{\text{out}}}$에 대해:

$$\Theta(x, x') := \frac{\partial f(x; \theta)}{\partial \theta} \left( \frac{\partial f(x'; \theta)}{\partial \theta} \right)^\top \bigg|_{\theta=\theta_0}$$

NTK matrix:

$$K_n := [\Theta(x_i, x_j)]_{i,j=1}^n \in \mathbb{R}^{n \times n}$$

**Lazy regime**: $K_n$ 수렴하고 fixed (as $m \to \infty$).

### 정의 5.2 — Lazy Training Regime

$$\|\theta_t - \theta_0\|_\infty \leq \delta, \quad \delta = o(1) \quad \text{(as width } m \to \infty \text{)}$$

이 조건에서, loss landscape의 기울기:

$$\nabla_\theta L(\theta_t) \approx \nabla_\theta L(\theta_0) - K_n (\theta_t - \theta_0)$$

즉, **linear in perturbation**.

### 정리 5.3 — Infinite-Width NTK Convergence (Jacot et al. 2018)

1-hidden-layer ReLU network with $m$ neurons:

$$f(x; \theta) = \frac{1}{\sqrt{m}} \sum_{i=1}^m a_i \sigma(b_i^\top x + c_i)$$

Initialize $a_i \sim \mathcal{N}(0, 1)$, $b_i, c_i \sim \mathcal{N}(0, I)$.

As $m \to \infty$, $K_m(x, x')$ converges in probability to deterministic limit:

$$K_\infty(x, x') = \mathbb{E}_{b,c}[\sigma(b^\top x + c) \sigma(b^\top x' + c)]$$

(expectation over initialization distribution).

### 정리 5.4 — Chizat–Oyallon–Bach 2019: Weight Distance in Lazy Regime

조건: Learning rate $\eta = O(1)$, width $m = \Omega(n^2)$ 이상.

Training 중:

$$\|\theta_t - \theta_0\|_\infty \leq O(1 / \sqrt{n})$$

더 나아가, loss decay:

$$L(t) \lesssim \exp(-\eta \lambda_{\min}(K_n) \cdot t)$$

여기서 $\lambda_{\min}(K_n)$ = kernel matrix의 최소 eigenvalue (positive).

### 정리 5.5 — NTK Approximation Error

$$\|f(x; \theta_t) - (f(x; \theta_0) + K(x, X) (\theta_t - \theta_0))\| \leq O(\|\theta_t - \theta_0\|^2)$$

Lazy regime ($\|\theta_t - \theta_0\| = O(1/\sqrt{n})$)에서:

$$\text{approximation error} = O(1/n)$$

---

## 🔬 수학적 유도

### 무한폭 극한의 NTK

$m$-dimensional hidden layer, He initialization:

$$f^{(m)}(x; \theta) = \frac{1}{\sqrt{m}} a^\top \sigma(W x)$$

where $W \in \mathbb{R}^{m \times d}$, $a \in \mathbb{R}^m$.

Gradient:

$$\frac{\partial f^{(m)}}{\partial W} = \frac{1}{\sqrt{m}} a \sigma'(Wx) x^\top$$

Gram matrix:

$$K^{(m)}_{ij} = \frac{1}{m} a^\top \sigma'(Wx_i) \sigma'(Wx_j) a x_i x_j^\top$$

As $m \to \infty$, $a/\sqrt{m} \approx \mathcal{N}(0, 1)$:

$$\mathbb{E}[K^{(m)}] = \mathbb{E}[\sigma'(W x_i) \sigma'(W x_j)] x_i x_j^\top + \text{(higher-order terms)}$$

First-order term이 dominant → **deterministic limit**.

### Lazy Training with NTK

Loss:

$$L(\theta_t) = \frac{1}{2} \|f(X; \theta_t) - y\|^2$$

Taylor near $\theta_0$:

$$L(\theta_t) \approx L(\theta_0) + \nabla_\theta L(\theta_0)^\top (\theta_t - \theta_0) + \frac{1}{2} (\theta_t - \theta_0)^\top H (\theta_t - \theta_0)$$

where Hessian $H \approx K_n K_n^\top$ (in lazy regime).

Gradient descent:

$$\dot{\theta}_t = -\eta \nabla_\theta L = -\eta K_n (f(X; \theta_t) - y)$$

이는:

$$\ddot{f}_t = -\eta K_n K_n^\top (f_t - y)$$

Eigenvalue decomposition $K_n = U \Lambda U^\top$:

$$f_t(k) = f_0(k) + y(k) (1 - e^{-\eta \lambda_k t})$$

각 eigenmode $k$는 exponential decay with rate $\eta \lambda_k$. $\square$

---

## 💻 실험 재현

### 실험 1 — Width vs NTK Convergence

```python
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

# ReLU network with varying width
def create_network(width, input_dim=10, output_dim=1):
    return nn.Sequential(
        nn.Linear(input_dim, width),
        nn.ReLU(),
        nn.Linear(width, output_dim)
    )

# Data
np.random.seed(42)
torch.manual_seed(42)
n_samples = 100
input_dim = 10
X = np.random.randn(n_samples, input_dim).astype(np.float32)
y = (X[:, 0] > 0).astype(np.float32).reshape(-1, 1)

X_torch = torch.from_numpy(X)
y_torch = torch.from_numpy(y)

# Compute NTK at initialization
def compute_ntk(model, X):
    """
    Compute Neural Tangent Kernel matrix: Θ(x_i, x_j) = <∇_θ f(x_i;θ), ∇_θ f(x_j;θ)>
    
    **중요**: NTK는 **파라미터 θ에 대한** Jacobian으로 정의된다.
    K_ij = ∑_output_dim ∑_params (∂f_out(x_i;θ)/∂θ_k) * (∂f_out(x_j;θ)/∂θ_k)
    """
    n = len(X)
    
    X_t = X.clone() if isinstance(X, torch.Tensor) else torch.from_numpy(X).float()
    
    # Step 1: 각 sample에 대해 parameter에 대한 Jacobian 계산
    # 형태: 각 sample마다 (output_dim, n_params) 행렬
    params = list(model.parameters())
    n_params = sum(p.numel() for p in params)
    
    jacobians = []
    for i in range(n):
        x_i = X_t[i:i+1]
        output = model(x_i)  # shape: (1, output_dim)
        output_dim = output.shape[1]
        
        # 각 output element에 대해 parameter gradient 계산
        J_i = []
        for j in range(output_dim):
            # f_j(x_i; θ)의 θ에 대한 gradient (∇_θ f_j)
            grads = torch.autograd.grad(
                output[0, j], params,
                retain_graph=(j < output_dim - 1),
                create_graph=False
            )
            grad_flat = torch.cat([g.reshape(-1) for g in grads])
            J_i.append(grad_flat)
        
        J_i = torch.stack(J_i)  # shape: (output_dim, n_params)
        jacobians.append(J_i)
    
    # Step 2: NTK matrix K_ij = Frobenius inner product <J_i, J_j>
    K = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            # K_ij = ∑_output ∑_params J_i[output,param] * J_j[output,param]
            K[i, j] = torch.sum(jacobians[i] * jacobians[j]).item()
    
    return K

widths = [32, 64, 128, 256, 512]
ntk_norms = []
ntk_conds = []  # condition numbers

for width in widths:
    torch.manual_seed(42)
    model = create_network(width, input_dim=input_dim)
    
    # Compute NTK
    K = compute_ntk(model, X_torch)
    
    # Properties
    norm = np.linalg.norm(K, 'fro')
    cond = np.linalg.cond(K)
    
    ntk_norms.append(norm)
    ntk_conds.append(cond)
    
    print(f"Width {width:3d}: NTK Frobenius norm = {norm:.4f}, condition = {cond:.2e}")

# Plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(widths, ntk_norms, 'bo-', markersize=8, linewidth=2)
axes[0].set_xlabel('Network Width')
axes[0].set_ylabel('NTK Frobenius Norm')
axes[0].set_title('NTK Norm Convergence (Infinite-Width Limit)')
axes[0].grid(True, alpha=0.3)

axes[1].loglog(widths, ntk_conds, 'rs-', markersize=8, linewidth=2)
axes[1].set_xlabel('Network Width')
axes[1].set_ylabel('NTK Condition Number')
axes[1].set_title('NTK Conditioning (should stabilize)')
axes[1].grid(True, alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('ntk_convergence.png', dpi=150)
plt.show()
```

### 실험 2 — Weight Distance in Lazy Regime

```python
# Train with different widths and measure ||θ_t - θ_0||_∞
def train_and_measure_drift(width, epochs=100, lr=0.01):
    torch.manual_seed(42)
    
    model = create_network(width, input_dim=input_dim)
    optimizer = optim.SGD(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    # Save initial parameters
    theta_0 = torch.cat([p.clone().reshape(-1) for p in model.parameters()])
    
    weight_drifts = []
    losses = []
    
    dataset = TensorDataset(X_torch, y_torch)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    for epoch in range(epochs):
        total_loss = 0
        for x_batch, y_batch in loader:
            optimizer.zero_grad()
            pred = model(x_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x_batch)
        
        # Measure drift
        theta_t = torch.cat([p.clone().reshape(-1) for p in model.parameters()])
        drift = torch.max(torch.abs(theta_t - theta_0)).item()
        weight_drifts.append(drift)
        losses.append(total_loss / n_samples)
    
    return weight_drifts, losses

# Train with different widths
widths_train = [32, 64, 128, 256]
results = {}

for width in widths_train:
    print(f"Training width={width}...")
    drifts, losses = train_and_measure_drift(width, epochs=100, lr=0.01)
    results[width] = {'drifts': drifts, 'losses': losses}

# Plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for width in widths_train:
    axes[0].plot(results[width]['drifts'], label=f'Width={width}', linewidth=2)

axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Max Weight Drift ||θ_t - θ_0||_∞')
axes[0].set_title('Weight Movement: Lazy Regime (drift → O(1/√n))')
axes[0].legend()
axes[0].grid(True, alpha=0.3)
axes[0].set_yscale('log')

for width in widths_train:
    axes[1].semilogy(results[width]['losses'], label=f'Width={width}', linewidth=2)

axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Training Loss')
axes[1].set_title('Loss Decay (should be faster for large width)')
axes[1].legend()
axes[1].grid(True, alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('lazy_regime_drift.png', dpi=150)
plt.show()

# Analyze scaling
print("\n=== Weight Drift Analysis ===")
final_drifts = [results[w]['drifts'][-1] for w in widths_train]
for w, d in zip(widths_train, final_drifts):
    print(f"Width {w:3d}: final drift = {d:.6f}, ~1/√n = {1/np.sqrt(w):.6f}")
```

### 실험 3 — NTK Prediction vs Actual Loss

```python
# Compare actual gradient descent with NTK prediction
def ntk_prediction(K, y, lr=0.01, steps=100):
    """
    Predict loss trajectory using NTK: ḟ = -η K K^T (f - y)
    """
    f_init = np.zeros_like(y)
    
    # Eigendecomposition
    evals, evecs = np.linalg.eigh(K)
    
    f_traj = [f_init.copy()]
    
    for step in range(steps):
        # Update: f_{t+1} = f_t - η K K^T (f_t - y)
        grad = K @ (f_traj[-1] - y)
        f_new = f_traj[-1] - lr * grad
        f_traj.append(f_new)
    
    losses_ntk = [0.5 * np.sum((f - y)**2) for f in f_traj]
    return losses_ntk

# Train actual network with large width
torch.manual_seed(42)
wide_model = create_network(512, input_dim=input_dim)
optimizer = optim.SGD(wide_model.parameters(), lr=0.01)
criterion = nn.MSELoss(reduction='mean')

# Compute NTK at init
K = compute_ntk(wide_model, X_torch)
K_normalized = K / np.linalg.norm(K, 'fro')  # Normalize

# Save init output
with torch.no_grad():
    f_init_actual = wide_model(X_torch).detach().numpy().flatten()

y_np = y_torch.numpy().flatten()

# Train and collect loss trajectory
actual_losses = []
dataset = TensorDataset(X_torch, y_torch)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

for epoch in range(100):
    total_loss = 0
    for x_batch, y_batch in loader:
        optimizer.zero_grad()
        pred = wide_model(x_batch)
        loss = criterion(pred, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(x_batch)
    
    actual_losses.append(total_loss / n_samples)

# NTK prediction
ntk_losses = ntk_prediction(K, y_np, lr=0.01, steps=100)

# Plot comparison
plt.figure(figsize=(12, 6))
plt.semilogy(actual_losses, 'b-', linewidth=2, label='Actual NN (width=512)')
plt.semilogy(ntk_losses, 'r--', linewidth=2, label='NTK Prediction')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title('Neural Network vs NTK Prediction (Lazy Regime)')
plt.legend()
plt.grid(True, alpha=0.3, which='both')
plt.tight_layout()
plt.savefig('ntk_prediction.png', dpi=150)
plt.show()

print(f"\nFinal actual loss: {actual_losses[-1]:.6f}")
print(f"Final NTK loss:    {ntk_losses[-1]:.6f}")
print(f"Relative error:    {abs(actual_losses[-1] - ntk_losses[-1]) / (actual_losses[-1] + 1e-8):.2%}")
```

---

## 🔗 이론과 실전의 간극

### Lazy Regime의 현실성

1. **무한폭이 아님**: 실제 신경망은 finite width. NTK 근사는 $m \approx n^2$ 정도에서 좋음 (매우 큼).

2. **Feature learning이 일어남**: 충분히 훈련되면 weight가 크게 변하고, lazy regime을 탈출함.

3. **학습률 의존성**: Small learning rate일 때만 lazy regime 성립. 일반적인 learning rate에서는 feature learning.

### 현대적 해석

**Lazy와 Feature Learning의 공존**:
- 초기: NTK regime, loss는 빨리 감소 (kernel method efficiency)
- 중기: 전이 구간, feature 생성
- 후기: Overfitted regime

대부분의 실전 훈련은 초기 NTK phase와 중기 feature learning을 모두 거친다.

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Infinite width $m \to \infty$ | Practical $m \approx n^2$ 필요 |
| Small learning rate | Large $\eta$에서는 feature learning |
| Continuous time | Discrete step의 momentum, adaptive method 미반영 |
| Specific initialization | ReLU He init. specific; 다른 init은 다름 |
| Scalar output | Multi-output, classification는 more complex |

---

## 📌 핵심 정리

$$\boxed{f(x; \theta_t) \approx f(x; \theta_0) + \Theta(x, X)(\theta_t - \theta_0), \quad \|\theta_t - \theta_0\| = O(1/\sqrt{n})}$$

$$\boxed{\text{NTK matrix } K_n : L(t) \lesssim \exp(-\eta \lambda_{\min}(K_n) t)}$$

| 개념 | 의미 |
|------|------|
| **NTK** | Infinite-width limit에서 weight와 function의 관계 |
| **Lazy Regime** | Weight change 무시할 수준, kernel method처럼 행동 |
| **Feature Learning** | Weight change 크면, non-linear feature 학습 |
| **NTK Approximation** | $f(\theta) \approx f(\theta_0) + K \Delta\theta$ |
| **Convergence Rate** | $\exp(-\lambda_{\min}(K) t)$, kernel의 spectral property에 의존 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): NTK matrix $K \in \mathbb{R}^{n \times n}$의 rank는 무엇인가? 어떤 조건에서 full rank인가?

<details>
<summary>힌트 및 해설</summary>

NTK rank는 network의 **parameter 수**와 **data dimension**에 의존.

최대: $\min(n, p)$ (n=sample, p=parameter).

Full rank 조건: $p \geq n$ (충분한 capacity) + initialization diversity.

실제로 wide network는 $p \gg n$이므로 거의 full rank.

</details>

**문제 2** (심화): Lazy regime에서 loss가 exponential decay하는 이유를 eigenmode 관점에서 설명하라.

<details>
<summary>힌트 및 해설</summary>

NTK gradient descent의 dynamics:

$$\dot{f}_t = -\eta K K^\top (f_t - y)$$

Eigendecomposition: $K = U \Lambda U^\top$ (Gram matrix는 positive semi-definite).

Each eigenmode $u_k$에서:

$$\dot{(u_k^\top f_t)} = -\eta \lambda_k^2 (u_k^\top f_t - u_k^\top y)$$

→ First-order ODE with decay rate $\eta \lambda_k^2$.

따라서 가장 느린 mode는 $\lambda_{\min}^2$로 결정 → exponential decay.

</details>

**問題 3** (이론-실전): 실전에서 "lazy regime 가정"을 확인하려면 어떻게 해야 할까? 즉, network가 실제로 lazy하게 훈련되는지 검증하는 방법을 제시하라.

<details>
<summary>힌트 및 해설</summary>

**검증 방법**:

1. **Weight drift 측정**: $\max_t \|\theta_t - \theta_0\|_\infty$ 추적. $O(1/\sqrt{n})$이면 lazy.

2. **NTK 안정성**: Training 중 NTK 재계산. Fixed이면 lazy (변하면 feature learning).

3. **Prediction accuracy**: NTK 기반 loss 예측이 실제 loss와 match하는지 확인.

4. **Width scaling**: Width 증가시켜서 convergence pattern 관찰. Lazy는 width-independent하게 수렴 속도 개선.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ ./04-mode-connectivity.md](./04-mode-connectivity.md) | [📚 README로 돌아가기](../README.md) | [다음 Chapter ▶](../ch6-lr-scheduling/01-fixed-vs-decay.md) |

</div>
