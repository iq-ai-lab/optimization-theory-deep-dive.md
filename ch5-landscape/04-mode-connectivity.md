# 04. Mode Connectivity (Garipov et al. 2018)

## 🎯 핵심 질문

- 두 개의 독립적으로 훈련된 neural network 해가 low-loss path로 연결되어 있는가?
- Bezier curve나 다각형 경로로 최소값 사이를 이동할 수 있는가?
- Mode connectivity는 loss landscape의 quasi-convexity를 의미하는가?
- 이 현상이 lottery ticket hypothesis와 어떻게 연결되는가?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

"꼭 다른 해에 도달했는데, 그 사이에 high loss barrier가 있을까?" — 이는 딥러닝 최적화의 근본적 질문이다. Garipov et al. (2018)의 "Loss Surfaces, Mode Connectivity, and Fast Ensembling"은 놀랍게도 **대부분의 해들이 low-loss path로 연결되어 있다**는 것을 보였다.

이는 Ch5-01의 "high-dim에서 saddle point가 드물다"는 이론적 관찰을 구체적 네트워크에서 확인한 것이다. 또한 **loss landscape의 quasi-convex (또는 multi-connected) 구조**를 시사하고, 앙상블 방법론과 model interpolation의 이론적 기초를 제공한다.

---

## 📐 수학적 선행 조건

- [Convex Optimization Deep Dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive): Quasi-convex, level set
- [Neural Network Theory Deep Dive](https://github.com/iq-ai-lab/neural-network-theory-deep-dive): Network architecture, parameter space
- Ch5-01: Saddle point, critical point index
- Ch5-03: Loss landscape 시각화, direction 선택

---

## 📖 직관적 이해

### Low-Loss Path의 의미

두 최소값 $\theta_A, \theta_B$가 있을 때:

$$\exists \gamma(t) : [0,1] \to \mathbb{R}^p, \ \gamma(0) = \theta_A, \ \gamma(1) = \theta_B$$

s.t.

$$\max_{t \in [0,1]} L(\gamma(t)) \lesssim L(\theta_A) + \delta$$

여기서 $\delta$는 작은 값. 즉, path를 따라 loss가 크게 증가하지 않는다.

### Parametric vs Non-parametric Interpolation

**Linear interpolation** (naive):
$$\gamma_{\text{lin}}(t) = (1-t)\theta_A + t\theta_B$$

대부분의 경우 중간에 큰 loss spike → high barrier.

**Mode-connecting curve** (Garipov et al.):
$$\gamma_{\text{Bezier}}(t) = (1-t)^3 \theta_A + 3(1-t)^2 t \mathbf{c}_1 + 3(1-t)t^2 \mathbf{c}_2 + t^3 \theta_B$$

세 개의 제어점 $\mathbf{c}_1, \mathbf{c}_2$를 최적화하면, loss barrier를 피할 수 있다.

### Quasi-Convexity와의 연결

Loss function $L$이 **quasi-convex** ⟺

$$\forall x, y, \lambda \in [0,1]: L(\lambda x + (1-\lambda)y) \leq \max(L(x), L(y))$$

Mode connectivity는 weaker condition:

$$\exists \text{path } \gamma(t) : \max_t L(\gamma(t)) \sim L(\theta_A) \text{ and } L(\theta_B)$$

즉, **approximate quasi-convexity**.

### Redundancy와의 관계

Neural network가 같은 loss를 달성하는 방법이 여러 개(redundancy) → parameter space에 "manifold of solutions" 존재.

Mode connectivity는 이 manifold가 **single connected component** 또는 **closely connected components**로 이루어져 있다는 뜻.

---

## ✏️ 엄밀한 정의·정리

### 정의 4.1 — Mode Connectivity

두 parameter sets $\theta_A, \theta_B$가 **mode-connected**하다 ⟺

$$\exists \text{continuous path } \gamma : [0,1] \to \mathbb{R}^p$$

s.t. $\gamma(0) = \theta_A$, $\gamma(1) = \theta_B$, and

$$\max_{t \in [0,1]} L(\gamma(t)) - \max(L(\theta_A), L(\theta_B)) \leq \epsilon$$

여기서 $\epsilon$ is tolerance (보통 매우 작음).

### 정의 4.2 — Bezier Curve Parametrization

3차 Bezier:
$$\gamma_B(t; \mathbf{c}_1, \mathbf{c}_2) = (1-t)^3 \theta_A + 3(1-t)^2 t \mathbf{c}_1 + 3(1-t)t^2 \mathbf{c}_2 + t^3 \theta_B$$

제어점 $\mathbf{c}_1, \mathbf{c}_2$는 최적화 변수.

### 정의 4.3 — Polygonal Path

Piecewise-linear approximation:
$$\gamma_P(t; \mathbf{v}_1, \ldots, \mathbf{v}_{K-1}) = \text{concatenate linear segments}$$

$K$개의 intermediate nodes를 통과.

### 정리 4.4 — Garipov et al. 2018: Universal Mode Connectivity

두 개의 **independently trained** models $\theta_A, \theta_B$ (같은 architecture, 다른 random seed)에 대해:

**CIFAR-10, ResNet:**
- $L(\theta_A) \approx 0.05$, $L(\theta_B) \approx 0.05$
- Linear interpolation: $\max_t L(\gamma_{\text{lin}}(t)) \approx 0.3$+ (barrier)
- Bezier: $\max_t L(\gamma_B(t)) \approx 0.06$ (낮음)

→ **대부분의 모델 쌍이 mode-connected**.

### 정리 4.5 — Lottery Ticket Hypothesis와의 연관 (Frankle–Carbin 2019)

Sparse lottery ticket $\theta_{\text{sparse}}$와 full dense model $\theta_{\text{full}}$ 사이에도 mode connectivity 존재 → sparse network가 dense network와 "같은 solution manifold"에 있다.

### 정리 4.6 — Linear Mode Connectivity (Frankle–Schwab–Morcos 2020)

더 강한 조건: 두 모델이 **linear interpolation만으로도 mode-connected** ⟺ 훈련 손실이 같은 "같은 basin"에 있다.

$$\theta_A, \theta_B \in \text{same basin} \implies L(\lambda \theta_A + (1-\lambda) \theta_B) \text{ smooth for all } \lambda$$

---

## 🔬 수학적 유도

### Bezier 제어점 최적화

목표: minimize

$$\mathcal{L}(\mathbf{c}_1, \mathbf{c}_2) := \max_{t \in [0,1]} L(\gamma_B(t; \mathbf{c}_1, \mathbf{c}_2))$$

또는 더 안정적으로:

$$\mathcal{L} = \frac{1}{K} \sum_{k=1}^K L(\gamma_B(t_k; \mathbf{c}_1, \mathbf{c}_2))$$

where $\{t_k\}$ is uniform grid.

**Optimization**:
$$(\mathbf{c}_1^*, \mathbf{c}_2^*) = \arg\min_{\mathbf{c}_1, \mathbf{c}_2} \mathcal{L}(\mathbf{c}_1, \mathbf{c}_2)$$

LBFGS 또는 Adam으로 수행 가능. 대부분 선형보다 훨씬 나은 결과.

### Linear Interpolation의 Failure Mechanism

$\gamma_{\text{lin}}(t) = (1-t)\theta_A + t\theta_B$ 일 때:

$$L(\gamma_{\text{lin}}(t)) \approx L(\theta_A) + t(L(\theta_B) - L(\theta_A)) + O(t^2) \|H\|$$

중간값 $t \approx 0.5$에서:

$$L(\gamma_{\text{lin}}(0.5)) \approx \frac{L(\theta_A) + L(\theta_B)}{2} + \text{curvature term}$$

curvature term이 크면 → high loss barrier.

**Bezier는 이를 회피**: 제어점을 "loss landscape의 골짜기"를 따라 배치하면, barrier 회피 가능.

### Quasi-Convexity의 Approximate성

High-dimensional random smooth function에서 (Dauphin et al.):

대부분의 두 점 사이에 low-cost path 존재 가능성 높음 ∝ $1 - e^{-cp}$ (ch5-01).

→ **High dimension이 자연스럽게 quasi-convex-like behavior를 유도한다**. $\square$

---

## 💻 실험 재현

### 실험 1 — Bezier Mode Connectivity

```python
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

# Simple CNN
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
    
    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.max_pool2d(x, 2)
        x = torch.relu(self.conv2(x))
        x = torch.max_pool2d(x, 2)
        x = x.reshape(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

# Generate toy data
np.random.seed(42)
torch.manual_seed(42)

n_samples = 1000
X = np.random.randn(n_samples, 1, 28, 28).astype(np.float32)
y = np.random.randint(0, 10, n_samples)

X_torch = torch.from_numpy(X)
y_torch = torch.from_numpy(y).long()

dataset = TensorDataset(X_torch, y_torch)
loader = DataLoader(dataset, batch_size=64, shuffle=True)

# Train two independent models
def train_model(seed, epochs=50):
    torch.manual_seed(seed)
    model = SimpleNet()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(epochs):
        total_loss = 0
        for x_batch, y_batch in loader:
            optimizer.zero_grad()
            pred = model(x_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x_batch)
    
    return model

print("Training model A...")
model_A = train_model(seed=42)

print("Training model B...")
model_B = train_model(seed=123)

# Helper functions
def get_flat_params(model):
    return torch.cat([p.clone().flatten() for p in model.parameters()])

def set_flat_params(model, flat_params):
    idx = 0
    for p in model.parameters():
        numel = p.numel()
        p.data = flat_params[idx:idx+numel].reshape(p.shape)
        idx += numel

def evaluate_loss(model, loader):
    criterion = nn.CrossEntropyLoss()
    total_loss = 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(x)
            loss = criterion(pred, y)
            total_loss += loss.item() * len(x)
    return total_loss / len(loader.dataset)

theta_A = get_flat_params(model_A)
theta_B = get_flat_params(model_B)

# Get initial losses
loss_A = evaluate_loss(model_A, loader)
loss_B = evaluate_loss(model_B, loader)
print(f"Loss A: {loss_A:.6f}, Loss B: {loss_B:.6f}")

# 1. Linear interpolation
def eval_path_linear(t_vals):
    losses = []
    for t in t_vals:
        theta_t = (1 - t) * theta_A + t * theta_B
        set_flat_params(model_A, theta_t)
        loss = evaluate_loss(model_A, loader)
        losses.append(loss)
    return losses

# 2. Bezier mode connectivity (optimize control points)
class BezierCurve:
    def __init__(self, theta_A, theta_B):
        self.theta_A = theta_A
        self.theta_B = theta_B
        self.c1 = nn.Parameter(0.3 * theta_A + 0.7 * theta_B)  # Initialize
        self.c2 = nn.Parameter(0.7 * theta_A + 0.3 * theta_B)
    
    def eval(self, t):
        """Cubic Bezier"""
        s = 1 - t
        return (s**3 * self.theta_A + 
                3 * s**2 * t * self.c1 + 
                3 * s * t**2 * self.c2 + 
                t**3 * self.theta_B)

bezier = BezierCurve(theta_A, theta_B)
optimizer_bezier = optim.Adam([bezier.c1, bezier.c2], lr=1e-3)

# Optimize control points
print("\nOptimizing Bezier control points...")
for opt_epoch in range(100):
    optimizer_bezier.zero_grad()
    
    # Sample points along curve
    t_samples = torch.linspace(0, 1, 5)
    losses_bezier = []
    
    for t in t_samples:
        theta_t = bezier.eval(t)
        set_flat_params(model_A, theta_t)
        loss = evaluate_loss(model_A, loader)
        losses_bezier.append(loss)
    
    loss_bezier = torch.tensor(losses_bezier).mean()
    loss_bezier.backward()
    optimizer_bezier.step()
    
    if (opt_epoch + 1) % 20 == 0:
        print(f"  Epoch {opt_epoch+1}: Max loss on curve = {max(losses_bezier):.6f}")

# Evaluate both paths
t_vals = np.linspace(0, 1, 50)
losses_lin = eval_path_linear(t_vals)

losses_bez = []
for t in t_vals:
    theta_t = bezier.eval(torch.tensor(t, dtype=torch.float32))
    set_flat_params(model_A, theta_t)
    loss = evaluate_loss(model_A, loader)
    losses_bez.append(loss)

# Plot
plt.figure(figsize=(12, 6))
plt.plot(t_vals, losses_lin, 'b-', linewidth=2, label='Linear interpolation')
plt.plot(t_vals, losses_bez, 'r-', linewidth=2, label='Bezier curve')
plt.axhline(y=loss_A, color='gray', linestyle='--', alpha=0.5, label=f'Loss A = {loss_A:.4f}')
plt.axhline(y=loss_B, color='gray', linestyle='--', alpha=0.5, label=f'Loss B = {loss_B:.4f}')
plt.xlabel('Interpolation parameter t')
plt.ylabel('Loss')
plt.title('Mode Connectivity: Linear vs Bezier')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('mode_connectivity_bezier.png', dpi=150)
plt.show()

print(f"\nLinear max loss: {max(losses_lin):.6f}")
print(f"Bezier max loss: {max(losses_bez):.6f}")
print(f"Barrier reduction: {(max(losses_lin) - max(losses_bez)):.6f}")
```

### 실험 2 — Polygonal Path (Multi-node)

```python
class PolygonalPath:
    def __init__(self, theta_A, theta_B, n_nodes=3):
        self.theta_A = theta_A
        self.theta_B = theta_B
        self.n_nodes = n_nodes
        # Initialize intermediate nodes
        self.nodes = nn.ParameterList([
            nn.Parameter(((n_nodes - i) / n_nodes) * theta_A + (i / n_nodes) * theta_B)
            for i in range(1, n_nodes)
        ])
    
    def eval(self, t):
        """Piecewise linear"""
        all_nodes = [self.theta_A] + list(self.nodes) + [self.theta_B]
        segment = min(int(t * len(all_nodes)), len(all_nodes) - 2)
        local_t = (t * len(all_nodes)) - segment
        
        return ((1 - local_t) * all_nodes[segment] + 
                local_t * all_nodes[segment + 1])

# Optimize polygonal path
polygon = PolygonalPath(theta_A, theta_B, n_nodes=5)
optimizer_poly = optim.Adam(polygon.nodes.parameters(), lr=1e-3)

print("Optimizing polygonal path...")
for opt_epoch in range(100):
    optimizer_poly.zero_grad()
    
    t_samples = torch.linspace(0, 1, 10)
    losses_poly = []
    
    for t in t_samples:
        theta_t = polygon.eval(t)
        set_flat_params(model_A, theta_t)
        loss = evaluate_loss(model_A, loader)
        losses_poly.append(loss)
    
    loss_poly = torch.tensor(losses_poly).mean()
    loss_poly.backward()
    optimizer_poly.step()
    
    if (opt_epoch + 1) % 20 == 0:
        print(f"  Epoch {opt_epoch+1}: Max loss on path = {max(losses_poly):.6f}")

# Evaluate polygonal path
losses_poly_eval = []
for t in t_vals:
    theta_t = polygon.eval(torch.tensor(t, dtype=torch.float32))
    set_flat_params(model_A, theta_t)
    loss = evaluate_loss(model_A, loader)
    losses_poly_eval.append(loss)

# Compare all three
plt.figure(figsize=(12, 6))
plt.plot(t_vals, losses_lin, 'b-', linewidth=2, label='Linear', alpha=0.7)
plt.plot(t_vals, losses_bez, 'r-', linewidth=2, label='Bezier', alpha=0.7)
plt.plot(t_vals, losses_poly_eval, 'g-', linewidth=2, label='Polygonal (5 nodes)', alpha=0.7)
plt.xlabel('Path parameter t')
plt.ylabel('Loss')
plt.title('Mode Connectivity: Multiple Path Types')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('mode_connectivity_comparison.png', dpi=150)
plt.show()
```

### 실험 3 — Linear Mode Connectivity Test

```python
# Check if two models are linearly mode-connected
def is_linearly_connected(theta_A, theta_B, loss_fn, threshold=0.1):
    """
    Check if linear path has low barrier
    """
    t_vals = np.linspace(0, 1, 11)
    losses = eval_path_linear(t_vals)
    max_loss = max(losses)
    min_loss = min(losses[0], losses[-1])
    barrier = max_loss - min_loss
    
    return barrier < threshold, barrier

is_linear, barrier = is_linearly_connected(theta_A, theta_B, None)
print(f"\nLinear connectivity: {is_linear} (barrier: {barrier:.6f})")

# Measure "basin similarity"
# If two models are in similar basins, linear should work better
similar_seed_A = train_model(seed=42)
similar_seed_B = train_model(seed=41)  # Close seed

different_seed_A = train_model(seed=42)
different_seed_B = train_model(seed=999)  # Far seed

theta_similar_A = get_flat_params(similar_seed_A)
theta_similar_B = get_flat_params(similar_seed_B)
theta_diff_A = get_flat_params(different_seed_A)
theta_diff_B = get_flat_params(different_seed_B)

losses_similar = eval_path_linear_between(theta_similar_A, theta_similar_B)
losses_diff = eval_path_linear_between(theta_diff_A, theta_diff_B)

print(f"\nSimilar seed barrier: {max(losses_similar):.6f}")
print(f"Different seed barrier: {max(losses_diff):.6f}")
```

---

## 🔗 이론과 실전의 간극

### Mode Connectivity의 Implications

1. **Ensemble이 왜 작동하는가**: 낮은 loss를 가진 모델들이 parameter space에서 연결되어 있으므로, 그들의 평균/투표도 합리적 성능을 가진다.

2. **Lottery Ticket의 정당성**: Sparse subnetwork가 full network와 mode-connected → 같은 "loss minimum"의 다른 표현.

3. **Transfer Learning**: 사전훈련 모델과 미세조정 모델 사이의 연속적 변환 가능.

### 실전 한계

- Mode connectivity는 존재하지만, path상의 loss drop이 클 수 있음 (중간에 0.3까지 증가)
- Test set에서는 다를 수 있음
- 큰 모델에서는 연산 비용 증가

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| 두 모델이 독립적으로 훈련됨 | 다른 architecture 간에는 미검증 |
| Convex path가 존재 | Path상에 loss drop 가능 (non-monotonic) |
| Bezier가 최적 | Higher-order parametrization 가능 |
| Train loss = test loss | Generalization gap 존재 가능 |

---

## 📌 핵심 정리

$$\boxed{\theta_A, \theta_B \text{ connected by low-loss path} \implies \text{Quasi-convex-like behavior}}$$

$$\boxed{\gamma_{\text{Bezier}}(t; \mathbf{c}_1^*, \mathbf{c}_2^*) : \max_t L \lesssim L(\theta_A) + \epsilon}$$

| 개념 | 의미 |
|------|------|
| **Mode** | Loss landscape 내 저손실 영역 |
| **Mode Connectivity** | 두 모드가 low-loss path로 연결됨 |
| **Linear Mode** | Linear interpolation만으로도 connected |
| **Bezier Path** | 제어점으로 최적화된 곡선 경로 |
| **Quasi-convexity** | High-dim에서 자연스러운 approximate property |

---

## 🤔 생각해볼 문제

**문제 1** (기초): Linear interpolation $\gamma(t) = (1-t)\theta_A + t\theta_B$가 중간에 high loss를 갖는 이유를 직관적으로 설명하라.

<details>
<summary>힌트 및 해설</summary>

Linear interpolation은 parameter space에서의 직선. 하지만 두 모델 $\theta_A, \theta_B$가 같은 loss를 갖더라도, 그들의 **활성화 패턴(activation patterns)** 또는 **gradient 방향**이 다를 수 있다.

중간값에서는 "섞인" activation pattern → 데이터를 제대로 분류하지 못함 → high loss.

Bezier는 parameter space에서 "곡선"을 따라 가므로, loss landscape의 골짜기를 더 잘 따라갈 수 있다.

</details>

**문제 2** (심화): Bezier 곡선의 제어점 $\mathbf{c}_1, \mathbf{c}_2$를 최적화할 때, initialization이 중요한 이유는 무엇인가?

<details>
<summary>힌트 및 해설</summary>

$\mathcal{L}(\mathbf{c}_1, \mathbf{c}_2) = \max_t L(\gamma_B(t; \mathbf{c}_1, \mathbf{c}_2))$는 non-convex optimization 문제다.

**Bad initialization** (예: random): local minimum이 많음, high barrier 유지.

**Good initialization** (예: $\mathbf{c}_1 \approx 0.3\theta_A + 0.7\theta_B$): 곡선이 이미 두 점 사이의 "대략적 경로"에서 시작 → 최적화가 valley를 찾기 쉬움.

</details>

**問題 3** (이론-실전): Mode connectivity가 존재한다면, SGD가 왜 두 모드 중 "하나"만 찾을까? 즉, 훈련 중에 mode 사이를 오가지 않는 이유는?

<details>
<summary>힌트 및 해설</summary>

**Phase transition**: 초기 단계에서는 mode들이 분리되지 않은 상태(high loss region). 훈련 진행되면서 특정 mode로 빨려 들어감(saddle point 탈출).

한번 mode에 도달하면, 그 mode는 **local basin of attraction**을 형성 → SGD 노이즈로도 탈출 어려움 (barrier 너무 높음).

따라서 초기화에 따라 어느 mode에 수렴할지 결정됨 (implicit bias).

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ ./03-landscape-viz.md](./03-landscape-viz.md) | [📚 README로 돌아가기](../README.md) | [05. Neural Tangent Kernel과 Lazy Regime ▶](./05-ntk-lazy.md) |

</div>
