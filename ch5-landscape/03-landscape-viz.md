# 03. Loss Landscape 시각화 (Li et al. 2018)

## 🎯 핵심 질문

- 고차원 loss landscape를 2D에 시각화할 때 어떤 방법이 representative한가?
- Filter normalization이 ReLU scale 문제를 어떻게 해결하는가?
- ResNet skip connection이 landscape를 smooth하게 만드는 정량적 증거는 무엇인가?
- BatchNorm이 optimization을 돕는 메커니즘은 무엇인가?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

Loss landscape를 **직접 시각화**하는 것은 기계 학습 직관을 기르는 가장 강력한 도구다. Li et al. (2018)의 "Visualizing the Loss Landscape of Neural Nets"는 단순하지만 영향력 있는 논문으로, 2D projection 기법을 통해 깊은 네트워크가 왜 실제로 훈련되는지를 보여줄 수 있다.

특히 **필터 정규화(filter normalization)**를 통해 ReLU의 scale ambiguity 문제를 해결하면서도, 구조적 특성(skip connection, BatchNorm)이 landscape smoothness에 미치는 영향을 정량적으로 비교할 수 있다. 이는 ch5-01의 이론과 실제 deep network의 괴리를 연결한다.

---

## 📐 수학적 선행 조건

- [Linear Algebra Deep Dive](https://github.com/iq-ai-lab/linear-algebra-deep-dive): 부공간, orthogonal projection, Frobenius norm
- [Neural Network Theory Deep Dive](https://github.com/iq-ai-lab/neural-network-theory-deep-dive): ReLU, skip connection, BatchNorm 구조
- Ch5-01: Hessian eigenvalue, landscape structure
- Ch5-02: Flat vs sharp minima, sharpness 정의

---

## 📖 직관적 이해

### 고차원에서 2D로의 Projection

$p$-차원 parameter space에서의 loss landscape:

$$L(\theta) : \mathbb{R}^p \to \mathbb{R}$$

이를 2D로 시각화하기 위해 두 개의 방향 $d_1, d_2 \in \mathbb{R}^p$를 선택하고:

$$L(\theta^* + \alpha d_1 + \beta d_2)$$

를 $(\alpha, \beta)$ 평면에 시각화. 선택한 방향이 landscape의 대표적 양상을 포착해야 한다.

### Random Projection의 문제

단순히 random orthogonal $d_1, d_2$를 선택하면:
- 대부분의 landscape 정보가 high-order 방향에 "숨음"
- 시각화된 landscape가 매우 험하게 보임
- 실제 최적화 경로(SGD trajectory)와 무관

### PCA와 Mean-centered Direction

개선된 접근:

1. **Trained solution에서 출발**: $\theta^*$ 또는 여러 수렴점들
2. **Initialization 방향** 또는 **훈련 궤적**을 첫 번째 축으로 사용
3. **Random orthogonal 방향**을 두 번째 축으로 사용

이렇게 하면 "SGD가 실제로 이동하는" 방향이 visible해진다.

### Filter Normalization

ReLU network에서 문제: weight rescaling $W_l \to \sigma W_l$가 activation magnitude를 바꾼다.

**해결책**: 각 필터별로 정규화:

$$\bar{d} := d / \|d\|_F \quad \text{(Frobenius norm)}$$

혹은 parameter norm으로 정규화:

$$\text{distance} := \alpha \frac{\|d_1\|_2}{\|\theta^*\|_2}, \quad \text{step size = } \|d_1\|_2$$

이러면 visualization이 architecture-invariant하게 된다.

### Landscape Smoothness의 정량화

두 가지 척도:

1. **Sharpness**: $\max_i |\lambda_i|$ (Hessian eigenvalue)
2. **Roughness**: gradient norm 변화율, curvature의 variance

---

## ✏️ 엄밀한 정의·정리

### 정의 3.1 — 1D Loss Profile

최소값 $\theta^*$에서 방향 $d \in \mathbb{R}^p$ ($\|d\|_2 = 1$)로의 loss profile:

$$L_d(t) := L(\theta^* + t \cdot d)$$

이는 1D curve. 최소값 근처의 curvature:

$$\kappa_d := L_d''(0) = d^\top H(\theta^*) d$$

### 정의 3.2 — 2D Loss Landscape

두 방향 $d_1, d_2$ ($\|d_1\|, \|d_2\| = 1$)에 대한 2D surface:

$$L_{2D}(\alpha, \beta) := L(\theta^* + \alpha d_1 + \beta d_2)$$

Visualization: contour plot 또는 3D surface.

### 정의 3.3 — Filter Normalization

Parameter vector $\theta$를 layer index로 분해: $\theta = [\theta^{(1)}, \ldots, \theta^{(L)}]$.

각 layer별 정규화:

$$\tilde{\theta}^{(l)} := \theta^{(l)} / \|\theta^{(l)}\|_F$$

혹은 weight-magnitude-normalized step:

$$\text{step}_{\text{norm}} := \text{step} \cdot \frac{\|\theta^*\|_F}{\|d\|_F}$$

### 정리 3.4 — Li et al. 2018: ResNet vs Vanilla CNN

같은 크기 CNN과 ResNet을 ImageNet에서 훈련한 후, 초기화에서 최종 weight까지의 경로로 visualization:

| 구조 | Valley width | Sharpness | Landscape smoothness |
|------|----------|----------|---|
| Vanilla CNN | Narrow | High | Rough |
| ResNet-50 | Wide | Low | Smooth |

→ **Skip connection이 landscape를 democratize한다** (덜 가파름).

### 정리 3.5 — BatchNorm의 Landscape 효과 (Santurkar et al. 2018)

Network $f_\theta$에 BatchNorm 추가하면:

$$\mathbb{E}_{\text{batch}}[\|\nabla_\theta L\|_2^2] \text{ 감소}$$

더 중요하게, loss Hessian의 condition number:

$$\kappa(H) := \frac{\lambda_{\max}}{\lambda_{\min}} \text{ 감소}$$

결과: gradient descent가 더 빨리 수렴 (더 smooth landscape).

### 정리 3.6 — 1D Sharpness 추정

방향 $d$에서의 second derivative:

$$L_d''(0) = d^\top H d$$

Sampling-based 추정 (finite difference):

$$\hat{\kappa}_d := \frac{L_d(\epsilon) - 2L_d(0) + L_d(-\epsilon)}{2\epsilon^2}$$

---

## 🔬 수학적 유도

### Filter Normalization의 필요성

ReLU network: $h_l = \text{ReLU}(W_l h_{l-1})$.

Weight rescaling $W_l \to \sigma W_l$ (다른 layer는 고정):

$$h_l = \text{ReLU}(\sigma W_l h_{l-1}) = \text{ReLU}(\sigma \cdot (\text{prev}))$$

이는 activation magnitude를 $\sigma$배로 변화시키고, 따라서 downstream gradient도 영향.

**Filter normalization**: 
$$\bar{d} = \frac{d}{\|W_l\|_F + \delta \| \text{prev layers}\|_F}$$

이렇게 하면 visualization이 weight scale에 불변.

### Hessian Condition Number와 BatchNorm

Santurkar et al. (2018):

BatchNorm 없이: $\kappa(H) = O(1/\epsilon)$ ($\epsilon$ = small eigenvalue)

BatchNorm 있음: $\kappa(H) = O(1)$ (near-constant)

**Implication**: Gradient descent step size가 BatchNorm으로 안정화 → landscape가 "더 convex-like".

### 2D Visualization 해석

$d_1$: 초기화에서 최종 weight로의 방향
$$d_1 = \frac{\theta_{\text{final}} - \theta_{\text{init}}}{\|\theta_{\text{final}} - \theta_{\text{init}}\|_2}$$

$d_2$: $d_1$과 정교정(orthogonal)인 random direction

따라서:
- Horizontal axis: SGD 실제 이동 방향
- Vertical axis: Orthogonal 방향 (SGD가 선택하지 않은)

Landscape가 horizontal에서 smooth하고 vertical에서 rough하면 → SGD는 "right valley"를 찾았다는 뜻. $\square$

---

## 💻 실험 재현

### 실험 1 — 2D Loss Landscape Visualization

```python
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Simple model: 2-layer MLP
class SimpleMLP(nn.Module):
    def __init__(self, input_dim=10, hidden_dim=32):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
    
    def forward(self, x):
        return torch.sigmoid(self.fc2(torch.relu(self.fc1(x))))

# Generate toy data
np.random.seed(42)
torch.manual_seed(42)

n_samples = 200
input_dim = 10
X = np.random.randn(n_samples, input_dim).astype(np.float32)
y = (X[:, 0] > 0).astype(np.float32)

X_torch = torch.from_numpy(X)
y_torch = torch.from_numpy(y.reshape(-1, 1))

# Train model
model = SimpleMLP(input_dim=input_dim, hidden_dim=32)
optimizer = optim.SGD(model.parameters(), lr=0.01)
criterion = nn.BCELoss()

theta_init = torch.cat([p.clone().flatten() for p in model.parameters()])

for epoch in range(200):
    optimizer.zero_grad()
    pred = model(X_torch)
    loss = criterion(pred, y_torch)
    loss.backward()
    optimizer.step()

theta_final = torch.cat([p.clone().flatten() for p in model.parameters()])

# Direction 1: init → final
d1 = theta_final - theta_init
d1_norm = torch.norm(d1)
d1 = d1 / (d1_norm + 1e-8)

# Direction 2: random orthogonal
d2 = torch.randn_like(d1)
d2 = d2 - (d2 @ d1) * d1  # Gram-Schmidt
d2 = d2 / (torch.norm(d2) + 1e-8)

# Helper to set model parameters from flat vector
def set_model_params(model, flat_params):
    idx = 0
    for p in model.parameters():
        numel = p.numel()
        p.data = flat_params[idx:idx+numel].reshape(p.shape)
        idx += numel

# Helper to get loss on data
def loss_on_data(model, X, y):
    with torch.no_grad():
        pred = model(X)
        loss = nn.BCELoss(reduction='mean')(pred, y)
    return loss.item()

# Compute 2D loss landscape
alpha_range = np.linspace(-1, 1, 50)
beta_range = np.linspace(-1, 1, 50)
loss_grid = np.zeros((len(beta_range), len(alpha_range)))

for i, beta in enumerate(beta_range):
    for j, alpha in enumerate(alpha_range):
        theta_perturb = theta_final + alpha * d1_norm.item() * d1 + beta * d1_norm.item() * d2
        set_model_params(model, theta_perturb)
        loss_grid[i, j] = loss_on_data(model, X_torch, y_torch)

# Visualization
fig = plt.figure(figsize=(15, 5))

# Contour plot
ax1 = fig.add_subplot(131)
contour = ax1.contour(alpha_range, beta_range, loss_grid, levels=20, cmap='viridis')
ax1.clabel(contour, inline=True, fontsize=8)
ax1.plot(0, 0, 'r*', markersize=15)  # Final point
ax1.set_xlabel('Direction 1 (Init→Final)')
ax1.set_ylabel('Direction 2 (Random orthogonal)')
ax1.set_title('Loss Landscape Contour')
ax1.grid(True, alpha=0.3)

# 3D surface
ax2 = fig.add_subplot(132, projection='3d')
A, B = np.meshgrid(alpha_range, beta_range)
ax2.plot_surface(A, B, loss_grid, cmap='viridis', alpha=0.8)
ax2.set_xlabel('α (d1)')
ax2.set_ylabel('β (d2)')
ax2.set_zlabel('Loss')
ax2.set_title('Loss Landscape Surface')

# 1D profile along d1
loss_d1 = []
for alpha in alpha_range:
    theta_perturb = theta_final + alpha * d1_norm.item() * d1
    set_model_params(model, theta_perturb)
    loss_d1.append(loss_on_data(model, X_torch, y_torch))

ax3 = fig.add_subplot(133)
ax3.plot(alpha_range, loss_d1, 'b-', linewidth=2, label='Along d1 (SGD path)')
ax3.axvline(x=0, color='r', linestyle='--', alpha=0.5, label='Final weight')
ax3.set_xlabel('Step size along d1')
ax3.set_ylabel('Loss')
ax3.set_title('1D Loss Profile')
ax3.legend()
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('loss_landscape_viz.png', dpi=150)
plt.show()

print(f"Loss at final point: {loss_on_data(model, X_torch, y_torch):.6f}")
print(f"Loss range in 2D grid: {loss_grid.min():.6f} ~ {loss_grid.max():.6f}")
```

### 실험 2 — Skip Connection vs Vanilla: Landscape 비교

```python
# Two architectures
class VanillaCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 1)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return torch.sigmoid(self.fc3(x))

class ResidualNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 1)
    
    def forward(self, x):
        x_in = torch.nn.functional.pad(x, (0, 54))  # Pad to 64 dim
        h = torch.relu(self.fc1(x))
        h = torch.relu(self.fc2(h)) + x_in  # Skip connection
        return torch.sigmoid(self.fc3(h))

# Train both
def train_and_analyze(model_class, name, epochs=200):
    model = model_class()
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.BCELoss()
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        pred = model(X_torch)
        loss = criterion(pred, y_torch)
        loss.backward()
        optimizer.step()
    
    # Analyze landscape smoothness
    theta = torch.cat([p.clone().flatten() for p in model.parameters()])
    
    # Compute Hessian diagonal (approximation)
    eps = 1e-3
    hess_diag = []
    
    for i in range(min(100, len(theta))):
        theta_plus = theta.clone()
        theta_plus[i] += eps
        set_model_params(model, theta_plus)
        loss_plus = loss_on_data(model, X_torch, y_torch)
        
        theta_minus = theta.clone()
        theta_minus[i] -= eps
        set_model_params(model, theta_minus)
        loss_minus = loss_on_data(model, X_torch, y_torch)
        
        hess_ii = (loss_plus - 2*loss_on_data(model, X_torch, y_torch) + loss_minus) / eps**2
        hess_diag.append(hess_ii)
    
    return {
        'name': name,
        'hess_max': np.max(np.abs(hess_diag)),
        'hess_mean': np.mean(np.abs(hess_diag)),
        'hess_std': np.std(hess_diag)
    }

vanilla_result = train_and_analyze(VanillaCNN, 'Vanilla')
residual_result = train_and_analyze(ResidualNet, 'ResNet')

print("\n=== Landscape Smoothness Analysis ===")
for result in [vanilla_result, residual_result]:
    print(f"\n{result['name']}:")
    print(f"  Max Hessian eigenvalue (approx): {result['hess_max']:.6f}")
    print(f"  Mean |Hessian diag|: {result['hess_mean']:.6f}")
    print(f"  Std of Hessian: {result['hess_std']:.6f}")

print(f"\nSmoothing factor (Vanilla/Residual): {vanilla_result['hess_max'] / (residual_result['hess_max'] + 1e-8):.2f}x")
```

### 실험 3 — BatchNorm 효과 정량화

```python
class NetWithoutBN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 1)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return torch.sigmoid(self.fc3(x))

class NetWithBN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.fc3 = nn.Linear(64, 1)
    
    def forward(self, x):
        x = torch.relu(self.bn1(self.fc1(x)))
        x = torch.relu(self.bn2(self.fc2(x)))
        return torch.sigmoid(self.fc3(x))

# Train and measure gradient norms
models = [
    (NetWithoutBN(), 'Without BN'),
    (NetWithBN(), 'With BN')
]

for model, label in models:
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.BCELoss()
    
    grad_norms = []
    
    for epoch in range(200):
        optimizer.zero_grad()
        pred = model(X_torch)
        loss = criterion(pred, y_torch)
        loss.backward()
        
        # Compute gradient norm
        grad_norm = sum(p.grad.norm()**2 for p in model.parameters() if p.grad is not None).sqrt().item()
        grad_norms.append(grad_norm)
        
        optimizer.step()
    
    plt.figure(figsize=(10, 6))
    plt.plot(grad_norms, label=label)
    plt.xlabel('Epoch')
    plt.ylabel('Gradient Norm')
    plt.title(f'Gradient Norm Evolution: {label}')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'gradient_norm_{label.replace(" ", "_")}.png', dpi=150)
    plt.show()
```

---

## 🔗 이론과 실전의 간극

### Visualization의 한계

1. **2D projection의 bias**: $d_1, d_2$가 전체 landscape 정보의 극히 일부만 포착
2. **Loss scale**: logarithmic scale을 쓰지 않으면 shallow region이 invisible
3. **Batch effects**: validation loss와 train loss의 landscape가 다를 수 있음

### 해석상 주의

- Smooth landscape = 최적화가 쉽다 (X)
- Smooth landscape = loss가 low (O)
- Smooth landscape with skip = SGD가 escaping할 곳이 많다 (O)

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| 2D projection이 representative | High-order structure 무시 |
| Filter normalization | Layer-wise 적응적 정규화는 여전히 ad-hoc |
| Skip connection이 universal smoothing | Layer-dependent; residual path 자체의 curvature도 있음 |
| BatchNorm이 정규 Hessian을 lower | Batch size에 의존; eval mode에서는 다름 |

---

## 📌 핵심 정리

$$\boxed{\text{Li et al. 2D visualization: } \theta^* + \alpha d_1 + \beta d_2, \quad d_1 = \frac{\theta_{\text{final}} - \theta_{\text{init}}}{\|\cdots\|}, \ d_2 \perp d_1}$$

$$\boxed{\text{Filter normalization: } \bar{d} = d / \|W_l\|_F \implies \text{Architecture-invariant comparison}}$$

| 개념 | 의미 |
|------|------|
| **1D Profile** | 특정 방향의 loss curve |
| **2D Landscape** | 두 직교 방향 조합 |
| **Filter Normalization** | ReLU scale ambiguity 해결 |
| **Skip Connection Effect** | Landscape smoothing, valley 넓혀짐 |
| **BatchNorm Impact** | Hessian condition number 개선 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): $d_1$을 "initialization에서 final weight로의 방향"으로 선택한 이유는 무엇인가?

<details>
<summary>힌트 및 해설</summary>

$d_1$이 SGD의 실제 궤적과 가장 연관되어 있기 때문. 

- 만약 random direction을 쓰면 대부분의 landscape가 "rough"하게 보인다 (concentration of measure).
- SGD가 실제로 따른 경로를 $d_1$으로 쓰면, horizontal axis에서의 smoothness를 직접 관찰 가능.

결론: **Visualization이 training dynamics와 aligned되어야 interpretable**함.

</details>

**문제 2** (심화): Filter normalization을 수식으로 엄밀히 정의하고, 이것이 왜 Dinh의 reparameterization 문제를 해결하는지 설명하라.

<details>
<summary>힌트 및 해설</summary>

**정의**:
$$\text{Step}_{\text{norm}} = \alpha \frac{\|d_i\|_2}{\max_l \|W_l\|_F}$$

이렇게 하면 weight 크기에 무관하게 visualized landscape가 동일 → ReLU scale ambiguity 극복.

**Dinh 문제 해결**: Dinh의 반론은 "parameterization에 따라 Hessian이 임의로 scale된다"였다. 하지만 filter normalization은 parameterization-adjusted step을 쓰므로, **최종적으로 visualized loss landscape가 scale-invariant**하게 된다.

</details>

**문제 3** (이론-실전): 실전에서 "smooth landscape = better generalization"이 항상 참일까? 반례를 제시하라.

<details>
<summary>힌트 및 해설</summary>

**반례**: Over-regularization.

매우 강한 regularization을 적용하면 landscape가 매우 smooth해진다 (loss가 everywhere high). 하지만 generalization은 나쁘다 (underfitting).

따라서 정확한 statement는:
$$\text{Smooth landscape} \wedge \text{Low training loss} \implies \text{Good generalization}$$

즉, "smooth하면서 동시에 loss가 작아야" 한다는 두 조건이 동시에 필요.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ ./02-flat-vs-sharp.md](./02-flat-vs-sharp.md) | [📚 README로 돌아가기](../README.md) | [04. Mode Connectivity ▶](./04-mode-connectivity.md) |

</div>
