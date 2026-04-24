# 06. Lion, Sophia와 최신 Optimizer

## 🎯 핵심 질문

- Sign-based optimizer Lion은 왜 gradient magnitude를 버릴 수 있는가?
- Hessian diagonal을 활용하는 Sophia는 어떤 이점을 얻는가?
- 최근 optimizer들이 공유하는 철학은 무엇인가?
- Adam 이후 10년간 optimizers는 어떻게 진화했는가?

---

## 🔍 왜 이 개념이 중요한가

Adam이 지배적이지만, 최근 몇 년간 새로운 아이디어들이 등장. **Lion** (Chen 2023)은 sign-based approach로 parameter 개수 절반만 추적해도 충분함을 보임. **Sophia** (Liu 2023)은 Hessian 대각을 Hutchinson trace estimator로 계산해 더 정교한 step 조정. 이들은 "2차 정보의 부분적 활용"이라는 새로운 방향을 제시.

---

## 📐 수학적 선행 조건

- Ch4-03: Adam, moment estimation
- [Convex Optimization Deep Dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive): Newton method, Hessian
- [Probability Theory Deep Dive](https://github.com/iq-ai-lab/probability-theory-deep-dive): Hutchinson estimator
- Linear algebra: Diagonal approximation

---

## 📖 직관적 이해

### Lion: Momentum의 Sign만 본다

**표준 Momentum**: $x_{t+1} = x_t - \eta m_t$ (크기와 방향 모두 사용)

**Lion** (Chen et al. 2023):
$$m_t = \beta m_{t-1} + (1-\beta) g_t$$
$$x_{t+1} = x_t - \eta \cdot \text{sign}(m_t)$$

**핵심 아이디어**: Momentum의 **방향**만 사용해 step = $\pm \eta$ (고정 크기). 따라서:
- Parameter 추적 필요: $m_t$ (momentum)만 필요
- 메모리: Adam의 약 절반 ($m$만, $v$ 없음)
- 계산: sign operation 간단

**왜 작동하는가?**: Momentum이 이미 gradient oscillation을 smooth하므로, magnitude 정보 (which v_t provides) 불필요.

### Sophia: Hessian 대각 활용

**Sophia** (Liu et al. 2023):
$$x_{t+1} = x_t - \eta \frac{g_t}{\text{diag}(H_t) + \epsilon}$$

여기서 $\text{diag}(H_t) \approx \text{diag of Hessian}$, **Hutchinson trace estimator**로 추정:

$$\text{diag}(H) \approx \mathbb{E}_z [z \odot \nabla(\nabla f \cdot z)]$$

($z$는 Rademacher random vector).

**이점**: 
- 2차 곡률 정보 → Newton method처럼 coordinate별 curvature에 맞춘 step
- Adam의 $v_t = \mathbb{E}[g_t^2]$와 다름 — Hessian은 **quadratic** 곡률

---

## ✏️ 엄밀한 정의·정리

### 정의 6.1 — Lion Algorithm

**Input**: $x_1$, learning rate $\eta$, momentum $\beta \in (0,1)$, update frequency $k$.

**For** $t = 1, 2, \ldots, T$:
1. $g_t = \nabla f(x_t)$
2. $m_t = \beta m_{t-1} + (1-\beta) g_t$ (exponential moving average)
3. $\text{sign}(m_t) := \begin{cases} +1 & \text{if } m_t > 0 \\ -1 & \text{if } m_t < 0 \\ 0 & \text{if } m_t = 0 \end{cases}$ (element-wise)
4. $x_{t+1} = x_t - \eta \cdot \text{sign}(m_t)$

**메모리**: $\mathcal{O}(d)$ for $m$ only (vs Adam's $2d$).

**기본값** (Chen et al. 2023): $\beta = 0.9, \eta = 0.001$ (Adam과 유사).

### 정의 6.2 — Sophia Algorithm

**Input**: $x_1, \eta, \beta_1, \beta_2$, Hutchinson sample count $K$.

**For** $t = 1, \ldots, T$:
1. $g_t = \nabla f(x_t)$
2. $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$ (first moment like Adam)
3. **Hutchinson Hessian diagonal**:
   - Sample $z^{(k)} \sim \text{Rademacher}$ for $k=1,\ldots,K$
   - $h_t = \frac{1}{K} \sum_{k=1}^K z^{(k)} \odot \nabla_x(\nabla_x f(x_t)^\top z^{(k)})$ (diagonal Hessian approx)
4. $h_t = \max(h_t, \rho)$ where $\rho$ small threshold (numerical stability)
5. $x_{t+1} = x_t - \eta \frac{m_t / (1-\beta_1^t)}{h_t}$ (clip clipped)

**기본값** (Liu et al. 2023): $\beta_1 = 0.9, K = 1, \eta = 0.001$.

### 정리 6.3 — Hutchinson Trace Estimator

Symmetric matrix $H \in \mathbb{R}^{d \times d}$에 대해, $z \sim \text{Rademacher}$ (각 성분 $\pm 1$ uniform):

$$\mathbb{E}[z \odot (Hz)] = \text{diag}(H)$$

**증명**: $(Hz)_i = \sum_j H_{ij} z_j$이므로 $z_i (Hz)_i = z_i \sum_j H_{ij} z_j = H_{ii} z_i^2 + \sum_{j \neq i} H_{ij} z_i z_j$.

$\mathbb{E}[z_i^2] = 1, \mathbb{E}[z_i z_j] = 0 (i \neq j)$ → $\mathbb{E}[z_i (Hz)_i] = H_{ii}$. $\square$

---

## 🔬 증명 스케치: Lion의 Sign 충분성

### Momentum의 수렴성

표준 heavy ball: $m_t = \beta m_{t-1} + (1-\beta) g_t$ (Gaussian 초기화)라 하면,

$$m_t = (1-\beta) \sum_{s=0}^{t-1} \beta^s g_{t-s}$$

stationary $g_t \sim \mathcal{N}(\bar{g}, \Sigma)$일 때:
$$m_t \sim \mathcal{N}\left(\bar{g}, \frac{\Sigma}{1 - \beta^2}\right)$$

따라서 $m_t$의 direction $\text{sign}(m_t)$는 이미 $\bar{g}$ 방향의 overwhelming 확률로 converge.

→ Magnitude 정보가 direction 품질에 큰 영향 없음 (이미 noise smooth되어 있음).

---

## 💻 실험 재현

### 실험 1 — Lion vs Adam: 메모리 효율

```python
import numpy as np
import matplotlib.pyplot as plt

# Parameter count
param_counts = np.array([1e6, 1e7, 1e8, 1e9])

# Memory (in GB)
# Adam: 4 bytes (params) + 4 bytes (m) + 4 bytes (v) = 12 bytes per param
adam_memory = param_counts * 12 / 1e9

# Lion: 4 bytes (params) + 4 bytes (m) = 8 bytes per param
lion_memory = param_counts * 8 / 1e9

# SGD: 4 bytes (params) only
sgd_memory = param_counts * 4 / 1e9

plt.figure(figsize=(10, 6))
plt.plot(param_counts / 1e6, adam_memory, label='Adam', marker='o', linewidth=2, markersize=8)
plt.plot(param_counts / 1e6, lion_memory, label='Lion', marker='s', linewidth=2, markersize=8)
plt.plot(param_counts / 1e6, sgd_memory, label='SGD', marker='^', linewidth=2, markersize=8)
plt.xlabel('Parameters (Millions)')
plt.ylabel('Memory (GB)')
plt.title('Optimizer Memory Footprint')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('lion_memory.png', dpi=150)
plt.show()

for p, a, l in zip(param_counts, adam_memory, lion_memory):
    savings = (a - l) / a * 100
    print(f"{p:.0e} params: Adam {a:.1f}GB, Lion {l:.1f}GB (saved {savings:.1f}%)")
```

### 실험 2 — Lion vs Adam 수렴 비교

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)

# Synthetic data
X = torch.randn(500, 20)
Y = torch.randn(500, 10)
dataset = TensorDataset(X, Y)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(20, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 10)
        )
    def forward(self, x):
        return self.fc(x)

# Simple Lion implementation
class SimpleLion:
    def __init__(self, params, lr=0.001, beta=0.9):
        self.param_groups = [{'params': params}]
        self.lr = lr
        self.beta = beta
        self.state = {}
        for i, p in enumerate(params):
            self.state[i] = {'m': torch.zeros_like(p.data)}
    
    def step(self):
        for group_id, group in enumerate(self.param_groups):
            for param_id, p in enumerate(group['params']):
                if p.grad is None:
                    continue
                g = p.grad.data
                m = self.state[group_id * 100 + param_id]['m']
                m.mul_(self.beta).add_(g, alpha=1-self.beta)
                p.data.add_(torch.sign(m), alpha=-self.lr)
    
    def zero_grad(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    p.grad.zero_()

# Train with Lion
net_lion = Net()
opt_lion = SimpleLion(net_lion.parameters(), lr=0.001, beta=0.9)
loss_fn = nn.MSELoss()
loss_lion = []

for epoch in range(50):
    for x, y in loader:
        logit = net_lion(x)
        loss = loss_fn(logit, y)
        opt_lion.zero_grad()
        loss.backward()
        opt_lion.step()
    loss_lion.append(loss.item())

# Train with Adam
net_adam = Net()
opt_adam = torch.optim.Adam(net_adam.parameters(), lr=0.001)
loss_adam = []

for epoch in range(50):
    for x, y in loader:
        logit = net_adam(x)
        loss = loss_fn(logit, y)
        opt_adam.zero_grad()
        loss.backward()
        opt_adam.step()
    loss_adam.append(loss.item())

plt.figure(figsize=(10, 6))
plt.semilogy(loss_lion, label='Lion', linewidth=2, marker='o', markersize=4)
plt.semilogy(loss_adam, label='Adam', linewidth=2, marker='s', markersize=4)
plt.xlabel('Epoch')
plt.ylabel('Loss (log scale)')
plt.title('Lion vs Adam Convergence')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('lion_vs_adam.png', dpi=150)
plt.show()
```

### 실험 3 — Hutchinson Hessian Diagonal 추정

```python
# Hessian diagonal estimation via Hutchinson
def hutchinson_diag_hessian(net, x, y, loss_fn, samples=10):
    d = sum(p.numel() for p in net.parameters())
    diag_est = torch.zeros(d)
    idx = 0
    
    for sample in range(samples):
        # Random Rademacher vector
        z = torch.randint(0, 2, (d,)).float() * 2 - 1  # -1 or +1
        z = z.to(x.device)
        
        # Compute grad
        net.zero_grad()
        logit = net(x)
        loss = loss_fn(logit, y)
        loss.backward(create_graph=True)
        
        # Vjp: grad_param^T @ z
        grad_vec = torch.cat([p.grad.flatten() for p in net.parameters()])
        dot_prod = torch.sum(grad_vec * z)
        
        # Hessian-vector product
        net.zero_grad()
        torch.autograd.backward(dot_prod, retain_graph=True)
        
        # diag_H ≈ z * (grad(grad^T @ z))
        for p in net.parameters():
            if p.grad is not None:
                diag_est[idx:idx+p.numel()] += (z[idx:idx+p.numel()] * p.grad.flatten())
                idx += p.numel()
    
    return diag_est / samples

# Test on small net
net_test = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 1))
X_small = torch.randn(50, 10)
Y_small = torch.randn(50, 1)

diag_hess = hutchinson_diag_hessian(net_test, X_small, Y_small, nn.MSELoss(), samples=5)

plt.figure(figsize=(10, 6))
plt.hist(diag_hess.detach().numpy(), bins=30, edgecolor='black', alpha=0.7)
plt.xlabel('Diagonal Hessian Element')
plt.ylabel('Frequency')
plt.title('Histogram of Estimated Hessian Diagonal')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('hessian_diagonal.png', dpi=150)
plt.show()
```

---

## 🔗 이론과 실전의 간극

### Lion: 메모리 vs 수렴 속도

메모리 절반이 장점이지만, magnitude 정보 손실 → 어떤 문제에서는 Adam이 더 빠름. 대규모 모델 (>1B params)에서만 차이 유의미.

### Sophia: Hessian 추정의 비용

Hutchinson 하나면 충분하지만, Hessian vector product 계산 비용 → gradient 계산보다 3~4배 느림. 실전에서는 1 step마다 1번이 아니라 $k$번마다 1번 업데이트 (sparse Hessian).

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Lion: sign충분 | Sparse gradient 환경에서는 양립 |
| Sophia: Hessian 대각 근사 | 실제 Hessian off-diagonal term 무시 |
| Hutchinson: E[z·Hz] = diag | Finite sample bias: variance $O(d/K)$ |

---

## 📌 핵심 정리

$$\boxed{\text{Lion: } x \gets x - \eta \cdot \text{sign}(m_t), \quad \text{Sophia: } x \gets x - \eta \frac{g_t}{\text{diag}(H_t)}}$$

| 개념 | 의미 |
|------|------|
| **Lion** | Sign-only update → 메모리 절반, 계산 간단 |
| **Sophia** | Hessian diagonal → 2차 곡률 정보 활용 |
| **Hutchinson** | Diagonal Hessian 추정의 표준 방법 |
| **추세** | Adam 이후 메모리/계산과 수렴 속도의 trade-off |

---

## 🤔 생각해볼 문제

**문제 1** (기초): Lion이 sign-only update를 사용해도 수렴하는 이유는?

<details>
<summary>힌트 및 해설</summary>

Momentum $m_t$가 이미 gradient들의 가중 평균이므로, gradient oscillation이 smooth되어 있음. Direction만으로도 충분한 정보 제공. Magnitude ($v_t$)는 oscillation이 이미 줄어든 후에는 큰 역할 안 함.

</details>

**문제 2** (심화): Hutchinson trace estimator에서 왜 Rademacher random variable을 쓰는가? Gaussian을 쓰면 안 되는가?

<details>
<summary>힌트 및 해설</summary>

Rademacher ($\pm 1$ uniform): 계산 간단, 모든 moment 존재, variance 최소화.

Gaussian: 이론적으로도 작동하지만, 분포가 unbounded → large outlier 가능 → Hessian-vector product 계산에서 numerical instability.

Rademacher가 practical 최적.

</details>

**問題 3** (이론-실전): Sophia가 2차 곡률을 사용하지만 실전에서 Adam만큼 널리 안 쓰이는 이유?

<details>
<summary>힌트 및 해설</summary>

1. **계산 비용**: Hessian-vector product가 gradient보다 비쌈 (3~4배). 큰 모델에서는 bottleneck.

2. **off-diagonal 무시**: Diagonal만 사용하면 Hessian의 대부분의 정보 손실 (특히 non-isotropic landscape에서).

3. **hyperparameter tuning**: $\rho$ (clipping threshold)를 잘 설정해야 함.

4. **실전 성과**: 특정 문제에서는 Adam보다 나지만, 범용성은 떨어짐.

Adam의 "robustness"가 아직 hard to beat.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ 05. AMSGrad와 AdamW](./05-amsgrad-adamw.md) | [📚 README로 돌아가기](../README.md) | [다음 ▶ ../ch5-landscape/01-high-dim-saddles.md](../ch5-landscape/01-high-dim-saddles.md) |

</div>
