# 03. Adam (Kingma & Ba 2014)

## 🎯 핵심 질문

- First moment (momentum)와 second moment (RMSProp)를 어떻게 결합하는가?
- Bias correction $\hat{m}_t, \hat{v}_t$의 수학적 유도는?
- 기본값 $\beta_1 = 0.9, \beta_2 = 0.999, \eta = 10^{-3}$는 어디서 나왔는가?
- Adam이 adaptive method 중에서 가장 널리 쓰이는 이유는?

---

## 🔍 왜 이 개념이 중요한가

Adam은 **momentum + adaptive learning rate**를 결합한 첫 번째 성공적 optimizer. RMSProp의 second moment와 heavy ball의 momentum을 동시에 활용해, non-convex 최적화에서 SGD와 adaptive methods 모두의 장점 획득. 초기화만 하면 대부분의 hyperparameter가 잘 작동하는 "robustness" 때문에 현대 딥러닝의 default optimizer.

---

## 📐 수학적 선행 조건

- Ch3-01: Heavy Ball Method, momentum
- Ch4-01/02: AdaGrad, RMSProp
- [Convex Optimization Deep Dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive): Moving average, exponential decay
- Bias-variance decomposition

---

## 📖 직관적 이해

### 두 가지 정보원의 결합

**Momentum** ($m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$):
- 과거 gradient들의 **방향**을 보존
- Oscillation 감소, 평탄한 방향으로 가속

**Adaptive LR** ($v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$):
- Gradient **크기**에 맞춰 step 조정
- Sparse/dense coordinate별 학습률 다름

**Adam**: 두 정보를 결합해 **방향은 smooth, 크기는 적응적**.

### 초기화 문제와 Bias Correction

$m_0 = 0, v_0 = 0$에서 시작하면:
- 초기 $m_t$는 작음 (exponential decay 때문)
- 초기 $v_t$도 작음 (second moment 축적 필요)

결과: 초기 step size 비정상적 (작아짐 또는 커짐).

**해결책**: Bias correction
$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$

이를 통해 $t=1$에서부터 정상 magnitude step.

---

## ✏️ 엄밀한 정의·정리

### 정의 3.1 — Adam Algorithm

**Input**: $x_1 \in \mathbb{R}^d$, learning rate $\eta$, decay rates $\beta_1, \beta_2 \in (0, 1)$, $\epsilon > 0$.

**For** $t = 1, 2, \ldots, T$:
1. $g_t = \nabla f(x_t)$
2. $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$ (first moment, 초기 $m_0 = 0$)
3. $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t \odot g_t$ (second moment, 초기 $v_0 = 0$)
4. $\hat{m}_t = m_t / (1 - \beta_1^t)$ (bias correction)
5. $\hat{v}_t = v_t / (1 - \beta_2^t)$ (bias correction)
6. $x_{t+1} = x_t - \eta \hat{m}_t / \sqrt{\hat{v}_t + \epsilon}$

**기본값** (Kingma & Ba 2014): $\beta_1 = 0.9, \beta_2 = 0.999, \eta = 0.001 (1e-3), \epsilon = 10^{-8}$.

### 정리 3.2 — Bias Correction의 수렴 성질

$g_t \sim \mathcal{N}(0, \Sigma)$ IID일 때:

$$\mathbb{E}[m_t] = (1-\beta_1) \sum_{s=0}^{t-1} \beta_1^s \mathbb{E}[g_{t-s}] = 0 \quad \text{(zero mean)}$$

$$\mathbb{E}[v_t] = (1-\beta_2) \sum_{s=0}^{t-1} \beta_2^s \mathbb{E}[g_{t-s}^2] \to \text{diag}(\Sigma)$$

Bias correction 후:
$$\mathbb{E}[\hat{m}_t] = 0, \quad \mathbb{E}[\hat{v}_t] \to (1-\beta_2) \text{diag}(\Sigma) \cdot \frac{1}{1-\beta_2^t}$$

$t$가 충분히 크면 $\mathbb{E}[\hat{v}_t] \approx \text{diag}(\Sigma)$.

### 정리 3.3 — 기본값 선택의 근거

**$\beta_1 = 0.9$**: Heavy Ball momentum의 standard, $\approx 10$ 시간 단위 기억
**$\beta_2 = 0.999$**: RMSProp보다 느린 second moment 업데이트, $\approx 1000$ 시간 단위 기억
**$\eta = 10^{-3}$**: Typical SGD learning rate보다 크지만, $\hat{m}_t, \hat{v}_t$의 크기를 고려해 선택

**결과**: 거의 모든 문제에 "plug and play" 가능.

---

## 🔬 Bias Correction의 수학적 유도

### 문제 설정

$m_0 = 0$에서 시작, $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$ 재귀.

$$m_t = (1-\beta_1) \sum_{s=0}^{t-1} \beta_1^s g_{t-s}$$

$\mathbb{E}[g_i] = 0$ 가정하면 $\mathbb{E}[m_t] = 0$ (이미 unbiased in expectation).

그러나 first moment의 **크기**:
$$\mathbb{E}[\|m_t\|] \lesssim (1-\beta_1) \sqrt{\sum \beta_1^{2s}} \|\mu\| = \frac{1-\beta_1}{\sqrt{1-\beta_1^2}} \|\mu\|$$

비편향 estimator의 scale: $\frac{\|m_t\|}{(1-\beta_1^t)}$ (맞춤).

$v_t$도 유사하게:
$$\mathbb{E}[v_t] \approx (1-\beta_2) \sum_s \beta_2^s \mathbb{E}[g_{t-s}^2] = (1-\beta_2) \frac{\Sigma}{1-\beta_2} = \Sigma \text{ at } t \to \infty$$

초기 $t$에서는 작으므로 $(1-\beta_2^t)$로 정규화. $\square$

---

## 💻 실험 재현

### 실험 1 — Bias Correction의 효과

```python
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# Simple quadratic: min 0.5 ||x - 1||^2
def loss(x): return 0.5 * (x - 1.0)**2
def grad(x): return x - 1.0

T = 100
x_start = 0.0
beta1, beta2 = 0.9, 0.999
eta = 0.01
eps = 1e-8

# Adam WITHOUT bias correction
x_no_bc = x_start
m, v = 0.0, 0.0
loss_no_bc = []
step_size_no_bc = []

for t in range(1, T+1):
    g = grad(x_no_bc)
    m = beta1 * m + (1-beta1) * g
    v = beta2 * v + (1-beta2) * g**2
    step = eta * m / (np.sqrt(v) + eps)
    step_size_no_bc.append(abs(step))
    x_no_bc -= step
    loss_no_bc.append(loss(x_no_bc))

# Adam WITH bias correction
x_bc = x_start
m, v = 0.0, 0.0
loss_bc = []
step_size_bc = []

for t in range(1, T+1):
    g = grad(x_bc)
    m = beta1 * m + (1-beta1) * g
    v = beta2 * v + (1-beta2) * g**2
    m_hat = m / (1 - beta1**t)
    v_hat = v / (1 - beta2**t)
    step = eta * m_hat / (np.sqrt(v_hat) + eps)
    step_size_bc.append(abs(step))
    x_bc -= step
    loss_bc.append(loss(x_bc))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].semilogy(loss_no_bc, label='No Bias Correction', linewidth=2)
axes[0].semilogy(loss_bc, label='With Bias Correction', linewidth=2)
axes[0].set_xlabel('Iteration')
axes[0].set_ylabel('Loss (log scale)')
axes[0].set_title('Bias Correction Effect on Convergence')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].semilogy(step_size_no_bc, label='No Bias Correction', linewidth=2)
axes[1].semilogy(step_size_bc, label='With Bias Correction', linewidth=2)
axes[1].set_xlabel('Iteration')
axes[1].set_ylabel('Step Size (log scale)')
axes[1].set_title('Step Size Stability')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('adam_bias_correction.png', dpi=150)
plt.show()

print(f"Initial step (no BC): {step_size_no_bc[0]:.6f}")
print(f"Initial step (BC): {step_size_bc[0]:.6f}")
```

**관찰**: Bias correction으로 초기 step이 stable해짐.

### 실험 2 — Neural Network에서 Adam vs SGD

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)

# Synthetic regression data
X = torch.randn(1000, 10)
w_true = torch.randn(10, 1)
Y = X @ w_true + 0.1 * torch.randn(1000, 1)

dataset = TensorDataset(X, Y)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

# Simple MLP
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

# Train with Adam
net_adam = Net()
opt_adam = torch.optim.Adam(net_adam.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()
loss_adam = []

for epoch in range(50):
    for x, y in loader:
        logit = net_adam(x)
        loss = loss_fn(logit, y)
        opt_adam.zero_grad()
        loss.backward()
        opt_adam.step()
    with torch.no_grad():
        val_loss = loss_fn(net_adam(X), Y).item()
    loss_adam.append(val_loss)

# Train with SGD + momentum
net_sgd = Net()
opt_sgd = torch.optim.SGD(net_sgd.parameters(), lr=0.01, momentum=0.9)
loss_sgd = []

for epoch in range(50):
    for x, y in loader:
        logit = net_sgd(x)
        loss = loss_fn(logit, y)
        opt_sgd.zero_grad()
        loss.backward()
        opt_sgd.step()
    with torch.no_grad():
        val_loss = loss_fn(net_sgd(X), Y).item()
    loss_sgd.append(val_loss)

plt.figure(figsize=(10, 6))
plt.semilogy(loss_adam, label='Adam (η=1e-3)', linewidth=2, marker='o', markersize=4)
plt.semilogy(loss_sgd, label='SGD+Momentum (η=1e-2)', linewidth=2, marker='s', markersize=4)
plt.xlabel('Epoch')
plt.ylabel('Validation Loss (log scale)')
plt.title('Adam vs SGD+Momentum on Synthetic Regression')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('adam_vs_sgd.png', dpi=150)
plt.show()
```

---

## 🔗 이론과 실전의 간극

### Convergence Rate의 차이

Convex 문제: Adam의 수렴 속도는 $O(1/T)$ 또는 $O(\log T)$ (RMSProp과 유사).

Non-convex 문제: 이론적 수렴 보증 약함. 실전에서는 잘 작동하지만, 특정 문제에서는 generalization gap이 커질 수 있음 (다음 문서 04 참고).

### "Adaptive"의 함정

Coordinate별 adaptation은 조합적 특성을 무시. 예: orthogonal 좌표 변환 후 Adam을 쓰면 step이 완전히 달라짐 (gradient는 같음).

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Gradient bounded | Large, outlier gradient에서 불안정 |
| IID sampling | Mini-batch correlations 무시 |
| Exponential decay의 수렴 | Non-stationary 환경에서 lag |
| Element-wise adaptation | Full Hessian interaction 무시 |

**주의**: Adam은 기본값이 좋지만, 문제에 따라 tuning 필요 (특히 $\eta, \beta_1, \beta_2$).

---

## 📌 핵심 정리

$$\boxed{m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2}$$
$$\boxed{x_{t+1} = x_t - \eta \frac{m_t/(1-\beta_1^t)}{\sqrt{v_t/(1-\beta_2^t)} + \epsilon}}$$

| 개념 | 의미 |
|------|------|
| **First Moment** | Momentum: 과거 gradient 방향 축적 |
| **Second Moment** | Adaptive LR: gradient 크기별 step 조정 |
| **Bias Correction** | 초기 단계에서 $m_t, v_t$ 정규화 |
| **기본값** | $\beta_1=0.9, \beta_2=0.999, \eta=10^{-3}$ |

---

## 🤔 생각해볼 문제

**문제 1** (기초): $\beta_1 = 0.9, \beta_2 = 0.999$일 때, $t=10$에서 bias correction 크기를 계산하라.

<details>
<summary>힌트 및 해설</summary>

Correction factor: $1/(1-0.9^{10}) \approx 1.33$, $1/(1-0.999^{10}) \approx 100.5$.

$\beta_2$가 매우 크므로 초기 $v_t$ 매우 작음 → bias correction 필요.

</details>

**문제 2** (심화): Bias correction 없으면 초기 learning rate가 왜 문제가 되는가?

<details>
<summary>힌트 및 해설</summary>

$v_0=0$에서 $v_1 = 0.001 g_1^2$ (매우 작음) → step size 불안정. Bias correction으로 $v_1$을 $g_1^2$로 정규화.

</details>

**문제 3** (이론-실전): Adam이 모든 문제에서 최고가 아닌 이유?

<details>
<summary>힌트 및 해설</summary>

Adaptive methods는 훈련 손실에만 집중. Generalization을 위해서는 데이터 구조 고려 필요. SGD+momentum이 더 balanced할 수 있음. 이것이 AMSGrad, AdamW 등장 배경.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ 02. RMSProp](./02-rmsprop.md) | [📚 README로 돌아가기](../README.md) | [04. Adam의 수렴 반례 ▶](./04-adam-counterexample.md) |

</div>
