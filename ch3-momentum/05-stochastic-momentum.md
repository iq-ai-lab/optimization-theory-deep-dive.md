# 05. SGD with Momentum의 수렴

## 🎯 핵심 질문

- Stochastic gradient에서 momentum 업데이트 $v_t = \beta v_{t-1} + g_t$의 수렴은?
- Non-convex smooth에서 Yan 2018의 $O(1/\sqrt{T})$ bound는 어떻게 유도되는가?
- Noise가 heavy ball 이득을 부분적으로 상쇄하는 메커니즘은?
- `torch.optim.SGD(momentum=0.9)`의 실전 기원은?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

Ch3-01~04는 모두 **deterministic** 함수에 대한 이론이다. 현실의 신경망은 SGD를 사용하므로 gradient noise가 항상 존재한다. 이 noise가 momentum의 이득을 어떻게 "상쇄"하는지 이해하는 것이 실전 optimizer design의 핵심이다. 예를 들어, GD에서는 momentum이 $\sqrt{\kappa}$ 배 가속을 주지만, SGD에서는 noise 때문에 **일부만 남는다**. Yan 2018의 분석은 정확히 이 "남은 이득"이 얼마인지를 정량화한다. 또한 PyTorch의 기본 `momentum=0.9` 값이 "왜 0.9인가?"를 이해하려면 stochastic 분석이 필수다.

---

## 📐 수학적 선행 조건

- [Ch2-02 Convex SGD: $O(1/\sqrt{T})$ 수렴](../ch2-sgd/02-convex-sgd-rate.md): Robbins–Monro 조건, variance bound
- [Ch2-04 Non-convex SGD](../ch2-sgd/04-non-convex-sgd-saddle.md): Smooth non-convex에서의 $O(1/\sqrt{T})$
- [Ch3-01 Heavy Ball Method](./01-heavy-ball.md): Momentum의 deterministic 이득
- 확률론: Conditional expectation, variance, martingale convergence

---

## 📖 직관적 이해

### Stochastic vs Deterministic의 차이

Deterministic momentum (Ch3-01):

$$x_{t+1} = x_t - \eta g_t + \beta(x_t - x_{t-1})$$

여기서 $g_t = \nabla f(x_t)$ (정확).

Stochastic momentum (SGD):

$$x_{t+1} = x_t - \eta \tilde{g}_t + \beta(x_t - x_{t-1})$$

여기서 $\tilde{g}_t = \nabla f(x_t) + \xi_t$ ($\xi_t$: gradient noise).

**문제**: Noise가 momentum 항 $\beta(x_t - x_{t-1})$에 "누적"되면서 수렴을 방해한다.

### Noise 누적의 메커니즘

```
t=1: v_1 = ηg_1 + ε_1
t=2: v_2 = β(ηg_1 + ε_1) + ηg_2 + ε_2  ← 이전 noise가 β배 커짐
t=3: v_3 = β²(ηg_1 + ε_1) + β(ηg_2 + ε_2) + ηg_3 + ε_3  ← 기하급수적 누적
```

Momentum이 크면 ($\beta$ 큼) 과거의 noise도 크게 반영되므로, 최종 업데이트에 큰 noise가 섞인다.

### Heavy Ball 이득의 부분 소실

Deterministic에서 $\sqrt{\kappa}$ 배 가속을 얻었지만, SGD에서는:
- Noise 없으면 (batch size $\infty$): 그대로 $\sqrt{\kappa}$ 배
- Noise 있으면: $\sqrt{\kappa}$ 배에서 감소한다
- Noise가 크면: GD와 비슷한 $O(1/\sqrt{T})$에 가까워진다

이 tradeoff가 "batch size와 learning rate"의 관계 (warm-up 등)를 결정한다.

---

## ✏️ 엄밀한 정의·정리

### 정의 5.1 — SGD with Momentum

Learning rate schedule $\{\eta_t\}$, momentum $\beta \in [0, 1)$:

$$v_t = \beta v_{t-1} + \tilde{g}_t$$
$$x_{t+1} = x_t - \eta_t v_t$$

여기서 $\tilde{g}_t \in \partial f(x_t) + \xi_t$ (또는 stochastic estimate).

### 정의 5.2 — Noise 가정

$\mathbb{E}[\xi_t | x_t] = 0$ (unbiased), $\mathbb{E}[\|\xi_t\|^2 | x_t] \leq \sigma^2$ (bounded variance).

### 정리 5.3 — Convex SGD+Momentum (Nesterov 2013)

$f$ convex, $L$-smooth, Robbins–Monro schedule $\sum \eta_t = \infty, \sum \eta_t^2 < \infty$.

Momentum이 **없으면** (GD):

$$\mathbb{E}[f(\bar x_T)] - f^* = O(1/\sqrt{T})$$

Momentum이 **있으면** ($\beta$ 상수):

$$\mathbb{E}[f(\bar x_T)] - f^* = O(1/\sqrt{T})$$

(convergence rate는 같으나, hidden constant가 더 작다.)

### 정리 5.4 — Non-convex SGD+Momentum (Yan 2018)

$f$ $L$-smooth, non-convex. $\eta_t = \eta/\sqrt{T}$ constant step size 형태.

Gradient norm의 expected value:

$$\mathbb{E}\left[\|\nabla f(\bar x_T)\|^2\right] \leq O\left(\frac{1}{\sqrt{T}}\right)$$

여기서 **$\beta$와 $\eta$의 관계**가 중요:
- $\beta$ 작음 (e.g., 0.5): GD와 유사, constant에 큰 변화 없음
- $\beta$ 큼 (e.g., 0.99): Noise 누적, constant가 커지거나 stepsize 더 작아야 함

### 정리 5.5 — Variance Reduction (Allen-Zhu–Hazan 2016)

SVRG (Stochastic Variance Reduced Gradient)와 momentum 조합:

$$\mathbb{E}[f(\bar x_T)] - f^* = O\left(\frac{1}{T}\right)$$

즉, variance를 제어하면 momentum이 그 momentum-specific benefit을 **완전히** 누릴 수 있다.

---

## 🔬 수학적 증명 스케치

### 증명 개요 (Yan 2018)

Momentum with SGD: $v_t = \beta v_{t-1} + \tilde{g}_t$, $x_{t+1} = x_t - \eta v_t$.

**Lyapunov function** (단순화):

$$\Phi_t = f(x_t) + \frac{1}{2}\|\eta v_t\|^2 + \text{cross term}$$

취하면:

$$\mathbb{E}[\Phi_{t+1} - \Phi_t | x_t] \leq -\eta c \|\nabla f(x_t)\|^2 + \eta^2 \sigma^2 (\beta^2 + \text{const})$$

오른쪽 항: 두 항의 balance.
- 첫 번째: descent (negative)
- 두 번째: noise 항 (positive), momentum $\beta$의 누적으로 인해 강화

$\beta$ 크면 두 번째 항이 커지므로, $\eta$ 더 작게 해야 할 수도 있다. 결과는 $O(1/\sqrt{T})$.

### 정확한 상수

**Standard SGD** ($\beta = 0$):

$$\mathbb{E}\|\nabla f\|^2 \leq O\left(\sigma^2 / \sqrt{T}\right)$$

**SGD + Momentum** ($\beta = 0.9$):

$$\mathbb{E}\|\nabla f\|^2 \leq O\left(\sigma^2 / \sqrt{T}\right) \cdot C_\beta$$

여기서 $C_\beta \approx (1 - \beta)^{-2} / (1 + \beta)^2$ 형태의 상수. $\beta = 0.9$일 때 $C_\beta \approx 0.5$~$1.0$ (설정에 따라).

---

## 💻 실험 재현

### 실험 1 — SGD vs SGD+Momentum on Quadratic

```python
import numpy as np
import matplotlib.pyplot as plt

# Quadratic f(x) = 0.5 x^T A x
L = 100.0
d = 50
A = L * np.eye(d)
x_star = np.zeros(d)

def f(x):
    return 0.5 * (x @ A @ x)

def grad_f(x):
    return A @ x

# SGD: stochastic gradient with noise
def sgd_step(x, eta, noise_level=0.1):
    grad = grad_f(x)
    noise = noise_level * np.random.randn(*grad.shape)
    return x - eta * (grad + noise)

def sgd_momentum_step(x, v, eta, beta, noise_level=0.1):
    grad = grad_f(x)
    noise = noise_level * np.random.randn(*grad.shape)
    v_new = beta * v + (grad + noise)
    return x - eta * v_new, v_new

# 비교: 다양한 β
np.random.seed(42)
x0 = np.ones(d)
eta = 1 / (2 * L)  # 보수적인 step size
T = 500
num_trials = 20

betas = [0.0, 0.5, 0.9, 0.95]
losses_avg = {b: np.zeros(T) for b in betas}

for trial in range(num_trials):
    for beta in betas:
        x = x0.copy()
        v = np.zeros(d)
        
        for t in range(T):
            if beta == 0.0:
                x = sgd_step(x, eta, noise_level=0.1)
            else:
                x, v = sgd_momentum_step(x, v, eta, beta, noise_level=0.1)
            
            losses_avg[beta][t] += f(x) / num_trials

# 평균 loss 곡선
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
for beta in betas:
    plt.semilogy(losses_avg[beta], linewidth=2.5, label=f'β={beta}')
plt.xlabel('Iteration', fontsize=12)
plt.ylabel('$f(x_t)$', fontsize=12)
plt.title('SGD with Momentum (noisy)', fontsize=12)
plt.legend(fontsize=11)
plt.grid(alpha=0.3)

plt.subplot(1, 2, 2)
# Convergence to noise floor
final_loss = {b: losses_avg[b][-1] for b in betas}
ax = plt.gca()
bars = ax.bar(range(len(betas)), list(final_loss.values()), color=['blue', 'green', 'orange', 'red'])
ax.set_xticks(range(len(betas)))
ax.set_xticklabels([f'β={b}' for b in betas])
ax.set_ylabel('Final $f(x_T)$', fontsize=12)
ax.set_title('Noise Floor Comparison', fontsize=12)
ax.set_yscale('log')
ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('/tmp/sgd_momentum.png', dpi=100)
plt.close()

print("✓ SGD+Momentum 수렴 비교 완료")
```

### 실험 2 — Noise 누적의 시각화

```python
# Gradient noise가 momentum 항에 어떻게 누적되는지
np.random.seed(42)

lambda_val = 10.0
eta = 1 / lambda_val
beta = 0.9
T = 100
noise_std = 0.5

x = 1.0
v = 0.0
x_trajectory = [x]
v_trajectory = [v]
noise_trajectory = []

for t in range(T):
    # Gradient (deterministic) + noise
    grad = lambda_val * x
    noise = noise_std * np.random.randn()
    
    # Update
    v_new = beta * v + grad + noise
    x_new = x - eta * v_new
    
    x_trajectory.append(x_new)
    v_trajectory.append(v_new)
    noise_trajectory.append(noise)
    
    x, v = x_new, v_new

x_trajectory = np.array(x_trajectory)
v_trajectory = np.array(v_trajectory)
noise_trajectory = np.array(noise_trajectory)

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# Position
axes[0, 0].plot(x_trajectory, 'b-', linewidth=1.5)
axes[0, 0].axhline(0, color='k', linestyle='--', alpha=0.3)
axes[0, 0].set_ylabel('Position $x_t$', fontsize=11)
axes[0, 0].set_title('Trajectory with noise', fontsize=11)
axes[0, 0].grid(alpha=0.3)

# Velocity (momentum)
axes[0, 1].plot(v_trajectory, 'r-', linewidth=1.5)
axes[0, 1].set_ylabel('Velocity $v_t$', fontsize=11)
axes[0, 1].set_title('Momentum accumulation', fontsize=11)
axes[0, 1].grid(alpha=0.3)

# Noise
axes[1, 0].plot(noise_trajectory, 'gray', linewidth=1, alpha=0.6)
axes[1, 0].set_ylabel('Gradient noise $\\xi_t$', fontsize=11)
axes[1, 0].set_title('Noise at each step', fontsize=11)
axes[1, 0].grid(alpha=0.3)

# Cumulative momentum effect
cumulative_noise = np.zeros(T+1)
for t in range(T):
    cumulative_noise[t+1] = beta * cumulative_noise[t] + noise_trajectory[t]

axes[1, 1].semilogy(np.abs(cumulative_noise) + 1e-6, 'g-', linewidth=1.5)
axes[1, 1].set_ylabel('Cumulative noise in $v_t$', fontsize=11)
axes[1, 1].set_title('Noise buildup (log scale)', fontsize=11)
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/tmp/noise_accumulation.png', dpi=100)
plt.close()

print("✓ Noise 누적 시각화 완료")
```

### 실험 3 — PyTorch SGD(momentum=0.9)의 실제 성능

```python
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# 간단한 toy problem: 2-layer MLP on synthetic data
torch.manual_seed(42)

n_samples = 1000
n_features = 50
n_output = 10

# Synthetic data
X = torch.randn(n_samples, n_features)
y = torch.randint(0, n_output, (n_samples,))

dataset = TensorDataset(X, y)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

# Model
model = nn.Sequential(
    nn.Linear(n_features, 128),
    nn.ReLU(),
    nn.Linear(128, n_output)
)

criterion = nn.CrossEntropyLoss()

# Optimizers
optim_sgd = torch.optim.SGD(model.parameters(), lr=0.01)
optim_sgd_mom = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

def train_epoch(optimizer, label):
    total_loss = 0
    count = 0
    for batch_x, batch_y in loader:
        optimizer.zero_grad()
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch_x.size(0)
        count += batch_x.size(0)
    return total_loss / count

# Training
epochs = 50
losses_sgd = []
losses_mom = []

for epoch in range(epochs):
    # Reset model
    model = nn.Sequential(
        nn.Linear(n_features, 128),
        nn.ReLU(),
        nn.Linear(128, n_output)
    )
    optim_sgd = torch.optim.SGD(model.parameters(), lr=0.01)
    optim_sgd_mom = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    
    l1 = train_epoch(optim_sgd, 'SGD')
    
    # Reset for SGD+momentum
    model = nn.Sequential(
        nn.Linear(n_features, 128),
        nn.ReLU(),
        nn.Linear(128, n_output)
    )
    optim_sgd_mom = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    l2 = train_epoch(optim_sgd_mom, 'SGD+mom')
    
    losses_sgd.append(l1)
    losses_mom.append(l2)
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}: SGD loss={l1:.4f}, SGD+Mom loss={l2:.4f}")

plt.figure(figsize=(10, 5))
plt.plot(losses_sgd, 'b-', linewidth=2, label='SGD (β=0)')
plt.plot(losses_mom, 'r-', linewidth=2, label='SGD (β=0.9)')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Training Loss', fontsize=12)
plt.title('PyTorch SGD vs SGD+Momentum', fontsize=12)
plt.legend(fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('/tmp/pytorch_sgd_momentum.png', dpi=100)
plt.close()

print("✓ PyTorch 실험 완료")
```

---

## 🔗 이론과 실전의 간극

### Variance Reduction의 필요성

Deterministic 이득을 완전히 누리려면 (e.g., $\sqrt{\kappa}$ 가속), SVRG, SAGA 같은 variance reduction 기법이 필요. 하지만 이들은 계산 비용이 크므로, 실전에서는 단순히 batch size를 크게 하는 것이 더 쉽고 효과적.

### Warm-up의 동기

Momentum이 큰 값 (0.99)일 때, 초기 few iterations에서 gradient noise가 momentum 항에 과도하게 누적되면 발산할 수 있다. 따라서 초기에는 **낮은 momentum** 또는 **낮은 learning rate**로 시작하여 "워밍업"하는 관례가 생겼다 (Ch6-02).

### PyTorch 기본값 `momentum=0.9`

경험적으로 0.9는:
- 충분히 큰 momentum으로 수렴 가속
- 충분히 작아서 noise 누적이 심하지 않음
- Batch size 32~128에서 안정적

이를 더 높이면 (0.95+) noise에 더 민감해지고, lower하면 (0.5) 가속 이득이 감소한다.

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Unbiased gradient noise | Biased estimator (e.g., data augmentation)에선 분석 다름 |
| Bounded variance $\sigma^2$ | Heavy-tailed noise에서는 보장 불가 |
| $L$-smooth | 신경망은 국소적으로만 smooth |
| Fixed momentum | 실전은 adaptive momentum도 사용 (Adam) |

---

## 📌 핵심 정리

$$\boxed{v_t = \beta v_{t-1} + \tilde{g}_t, \quad x_{t+1} = x_t - \eta v_t \implies \mathbb{E}[\|\nabla f\|^2] = O(1/\sqrt{T})}$$

| 개념 | 의미 |
|------|------|
| **Noise 누적** | 과거 noise도 $\beta^k$ 크기로 남음 |
| **Convergence rate** | Non-convex에서 GD와 같은 $O(1/\sqrt{T})$ |
| **Hidden constant** | Momentum이 작으나 β에 의존 |
| **Variance reduction** | SVRG+momentum으로 $O(1/T)$ 가능 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): $\beta = 0.9$일 때, 과거 gradient noise는 몇 step까지 유의미한가?

<details>
<summary>힌트 및 해설</summary>

$0.9^k < 0.1 \Rightarrow k \approx 22$. 약 20~25 step.

이 이상 이전 noise의 영향은 무시할 수 있다. 따라서 batch normalization처럼 시간 window가 있는 기법과 compatible.

</details>

**문제 2** (심화): Variance reduction (SVRG) 없이, batch size만으로 momentum의 이득을 누릴 수 있는가?

<details>
<summary>힌트 및 해설</summary>

부분적으로 가능. 매우 큰 batch size (e.g., 10K+)이면 noise가 $O(1/\sqrt{B})$로 줄어들어, momentum 이득을 더 많이 누린다. 다만 완전한 $\sqrt{\kappa}$ 가속을 얻으려면 SVRG 같은 explicit variance control이 필요.

</details>

**문제 3** (이론-실전): Adam의 momentum ($\beta_1 = 0.9$, 기본값)이 SGD의 momentum과 같은 이유/차이는?

<details>
<summary>힌트 및 해설</summary>

**같은 점**: 둘 다 과거 gradient를 exponentially weighted average로 누적.

**차이**: 
- SGD momentum: 누적된 velocity로 직접 업데이트
- Adam momentum: 누적 velocity를 adaptive learning rate로 나눔 (coordinate-wise normalization)

따라서 Adam의 momentum은 "덜 aggressive" — noise에 더 robust. Ch4-03 참고.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ ./04-momentum-oscillation.md](./04-momentum-oscillation.md) | [📚 README로 돌아가기](../README.md) | [다음 ▶](../ch4-adaptive/01-adagrad.md) |

</div>
