# 05. AMSGrad와 AdamW

## 🎯 핵심 질문

- AMSGrad의 $\hat{v}_t = \max(\hat{v}_{t-1}, v_t)$는 무엇을 보장하는가?
- $O(\sqrt{T})$ regret bound를 어떻게 얻는가?
- AdamW의 weight decay와 L2 regularization의 차이는?
- Weight decay가 adaptive learning rate 하에서 왜 약화되는가?

---

## 🔍 왜 이 개념이 중요한가

**AMSGrad** (Reddi et al. 2018): Adam의 non-monotonic $v_t$ 문제를 해결. Max operation으로 $v_t$를 단조증가시켜 수렴 보증 획득.

**AdamW** (Loshchilov & Hutter 2019): L2 regularization과 weight decay의 구분. Adam에서 L2는 adaptive LR에 의해 distort되지만, weight decay는 직접 적용하면 유효 → 최신 SOTA.

---

## 📐 수학적 선행 조건

- Ch4-03, 04: Adam, 수렴 반례
- [Convex Optimization Deep Dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive): Regret analysis, monotone convergence
- Regularization, weight decay

---

## 📖 직관적 이해

### AMSGrad: Max로 단조성 복구

**Adam**: $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$ (non-monotonic)

**AMSGrad**: $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$는 같지만, update 시에는
$$\hat{v}_t := \max(\hat{v}_{t-1}, v_t / (1-\beta_2^t))$$
를 사용.

결과: $\hat{v}_{t-1} \leq \hat{v}_t$ (엄격히 단조증가).

→ Denominator가 exponentially increasing → step size 안정적 감소 → regret $O(\sqrt{T})$ 보증 가능.

### AdamW: Weight Decay의 정확한 형태

**L2 Regularization** (전통적):
$$\text{loss} = f(x) + \frac{\lambda}{2} \|x\|^2$$
$$\nabla = \nabla f(x) + \lambda x$$

Adam에 적용: 큰 coordinate에는 작은 step (adaptive LR) → L2 penalty 약화.

**Weight Decay** (AdamW):
$$x_{t+1} = x_t (1 - \lambda \eta) - \eta \hat{m}_t / \sqrt{\hat{v}_t + \epsilon}$$

두 항이 분리됨:
1. $(1-\lambda \eta)$: 모든 좌표에 동등한 decay
2. Adaptive step: 각 coordinate별 크기 조정

→ L2처럼 보이지만, denominator에 안 들어감 → adaptive learning rate와 무관.

---

## ✏️ 엄밀한 정의·정리

### 정의 5.1 — AMSGrad Algorithm

**Input**: $x_1 \in \mathbb{R}^d$, $\eta, \beta_1, \beta_2, \epsilon$.

**For** $t = 1, 2, \ldots, T$:
1. $g_t = \nabla f_t(x_t)$
2. $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$
3. $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t \odot g_t$
4. $\hat{m}_t = m_t / (1-\beta_1^t)$
5. $\hat{v}_t = \max(\hat{v}_{t-1}, v_t / (1-\beta_2^t))$ ← Key: max operation
6. $x_{t+1} = x_t - \eta \hat{m}_t / \sqrt{\hat{v}_t + \epsilon}$

### 정리 5.2 — AMSGrad Regret Bound (Reddi et al. 2018)

Online convex optimization에서, 모든 $t$와 모든 비교 점 $u^*$에 대해 (확률 $\geq 1-\delta$):

$$\sum_{t=1}^T (f_t(x_t) - f_t(u^*)) \leq O\left(\frac{\|u^*\|_\infty \sqrt{\sum_i v_{T,ii}}}{1-\beta_2}\right) + O(\sqrt{T \log(1/\delta)})$$

→ $O(\sqrt{T})$ regret (Adam과 유사하지만 이제 **증명 가능**).

### 정의 5.3 — AdamW Algorithm

**Input**: $x_1, \eta, \beta_1, \beta_2, \epsilon$, **weight decay** $\lambda$.

**For** $t = 1, \ldots, T$:
1-5. Adam의 $m_t, v_t, \hat{m}_t, \hat{v}_t$ 계산
6. **Weight Decay + Step**:
$$x_{t+1} = x_t (1 - \lambda \eta) - \eta \hat{m}_t / \sqrt{\hat{v}_t + \epsilon}$$

**vs. Traditional Adam+L2**:
```python
# Traditional Adam (L2 regularization)
loss = f(x) + (lambda/2) * ||x||^2
grad = nabla_f(x) + lambda * x
adam_step(grad)

# AdamW (weight decay)
adam_step(grad_f(x))
x = x * (1 - lambda*eta)  # Separate decay term
```

### 정리 5.4 — AdamW와 L2의 관계 (Loshchilov & Hutter 2019)

Adam에서 L2 regularization을 적용하면:
$$\text{effective decay} = \frac{\lambda}{\sqrt{v_t + \epsilon}} \approx \frac{\lambda}{\sqrt{v_t}}$$

→ 큰 $v_t$에서는 decay 약화. 반면 AdamW:
$$\text{decay} = \lambda \cdot 1 \text{ (독립적)}$$

따라서 **같은 $\lambda$라도 AdamW가 더 강한 regularization**.

---

## 🔬 증명 스케치: AMSGrad 수렴

### Regret 분해

Online gradient descent의 표준 기법:

$$f_t(x_t) - f_t(u^*) \leq g_t^\top (x_t - u^*)$$

Step은 $x_{t+1} = x_t - \eta \hat{m}_t \odot (\hat{v}_t)^{-1/2}$.

Monotone $\hat{v}_t$ 하에서:
$$\|\hat{v}_{t+1}^{-1/2}\|_2 \leq \|\hat{v}_t^{-1/2}\|_2$$

→ Denominator 제어 가능, standard descent analysis로 regret bound 도출. $\square$

---

## 💻 실험 재현

### 실험 1 — AMSGrad vs Adam on Reddi Counterexample

```python
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

def get_grad(t):
    cycle_pos = (t - 1) % 3
    return 1010.0 if cycle_pos == 0 else -1.0

beta1, beta2 = 0.1, 0.9
eta = 100.0
eps = 1e-8
T = 100

# Adam
x_adam = 0.0
m_adam, v_adam = 0.0, 0.0
x_traj_adam = [x_adam]

for t in range(1, T+1):
    g = get_grad(t)
    m_adam = beta1 * m_adam + (1-beta1) * g
    v_adam = beta2 * v_adam + (1-beta2) * g**2
    m_hat = m_adam / (1 - beta1**t)
    v_hat = v_adam / (1 - beta2**t)
    x_adam -= eta * m_hat / (np.sqrt(v_hat) + eps)
    x_traj_adam.append(x_adam)

# AMSGrad
x_ams = 0.0
m_ams, v_ams = 0.0, 0.0
v_hat_ams = 0.0
x_traj_ams = [x_ams]

for t in range(1, T+1):
    g = get_grad(t)
    m_ams = beta1 * m_ams + (1-beta1) * g
    v_ams = beta2 * v_ams + (1-beta2) * g**2
    m_hat = m_ams / (1 - beta1**t)
    v_hat_raw = v_ams / (1 - beta2**t)
    v_hat_ams = max(v_hat_ams, v_hat_raw)  # Key difference
    x_ams -= eta * m_hat / (np.sqrt(v_hat_ams) + eps)
    x_traj_ams.append(x_ams)

plt.figure(figsize=(12, 6))
plt.plot(x_traj_adam, label='Adam (발산)', linewidth=2, marker='o', markersize=4)
plt.plot(x_traj_ams, label='AMSGrad (수렴)', linewidth=2, marker='s', markersize=4)
plt.xlabel('Step t')
plt.ylabel('$x_t$')
plt.title('Adam vs AMSGrad on Reddi Counterexample')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('amsgrad_vs_adam.png', dpi=150)
plt.show()

print(f"Adam final x: {x_traj_adam[-1]:.2f}")
print(f"AMSGrad final x: {x_traj_ams[-1]:.6f}")
```

**예상**: Adam은 큰 양수로 발산, AMSGrad는 0 근처에 머물러 수렴.

### 실험 2 — AdamW vs Adam (with L2)

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)

# Overfit problem: small data, large model
X = torch.randn(20, 5)
Y = torch.randn(20, 1)

dataset = TensorDataset(X, Y)
loader = DataLoader(dataset, batch_size=4, shuffle=True)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(5, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.fc(x)

# Test data
X_test = torch.randn(100, 5)
Y_test = torch.randn(100, 1)

loss_fn = nn.MSELoss()

# Adam + L2
net_l2 = Net()
opt_l2 = torch.optim.Adam(net_l2.parameters(), lr=0.001, weight_decay=0.01)
loss_train_l2, loss_test_l2 = [], []

for epoch in range(200):
    for x, y in loader:
        logit = net_l2(x)
        loss = loss_fn(logit, y)
        opt_l2.zero_grad()
        loss.backward()
        opt_l2.step()
    with torch.no_grad():
        train_loss = loss_fn(net_l2(X), Y).item()
        test_loss = loss_fn(net_l2(X_test), Y_test).item()
    loss_train_l2.append(train_loss)
    loss_test_l2.append(test_loss)

# AdamW
net_adamw = Net()
opt_adamw = torch.optim.AdamW(net_adamw.parameters(), lr=0.001, weight_decay=0.01)
loss_train_adamw, loss_test_adamw = [], []

for epoch in range(200):
    for x, y in loader:
        logit = net_adamw(x)
        loss = loss_fn(logit, y)
        opt_adamw.zero_grad()
        loss.backward()
        opt_adamw.step()
    with torch.no_grad():
        train_loss = loss_fn(net_adamw(X), Y).item()
        test_loss = loss_fn(net_adamw(X_test), Y_test).item()
    loss_train_adamw.append(train_loss)
    loss_test_adamw.append(test_loss)

# Plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(loss_train_l2, label='Adam+L2 train', linewidth=2)
axes[0].plot(loss_test_l2, label='Adam+L2 test', linewidth=2, linestyle='--')
axes[0].plot(loss_train_adamw, label='AdamW train', linewidth=2)
axes[0].plot(loss_test_adamw, label='AdamW test', linewidth=2, linestyle='--')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('MSE Loss')
axes[0].set_title('Regularization: Adam+L2 vs AdamW')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Weight norm
w_norm_l2 = []
for p in net_l2.parameters():
    w_norm_l2.append(p.data.norm().item())
w_norm_adamw = []
for p in net_adamw.parameters():
    w_norm_adamw.append(p.data.norm().item())

axes[1].bar(np.arange(len(w_norm_l2)), w_norm_l2, label='Adam+L2', alpha=0.7)
axes[1].bar(np.arange(len(w_norm_adamw)) + 0.4, w_norm_adamw, label='AdamW', alpha=0.7)
axes[1].set_xlabel('Parameter Group')
axes[1].set_ylabel('Weight Norm')
axes[1].set_title('Final Weight Magnitudes')
axes[1].legend()
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('adamw_vs_l2.png', dpi=150)
plt.show()

print(f"Adam+L2 final test loss: {loss_test_l2[-1]:.6f}")
print(f"AdamW final test loss: {loss_test_adamw[-1]:.6f}")
```

---

## 🔗 이론과 실전의 간극

### AMSGrad: 이론적 개선, 실전 미흡

AMSGrad는 regret bound를 얻지만, **실전에서는 Adam과 비슷하거나 약간 떨어짐**. 이유:
- Max operation의 overhead
- Monotone $v_t$가 너무 보수적 (initial phase에서 step이 작음)

### AdamW: 실전 필수

최신 SOTA 모델 (Transformers, ResNets)에서는 **AdamW 표준화**. L2와의 차이:
- ResNet: $\lambda \approx 10^{-4}$일 때 Adam+L2와 AdamW 효과 크게 다름
- Vision Transformers: AdamW 없으면 generalization gap 증가

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| AMSGrad: Online convex | Non-convex에서는 모기증명 미약 |
| AdamW: Weight decay 모든 좌표 동등 | 실제로는 coordinate별로 decay 조정 필요할 수 있음 |
| Max operation efficient | Large-scale에서는 memory overhead |

---

## 📌 핵심 정리

$$\boxed{\text{AMSGrad: } \hat{v}_t = \max(\hat{v}_{t-1}, v_t), \quad \text{AdamW: } x \gets x(1-\lambda\eta) - \eta\text{step}}$$

| 개념 | 의미 |
|------|------|
| **Monotone $v_t$** | Step size 안정적 감소 → regret bound |
| **Weight Decay** | L2와 다름: adaptive LR에 영향 안 받음 |
| **실전 선택** | AdamW가 새로운 표준 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): AdamW의 weight decay $(1-\lambda\eta)$가 매우 작으면 어떻게 되는가?

<details>
<summary>힌트 및 해설</summary>

$\lambda = 0.01, \eta = 0.1 \implies (1-\lambda\eta) = 0.999$. 매우 약한 decay.

$\lambda = 0.1, \eta = 0.1 \implies (1-\lambda\eta) = 0.99$. 조금 더 강함.

너무 작으면 regularization 효과 없음. 적절히 큰 $\lambda$와 $\eta$ 필요.

</details>

**문제 2** (심화): Adam+L2에서 L2 penalty가 adaptive LR에 의해 왜 distort되는가? 수식으로 설명.

<details>
<summary>힌트 및 해설</summary>

Loss: $f(x) + (\lambda/2)\|x\|^2 \implies \nabla = \nabla f + \lambda x$.

Adam step: $x \gets x - \eta m_t / \sqrt{v_t}$.

$m_t$에는 $\nabla f$와 $\lambda x$ 둘 다 포함. 하지만 큰 좌표 $i$에서는 $v_t$ 크면 $m_{t,i} / \sqrt{v_{t,i}}$ 작아짐 → L2 penalty $\lambda x_i$도 작아짐.

반대로 작은 좌표에서는 $v_t$ 작으면 L2 penalty 상대적으로 커짐 → unbalanced regularization.

AdamW는 L2를 제약 밖에서 적용 → 모든 좌표에 uniform $\lambda$ 가능.

</details>

**문제 3** (이론-실전): AMSGrad가 온라인 convex에서는 regret bound를 주지만, 실전 non-convex에서 Adam보다 나지 않는 이유?

<details>
<summary>힌트 및 해설</summary>

AMSGrad의 max operation은 **online convex regret 분석에 필수**. 하지만 non-convex 문제에서는:
1. Regret이 아니라 convergence to stationary point 관심
2. Max operation의 보수성 → 초기 step 작음 → convergence 느림
3. 실제 non-convex landscape에서는 Adam의 non-monotonic $v_t$가 실제로 도움될 수 있음 (rare gradient를 빠르게 버림)

따라서 이론적으로는 AMSGrad가 나지만, 실전 non-convex에서는 Adam과 비슷하거나 약함.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ 04. Adam의 수렴 반례](./04-adam-counterexample.md) | [📚 README로 돌아가기](../README.md) | [06. Lion, Sophia와 최신 Optimizer ▶](./06-lion-sophia.md) |

</div>
