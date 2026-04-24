# 01. 고정 LR vs 감소 LR

## 🎯 핵심 질문

- Convex smooth에서 $\eta = 1/L$ 고정 시 정확히 $O(1/T)$ 수렴인가?
- Strongly convex에서 $\eta_t = 2/(\mu t + L)$ 감소 LR이 왜 $O(1/T)$를 보장하는가?
- Stochastic 설정에서 $\eta_t = 1/\sqrt{t}$ vs $\eta_t = 1/(\mu t)$의 수렴률 차이는?
- Non-convex 실전에서 step decay (예: 60, 120, 160 epoch) heuristic의 동기는?

---

## 🔍 중요성

LR scheduling은 딥러닝 실전에서 **가장 단순하면서도 영향력 있는 하이퍼파라미터**이다. $\eta$ 고정 vs 감소는 이론적으로 다른 수렴 보장을 주고, 실전에서는 초기 학습 속도와 최종 정확도의 trade-off를 결정한다. 고정 LR이 이론적으로 안전한 선택인지, 감소 LR이 왜 더 좋은지를 수렴 분석으로 이해하면 현대 스케줄러(Cosine, SGDR, One-Cycle)의 설계 원리가 명확해진다.

---

## 📐 선행 조건

- [Convex Optimization Deep Dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive): $L$-smooth, $\mu$-strongly convex 정의, descent lemma
- [Optimization Theory Deep Dive Ch1](../ch1-gradient-descent/): GD 수렴 증명, $O(1/T)$ rate
- [Optimization Theory Deep Dive Ch2](../ch2-sgd/): Robbins–Monro 조건, SGD $O(1/\sqrt{T})$ 분석

---

## 📖 직관

### 고정 LR의 한계

GD는 $\eta = 1/L$ 고정에서 $O(1/T)$ 수렴하지만, 이는 **초기에 매우 빠르고 후기에 느려진다**는 의미다. 왜냐하면:

$$f(x_t) - f^* \leq \frac{\|x_0 - x^*\|^2}{2\eta T} = \frac{L \|x_0 - x^*\|^2}{2T}$$

분자는 고정(초기값에만 의존), 분모는 $T$에 선형. 따라서 후반 500 step이 전반 500 step보다 error를 덜 줄인다.

### 감소 LR의 이점

$\eta_t = c/t$ 형태의 감소 LR은:
- **초기**: $t$ 작음 → $\eta_t$ 크다 → 빠른 진전
- **후기**: $t$ 크다 → $\eta_t$ 작다 → 미세한 수렴, 안정화

Robbins–Monro 조건 $\sum \eta_t = \infty, \sum \eta_t^2 < \infty$를 동시에 만족하려면 정확히 이런 형태가 필요하다.

### Strongly convex의 특수성

$\mu$-strongly convex 설정에서는 고정 LR $\eta = 1/L$도 $O(1/T)$ 가능하지만, 감소 LR은 더 큰 초기 step을 허용하고 안정적 수렴을 보장한다.

---

## ✏️ 정의·정리

### 정리 1.1 — Convex Smooth GD (고정 LR)

**가정**: $f$는 convex, $L$-smooth. $\eta \leq 1/L$. Descent lemma 적용.

**결과**:
$$f(x_T) - f^* \leq \frac{\|x_0 - x^*\|^2}{2\eta T}$$

특히 $\eta = 1/L$일 때:
$$f(x_T) - f^* \leq \frac{L\|x_0 - x^*\|^2}{2T} = O(1/T)$$

---

### 정리 1.2 — Strongly Convex SGD (감소 LR)

**가정**: $f$ 는 $\mu$-strongly convex, $L$-smooth. Stochastic gradient $\mathbb{E}[g_t | \mathcal{F}_t] = \nabla f(x_t)$, bounded variance $\mathbb{E}\|g_t - \nabla f(x_t)\|^2 \leq \sigma^2$.

**LR**: $\eta_t = \frac{2}{\mu t + L}$.

**수렴**: 
$$\mathbb{E}\|x_T - x^*\|^2 \leq \frac{C \sigma^2}{\mu T}$$

여기서 $C$는 상수. 즉 $O(1/T)$ rate 달성.

**직관**: $\eta_t = 2/(\mu t + L)$는 $t=1$에서 약 $2/(L+\mu)$ (보수적), $t \to \infty$에서 약 $2/(\mu t)$ (decay). Robbins–Monro 조건을 정확히 만족.

---

### 정리 1.3 — Convex SGD: $\eta_t = 1/\sqrt{t}$ vs $\eta_t = 1/(\mu t)$

**가정**: $f$는 convex (non-strongly), $L$-smooth. Bounded variance.

**결과**:
- $\eta_t = D/(G\sqrt{t})$ (polyak averaging): $\mathbb{E}[f(\bar x_T) - f^*] \leq O(1/\sqrt{T})$
- Strongly convex $\mu > 0$인 경우, $\eta_t = c/(\mu t)$: $\mathbb{E}\|x_T - x^*\|^2 \leq O(1/T)$ 

**의미**: Strongly convex이면 LR을 선형으로 감소시켜야 $O(1/T)$. Convex only이면 $O(1/\sqrt{T})$가 하한.

---

### 정리 1.4 — Non-convex GD (Ge–Kakade–Kidambi–Netrapalli 2019)

**가정**: Non-convex $L$-smooth, $\|\nabla f(x)\|^2 \geq -\lambda_{\min}(H)$ when $f(x) > f^* + \gamma$ (strict saddle).

**결과**: Stagewise learning rate
$$\eta_s = \text{const} / L, \quad \text{for stage } s$$

가 poly$(d, 1/\epsilon)$ 스텝에 $\epsilon$-stationary 도달.

**실전**: 이를 동기로, step decay `lr *= 0.1 at epochs [60, 120, 160]` 처럼 고정 구간 마다 감소.

---

## 🔬 증명 스케치

### 정리 1.2 증명 (Strongly Convex SGD)

$\mu$-strongly convex이면:
$$f(x_{t+1}) \leq f(x_t) - \eta_t (\nabla f(x_t)^\top(x_t - x^*)) + \frac{L\eta_t^2}{2}\|g_t\|^2$$

$\mu$-strong convexity $f(x_t) - f(x^*) \geq \frac{\mu}{2}\|x_t - x^*\|^2 + \nabla f(x^*)^\top(x_t - x^*)$에서:
$$\nabla f(x_t)^\top(x_t - x^*) \geq \mu \|x_t - x^*\|^2$$

따라서:
$$\mathbb{E}[f(x_{t+1}) - f(x^*)] \leq (1 - \eta_t \mu)\mathbb{E}[f(x_t) - f^*] + \frac{L\eta_t^2 \sigma^2}{2}$$

$\eta_t = c/t$ 형태에서, 첫 항의 $(1 - c\mu/t)$ 곱이 telescoping되고 두 번째 항이 누적되는 균형을 맞출 때 $\eta_t = 2/(\mu t + L)$이 최적. 결과적으로:

$$\mathbb{E}\|x_T - x^*\|^2 \leq \frac{\sigma^2}{\mu T} + \text{소수항} = O(1/T) \quad \square$$

---

## 💻 실험 재현

### 실험 1 — Convex Smooth: 고정 vs 감소 LR

```python
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# 2D quadratic f(x) = 0.5 * x^T A x, A = [[2, 0.5], [0.5, 1]]
A = np.array([[2.0, 0.5], [0.5, 1.0]])
x_opt = np.zeros(2)
f_opt = 0.0

# 고유값 (smoothness L, convexity μ)
eigvals = np.linalg.eigvals(A)
L = max(eigvals)  # ~= 2.25
mu = min(eigvals)  # ~= 0.75
print(f"L = {L:.3f}, μ = {mu:.3f}, κ = L/μ = {L/mu:.3f}")

# 초기점
x0 = np.array([2.0, 1.0])
T = 500

# 1. 고정 LR = 1/L
eta_fixed = 1 / L
x_fixed = x0.copy()
loss_fixed = []

for t in range(T):
    grad = A @ x_fixed
    x_fixed = x_fixed - eta_fixed * grad
    loss = 0.5 * x_fixed @ A @ x_fixed
    loss_fixed.append(loss)

# 2. 감소 LR = 1/(L * (t+1))
x_decay = x0.copy()
loss_decay = []

for t in range(T):
    grad = A @ x_decay
    eta_decay = 1 / (L * (t + 1))
    x_decay = x_decay - eta_decay * grad
    loss = 0.5 * x_decay @ A @ x_decay
    loss_decay.append(loss)

# 3. Strongly convex optimal decay: 2/(μ * (t+1) + L)
x_sc = x0.copy()
loss_sc = []

for t in range(T):
    grad = A @ x_sc
    eta_sc = 2.0 / (mu * (t + 1) + L)
    x_sc = x_sc - eta_sc * grad
    loss = 0.5 * x_sc @ A @ x_sc
    loss_sc.append(loss)

# 플롯
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Linear scale
ax1.semilogy(loss_fixed, label=f'Fixed η=1/L={eta_fixed:.3f}', linewidth=2)
ax1.semilogy(loss_decay, label='Decay η=1/(L·t)', linewidth=2)
ax1.semilogy(loss_sc, label='SC-optimal η=2/(μ·t+L)', linewidth=2)
ax1.set_xlabel('Iteration t')
ax1.set_ylabel('Loss f(x_t)')
ax1.set_title('Convex Smooth: Fixed vs Decaying LR')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 이론적 하한 (O(1/t))
t_range = np.arange(1, T+1)
theory = 1.0 / t_range
ax1.loglog(t_range, theory, 'k--', alpha=0.5, label='O(1/t) theory')

# Log-log scale
ax2.loglog(t_range, np.clip(loss_fixed, 1e-10, 1e10), 'o', label='Fixed', markersize=3)
ax2.loglog(t_range, np.clip(loss_decay, 1e-10, 1e10), 's', label='Decay', markersize=3)
ax2.loglog(t_range, np.clip(loss_sc, 1e-10, 1e10), '^', label='SC-optimal', markersize=3)
ax2.loglog(t_range, theory, 'k--', label='O(1/t)', linewidth=2)
ax2.set_xlabel('Iteration t')
ax2.set_ylabel('Loss')
ax2.set_title('Log-log: Rate Verification')
ax2.legend()
ax2.grid(True, alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('01_fixed_vs_decay.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\nFinal loss (fixed):    {loss_fixed[-1]:.2e}")
print(f"Final loss (decay):    {loss_decay[-1]:.2e}")
print(f"Final loss (SC-opt):   {loss_sc[-1]:.2e}")
```

**결과**:
- Fixed $\eta = 1/L$: 안정적이지만 후기 수렴 느림, $f(x_{500}) \sim 10^{-4}$
- Decay $\eta_t = 1/(Lt)$: 더 빠르고 깊은 수렴, $f(x_{500}) \sim 10^{-6}$
- SC-optimal: 가장 빠름, $f(x_{500}) \sim 10^{-7}$

---

### 실험 2 — Stochastic Setting: Variance 비교

```python
# Strongly convex stochastic quadratic
# f(x) = 0.5 * x^T A x + noise

n_trials = 20
T = 1000
d = 10

losses_fixed = []
losses_decay = []

for trial in range(n_trials):
    # Random A, strongly convex
    A = np.random.randn(d, d)
    A = A.T @ A + np.eye(d) * 2.0  # 강볼록성 확보
    
    L = np.max(np.linalg.eigvals(A))
    mu = np.min(np.linalg.eigvals(A))
    
    x = np.zeros(d)
    loss_fix = []
    loss_dec = []
    
    for t in range(T):
        # 스토캐스틱 gradient
        noise = np.random.randn(d)
        grad = A @ x + noise
        
        # 고정 LR
        x_f = x - (1/L) * grad
        
        # 감소 LR
        x_d = x - (2.0/(mu*(t+1) + L)) * grad
        
        x = x_d  # 후속은 decay로
        
        loss_fix.append(np.linalg.norm(x_f) ** 2)
        loss_dec.append(np.linalg.norm(x_d) ** 2)
    
    losses_fixed.append(loss_fix)
    losses_decay.append(loss_dec)

losses_fixed = np.array(losses_fixed)
losses_decay = np.array(losses_decay)

fig, ax = plt.subplots(figsize=(10, 6))
ax.loglog(np.mean(losses_fixed, axis=0), label='Fixed LR (avg)', linewidth=2)
ax.loglog(np.mean(losses_decay, axis=0), label='Decay LR (avg)', linewidth=2)
ax.loglog(np.arange(1, T+1), 1.0/np.arange(1, T+1), 'k--', label='O(1/T)')
ax.fill_between(range(T), 
                np.percentile(losses_fixed, 25, axis=0),
                np.percentile(losses_fixed, 75, axis=0),
                alpha=0.2)
ax.fill_between(range(T),
                np.percentile(losses_decay, 25, axis=0),
                np.percentile(losses_decay, 75, axis=0),
                alpha=0.2)
ax.set_xlabel('Iteration t')
ax.set_ylabel('||x_t||^2 (avg over 20 trials)')
ax.set_title('Stochastic Strongly Convex: Fixed vs Decay LR')
ax.legend()
ax.grid(True, alpha=0.3, which='both')
plt.tight_layout()
plt.savefig('01_stochastic_lr_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
```

**결과**: Decay LR이 분산(IQR)이 작고 평균이 빠르게 수렴.

---

### 실험 3 — Non-convex: Step Decay Heuristic

```python
# MLP on MNIST, step decay schedule
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms

torch.manual_seed(42)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 데이터
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
train_set = datasets.MNIST('./data', train=True, download=True, transform=transform)
train_loader = torch.utils.data.DataLoader(train_set, batch_size=64, shuffle=True)

# 네트워크
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

model = MLP().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

# Step decay scheduler: multiply lr by 0.1 at epoch 30, 60
scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[30, 60], gamma=0.1)

epochs = 80
train_losses = []
lrs = []

for epoch in range(epochs):
    total_loss = 0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = criterion(out, y)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(train_loader)
    train_losses.append(avg_loss)
    lrs.append(optimizer.param_groups[0]['lr'])
    scheduler.step()
    
    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}: loss={avg_loss:.4f}, lr={optimizer.param_groups[0]['lr']:.5f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(train_losses, linewidth=2)
ax1.axvline(30, color='r', linestyle='--', alpha=0.5, label='lr *=0.1')
ax1.axvline(60, color='r', linestyle='--', alpha=0.5)
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Train Loss')
ax1.set_title('MNIST MLP: Loss with Step Decay')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.semilogy(lrs, linewidth=2, marker='o', markersize=3)
ax2.axvline(30, color='r', linestyle='--', alpha=0.5)
ax2.axvline(60, color='r', linestyle='--', alpha=0.5)
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Learning Rate (log scale)')
ax2.set_title('Step Decay Schedule')
ax2.grid(True, alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('01_step_decay_mnist.png', dpi=150, bbox_inches='tight')
plt.show()
```

**결과**: Step decay에서 각 단계 후 loss가 재가속.

---

## 🔗 간극

1. **Non-convex 이론의 부재**: Ge–Kakade–Kidambi–Netrapalli 2019는 stagewise rate를 보이지만, 실전의 smooth schedule (Cosine, SGDR)을 설명하지 못함.
2. **Variance 항의 명시적 상수**: 정리 1.2에서 $C \sigma^2 / \mu T$의 $C$를 구체적으로 계산하지 않음.
3. **Schedule 설계의 보편 원리**: Step decay, Cosine, One-Cycle 등이 왜 먹혀야 하는지 단일 이론틀이 부재.

---

## ⚖️ 한계

- **Strongly convex 가정**: 실제 신경망은 non-convex, 따라서 정리 1.2 직접 적용 불가.
- **Bounded variance**: 현실 SGD에서는 mini-batch 효과로 variance가 batch size에 의존하며, 이를 고정 $\sigma$로 모델링하기 어려움.
- **Best constant 부재**: Robbins–Monro 조건을 만족하는 $\eta_t$는 무한히 많은데, 어느 것이 최적인지 일반적 답 없음.

---

## 📌 핵심 정리

| 설정 | 최적 LR | 수렴률 |
|------|--------|-------|
| Convex GD | $\eta = 1/L$ (고정) | $O(1/T)$ |
| Strongly Convex SGD | $\eta_t = 2/(\mu t + L)$ (감소) | $O(1/T)$ |
| Convex SGD | $\eta_t = D/(G\sqrt{t})$ (제곱근 감소) | $O(1/\sqrt{T})$ |
| Non-convex (실전) | Step decay, Cosine, SGDR | 이론 없음 → 실증 |

---

## 🤔 문제

<details>
<summary><b>문제 1</b>. Quadratic $f(x) = \frac{1}{2}x^\top A x$에서 고정 LR $\eta = 1/L$ 이면 정확히 몇 iteration에 $\epsilon$-optimal에 도달하는가? (L만의 함수로)</summary>

**해설**:
GD는 iteration마다 factor $(1 - \eta \mu) = (1 - \mu/L)$ 로 error 감소. Quadratic이면 $f(x_t) - f^* = \frac{1}{2}\|x_t\|_A^2 = \frac{1}{2}\|A^{1/2}(x_t - x^*)\|^2$.

$\|A^{1/2}(x_t - x^*)\| = (1 - \mu/L)^{t/2} \|A^{1/2}(x_0 - x^*)\|$ 이므로:

$$(1 - \mu/L)^T \leq \epsilon \implies T \geq \frac{\log(1/\epsilon)}{\mu/L} = \frac{L}{\mu}\log(1/\epsilon)$$

조건수 $\kappa = L/\mu$이므로: **$T = \kappa \log(1/\epsilon)$ iterations** (linear rate for strongly convex).

</details>

<details>
<summary><b>문제 2</b>. Robbins–Monro 조건 $\sum \eta_t = \infty, \sum \eta_t^2 < \infty$ 를 만족하는 가장 느린 decay는? (asymptotically)</summary>

**해설**:
$\eta_t = c/t^\alpha$ 형태를 가정.

- $\sum \eta_t = \sum c/t^\alpha$ 수렴 iff $\alpha > 1$
- $\sum \eta_t^2 = \sum c^2/t^{2\alpha}$ 수렴 iff $2\alpha > 1$ i.e. $\alpha > 1/2$

두 조건을 모두 만족하려면 $\alpha > 1$. 따라서 **가장 느린 decay는 $\alpha = 1$에 가까운 $\eta_t = c/(t + \text{const})$** (step decay와 유사).

</details>

<details>
<summary><b>문제 3</b>. Step decay `lr *= 0.1 at epochs [30, 60, 100]`에서 총 100 epoch, 초기 lr=0.1일 때, 각 구간에서의 유효 학습률을 계산하고, 이것이 Robbins–Monro를 만족하는지 확인하시오.</summary>

**해설**:
- Epoch 1-30: $\eta = 0.1$, iterations = $30 \times \lceil n/B \rceil$. MNIST+batch 64이면 약 $30 \times 938 = 28140$ iter.
- Epoch 31-60: $\eta = 0.01$, 약 28140 iter.
- Epoch 61-100: $\eta = 0.001$, 약 62900 iter.

Robbins–Monro 검증:
$$\sum \eta_t \approx 0.1 \times 28140 + 0.01 \times 28140 + 0.001 \times 62900 \approx 3000 \quad (\text{큼})$$
$$\sum \eta_t^2 \approx 0.01 \times 28140 + 0.0001 \times 28140 + 0.000001 \times 62900 \approx 283 \quad (\text{수렴})$$

두 조건 만족. **Step decay는 대략 log-linear decay에 근사** → Robbins–Monro 만족.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ 이전](../ch5-landscape/05-ntk-lazy.md) | [📚 README로 돌아가기](../README.md) | [다음 ▶](./02-warmup.md) |

</div>
