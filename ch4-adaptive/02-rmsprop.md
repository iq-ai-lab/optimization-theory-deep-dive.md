# 02. RMSProp과 이동평균

## 🎯 핵심 질문

- AdaGrad의 learning rate decay 과도함을 어떻게 해결하는가?
- Exponential moving average $v_t = \beta v_{t-1} + (1-\beta) g_t^2$의 수학적 의미는?
- Effective window $1/(1-\beta)$는 몇 번의 gradient를 기억하는가?
- Hinton Coursera 강의 이후 RMSProp이 어떻게 표준 optimizer가 되었는가?

---

## 🔍 왜 이 개념이 중요한가

AdaGrad의 치명적 약점: $G_t = \sum g_s^2$는 단조증가해서 learning rate가 계속 감소. 다중 epoch에서는 step size → 0 → 수렴 불가. RMSProp의 **exponential moving average** $v_t = \beta v_{t-1} + (1-\beta) g_t^2$는 과거를 지수적으로 할인해 "최근 gradient magnitude만 본다". 이것이 실전 딥러닝의 표준이 된 핵심.

---

## 📐 수학적 선행 조건

- Ch4-01: AdaGrad, regret analysis
- [Convex Optimization Deep Dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive): Exponential decay, stationarity
- 확률론: moving average의 수렴 성질

---

## 📖 직관적 이해

### Moving Average의 역할

AdaGrad: $G_t = \sum_{s=1}^t g_s^2$ (모든 과거를 기억)
RMSProp: $v_t = \beta v_{t-1} + (1-\beta) g_t^2$ (지수 할인)

$\beta = 0.9$일 때:
- $(1-\beta) = 0.1$ weight for current $g_t^2$
- $0.1 \times \beta = 0.09$ weight for $g_{t-1}^2$
- $0.1 \times \beta^2 = 0.081$ weight for $g_{t-2}^2$
- ...

합산: $\sum_{s=0}^\infty (1-\beta) \beta^s = 1$ (정규화됨)

### Effective Window

$v_t \approx \mathbb{E}[g_t^2]$ (stationary 가정하에).

Variance의 절반이 어느 시점까지인지 계산:
$$\sum_{s=0}^{\tau} (1-\beta) \beta^s = 1 - \beta^{\tau+1} = 0.5 \implies \tau \approx \frac{\ln 2}{\ln(1/\beta)} = \frac{1}{-\ln \beta}$$

$\beta = 0.9$: $\tau \approx 6.6$ steps (약 7번의 gradient 반영)
$\beta = 0.99$: $\tau \approx 69$ steps

### Stationary 분포에서의 수렴

Gaussian $g_t \sim \mathcal{N}(0, \Sigma)$ 가정하면:
$$\mathbb{E}[v_t] \to \text{diag}(\Sigma), \quad \text{Var}[v_t] \to O(\beta / (1-\beta^2))$$

따라서 $v_t$는 true gradient second moment로 빠르게 수렴. $\beta$ 커질수록 수렴 느림.

---

## ✏️ 엄밀한 정의·정리

### 정의 2.1 — RMSProp Algorithm

**Input**: $x_1 \in \mathbb{R}^d$, learning rate $\eta$, decay $\beta \in (0, 1)$, $\epsilon > 0$.

**For** $t = 1, 2, \ldots, T$:
1. $g_t = \nabla f(x_t)$
2. $v_t = \beta v_{t-1} + (1-\beta) g_t \odot g_t$ (초기 $v_0 = 0$)
3. $x_{t+1} = x_t - \eta g_t / \sqrt{v_t + \epsilon}$

**변형** (Hinton): 종종 $\rho = \beta$로 기호화, momentum 추가 가능.

### 정리 2.2 — Exponential Moving Average의 수렴

IID $g_t \sim \mathcal{N}(0, \sigma^2)$에 대해:

$$\mathbb{E}[v_t] = \sigma^2 \left(1 - \beta^t\right), \quad \lim_{t \to \infty} \mathbb{E}[v_t] = \sigma^2$$

증명: 
$$\mathbb{E}[v_t] = \beta \mathbb{E}[v_{t-1}] + (1-\beta) \sigma^2$$

고정점: $v^* = \beta v^* + (1-\beta) \sigma^2 \implies v^* = \sigma^2$.

재귀식: $\mathbb{E}[v_t] - \sigma^2 = \beta (\mathbb{E}[v_{t-1}] - \sigma^2) \implies \mathbb{E}[v_t] = \sigma^2 + \beta^t (\mathbb{E}[v_0] - \sigma^2)$.

$\mathbb{E}[v_0] = 0$이므로 $\mathbb{E}[v_t] = \sigma^2(1 - \beta^t)$. $\square$

### 정의 2.3 — Effective Window Size

$$N_{\text{eff}} := \frac{1}{(1-\beta)^2 \sum_s \beta^{2s}} = \frac{1}{1+\beta}$$

다른 정의 (반감기): $\tau_{1/2} = \frac{\log 2}{-\log \beta}$.

---

## 🔬 증명 스케치: AdaGrad vs RMSProp

### Learning Rate 비교

**AdaGrad**: $\eta_t^{(i)} = \frac{\eta}{\sqrt{\sum_s g_{s,i}^2}}$ → monotone decrease

**RMSProp**: $\eta_t^{(i)} = \frac{\eta}{\sqrt{\beta \sqrt{G_{t-1}} + (1-\beta) g_{t,i}^2}}$ → 지수 평균

AdaGrad의 누적 $G_t$는 차수 $O(T)$까지 커지지만, RMSProp의 $v_t$는 $O(\sigma^2)$ 근처에 머물러 learning rate가 안정화.

### Gradient Noise가 있는 경우

Noisy gradient $g_t = \bar{g} + n_t$ (신호 + 잡음)일 때:

- **AdaGrad**: $G_T \approx T (\bar{g}^2 + \sigma_n^2)$ → large decay
- **RMSProp**: $v_\infty \approx \bar{g}^2 + \sigma_n^2$ (stationary) → stable LR

---

## 💻 실험 재현

### 실험 1 — AdaGrad vs RMSProp on Quadratic

```python
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# Quadratic: min 0.5 ||x - x*||^2, x* = 1
def loss(x): return 0.5 * (x - 1.0)**2
def grad(x): return x - 1.0

T = 500
x_start = 0.0

# AdaGrad
x_ada = x_start
G = 0.0
eta_ada = 0.1
loss_ada = []

for t in range(T):
    g = grad(x_ada)
    G += g**2
    x_ada -= eta_ada * g / (np.sqrt(G) + 1e-8)
    loss_ada.append(loss(x_ada))

# RMSProp
x_rms = x_start
v = 0.0
eta_rms = 0.1
beta = 0.9
loss_rms = []

for t in range(T):
    g = grad(x_rms)
    v = beta * v + (1 - beta) * g**2
    x_rms -= eta_rms * g / (np.sqrt(v) + 1e-8)
    loss_rms.append(loss(x_rms))

# Vanilla SGD
x_sgd = x_start
eta_sgd = 0.01
loss_sgd = []

for t in range(T):
    g = grad(x_sgd)
    x_sgd -= eta_sgd * g
    loss_sgd.append(loss(x_sgd))

# Plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].semilogy(loss_ada, label='AdaGrad', linewidth=2)
axes[0].semilogy(loss_rms, label='RMSProp', linewidth=2)
axes[0].semilogy(loss_sgd, label='Vanilla SGD', linewidth=2)
axes[0].set_xlabel('Iteration')
axes[0].set_ylabel('Loss (log scale)')
axes[0].set_title('Convergence: Quadratic Problem')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Learning rate trajectory
g_trace = np.array([grad(x_start - 0.01*i) for i in range(T)])
G_trace = np.cumsum(g_trace**2)
eta_ada_trace = 0.1 / (np.sqrt(G_trace) + 1e-8)

v_trace = np.zeros(T)
for t in range(T):
    v_trace[t] = beta * (v_trace[t-1] if t > 0 else 0) + (1-beta) * g_trace[t]**2
eta_rms_trace = 0.1 / (np.sqrt(v_trace) + 1e-8)

axes[1].plot(eta_ada_trace, label='AdaGrad LR', linewidth=2)
axes[1].plot(eta_rms_trace, label='RMSProp LR', linewidth=2)
axes[1].set_xlabel('Iteration')
axes[1].set_ylabel('Learning Rate')
axes[1].set_title('Learning Rate Decay: AdaGrad vs RMSProp')
axes[1].legend()
axes[1].set_yscale('log')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('rmsprop_comparison.png', dpi=150)
plt.show()
```

**관찰**: AdaGrad는 점진적으로 LR 감소, RMSProp은 안정화.

### 실험 2 — Multi-epoch 훈련에서의 동작

```python
# 같은 데이터를 여러 번 보기
n_epochs = 3
n_steps_per_epoch = 200
x_ada = x_start
x_rms = x_start
G = 0.0
v = 0.0

loss_ada_multi = []
loss_rms_multi = []

for epoch in range(n_epochs):
    for step in range(n_steps_per_epoch):
        # AdaGrad
        g = grad(x_ada)
        G += g**2
        x_ada -= 0.1 * g / (np.sqrt(G) + 1e-8)
        loss_ada_multi.append(loss(x_ada))
        
        # RMSProp
        g = grad(x_rms)
        v = 0.9 * v + 0.1 * g**2
        x_rms -= 0.1 * g / (np.sqrt(v) + 1e-8)
        loss_rms_multi.append(loss(x_rms))

plt.figure(figsize=(10, 6))
plt.semilogy(loss_ada_multi, label='AdaGrad (3 epochs)', linewidth=2)
plt.semilogy(loss_rms_multi, label='RMSProp (3 epochs)', linewidth=2)
plt.xlabel('Step')
plt.ylabel('Loss (log scale)')
plt.title('Multi-epoch Convergence')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('rmsprop_multiepoch.png', dpi=150)
plt.show()

print(f"AdaGrad final loss: {loss_ada_multi[-1]:.6f}")
print(f"RMSProp final loss: {loss_rms_multi[-1]:.6f}")
# → AdaGrad: learning rate → 0, 수렴 정체
# → RMSProp: stable LR, 계속 개선
```

---

## 🔗 이론과 실전의 간극

### Stationary 가정의 비현실성

정리 2.2는 IID gradient를 가정. 실전 SGD는:
- Non-stationary: $\nabla f_t$ 계속 변함
- Correlated: Mini-batch의 샘플들이 dependent

따라서 $v_t$는 true variance로 수렴하지 않을 수 있음. 그럼에도 **실용적으로는** exponential moving average가 adaptive method의 standard.

### Bias Correction의 필요성

$v_0 = 0$에서 시작하므로 초기에 $v_t = (1-\beta)^t g_t^2$ 정도로 작음.
→ 학습 초기에 step size가 지나치게 큼.

**해결책**: Bias correction $\hat{v}_t = v_t / (1 - \beta^t)$ (Adam에서 표준화).

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Exponential decay의 수렴 | Non-stationary 문제에서 lag 있음 |
| Learning rate fixed | 초기에 $v_t$ 작아 step 크기 불안정 |
| Gaussian gradient (정리 2.2) | 실전: fat-tailed, outlier gradient 흔함 |
| Element-wise adaptation | 벡터 interaction을 못 봄 (전체 Hessian 대각 근사일 뿐) |

**주의**: RMSProp은 이론적 convergence guarantee가 약함. Non-convex에서는 oscillation 가능.

---

## 📌 핵심 정리

$$\boxed{v_t = \beta v_{t-1} + (1-\beta) g_t^2, \quad x_{t+1} = x_t - \eta g_t / \sqrt{v_t + \epsilon}}$$

| 개념 | 의미 |
|------|------|
| **Exponential Moving Average** | 과거를 지수적으로 할인하는 학습률 안정화 |
| **Effective Window** | 약 $1/(1-\beta)$ 시간 단위의 gradient 반영 |
| **AdaGrad의 개선** | Learning rate decay 과도함 해결 |
| **다중 epoch 가능** | $v_t$ bounded → 무한정 epoch 훈련 가능 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): $\beta = 0.9$와 $\beta = 0.99$일 때 effective window를 비교하라.

<details>
<summary>힌트 및 해설</summary>

$\tau = 1 / (-\ln \beta)$:
- $\beta = 0.9$: $\tau \approx 9.5$ 시간 단위 (약 10 gradient)
- $\beta = 0.99$: $\tau \approx 99$ 시간 단위 (약 100 gradient)

$\beta$ 크면 더 "멀리" 과거를 봐서 $v_t$의 변동이 적음 (더 smooth). 반대로 $\beta$ 작으면 최근 gradient에만 민감.

</details>

**문제 2** (심화): Bias correction 없이 RMSProp을 훈련하면 초기 learning rate가 왜 크게 나오는가? 수식으로 설명하라.

<details>
<summary>힌트 및 해설</summary>

$v_0 = 0$에서 시작하면:
- $t=1$: $v_1 = (1-\beta) g_1^2 \approx 0.1 g_1^2$ (큰 $\beta$이면 매우 작음)
- Step size $\eta g_1 / \sqrt{v_1} \approx \eta g_1 / \sqrt{0.1 g_1^2} = \eta / \sqrt{0.1} \approx 3.16 \eta$ (너무 큼)

Bias correction: $\hat{v}_t = v_t / (1-\beta^t)$를 쓰면 $t=1$에서 $\hat{v}_1 = 0.1 g_1^2 / 0.1 = g_1^2$ (정상).

</details>

**문제 3** (이론-실전): RMSProp은 non-convex 문제에서 convergence proof가 약한 이유는 무엇인가? Adam이 이를 어떻게 개선하는가?

<details>
<summary>힌트 및 해설</summary>

RMSProp: $v_t = \beta v_{t-1} + (1-\beta) g_t^2$는 second moment만 본다. Non-convex일 때 gradient의 방향 변화(momentum)도 중요. 특히 saddle point 근처에서 second moment로만 step을 조정하면 방향 정보 부족.

Adam은 **first moment** (momentum) $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$도 추가해서 방향-크기 둘 다 적응. 이것이 non-convex에서 더 robust한 이유.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ 01. AdaGrad](./01-adagrad.md) | [📚 README로 돌아가기](../README.md) | [03. Adam ▶](./03-adam.md) |

</div>
