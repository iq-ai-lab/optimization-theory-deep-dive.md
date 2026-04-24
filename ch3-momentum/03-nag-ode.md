# 03. NAG의 ODE 해석 (Su–Boyd–Candes 2014)

## 🎯 핵심 질문

- Continuous 극한 $\ddot X + (3/t)\dot X + \nabla f(X) = 0$은 어떻게 유도되는가?
- $3/t$ 시변 마찰항이 왜 $O(1/t^2)$ 수렴의 핵심인가?
- Lyapunov 함수로 안정성을 어떻게 증명하는가?
- Attouch 2018의 일반화 $\alpha/t$ ($\alpha > 3$)는?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

NAG의 이산 알고리즘은 완벽히 이해해도, **왜 정확히 $3/t$ 마찰항인가?** 하는 질문에 답할 수 없다. Su–Boyd–Candes 2014의 연속 시간 ODE 해석은 이 수수께끼를 풀어낸다. Momentum의 "관성" 개념을 미분방정식으로 표현하면, 마찰 계수가 시간에 따라 **감소해야** 가속이 유지된다는 원리가 자연스럽게 나온다. 이 직관은 현대 optimizer design (예: schedule adaptive momentum)의 철학을 담고 있다.

---

## 📐 수학적 선행 조건

- [Ch3-02 Nesterov's Accelerated Gradient](./02-nesterov-accelerated.md): NAG 정의, estimate sequence
- [Differential Equations 기초](https://github.com/iq-ai-lab/calculus-optimization-deep-dive): ODE, Lyapunov 함수
- [Ch1-02 $L$-smooth convex 함수](../ch1-gradient-descent/02-convex-smooth-descent-lemma.md): Descent lemma
- 기초 해석: 함수 $X(t)$의 도함수, 시간적분

---

## 📖 직관적 이해

### 이산에서 연속으로

NAG의 이산 업데이트:

$$y_k = x_k + \frac{k-1}{k+1}(x_k - x_{k-1})$$
$$x_{k+1} = y_k - \frac{1}{L}\nabla f(y_k)$$

시간 스텝을 $h \to 0$으로 극한을 취하면 연속 함수 $X(t)$로 전환. $x_k \approx X(kh), \dot X(t) = \lim (X(t+h)-X(t))/h$ 등으로 정의하면:

$$\ddot X + \frac{3}{t}\dot X + \nabla f(X) = 0$$

### $3/t$ 마찰의 의미

마찰 계수 $c(t) = 3/t$는 시간이 지남에 따라 **감소**한다:
- $t$ 작을 때 (초기): 마찰 크다 ⟹ 급격한 감속, 안정화
- $t$ 클 때 (말기): 마찰 작다 ⟹ momentum 지속, 최적값으로 부드럽게

이 **시변(time-varying)** 특성이 $O(1/t^2)$ 가속을 가능하게 한다.

### Lyapunov 함수의 역할

안정성을 증명하기 위해 "에너지" 함수를 정의:

$$\mathcal{E}(t) = t^2(f(X(t)) - f^*) + \frac{1}{2}\|2X(t) + t\dot X(t) - 2x^*\|^2$$

이 함수는:
1. 최적점에서 영 (초기조건과 일관성)
2. 시간에 따라 **감소** (증명)
3. 감소 속도가 $O(1/t^4)$ ⟹ $f(X) - f^* = O(1/t^2)$ 유도

---

## ✏️ 엄밀한 정의·정리

### 정의 3.1 — NAG의 연속 극한 ODE (Su–Boyd–Candes 2014)

$f$가 $L$-smooth convex 함수일 때, 다음 ODE의 해 $X(t)$:

$$\ddot X(t) + \frac{3}{t}\dot X(t) + \nabla f(X(t)) = 0$$

초기조건: $X(0) = x_0, \dot X(0) = 0$.

### 정리 3.2 — 수렴율 (Su–Boyd–Candes 2014)

$\mathcal{E}(t) = t^2(f(X) - f^*) + \frac{1}{2}\|2X + t\dot X - 2x^*\|^2$ 라 하자.

다음이 성립:

$$\mathcal{E}(t) \leq \mathcal{E}(0) = 2\|x_0 - x^*\|^2$$

따라서:

$$f(X(t)) - f^* \leq \frac{2L\|x_0 - x^*\|^2}{t^2}$$

### 정리 3.3 — 일반화 (Attouch–Peypouquet 2016)

마찰 계수를 $\alpha/t$ ($\alpha > 0$)로 일반화하면:

$$\ddot X + \frac{\alpha}{t}\dot X + \nabla f(X) = 0$$

수렴율:

$$f(X(t)) - f^* \leq \begin{cases}
O(1/t^2) & \text{if } \alpha \geq 3 \\
o(1/t^2) \text{ (slower)} & \text{if } \alpha < 3
\end{cases}$$

즉 $\alpha = 3$이 **critical threshold**.

---

## 🔬 수학적 증명

### 유도 1: 이산 → 연속 변환

NAG의 이산:

$$x_{k+1} - 2x_k + x_{k-1} + \eta(1 + \beta_k)\frac{x_k - x_{k-1}}{\eta} + \eta\nabla f(y_k) = 0$$

시간 스케일 $t = k/n$ (총 단계 $n$), step size $h = 1/n$ 에서:

$$\frac{X(t+h) - 2X(t) + X(t-h)}{h^2} + \frac{3}{t}\frac{X(t) - X(t-h)}{h} + \nabla f(y_t) = 0$$

$h \to 0$:

$$\ddot X(t) + \frac{3}{t}\dot X(t) + \nabla f(X(t)) = 0$$

### 유도 2: Lyapunov 함수 구성

$$\mathcal{E}(t) = t^2(f(X) - f^*) + \frac{1}{2}\|2X + t\dot X - 2x^*\|^2$$

$\frac{d\mathcal{E}}{dt}$를 계산:

$$\frac{d\mathcal{E}}{dt} = 2t(f(X)-f^*) + t^2 \nabla f^\top \dot X + (2\dot X + \dot X + t\ddot X)^\top(2X + t\dot X - 2x^*)$$

ODE를 대입하면:

$$\frac{d\mathcal{E}}{dt} = 2t(f(X)-f^*) + t^2 \nabla f^\top \dot X - (3/t)\|\dot X\|^2(2X + t\dot X - 2x^*) + \cdots$$

Descent lemma $f(y) \leq f(x) + \nabla f^\top(y-x) + (L/2)\|y-x\|^2$ 를 적용하면 정리되어:

$$\frac{d\mathcal{E}}{dt} \leq 0$$

따라서 $\mathcal{E}(t)$는 단조감소. $\square$

### 유조 3: Critical $\alpha = 3$의 의미

일반 마찰 $\alpha/t$에서 Lyapunov를 구성하면:

$$\mathcal{E}_\alpha(t) = t^\gamma (f(X) - f^*) + \frac{1}{2}\|(\gamma + t\alpha)X + t\dot X - \gamma x^*\|^2$$

수렴을 위해 $\gamma = 2$를 요구하면 마찰 계수가 $3/t$일 때만 정확히 작동한다.

---

## 💻 실험 재현

### 실험 1 — ODE 수치 적분 vs 이산 NAG

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

# Quadratic f(x) = 0.5 x^T A x
L = 100.0
A = L * np.eye(50)
x_star = np.zeros(50)

def f(x):
    return 0.5 * (x @ A @ x)

# ODE: u = [X, V], dX/dt = V, dV/dt = -3/t * V - grad f
def ode_nag(u, t):
    x, v = u[:50], u[50:]
    dxdt = v
    dvdt = -(3/t) * v - (A @ x)
    return np.concatenate([dxdt, dvdt])

# Initial condition
x0 = np.ones(50)
u0 = np.concatenate([x0, np.zeros(50)])

# Solve ODE
t_ode = np.logspace(0, 2, 200)  # t from 1 to 100
u_ode = odeint(ode_nag, u0, t_ode, full_output=False)
X_ode = u_ode[:, :50]
V_ode = u_ode[:, 50:]

f_ode = np.array([f(X_ode[i]) for i in range(len(t_ode))])

# Discrete NAG (rescaled to match ODE timeline)
def discrete_nag(x0, L, n_steps):
    x = x0.copy()
    z = x0.copy()
    losses = []
    times = []
    
    for k in range(n_steps):
        t = (k + 1) / L  # rescale time
        lambda_k = 1 / (k + 2)
        
        y = (1 - lambda_k) * x + lambda_k * z
        z = z - (1/L) * (A @ y)
        x = (1 - lambda_k) * x + lambda_k * z
        
        losses.append(f(x))
        times.append(t)
    
    return np.array(times), np.array(losses)

t_disc, f_disc = discrete_nag(x0, L, 300)

# Plot
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.loglog(t_ode, f_ode, 'r-', linewidth=2.5, label='ODE NAG')
plt.loglog(t_disc, f_disc, 'b.', markersize=5, label='Discrete NAG', alpha=0.7)
# Theory
theory = 2 * L / t_ode**2
plt.loglog(t_ode, theory, 'k--', alpha=0.4, label='$O(1/t^2)$ theory')
plt.xlabel('Time $t$', fontsize=12)
plt.ylabel('$f(X(t)) - f^*$', fontsize=12)
plt.title('NAG Convergence: Continuous vs Discrete', fontsize=12)
plt.legend(fontsize=10)
plt.grid(alpha=0.3)

# Lyapunov function
plt.subplot(1, 2, 2)
# For ODE
E_ode = t_ode**2 * f_ode + 0.5 * np.linalg.norm(2*X_ode + t_ode[:, None]*V_ode - 2*x_star[None, :], axis=1)**2
plt.semilogy(t_ode, E_ode, 'r-', linewidth=2.5, label='$\mathcal{E}(t)$ (ODE)')
plt.xlabel('Time $t$', fontsize=12)
plt.ylabel('Lyapunov $\mathcal{E}(t)$', fontsize=12)
plt.title('Monotone Decrease of Lyapunov', fontsize=12)
plt.legend(fontsize=10)
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/tmp/nag_ode.png', dpi=100)
plt.close()

print("✓ ODE 수치 적분 완료")
```

### 실험 2 — 마찰 계수 $\alpha$에 따른 수렴 속도

```python
# alpha/t 마찰으로 조정, alpha 변화 관찰
def ode_nag_alpha(u, t, alpha):
    x, v = u[:50], u[50:]
    dxdt = v
    if t < 0.01:  # avoid division by 0
        t = 0.01
    dvdt = -(alpha/t) * v - (A @ x)
    return np.concatenate([dxdt, dvdt])

alphas = [1, 2, 3, 4, 5]
colors = plt.cm.viridis(np.linspace(0, 1, len(alphas)))

plt.figure(figsize=(10, 6))
t_ode = np.logspace(0.1, 2, 200)

for alpha, color in zip(alphas, colors):
    u_ode = odeint(
        lambda u, t: ode_nag_alpha(u, t, alpha),
        u0, t_ode
    )
    X_ode = u_ode[:, :50]
    f_ode = np.array([f(X_ode[i]) for i in range(len(t_ode))])
    
    rate = "O(1/t²)" if alpha >= 3 else "slower"
    plt.loglog(t_ode, f_ode, color=color, linewidth=2.5, label=f'α={alpha} ({rate})')

theory = 2 * L / t_ode**2
plt.loglog(t_ode, theory, 'k--', alpha=0.3, linewidth=2, label='Reference: $O(1/t^2)$')

plt.xlabel('Time $t$', fontsize=12)
plt.ylabel('$f(X) - f^*$', fontsize=12)
plt.title('Effect of Friction Coefficient $α$ on Convergence', fontsize=12)
plt.legend(fontsize=10, loc='upper right')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('/tmp/nag_alpha_effect.png', dpi=100)
plt.close()

print("✓ 마찰 계수 분석 완료")
```

---

## 🔗 이론과 실전의 간극

### ODE 극한의 타당성

이산 NAG가 ODE로 정확히 수렴하려면 step size $h \to 0$, 즉 **무한 많은 반복**을 가정. 실제로는 유한 반복에서 이산화 오차가 남지만, 대부분의 문제에서 무시할 수 있는 크기다.

### 시변 마찰의 해석

Continuous ODE는 **마찰이 시간에 따라 감소**함을 명시. 이는:
- 초기: 안정화 (큰 마찰)
- 중기: 가속 (마찰 감소)
- 말기: 부드러운 수렴 (거의 관성)

이 철학은 현대 "warm-up & decay" LR schedule의 기원.

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| $L$-smooth convex | Non-convex에 직접 확장 곤란 |
| 연속 시간 극한 | 실제는 이산; 오차 항 존재 |
| 고정 $L$ | Adaptive $L$ estimate는 다름 |

---

## 📌 핵심 정리

$$\boxed{\ddot X + \frac{3}{t}\dot X + \nabla f(X) = 0 \implies f(X(t)) - f^* = O(1/t^2)}$$

| 개념 | 의미 |
|------|------|
| **시변 마찰** | $c(t) = 3/t$ — 시간에 따라 감소 |
| **Critical $\alpha = 3$** | $\alpha < 3$: 느린 수렴, $\alpha > 3$: 진동 가능 |
| **Lyapunov 함수** | $\mathcal{E}(t) = t^2(f-f^*) + \frac{1}{2}\|\cdots\|^2$ — 단조감소 |
| **ODE 해석** | 이산 알고리즘의 연속 극한 — 직관 제공 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): ODE $\ddot X + (3/t)\dot X + \nabla f = 0$에서 $t \to \infty$일 때 $\dot X \to 0$임을 보이라.

<details>
<summary>힌트 및 해설</summary>

$t$가 크면 $3/t$ 작음. 또한 $f(X) - f^*$이 빠르게 감소하므로 $\nabla f \to 0$. 따라서 $\ddot X + o(1)\dot X \approx 0 \Rightarrow \dot X$ 감소. 수렴 속도는 $O(1/t^2)$ ODE Lyapunov에서 유도.

</details>

**문제 2** (심화): Lyapunov 함수에서 $2X + t\dot X - 2x^*$ 항은 왜 이런 형태여야 하는가?

<details>
<summary>힌트 및 해설</summary>

이는 ODE의 특수해 구조와 관련. NAG 이산화에서 momentum 항 $(k-1)/(k+1)(x_k - x_{k-1})$을 연속화하면 정확히 이 형태가 나온다. 이것이 "자연스러운" Lyapunov 선택의 근거.

</details>

**문제 3** (이론-실전): Non-convex loss에서 이 ODE 분석이 어떻게 적용되나?

<details>
<summary>힌트 및 해설</summary>

직접 적용은 안 되지만, **로컬 landscape**를 quadratic으로 근사하면 ODE 직관이 여전히 유용. 많은 현대 non-convex optimizer (예: 시변 momentum)는 이 ODE 철학에서 영감.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ ./02-nesterov-accelerated.md](./02-nesterov-accelerated.md) | [📚 README로 돌아가기](../README.md) | [다음 ▶](./04-momentum-oscillation.md) |

</div>
