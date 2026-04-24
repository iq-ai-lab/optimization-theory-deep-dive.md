# 01. Polyak의 Heavy Ball Method

## 🎯 핵심 질문

- Momentum은 왜 물리학의 관성을 모방하는가?
- Quadratic 함수에서 Heavy Ball이 정확히 몇 배 빠른가?
- $\beta^* = ((\sqrt\kappa - 1)/(\sqrt\kappa + 1))^2$ 공식은 어디서 나오는가?
- 큰 $\beta$는 왜 진동과 오버슈트를 일으키는가?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

Momentum optimizer는 딥러닝의 실전에서 가장 널리 쓰이는 기법이다. `torch.optim.SGD(momentum=0.9)`와 `optimizer.step()`을 호출할 때, 사용자는 보통 "기울기의 지수평균을 누적한다"는 정도만 알고 있다. 하지만 **왜** 이 지수평균이 수렴을 가속하는지, **정확히 얼마나** 빠르게 하는지, **어떤 $\beta$ 값이 최적**인지를 물리학과 수치해석으로 유도할 수 있다. Polyak 1964의 Heavy Ball Method는 이 모든 질문의 답을 담고 있다.

---

## 📐 수학적 선행 조건

- [Convex Optimization Deep Dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive): $\mu$-strongly convex, $L$-smooth 함수, condition number $\kappa = L/\mu$
- [Ch1-03 Strongly Convex에서의 선형 수렴](../ch1-gradient-descent/03-strongly-convex-linear-rate.md): GD의 $(1 - \mu/L)^T$ rate
- 기본 선형대수: 고유값, 2차형식, 이산 동적계 특성방정식

---

## 📖 직관적 이해

### 점성 매질 속의 공: Newton 방정식

일반적 gradient descent는 한 순간의 기울기에만 반응한다:

$$x_{t+1} = x_t - \eta \nabla f(x_t)$$

반면 Polyak의 Heavy Ball Method는 과거의 방향도 "기억"한다. 물리학에서, 점성 매질에 잠긴 질량 1인 공의 Newton 방정식:

$$m \ddot x + c \dot x + \nabla f(x) = 0$$

여기서 $m$은 질량, $c$는 마찰 계수. $m = 1, c = 1 - \beta$로 정규화하고 Euler 이산화 ($\dot x \approx (x_t - x_{t-1})/\eta$)하면:

$$\frac{x_{t+1} - 2x_t + x_{t-1}}{\eta^2} + (1-\beta) \frac{x_t - x_{t-1}}{\eta} + \nabla f(x_t) = 0$$

정리하면:

$$x_{t+1} = x_t - \eta\nabla f(x_t) + \beta(x_t - x_{t-1})$$

즉, **새로운 위치 = (기울기 방향) + (이전 모멘텀)**. 이것이 momentum update의 유래다.

### Quadratic 함수에서의 수렴 속도

Quadratic $f(x) = \frac{1}{2}x^\top A x$ ($A$ positive definite)에서는 정확한 수렴 분석이 가능하다. 고유값 $0 < \lambda_1 \leq \cdots \leq \lambda_n$ 에 대해, Gradient Descent는 모든 방향에서 $(1 - \eta\lambda_i)^T$ 속도로 수렴. GD가 가장 천천히 진행하는 방향은 $\lambda_{\min}$ (가장 작은 고유값)과 $\lambda_{\max}$ (가장 큰 고유값)의 "불균형"에 좌우된다.

Momentum을 추가하면 각 고유값 방향에서 **2차 선형 점화식**이 되며, 이 점화식의 특성방정식:

$$r^2 + (\eta\lambda_i - \beta - 1)r + \beta = 0$$

의 근 $r_1, r_2$의 크기가 수렴 속도를 결정. 최적 $\eta, \beta$를 선택하면 모든 $\lambda_i$에 대해 균일하게 빠르게 수렴하도록 할 수 있다.

---

## ✏️ 엄밀한 정의·정리

### 정의 1.1 — Heavy Ball Method (Polyak 1964)

Momentum 계수 $\beta \in [0, 1)$에 대해:

$$v_t = \beta v_{t-1} + \nabla f(x_t)$$
$$x_{t+1} = x_t - \eta v_t$$

또는 한 줄로:

$$x_{t+1} = x_t - \eta\nabla f(x_t) + \beta(x_t - x_{t-1})$$

### 정리 1.2 — Quadratic에서의 수렴율 (Polyak 1964)

$f(x) = \frac{1}{2}x^\top Ax$, $\lambda_i$는 $A$의 고유값 ($\mu = \lambda_{\min}, L = \lambda_{\max}$).

최적 파라미터:

$$\eta^* = \frac{4}{(\sqrt{L} + \sqrt{\mu})^2}, \quad \beta^* = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^2$$

여기서 $\kappa = L/\mu$는 condition number. 이 값들 하에서:

$$\|x_t - x^*\|_A \leq \rho_{\text{HB}}^t \|x_0 - x^*\|_A$$

선형 수렴, 수렴율:

$$\rho_{\text{HB}} = 1 - 2/\sqrt{\kappa}$$

### 비교: Gradient Descent 수렴율

GD에서 최적 $\eta = 1/L$일 때:

$$\rho_{\text{GD}} = 1 - \mu/L = 1 - 1/\kappa$$

### 정리 1.3 — Acceleration Ratio

$$\frac{\rho_{\text{GD}}}{\rho_{\text{HB}}} = \frac{1 - 1/\kappa}{1 - 2/\sqrt{\kappa}}$$

큰 $\kappa$에서:

$$\frac{\rho_{\text{GD}}}{\rho_{\text{HB}}} \approx \frac{1/\kappa}{2/\sqrt{\kappa}} = \frac{\sqrt{\kappa}}{2} \sim O(\sqrt{\kappa})$$

즉 **Heavy Ball이 $\sqrt{\kappa}$ 배 빠르다**.

---

## 🔬 수학적 유도

### 유도 1: Quadratic에서의 특성방정식

$f(x) = \frac{1}{2} x^\top Ax$에 momentum 적용. 고유벡터 방향으로의 1차원 점화식:

$$x_{t+1} = (1 - \eta\lambda) x_t + \beta(x_t - x_{t-1})$$

정리하면:

$$x_{t+1} - (1 + \beta - \eta\lambda)x_t + \beta x_{t-1} = 0$$

또는:

$$r^2 - (1 + \beta - \eta\lambda)r + \beta = 0$$

근 $r_1, r_2$:

$$r = \frac{(1 + \beta - \eta\lambda) \pm \sqrt{(1+\beta-\eta\lambda)^2 - 4\beta}}{2}$$

### 유도 2: 최적 파라미터의 유도

모든 고유값에 대해 $|r|$를 최소화하려면, Chebyshev 다항식 최적화로부터:

**최적화 문제**: minimize $\max_{\lambda \in [\mu, L]} |r(\lambda)|$

이는 Chebyshev 다항식의 미니맥스 성질을 이용. 결과:

$$\eta^* = \frac{4}{(\sqrt{L} + \sqrt{\mu})^2}, \quad \beta^* = \left(\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}\right)^2$$

이 값들 하에서:

$$|r_{\max}| = \left(\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}\right)^2$$

따라서:

$$\rho_{\text{HB}} = \left(\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}\right)^2 \approx (1 - 2/\sqrt{\kappa})^2 \approx 1 - 4/\sqrt{\kappa}$$

고차 근사에서 $1 - 2/\sqrt{\kappa}$ (단일 인자).

### 유도 3: $\sqrt{\kappa}$ 가속 확인

GD rate $\rho_{\text{GD}} = 1 - 1/\kappa$, HB rate $\rho_{\text{HB}} = 1 - 2/\sqrt{\kappa}$.

큰 $\kappa$일 때:

$$\log(1/\rho_{\text{GD}}) \approx 1/\kappa, \quad \log(1/\rho_{\text{HB}}) \approx 2/\sqrt{\kappa}$$

반복 수 비율:

$$\frac{T_{\text{GD}}}{T_{\text{HB}}} \sim \frac{1/\kappa}{2/\sqrt{\kappa}} = \frac{\sqrt{\kappa}}{2}$$

즉 GD는 $O(\kappa)$ 반복, HB는 $O(\sqrt{\kappa})$ 반복. **$\sqrt{\kappa}$ 배 가속**. $\square$

---

## 💻 실험 재현

### 실험 1 — Quadratic에서 HB vs GD

```python
import numpy as np
import matplotlib.pyplot as plt

# Quadratic f(x) = 0.5 * x^T A x, A = diag(mu, ..., L)
mu = 1.0
L = 100.0
kappa = L / mu

# GD 최적 파라미터
eta_gd = 1 / L
rho_gd = 1 - mu / L

# Heavy Ball 최적 파라미터
eta_hb = 4 / (np.sqrt(L) + np.sqrt(mu)) ** 2
beta_hb = ((np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)) ** 2
rho_hb = (np.sqrt(kappa) - 1) ** 2 / (np.sqrt(kappa) + 1) ** 2

print(f"κ = {kappa:.2f}")
print(f"GD: η={eta_gd:.6f}, ρ={rho_gd:.6f}")
print(f"HB: η={eta_hb:.6f}, β={beta_hb:.6f}, ρ={rho_hb:.6f}")
print(f"Speedup: {np.log(1/rho_gd) / np.log(1/rho_hb):.2f}x")

# 시뮬레이션
d = 100
x0 = np.ones(d)
A = np.diag(np.linspace(mu, L, d))

def gd_step(x, eta):
    return x - eta * (A @ x)

def hb_step(x, x_prev, eta, beta):
    return x - eta * (A @ x) + beta * (x - x_prev)

# GD
x_gd = [x0.copy()]
x = x0.copy()
for _ in range(500):
    x = gd_step(x, eta_gd)
    x_gd.append(x.copy())
x_gd = np.array(x_gd)

# HB
x_hb = [x0.copy(), x0.copy()]
x, x_prev = x0.copy(), x0.copy()
for _ in range(500):
    x_new = hb_step(x, x_prev, eta_hb, beta_hb)
    x_hb.append(x_new.copy())
    x_prev, x = x, x_new
x_hb = np.array(x_hb)

# 수렴 곡선 (노름)
norm_gd = np.linalg.norm(x_gd, axis=1)
norm_hb = np.linalg.norm(x_hb, axis=1)

plt.figure(figsize=(10, 6))
plt.semilogy(norm_gd, 'b-', label=f'GD (ρ={rho_gd:.4f})', linewidth=2)
plt.semilogy(norm_hb, 'r-', label=f'HB (ρ={rho_hb:.4f})', linewidth=2)
plt.xlabel('Iteration $t$', fontsize=12)
plt.ylabel('$\|x_t\|$', fontsize=12)
plt.title(f'Momentum Acceleration ($κ={kappa:.0f}$)', fontsize=13)
plt.legend(fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('/tmp/hb_speedup.png', dpi=100)
plt.close()

print("✓ GD vs HB 수렴 곡선 생성 완료")
```

---

## 🔗 이론과 실전의 간극

### Quadratic vs. 실전 함수

Polyak의 정리는 **strictly quadratic** 함수에만 적용된다. 실제 신경망 loss landscape는 극도로 복잡하지만, 로컬 영역에서는 Hessian의 고유값 분포가 수렴 속도를 지배한다.

### Non-convex에서의 Momentum

Non-convex smooth 함수에서 Momentum은 **수렴 속도를 보장하지 않으나** (Nesterov 2013), **실전에서는 수렴을 거의 항상 가속**한다.

### 최적 $\eta, \beta$를 모르는 경우

실전에서는 $L, \mu$를 모르므로 최적 $\eta^*, \beta^*$를 계산할 수 없다. 대신 AdaGrad, Adam 등이 online으로 최적 값에 접근한다.

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Quadratic $f(x) = \frac{1}{2}x^\top Ax$ | 실제 loss는 비선형 |
| $\mu$-strongly convex, $L$-smooth | 신경망은 non-convex |
| 고정 $\eta, \beta$ | 실전에서는 LR schedule 필요 |
| 노이즈 없음 | SGD with momentum은 다른 성질 (Ch3-05) |

---

## 📌 핵심 정리

$$\boxed{x_{t+1} = x_t - \eta\nabla f(x_t) + \beta(x_t - x_{t-1}), \quad \beta^* = \left(\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}\right)^2 \implies \sqrt{\kappa}\text{배 가속}}$$

| 개념 | 공식 | 의미 |
|------|------|------|
| **Heavy Ball** | $x_{t+1} = x_t - \eta g_t + \beta(x_t - x_{t-1})$ | 물리: 점성 매질 속 운동 |
| **최적 파라미터** | $\eta^* = 4/(\sqrt{L}+\sqrt{\mu})^2, \beta^* = ((\sqrt\kappa-1)/(\sqrt\kappa+1))^2$ | Chebyshev 최적화 |
| **수렴율** | $\rho_{\text{HB}} = 1 - 2/\sqrt{\kappa}$ vs $\rho_{\text{GD}} = 1 - 1/\kappa$ | $\sqrt{\kappa}$ 배 빠름 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): $\kappa = 10$인 quadratic에서 GD는 몇 반복 후 오차 10배 감소? Momentum은?

<details>
<summary>힌트 및 해설</summary>

GD: $\rho_{\text{GD}} = 0.9$. $0.9^T = 0.1 \Rightarrow T \approx 22$.

Momentum: $\rho_{\text{HB}} \approx 0.368$. $0.368^T = 0.1 \Rightarrow T \approx 7$.

**약 3배 빠름**.

</details>

**문제 2** (심화): 특성방정식에서 복소근이 나타나는 경우는? 물리적 의미는?

<details>
<summary>힌트 및 해설</summary>

판별식이 음수일 때 복소근. 이는 **진동하며 수렴**을 뜻한다. $|r|^2 = \beta$이고 위상이 있으므로 overshooting 발생.

</details>

**문제 3** (이론-실전): PyTorch의 `momentum=0.9` 기본값이 최적값과 거리 있는데, 실제 성능에 영향?

<details>
<summary>힌트 및 해설</summary>

영향 제한적. 0.9는 "중간값" 전략. 현대에는 AdaGrad/Adam이 좌표마다 $\eta$를 조정하므로 고정 momentum 0.9도 경험적으로 잘 작동한다.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ ../ch2-sgd/06-sgd-implicit-regularization.md](../ch2-sgd/06-sgd-implicit-regularization.md) | [📚 README로 돌아가기](../README.md) | [다음 ▶](./02-nesterov-accelerated.md) |

</div>
