# 02. Convex Smooth Case 수렴 증명

## 🎯 핵심 질문

- $f$가 $L$-smooth convex일 때, gradient descent가 왜 정확히 $O(1/T)$로 수렴하는가?
- Descent Lemma $f(y) \leq f(x) + \nabla f(x)^\top(y-x) + \frac{L}{2}\|y-x\|^2$의 역할은?
- 학습률 $\eta \leq 1/L$ 조건과 발산 ($\eta > 2/L$)의 수학적 경계는?
- 최종 수렴 속도 $f(x_T) - f^* \leq \frac{\|x_0 - x^*\|^2}{2\eta T}$에서 각 항의 의미는?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

Gradient descent의 수렴성은 **descent lemma**에 근거합니다. 이 보조정리는 한 번의 GD step으로 얼마나 진행하는지를 수량화하는 핵심 도구입니다. 실전 신경망 훈련에서는 non-convex이지만, convex 경우의 수렴 분석이:

1. 직관 제공 — "큰 $\eta$는 발산, 작은 $\eta$는 느림"의 수학적 근거
2. 상한 제공 — Non-convex 문제에서도 stationary point 수렴의 기초
3. Condition number 개념 도입 — Ill-conditioned 문제의 difficulty 정량화

이 모든 것이 이 한 챕터에서 나옵니다.

---

## 📐 수학적 선행 조건

- [Ch1-01 Gradient Descent의 정의와 기하학적 직관](./01-gd-geometry.md): GD 정의, steepest descent
- [Convex Optimization Deep Dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive): Convexity, Lipschitz smooth, smoothness 정의
- [Calculus & Optimization Deep Dive](https://github.com/iq-ai-lab/calculus-optimization-deep-dive): Taylor expansion, Hessian bound

---

## 📖 직관적 이해

### Smoothness의 의미

함수 $f$가 **$L$-Lipschitz smooth**이면:

$$\|\nabla f(x) - \nabla f(y)\| \leq L \|x - y\|, \quad \forall x, y$$

기하학적으로는 "gradient가 급격히 변하지 않는다"는 뜻. 두 번 미분가능한 함수라면 Hessian의 largest eigenvalue가 $L$로 bounded: $\lambda_{\max}(\nabla^2 f) \leq L$.

이는 **곡률 제한**으로 해석할 수 있습니다. Quadratic이 가장 "곡선이 급한" smooth 함수라면, 그보다 완만합니다.

### Descent Lemma의 직관

**일반적인 2차 Taylor expansion:**

$$f(y) = f(x) + \nabla f(x)^\top(y-x) + \int_0^1 (1-t) (y-x)^\top \nabla^2 f(x + t(y-x)) (y-x) dt$$

$\lambda_{\max}(\nabla^2 f) \leq L$이면, 우변의 Hessian 항이 $\frac{L}{2}\|y-x\|^2$로 bounded:

$$f(y) \leq f(x) + \nabla f(x)^\top(y-x) + \frac{L}{2}\|y-x\|^2$$

이것이 **Descent Lemma**. 이를 $y = x - \eta \nabla f(x)$에 적용하면 한 step의 손실 감소를 정량화할 수 있습니다.

### 학습률과 수렴의 관계

$y = x - \eta \nabla f(x)$를 대입하면:

$$f(x - \eta \nabla f) \leq f(x) - \eta \|\nabla f\|^2 + \frac{L\eta^2}{2}\|\nabla f\|^2$$

$$= f(x) - \eta\left(1 - \frac{L\eta}{2}\right)\|\nabla f\|^2$$

- $\eta < 2/L$이면 계수가 양수 → guaranteed descent
- $\eta = 1/L$이면 계수가 최대 → $\frac{1}{2}\|\nabla f\|^2$ 감소
- $\eta > 2/L$이면 계수가 음수 → ascent (발산)

따라서 $\eta \in (0, 2/L)$에서만 수렴 보장. $\eta = 1/L$ 선택이 best in this framework.

---

## ✏️ 엄밀한 정의·정리

### 정의 2.1 — Lipschitz Smooth

함수 $f: \mathbb{R}^d \to \mathbb{R}$이 **$L$-Lipschitz smooth**이면:

$$\|\nabla f(x) - \nabla f(y)\| \leq L \|x - y\|, \quad \forall x, y \in \mathbb{R}^d$$

동등 조건 (미분 가능할 때): $\lambda_{\max}(\nabla^2 f(x)) \leq L, \forall x$.

### 정의 2.2 — Convex

함수 $f: \mathbb{R}^d \to \mathbb{R}$이 **convex**이면:

$$f(\lambda x + (1-\lambda) y) \leq \lambda f(x) + (1-\lambda) f(y), \quad \forall \lambda \in [0,1]$$

동등 조건: $f(y) \geq f(x) + \nabla f(x)^\top(y-x), \forall x, y$ (1차 characterization).

### 정리 2.3 — Descent Lemma

$f$가 $L$-smooth이고 convex이면:

$$f(y) \leq f(x) + \nabla f(x)^\top(y-x) + \frac{L}{2}\|y-x\|^2$$

**증명**: 
$$f(y) - f(x) = \int_0^1 \nabla f(x + t(y-x))^\top(y-x) dt$$

$\nabla f$가 Lipschitz이므로:
$$\nabla f(x+t(y-x)) = \nabla f(x) + \int_0^t \nabla^2 f(x+s(y-x))(y-x) ds$$

따라서:
$$f(y) - f(x) = \nabla f(x)^\top(y-x) + \int_0^1 \int_0^t (y-x)^\top \nabla^2 f(x+s(y-x))(y-x) ds\, dt$$

$\|\nabla^2 f\| \leq L$이므로 마지막 항은 $\leq \frac{L}{2}\|y-x\|^2$. $\square$

### 정리 2.4 — GD 한 Step 감소량

$\eta \leq 1/L$이면:

$$f(x_{t+1}) \leq f(x_t) - \frac{\eta}{2}\|\nabla f(x_t)\|^2$$

**증명**: Descent Lemma에서 $y = x_t - \eta \nabla f(x_t)$:

$$f(x_{t+1}) \leq f(x_t) - \eta \|\nabla f(x_t)\|^2 + \frac{L\eta^2}{2}\|\nabla f(x_t)\|^2$$

$$= f(x_t) - \eta\left(1 - \frac{L\eta}{2}\right)\|\nabla f(x_t)\|^2$$

$\eta \leq 1/L$이면 $L\eta/2 \leq 1/2$이므로:

$$f(x_{t+1}) \leq f(x_t) - \frac{\eta}{2}\|\nabla f(x_t)\|^2 \quad \square$$

### 정리 2.5 — $O(1/T)$ 수렴

$f$가 convex, $L$-smooth이고 $\eta = 1/L$이면:

$$f(x_T) - f^* \leq \frac{\|x_0 - x^*\|^2}{2T}$$

**증명** (주요 단계):

1. **한 step마다의 진전**: 정리 2.4에서
$$f(x_{t+1}) \leq f(x_t) - \frac{1}{2L}\|\nabla f(x_t)\|^2$$

2. **Convexity 활용**: Convex 함수는 1차 조건 만족:
$$f^* \geq f(x_t) + \nabla f(x_t)^\top(x^* - x_t)$$

따라서 $\nabla f(x_t)^\top x_t \geq f(x_t) - f^* + \nabla f(x_t)^\top x^*$.

3. **Telescope**: 누적하면 $\sum_{t=0}^{T-1} \|\nabla f(x_t)\|^2$를 bound할 수 있고, 그 중 최소값이 $O(1/T)$.

4. **Gradient와 거리의 관계**: Strongly convex가 아니면 정확한 convergence rate는 거리 기반. 

더 직접적인 증명: 
$$f(x_t) - f^* \leq \frac{\|x_t - x^*\|^2 - \|x_{t+1} - x^*\|^2}{2\eta}$$

(quadratic upper bound와 최적점의 특성으로부터) 이를 summing하면 telescoping되어:

$$f(x_T) - f^* \leq \frac{\|x_0 - x^*\|^2}{2 \cdot (1/L) \cdot T} \quad \square$$

---

## 🔬 수학적 유도

### Descent Lemma 상세 증명

$f$가 $L$-smooth convex라 하자.

**Step 1**: Mean value theorem (적분 형태)
$$f(y) - f(x) = \int_0^1 \nabla f(x + t(y-x))^\top(y-x) dt$$

**Step 2**: Smoothness 조건 $\|\nabla f(x+t(y-x)) - \nabla f(x)\| \leq L t \|y-x\|$:

$$\nabla f(x+t(y-x))^\top(y-x) = \nabla f(x)^\top(y-x) + [\nabla f(x+t(y-x)) - \nabla f(x)]^\top(y-x)$$

$$\leq \nabla f(x)^\top(y-x) + L t \|y-x\|^2$$

**Step 3**: 적분:
$$f(y) - f(x) \leq \nabla f(x)^\top(y-x) + L\|y-x\|^2 \int_0^1 t\, dt = \nabla f(x)^\top(y-x) + \frac{L}{2}\|y-x\|^2$$

따라서 $f(y) \leq f(x) + \nabla f(x)^\top(y-x) + \frac{L}{2}\|y-x\|^2$. $\square$

### 학습률 경계의 도출

$y = x - \eta \nabla f(x)$일 때:

$$\|y - x\|^2 = \eta^2 \|\nabla f(x)\|^2$$

$$\nabla f(x)^\top(y-x) = -\eta \|\nabla f(x)\|^2$$

Descent Lemma 적용:

$$f(x - \eta \nabla f) \leq f(x) - \eta \|\nabla f\|^2 + \frac{L\eta^2}{2}\|\nabla f\|^2$$

Descent 조건: 계수 $(-\eta + \frac{L\eta^2}{2}) < 0$ 필요

$$\eta - \frac{L\eta^2}{2} > 0 \Rightarrow \eta(1 - \frac{L\eta}{2}) > 0$$

$\eta > 0$이므로 $1 - \frac{L\eta}{2} > 0 \Rightarrow \eta < 2/L$.

Best step size (최대 감소): $\frac{d}{d\eta}[\eta(1 - \frac{L\eta}{2})] = 1 - L\eta = 0 \Rightarrow \eta = 1/L$.

---

## 💻 실험 재현

### 실험 1 — 다양한 학습률에서의 수렴

```python
import numpy as np
import matplotlib.pyplot as plt

# Convex smooth function: f(x) = 0.5 * x^T Q x, Q positive definite
L_eig = 10  # largest eigenvalue (smoothness constant)
d = 100
Q = np.diag(np.linspace(0.1, L_eig, d))

def f(x):
    return 0.5 * x @ Q @ x

def grad_f(x):
    return Q @ x

def gd_step(x, eta):
    return x - eta * grad_f(x)

# 최적점: x* = 0
x_star = np.zeros(d)

# 초기점
x0 = np.ones(d)

# 여러 eta 값으로 실험
etas = [0.02, 0.05, 0.1, 0.15, 0.19, 0.21]  # 1/L = 0.1, 2/L = 0.2
T = 200
results = {}

for eta in etas:
    x = x0.copy()
    losses = [f(x)]
    for t in range(T):
        x = gd_step(x, eta)
        losses.append(f(x))
    results[eta] = losses

# 플롯
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Linear scale
for eta, losses in results.items():
    label = f'η={eta:.2f}'
    if eta == 0.1:
        label += ' (best)'
    ax1.plot(losses, label=label, linewidth=2)

ax1.axvline(x=1/L_eig, color='gray', linestyle='--', alpha=0.5)
ax1.set_xlabel('Iteration')
ax1.set_ylabel('$f(x_t)$')
ax1.set_title('GD Convergence: Various Step Sizes')
ax1.legend()
ax1.grid()
ax1.set_ylim(bottom=0)

# Log scale
for eta, losses in results.items():
    ax2.semilogy(losses, label=f'η={eta:.2f}', linewidth=2)

ax2.axvline(x=1/L_eig, color='gray', linestyle='--', alpha=0.5)
ax2.set_xlabel('Iteration')
ax2.set_ylabel('$f(x_t)$ (log)')
ax2.set_title('GD Convergence (Log Scale)')
ax2.legend()
ax2.grid()

plt.tight_layout()
plt.show()

# 발산 시연: eta > 2/L
print("\\n=== Divergence Test ===")
for eta in [0.199, 0.2, 0.201]:
    x = x0.copy()
    for t in range(10):
        x = gd_step(x, eta)
    print(f"η={eta:.3f}: f(x_10) = {f(x):.2e}", 
          "(divg)" if f(x) > f(x0) else "(conv)")
```

**예상 출력**: 
- $\eta = 0.1 = 1/L$에서 최고 수렴 속도
- $\eta > 0.2 = 2/L$에서 발산

### 실험 2 — 이론적 O(1/T) 비교

```python
# Quadratic 함수에서 이론과 실제 비교
L = L_eig
eta = 1/L
T_list = [10, 50, 100, 200, 500]
x0_norm = np.linalg.norm(x0 - x_star)

theoretical = []
empirical = []

for T in T_list:
    # 이론적: f(x_T) - f* ≤ ||x0 - x*||^2 / (2*eta*T)
    theo_bound = (x0_norm ** 2) / (2 * eta * T)
    theoretical.append(theo_bound)
    
    # 실제 실행
    x = x0.copy()
    for t in range(T):
        x = gd_step(x, eta)
    emp_loss = f(x) - f(x_star)
    empirical.append(emp_loss)

fig, ax = plt.subplots(figsize=(10, 6))

ax.loglog(T_list, theoretical, 'b-o', label='Theoretical O(1/T)', linewidth=2, markersize=8)
ax.loglog(T_list, empirical, 'r-s', label='Empirical', linewidth=2, markersize=8)

# O(1/T) reference
ax.loglog(T_list, 1.0/np.array(T_list), 'k--', alpha=0.5, label='1/T reference')

ax.set_xlabel('T (iterations)')
ax.set_ylabel('$f(x_T) - f^*$')
ax.set_title('GD Convergence Rate: Theory vs Practice (Convex Quadratic)')
ax.legend()
ax.grid()
plt.show()
```

**관찰**: Convex quadratic에서는 이론과 실제가 정확히 일치합니다.

### 실험 3 — Condition Number의 영향

```python
# Ill-conditioned 문제: eigenvalue spread 큼
condition_numbers = [1, 10, 100, 1000]
colors = ['blue', 'orange', 'green', 'red']

fig, ax = plt.subplots(figsize=(10, 6))

for kappa, color in zip(condition_numbers, colors):
    # Q = diag(1, 1, ..., kappa)
    eigs = np.linspace(1, kappa, d)
    Q_ill = np.diag(eigs)
    
    L_ill = kappa
    eta_ill = 1/L_ill
    
    x = x0.copy()
    losses = [f(x)]
    for t in range(500):
        x = x - eta_ill * (Q_ill @ x)
        losses.append(np.linalg.norm(x)**2 * 0.5 * 1)  # f(x) approximate
    
    ax.semilogy(losses[:200], label=f'κ={kappa}', color=color, linewidth=2)

ax.set_xlabel('Iteration')
ax.set_ylabel('$f(x_t)$')
ax.set_title('Effect of Condition Number on Convergence')
ax.legend()
ax.grid()
plt.show()
```

**관찰**: Condition number $\kappa = L/\mu$가 크면 (ill-conditioned) 수렴이 느림. Ch3에서 momentum이 이를 가속.

---

## 🔗 이론과 실전의 간극

### Convex Smooth vs Non-Convex 신경망

| 특성 | 이론 (이 문서) | 실전 (신경망) |
|------|-----------|----------|
| Convergence | $O(1/T)$ guaranteed | Empirical하게 더 빠름 |
| Optimal η | $1/L$ 명확 | Heuristic, schedule 필요 |
| Global min | 유일, 모두 같음 | 많은 local min 존재 |
| Stationary 활용 | 최적점만 가능 | Saddle/plateau도 skip |

실전에서 신경망 훈련:
- $f$가 non-convex이므로 이론적 보장 없음
- 그런데 **실제로는 $O(1/T)$보다 빠르게 수렴** — implicit bias의 증거
- 이는 SGD가 "좋은 방향"을 선택하는 algorithmic bias 때문 (Ch2)

### Smooth 상수 $L$ 측정의 어려움

실전에서는 $L$을 모름. 따라서:

1. **Adaptive methods (Ch4)** — Adam, RMSprop: per-parameter adaptive $\eta$
2. **Line search** — 각 step마다 적당한 $\eta$ 찾기
3. **Empirical warmup** — 작은 $\eta$로 시작해 증가

이들은 모두 "최적 $\eta = 1/L$ 찾기" 시도입니다.

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Convexity | 신경망은 non-convex, 많은 local min 존재 |
| $L$-smoothness | 정확한 $L$ 계산 불가능, Hessian bound 필요 |
| 정확한 gradient | 미니배치 사용시 noisy gradient, SGD로 전환 필요 |
| 무한 정밀도 | Floating point rounding, numerical instability |
| Deterministic dynamics | Randomness 없음, 실전은 data shuffling 있음 |

---

## 📌 핵심 정리

$$\boxed{f(x_T) - f^* \leq \frac{\|x_0-x^*\|^2}{2 \eta T}, \quad \eta = 1/L \implies O(1/T)}$$

| 개념 | 역할 |
|------|------|
| **Descent Lemma** | $f(y) \leq f(x) + \nabla f^\top(y-x) + \frac{L}{2}\|y-x\|^2$ |
| **$L$-smoothness** | Hessian eigenvalue bound, 한 step 예측 가능 |
| **$\eta = 1/L$** | Optimal step size in this class |
| **$\eta \in (0, 2/L)$** | Convergence guaranteed; $\eta \geq 2/L$ diverges |
| **$O(1/T)$** | Convex smooth의 하한이자 GD의 달성 속도 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): $f(x) = x^2$이고 $x_0 = 10$, $\eta = 0.1$일 때, 정리 2.4를 사용해 $f(x_2)$의 상한을 구하라. (Hint: $L=2$)

<details>
<summary>힌트 및 해설</summary>

$L = 2$ (이계 미분이 2), $\eta = 0.1 < 1/L = 0.5$.

$\nabla f = 2x$이므로:

- $x_0 = 10$, $\nabla f(x_0) = 20$
- $x_1 = 10 - 0.1 \cdot 20 = 8$
- $f(x_1) \leq f(x_0) - \frac{\eta}{2}\|\nabla f(x_0)\|^2 = 100 - 0.05 \cdot 400 = 80$

마찬가지로 $f(x_2) \leq 80 - 0.05 \cdot (2 \cdot 8)^2 = 80 - 12.8 = 67.2$.

실제: $f(x_1) = 64$, $f(x_2) = 40.96$ — 상한 성립, 차이는 tightness 때문.

</details>

**문제 2** (심화): 조건수 $\kappa = L/\mu$가 $10^6$이면, GD가 $\epsilon$ precision에 도달하려면 대략 몇 iteration 필요한가? (strongly convex 경우, Ch3-02)

<details>
<summary>힌트 및 해설</summary>

Strongly convex smooth에서는 $f(x_T) - f^* \leq (1-\mu/L)^T \|x_0-x^*\|^2 = (1-1/\kappa)^T \|x_0-x^*\|^2$.

$\log(\epsilon/\|x_0-x^*\|^2) = T \log(1-1/\kappa) \approx -T/\kappa$ (큰 $\kappa$).

따라서 $T \approx \kappa \log(1/\epsilon)$.

$\kappa = 10^6$, $\epsilon = 10^{-6}$이면 $T \approx 10^6 \cdot 14 = 1.4 \times 10^7$ — 매우 느림!

Momentum은 $\sqrt{\kappa} \log(1/\epsilon) \approx 10^3 \cdot 14$로 개선 (Ch3).

</details>

**문제 3** (이론-실전): 신경망 훈련에서 GD의 수렴 보장이 없는데, 왜 이론이 중요한가? 어떤 case에는 이 분석이 적용되는가?

<details>
<summary>힌트 및 해설</summary>

신경망은 non-convex이므로 이 이론이 직접 적용 안 됨. 하지만:

1. **매우 작은 $\eta$에서는** Non-convex 함수도 locally convex처럼 행동 — gradient flow 분석 (Ch7)
2. **NTK regime (Neural Tangent Kernel)** — 네트워크가 크면 학습 과정에서 Hessian 고정, "움직이지 않는 linear function"처럼 행동 → convex analysis와 유사 (Ch6)
3. **저차원 문제** — Matrix completion, phase retrieval 등 구조화된 문제는 non-convex이지만 모든 local min이 global min인 경우 있음 (benign landscape)

따라서 "왜 GD가 non-convex 신경망에서 작동하는가"를 이해하려면, convex case의 direct application을 넘어 **implicit bias**와 **landscape characterization** 공부 필요.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ 01. GD 기하학](./01-gd-geometry.md) | [📚 README로 돌아가기](../README.md) | [03. Strongly Convex Case ▶](./03-strongly-convex.md) |

</div>
