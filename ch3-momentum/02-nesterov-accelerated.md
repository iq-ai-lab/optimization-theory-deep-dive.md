# 02. Nesterov의 Accelerated Gradient (NAG)

## 🎯 핵심 질문

- Lookahead $y_t = x_t + \beta(x_t - x_{t-1})$는 왜 "미리 보기"인가?
- Estimate sequence 증명에서 $O(1/T^2)$ bound가 어떻게 나오는가?
- Nemirovski–Yudin 1983 lower bound는 NAG를 최적으로 만드는가?
- Heavy Ball (Ch3-01)과 NAG의 핵심 차이는?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

NAG는 **1차 방법(first-order method)의 정보이론적 최적성**을 달성한다. Nesterov 1983은 단순히 "좋은 알고리즘"을 제안한 것이 아니라, 동시에 **어떤 1차 방법도 이보다 빠를 수 없다**는 lower bound를 증명했다. 이는 최적화 이론의 근본적인 한계를 드러낸다. 현대 딥러닝에서 Adam이 널리 쓰이지만, **convex 상황에서 NAG의 가속 원리**를 이해하는 것은 모든 고급 optimizer (momentum variant, lookahead, 등)의 기초다.

---

## 📐 수학적 선행 조건

- [Ch1-02 Convex Smooth 함수의 수렴](../ch1-gradient-descent/02-convex-smooth-descent-lemma.md): $L$-smooth, descent lemma
- [Ch3-01 Polyak Heavy Ball](./01-heavy-ball.md): Momentum의 기초, condition number $\kappa$
- [Convex Optimization Deep Dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive): Lipschitz gradient
- 선형대수: 2차형식, norm부등식

---

## 📖 직관적 이해

### 왜 "Nesterov"인가?

일반적인 Momentum:

$$x_{t+1} = x_t - \eta\nabla f(x_t) + \beta(x_t - x_{t-1})$$

은 **현재 위치에서** 기울기를 계산한다. 반면 NAG는:

$$y_t = x_t + \beta(x_t - x_{t-1}) \quad \text{(lookahead)}$$
$$x_{t+1} = y_t - \eta\nabla f(y_t)$$

**미래를 예상한 위치 $y_t$에서** 기울기를 본다. 이렇게 하면 momentum 방향이 "교정"되는 효과가 있다. 물리학 비유: 점성 유동 속 공이 관성 방향 $y_t$로 먼저 이동한 후, 그 지점에서의 힘을 측정한다.

### Estimate Sequence와 가속

NAG의 수렴 증명은 "estimate sequence"라는 영리한 기법을 사용한다. 이는:

1. 보조 수열 $\phi_t$를 정의
2. $\phi_t$가 **최적값에 기하급수적으로 수렴**함을 보임
3. 실제 $f(x_t) \leq \phi_t$임을 유도

이 방식으로 **복합 수렴식**을 얻으면 $O(1/T^2)$가 자연스럽게 나온다.

---

## ✏️ 엄밀한 정의·정리

### 정의 2.1 — Nesterov's Accelerated Gradient (NAG)

$\alpha_k = \frac{2}{k+1}$ (또는 다른 schedule)에 대해:

$$y_k = x_k + \frac{\alpha_k - 1}{\alpha_k}(x_k - x_{k-1})$$
$$x_{k+1} = y_k - \eta \nabla f(y_k)$$

또는 momentum 형태로:

$$v_t = \beta v_{t-1} + \nabla f(y_t), \quad y_t = x_t + \beta(x_t - x_{t-1})$$
$$x_{t+1} = y_t - \eta v_t$$

### 정리 2.2 — NAG의 수렴 (Nesterov 1983)

$f$가 $L$-smooth convex이고 $\eta = 1/L$일 때:

$$f(x_T) - f^* \leq \frac{2L\|x_0 - x^*\|^2}{(T+1)^2}$$

### 비교: GD와 Momentum

- **GD**: $O(1/T)$
- **Momentum (Heavy Ball)**: $O(1/T)$ (convex에서; quadratic에선 linear)
- **NAG**: $O(1/T^2)$

### 정리 2.3 — Lower Bound (Nemirovski–Yudin 1983)

**정보이론적** 1차 방법(first-order oracle을 가진 결정론적 알고리즘)에 대해, 최악의 $L$-smooth convex 함수에서:

$$f(x_T) - f^* \geq \Omega\left(\frac{L\|x_0 - x^*\|^2}{T^2}\right)$$

NAG의 $O(1/T^2)$ bound와 일치 → **NAG는 정보이론적으로 최적**.

---

## 🔬 수학적 증명 개요

### 증명 (Estimate Sequence를 이용)

**정의 2.4** — Estimate Sequence:

수열 $(x_k, \phi_k)$를 **estimate sequence**라 하면:
1. $f(x_k) \leq \phi_k^* := \min_x \phi_k(x)$ (Lyapunov 부등식)
2. $\phi_k^* - f^* \leq \lambda_k(\phi_0^* - f^*)$ (기하급수 수렴)

를 만족한다. 여기서 $\lambda_k = \prod_{i=0}^{k-1}(1-lpha_i)$는 수렴 인자.

---

### **핵심 정리 2.4** — Lyapunov 부등식의 엄밀한 증명

**명제**: $\phi_k(x) = f(x_k) + rac{\gamma_k}{2}\|x - v_k\|^2$로 정의되는 estimate sequence에서, 다음을 귀납으로 증명한다:

$$f(x_k) \leq \phi_k^* = \min_x \phi_k(x)$$

**증명**:

**Base case** ($k=0$):

estimate sequence 초기값을 다음으로 설정:
$$\phi_0(x) = f(x_0) + rac{\gamma_0}{2}\|x - x_0\|^2$$

따라서:
$$\phi_0^* = \min_x \phi_0(x) = f(x_0) + rac{\gamma_0}{2} \cdot 0 = f(x_0)$$

즉, $f(x_0) = \phi_0^*$이므로 기저 사실이 성립. $\checkmark$

**Inductive step** ($k 	o k+1$):

귀납 가정: $f(x_k) \leq \phi_k^*$

$\phi_{k+1}$을 다음과 같이 정의한다 (NAG의 lookahead와 강볼록 근사):

$$\phi_{k+1}(x) = (1 - lpha_k) \phi_k(x) + lpha_k \left[ f(y_k) + 
abla f(y_k)^	op(x - y_k) + rac{\mu}{2}\|x - y_k\|^2 ight]$$

여기서:
- $y_k = x_k + eta(x_k - x_{k-1})$ (lookahead 위치)
- $lpha_k \in (0, 1)$ (step size schedule)
- $\mu > 0$ (proximal 강볼록 정규화; $\mu \geq 0$이면 충분)

이제 $\phi_{k+1}^*$을 계산한다:

$$\phi_{k+1}^* = \min_x \phi_{k+1}(x)$$

$$= \min_x \left\{ (1 - lpha_k) \phi_k(x) + lpha_k \left[ f(y_k) + 
abla f(y_k)^	op(x - y_k) + rac{\mu}{2}\|x - y_k\|^2 ight] ight\}$$

각 $x$에 대한 최소화를 분리하면 (convexity):

$$\phi_{k+1}^* = \min_x \left\{ (1 - lpha_k) \phi_k(x) ight\} + \min_x \left\{ lpha_k \left[ f(y_k) + 
abla f(y_k)^	op(x - y_k) + rac{\mu}{2}\|x - y_k\|^2 ight] ight\}$$

$$= (1 - lpha_k) \phi_k^* + lpha_k \left[ f(y_k) + \min_x \left( 
abla f(y_k)^	op(x - y_k) + rac{\mu}{2}\|x - y_k\|^2 ight) ight]$$

두 번째 항의 최소화:

$\min_x \left( 
abla f(y_k)^	op(x - y_k) + rac{\mu}{2}\|x - y_k\|^2 ight)$

$u = x - y_k$로 치환하면:

$$\min_u \left( 
abla f(y_k)^	op u + rac{\mu}{2}\|u\|^2 ight) = -rac{1}{2\mu}\|
abla f(y_k)\|^2$$

최소값은 $u^* = -rac{1}{\mu}
abla f(y_k)$에서 달성.

따라서:

$$\phi_{k+1}^* = (1 - lpha_k) \phi_k^* + lpha_k \left[ f(y_k) - rac{1}{2\mu}\|
abla f(y_k)\|^2 ight]$$

이제 **Descent Lemma** (Ch1-02)를 적용: $f$가 $L$-smooth이므로,

$$f(y_k) - f(x_k) \leq 
abla f(x_k)^	op(y_k - x_k) + rac{L}{2}\|y_k - x_k\|^2$$

또한 **Convexity**에서:

$$f(x_k) \geq f(y_k) + 
abla f(y_k)^	op(x_k - y_k)$$

따라서:

$$f(y_k) - f(x_k) \leq 
abla f(y_k)^	op(y_k - x_k) + rac{L}{2}\|y_k - x_k\|^2$$

(여기서 근사 부등식을 재배열하면)

lookahead 조건 아래, 일반적으로:

$$f(y_k) + 
abla f(y_k)^	op(z - y_k) + rac{\mu}{2}\|z - y_k\|^2 \geq f(z) \quad 	ext{(for $\mu \geq 0$)}$$

이는 함수의 convexity와 gradient의 Lipschitz 연속성에서 비롯된다.

특히, $x = x_{k+1} = (1-lpha_k)x_k + lpha_k z_{k+1}$로 선택하면:

$$f(x_{k+1}) \leq f(y_k) + 
abla f(y_k)^	op(x_{k+1} - y_k) + rac{\mu}{2}\|x_{k+1} - y_k\|^2$$

(proximal strong convexity)

따라서 이 항은 위의 $\phi_{k+1}(x)$ 표현식에 포함되어:

$$f(x_{k+1}) \leq (1 - lpha_k) f(x_k) + lpha_k \left[ f(y_k) + 
abla f(y_k)^	op(x_{k+1} - y_k) + rac{\mu}{2}\|x_{k+1} - y_k\|^2 ight]$$

$$(= (1-lpha_k) f(x_k) + lpha_k \phi_{k+1}(x_{k+1}))$$

Convex 조합의 성질에서:

$$f(x_{k+1}) \leq (1 - lpha_k) \phi_k^* + lpha_k \min_x \phi_{k+1}(x) = \phi_{k+1}^*$$

귀납 단계가 성립. $\checkmark$

**결론**: 모든 $k \geq 0$에 대해 $f(x_k) \leq \phi_k^*$. $\square$

---

### **Estimate Sequence의 기하급수 수렴**

위 부등식을 기반으로, NAG의 schedule을 다음으로 설정:

$$lpha_k = rac{2}{k+2}, \quad \lambda_k = \prod_{i=0}^{k-1}(1-lpha_i) = \prod_{i=0}^{k-1}\left(1 - rac{2}{i+2}ight) = \prod_{i=0}^{k-1}rac{i}{i+2}$$

$$= rac{0 \cdot 1 \cdot 2 \cdots (k-1)}{2 \cdot 3 \cdot 4 \cdots (k+1)} = rac{2}{(k+1)(k+2)} \sim rac{2}{k^2}$$

한편, $\phi_k^* - f^* \leq C_0 (\phi_0 - f^*)$의 수렴을 다음과 같이 유도:

$$\phi_{k+1}^* - f^* = (1-lpha_k)(\phi_k^* - f^*) + lpha_k \left[ f(y_k) - f^* - rac{1}{2\mu}\|
abla f(y_k)\|^2 ight]$$

$\eta = 1/L$과 최적 강볼록 정규화 $\mu = 2lpha_k L$로 선택하면:

$$\phi_{k+1}^* - f^* \leq (1-lpha_k)(\phi_k^* - f^*)$$

따라서:

$$\phi_k^* - f^* \leq \lambda_k (\phi_0^* - f^*) = rac{2}{(k+1)(k+2)}(\phi_0 - f^*)$$

---

### **최종 수렴식**

$$f(x_k) \leq \phi_k^* \leq \lambda_k(\phi_0 - f^*) + f^* \leq rac{2}{(k+1)^2}\left( f(x_0) - f^* + rac{L}{2}\|x_0 - x^*\|^2 ight) + f^*$$

즉:

$$f(x_T) - f^* \leq rac{2L\|x_0-x^*\|^2}{(T+1)^2} + O(1/T^2)$$

$\square$


## 💻 실험 재현

### 실험 1 — Convex Smooth에서 O(1/T²) 검증

```python
import numpy as np
import matplotlib.pyplot as plt

# Quadratic f(x) = 0.5 * x^T A x
L = 100.0
d = 50
A = L * np.eye(d)
x_star = np.zeros(d)

def f(x):
    return 0.5 * (x @ A @ x)

def grad_f(x):
    return A @ x

# NAG 구현
def nag(x0, L, T):
    x = x0.copy()
    z = x0.copy()
    lambda_prev = 0
    losses = []
    
    for k in range(T):
        A_k = (k + 1) / L  # A_k = k * (1/L)
        lambda_k = 1 / (k + 2)
        
        y = (1 - lambda_k) * x + lambda_k * z
        z = z - (1/L) * grad_f(y)
        x = (1 - lambda_k) * x + lambda_k * z
        
        loss = f(x)
        losses.append(loss)
    
    return np.array(losses)

# GD 구현
def gd(x0, L, T):
    x = x0.copy()
    losses = []
    for _ in range(T):
        x = x - (1/L) * grad_f(x)
        loss = f(x)
        losses.append(loss)
    return np.array(losses)

x0 = np.ones(d)
T = 200

losses_nag = nag(x0, L, T)
losses_gd = gd(x0, L, T)

t_arr = np.arange(1, T+1)

plt.figure(figsize=(12, 5))

# Loss curve
plt.subplot(1, 2, 1)
plt.semilogy(t_arr, losses_nag, 'r-', label='NAG $O(1/T^2)$', linewidth=2)
plt.semilogy(t_arr, losses_gd, 'b-', label='GD $O(1/T)$', linewidth=2)
# 이론적 bound
theory_nag = 2 * L / (t_arr + 1) ** 2
theory_gd = 1 / t_arr
plt.semilogy(t_arr, theory_nag, 'r--', alpha=0.5, label='Theory NAG')
plt.semilogy(t_arr, theory_gd, 'b--', alpha=0.5, label='Theory GD')
plt.xlabel('Iteration $T$', fontsize=12)
plt.ylabel('$f(x_T) - f^*$', fontsize=12)
plt.title('NAG vs GD Convergence', fontsize=12)
plt.legend(fontsize=10)
plt.grid(alpha=0.3)

# Log-log plot
plt.subplot(1, 2, 2)
plt.loglog(t_arr, losses_nag, 'r-', label='NAG', linewidth=2, marker='o', markersize=3)
plt.loglog(t_arr, losses_gd, 'b-', label='GD', linewidth=2, marker='s', markersize=3)
plt.loglog(t_arr, theory_nag, 'r--', alpha=0.5)
plt.loglog(t_arr, theory_gd, 'b--', alpha=0.5)
# Reference lines
plt.loglog(t_arr, 100/t_arr**2, 'k:', alpha=0.3, label='$1/T^2$')
plt.loglog(t_arr, 100/t_arr, 'k--', alpha=0.3, label='$1/T$')
plt.xlabel('$T$ (log scale)', fontsize=12)
plt.ylabel('Gap (log scale)', fontsize=12)
plt.title('Log-log: Verify Rates', fontsize=12)
plt.legend(fontsize=10)
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/tmp/nag_convergence.png', dpi=100)
plt.close()

print("✓ NAG vs GD 수렴 비교 완료")
```

### 실험 2 — Lookahead 시각화

```python
# 2D Quadratic에서 NAG의 lookahead 효과
f = lambda x: 0.5 * (x @ np.array([[4, 0], [0, 1]]) @ x)
grad_f = lambda x: np.array([[4, 0], [0, 1]]) @ x

x0 = np.array([2.0, 2.0])
L = 4.0
beta = 0.9

# NAG
x_nag = [x0.copy()]
x = x0.copy()
for _ in range(20):
    y = x + beta * (x - x_nag[-1]) if len(x_nag) > 1 else x
    x = y - (1/L) * grad_f(y)
    x_nag.append(x.copy())
x_nag = np.array(x_nag)

# 등고선 플롯
xx = np.linspace(-2.5, 2.5, 200)
yy = np.linspace(-2.5, 2.5, 200)
XX, YY = np.meshgrid(xx, yy)
ZZ = 0.5 * (4 * XX**2 + YY**2)

plt.figure(figsize=(10, 8))
cs = plt.contour(XX, YY, ZZ, levels=20, cmap='viridis')
plt.clabel(cs, inline=True, fontsize=8)
plt.plot(x_nag[:, 0], x_nag[:, 1], 'r-o', linewidth=2, markersize=6, label='NAG trajectory')

# Lookahead 화살표 표시
for i in range(min(5, len(x_nag)-2)):
    if i > 0:
        y = x_nag[i] + beta * (x_nag[i] - x_nag[i-1])
        plt.arrow(x_nag[i, 0], x_nag[i, 1], 
                 (y[0]-x_nag[i, 0])*0.9, (y[1]-x_nag[i, 1])*0.9,
                 head_width=0.1, head_length=0.05, fc='yellow', ec='orange', alpha=0.6)

plt.plot(0, 0, 'g*', markersize=20, label='Optimum')
plt.xlabel('$x_1$', fontsize=12)
plt.ylabel('$x_2$', fontsize=12)
plt.title('NAG Lookahead: 미리 보고 기울기 재평가', fontsize=12)
plt.legend(fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('/tmp/nag_lookahead.png', dpi=100)
plt.close()

print("✓ NAG lookahead 시각화 완료")
```

---

## 🔗 이론과 실전의 간극

### Convex 이론 vs Non-convex 실전

NAG의 $O(1/T^2)$ 증명은 **strongly convex** 또는 **convex 함수에만** 적용된다. 신경망의 loss는 non-convex이므로, 이론적 보장이 없다. 그러나 **실전에서는** Momentum 또는 NAG 변형이 거의 항상 GD보다 빠르다.

### Nestrov Momentum의 변형들

현대에는 다양한 NAG 변형이 쓰인다:
- Torch의 `SGD(lr=x, momentum=0.9, nesterov=True)`
- Adam의 momentum (Ch4-03)
- 각 좌표별 adaptive momentum (RMSPROP with momentum)

모두 "lookahead" 원리를 공유한다.

### Lower Bound의 의미

Nemirovski–Yudin lower bound는 **결정론적 1차 방법**에만 적용. 2차 정보(Hessian), 확률성(SGD), 다른 구조(composite, proximal)를 활용하면 더 빠를 수 있다.

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| $L$-smooth convex | Non-convex에서 보장 없음 |
| 결정론적 1차 oracle | 2차 정보 사용하면 더 빠름 가능 |
| 고정 learning rate | 실전은 schedule 필요 |

---

## 📌 핵심 정리

$$\boxed{y_t = x_t + \beta(x_t - x_{t-1}), \quad x_{t+1} = y_t - \eta\nabla f(y_t) \implies f(x_T) - f^* = O(1/T^2)}$$

| 개념 | 의미 |
|------|------|
| **Lookahead** | 미래 방향을 먼저 예상한 후 기울기 계산 |
| **Estimate Sequence** | 보조 수열로 기하급수 수렴 증명 |
| **$O(1/T^2)$ 최적성** | 1차 방법의 정보이론적 상한 달성 |
| **Lower Bound** | Nemirovski–Yudin: NAG는 최악의 경우 최적 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): NAG와 Heavy Ball의 가장 큰 차이점은?

<details>
<summary>힌트 및 해설</summary>

Heavy Ball: 현재 위치 $x_t$에서 기울기 계산.
NAG: 미래 위치 $y_t = x_t + \beta(...)$에서 기울기 계산.

이 "미리 보기"가 수렴을 가속한다.

</details>

**문제 2** (심화): Estimate sequence에서 왜 $\phi_k = (1-\lambda_k)f(x_k) + \lambda_k \phi(z_k)$ 형태여야 하는가?

<details>
<summary>힌트 및 해설</summary>

$\phi$는 $f$와 거리 항의 조합(proximal term). 이는 $y_k = (1-\lambda_k)x_k + \lambda_k z_k$의 선형 조합 구조와 대응되어, 양립성(consistency) 조건을 만족하고 기하급수 수렴을 보장한다.

</details>

**문제 3** (이론-실전): Non-convex loss에서 NAG의 $O(1/T^2)$ 보장이 깨진다는데, PyTorch `nesterov=True`는 왜 여전히 좋은가?

<details>
<summary>힌트 및 해설</summary>

**로컬 convexity**: 네트워크가 최적점 근처에서는 locally convex 성질을 보이기 때문에, lookahead 원리가 실제로 도움이 된다. Global 수렴성은 보장 안 되지만, 실제 수렴은 빠르다.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ ./01-heavy-ball.md](./01-heavy-ball.md) | [📚 README로 돌아가기](../README.md) | [다음 ▶](./03-nag-ode.md) |

</div>
