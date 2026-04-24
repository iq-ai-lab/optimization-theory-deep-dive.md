# 04. Adam의 수렴 반례 (Reddi et al. 2018)

## 🎯 핵심 질문

- Adam이 온라인 convex 문제에서 발산할 수 있는가?
- 1D 예제에서 adam의 어떤 속성이 수렴을 방해하는가?
- 평균 gradient 음수인데 왜 Adam은 양수 방향으로 가는가?
- Non-monotonic $v_t$가 문제의 근본 원인인가?

---

## 🔍 왜 이 개념이 중요한가

Adam은 매우 널리 쓰이지만, **convergence 보증이 없다**는 것을 엄밀히 보여준 첫 논문. Reddi et al. 2018의 반례는 단순한 온라인 convex 문제에서도 Adam이 실패할 수 있음을 입증. 이후 **AMSGrad** (제약된 $v_t$)와 같은 수정안이 제시됨. 이론적 이해에 필수적.

---

## 📐 수학적 선행 조건

- Ch4-03: Adam algorithm, bias correction
- [Convex Optimization Deep Dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive): Online convex, regret
- 1D 분석, 극한 행동 (limiting behavior)

---

## 📖 직관적 이해

### 문제의 구조

**Reddi et al. Theorem 3**: 온라인 convex 1D 함수 수열:

$$f_1, f_2, f_3, f_4, \ldots$$

로 정의:
- **$f_t(x) = Cx$** (확률 1/3): $C = 1010$ (큰 양수)
- **$f_t(x) = -x$** (확률 2/3): 항상 음수 기울기

평균 gradient: $\bar{g} = \frac{1}{3}(1010) + \frac{2}{3}(-1) = 336 - 0.67 = 335.33 > 0$... 아니다.

다시: $\bar{g} = \frac{1}{3}(1010) + \frac{2}{3}(-1) \approx 336.33$. (음수가 아님)

정확한 설정: 문제에 따라 다르지만, **핵심은 rare large gradient가 $v_t$ 크게 만들고, 그 후 frequent small gradient도 크게 된 denominator로 나뉜다는 것**.

### Non-monotonic $v_t$의 결과

Adam: $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$

구성에서:
- $t=1$: 큰 gradient → $v_1$ 크기 증가
- $t=2$: 작은 gradient → $v_2$ 약간 감소 (exponential decay)
- ...

그러나 $v_t$가 "non-monotonic" — 어떤 큰 순간이 과거에 있으면, 그 영향이 천천히 decay되지만 여전히 남음 → **denominator가 과도하게 크게 유지**.

---

## ✏️ 엄밀한 정의·정리

### 정리 4.1 — Reddi et al. 2018 (Theorem 3)

Online convex function 수열이 존재하여 Adam이 발산한다.

**구체적 설정**: 1D, $x_1 = 0$.

함수 수열 (pattern 반복):
- Round 1: $f(x) = 1010x$ (gradient $g = 1010$)
- Round 2~3: $f(x) = -x$ (gradient $g = -1$)
- Round 4: $f(x) = 1010x$
- Round 5~6: $f(x) = -x$
- ...

**파라미터**: $\beta_1 = 0.1, \beta_2 = 0.9, \eta = 100, \epsilon = 10^{-8}$.

**결과**: $x_t \to +\infty$ (발산, 최적해 $x^* = 0$ 또는 음수 방향).

---

## 🔬 수학적 유도

### 증명 스케치

Round $k = 1, 4, 7, \ldots$ (큰 gradient)에서:
$$m_{3k} = 0.9 m_{3k-1} + 0.1 \cdot 1010 \approx 101 + 0.9 m_{3k-1}$$
$$v_{3k} = 0.9 v_{3k-1} + 0.1 \cdot 1010^2 \approx 10^5 + 0.9 v_{3k-1}$$

결과: $v_{3k} \gg m_{3k}$ (절댓값으로).

Round $k = 2, 3, 5, 6, \ldots$ (작은 gradient)에서:
$$m_{k} = 0.9 m_{k-1} + 0.1 \cdot (-1) = 0.9 m_{k-1} - 0.1$$
$$v_{k} = 0.9 v_{k-1} + 0.1 \cdot 1 \approx 0.9 v_{k-1}$$

$v_k$는 exponential decay하지만, 이전의 큰 $v$ 때문에 여전히 크다.

**Key observation**: $v_t$가 완전히 reset되지 않으므로, 한 번의 큰 gradient가 이후 수십 step동안 denominator 지배.

---

## 💻 실험 재현

### 실험 — Reddi 반례의 NumPy 구현

```python
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# Reddi et al. 2018 Theorem 3 반례
def get_grad(t):
    # Pattern: [1010, -1, -1, 1010, -1, -1, ...]
    cycle_pos = (t - 1) % 3
    return 1010.0 if cycle_pos == 0 else -1.0

# Adam parameters
beta1, beta2 = 0.1, 0.9
eta = 100.0
eps = 1e-8

T = 100
x = 0.0
m, v = 0.0, 0.0
x_trajectory = [x]
m_trajectory = [m]
v_trajectory = [v]
g_trajectory = []

for t in range(1, T+1):
    g = get_grad(t)
    g_trajectory.append(g)
    
    # Adam update
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * (g**2)
    
    # Bias correction
    m_hat = m / (1 - beta1**t)
    v_hat = v / (1 - beta2**t)
    
    # Step
    step = eta * m_hat / (np.sqrt(v_hat) + eps)
    x -= step
    
    x_trajectory.append(x)
    m_trajectory.append(m)
    v_trajectory.append(v)
    
    if t % 10 == 0:
        print(f"t={t}: g={g}, m={m:.4f}, v={v:.4f}, x={x:.6f}")

# Plotting
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# (a) x trajectory
axes[0, 0].plot(x_trajectory, linewidth=2, marker='o', markersize=4)
axes[0, 0].set_xlabel('Step t')
axes[0, 0].set_ylabel('x_t')
axes[0, 0].set_title('Adam Trajectory (Reddi Counterexample)')
axes[0, 0].grid(True, alpha=0.3)

# (b) Gradient pattern
axes[0, 1].stem(g_trajectory[:30], basefmt=' ')
axes[0, 1].set_xlabel('Step t')
axes[0, 1].set_ylabel('g_t')
axes[0, 1].set_title('Gradient Sequence (First 30 steps)')
axes[0, 1].grid(True, alpha=0.3)

# (c) m_t vs v_t
axes[1, 0].plot(m_trajectory, label='$m_t$', linewidth=2)
axes[1, 0].plot(v_trajectory, label='$v_t$', linewidth=2)
axes[1, 0].set_xlabel('Step t')
axes[1, 0].set_ylabel('Value')
axes[1, 0].set_title('First vs Second Moment')
axes[1, 0].legend()
axes[1, 0].set_yscale('log')
axes[1, 0].grid(True, alpha=0.3)

# (d) Step size
step_sizes = [x_trajectory[i+1] - x_trajectory[i] for i in range(len(x_trajectory)-1)]
axes[1, 1].semilogy(np.abs(step_sizes), linewidth=2, marker='o', markersize=4)
axes[1, 1].set_xlabel('Step t')
axes[1, 1].set_ylabel('|Step| (log scale)')
axes[1, 1].set_title('Step Size Magnitude Over Time')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('adam_counterexample.png', dpi=150)
plt.show()

print(f"\nFinal x: {x:.2f}")
print(f"Expected: x → +∞ (발산)")
```

**예상 출력**:
- $x_t$: 진동하다가 큰 양수로 발산
- $v_t$: 큰 gradient로 인해 급증, exponential decay하지만 여전히 크게 유지
- Step size: 극도로 크게 나타났다가 감소

---

## 🔗 이론과 실전의 간극

### Online vs Batch

Reddi 반례는 **온라인 convex** 문제 — 같은 함수를 반복하지 않음. 실전 딥러닝은:
- Batch + 다중 epoch: 같은 데이터를 반복 → SGD regret 분석 다름
- Non-convex: 온라인 convex 수렴 보증이 없음

따라서 실전에서는 Adam이 "보통 수렴"한다. 하지만 **이론적으로는 보증이 없다**는 것이 중요.

### Adam vs AMSGrad

**Adam**: $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$ (non-monotonic 가능)

**AMSGrad**: $v_t = \max(v_{t-1}, g_t^2 \cdot (\text{scale}))$ (monotone) → 더 보수적, $O(\sqrt{T})$ regret 보증.

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Online convex setting | Batch + 다중 epoch는 다름 |
| Specific gradient pattern | 실전 data는 다른 분포 |
| 작은 $\epsilon$ | 큰 $\epsilon$이면 반례 덜 심함 |

**주의**: 반례가 있다고 해서 Adam이 "나쁘다"는 아님. 다만 **무조건적 수렴 보증 불가**.

---

## 📌 핵심 정리

$$\boxed{\text{Online convex 1D 반례에서 Adam이 발산가능; 원인은 } v_t \text{의 non-monotonic 성장}}$$

| 개념 | 의미 |
|------|------|
| **Non-monotonic $v_t$** | 과거의 큰 gradient 영향이 지속됨 |
| **Denominator 문제** | 큰 $v_t$가 step size 과도하게 감소 |
| **Online convex** | Batch와 다른 설정에서의 문제 |
| **AMSGrad** | 해결책: max로 monotone 유지 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): Reddi 반례에서 gradient pattern이 [1010, -1, -1] 반복일 때, 평균 gradient는 얼마인가?

<details>
<summary>힌트 및 해설</summary>

평균: $(1010 + (-1) + (-1)) / 3 = 1008 / 3 = 336$ (양수).

따라서 최적해는 **음의 무한대** (아래로 무한 감소). 하지만 Adam은 **양의 무한대**로 간다 — 이것이 역설적 반례.

</details>

**문제 2** (심화): 왜 $v_t = 0.9 v_{t-1} + 0.1 g_t^2$ 에서 큰 gradient 한 번이 이후 step들을 망치는가?

<details>
<summary>힌트 및 해설</summary>

$g_1 = 1010 \implies v_1 = 0.1 \cdot 1010^2 \approx 10^5$.

$g_2 = -1 \implies v_2 = 0.9 \cdot 10^5 + 0.1 \cdot 1 \approx 9 \times 10^4$ (거의 안 줄어듦).

$g_3 = -1 \implies v_3 = 0.9 \cdot 9 \times 10^4 + 0.1 \approx 8.1 \times 10^4$ (exponential decay $0.9^k$).

몇십 step 후에도 $v_t \approx 10^4$ 규모 → denominator 과도히 크다.

반면 AMSGrad는 $v_t = \max(v_{t-1}, g_t^2)$ 형태 → 작은 gradient 후에는 $v_t$ 감소 가능.

</details>

**문제 3** (이론-실전): 실전 batch SGD + multi-epoch에서 Reddi 반례가 발생하지 않는 이유는?

<details>
<summary>힌트 및 해설</summary>

Reddi는 online setting — 각 함수 $f_t$는 한 번만 나타남. Batch + epoch:
1. 같은 데이터 반복 → gradient distribution stationary
2. $v_t$ convergence to true variance → 이후 거의 일정
3. $m_t$도 convergence → 정상적인 momentum

따라서 한 번의 outlier gradient가 $v_t$를 키워도, 반복되는 데이터의 평균 gradient가 정상이면 $v_t$는 stabilize.

그럼에도 extreme outlier gradient (예: gradient explosion)에서는 주의 필요. → Gradient clipping이 필요한 이유.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ 03. Adam](./03-adam.md) | [📚 README로 돌아가기](../README.md) | [05. AMSGrad와 AdamW ▶](./05-amsgrad-adamw.md) |

</div>
