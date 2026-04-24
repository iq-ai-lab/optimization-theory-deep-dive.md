# 04. Momentum과 Optimum Oscillation

## 🎯 핵심 질문

- 큰 $\beta$가 왜 진동과 오버슈트를 일으키는가?
- Quadratic에서 진동 조건을 정확히 유도할 수 있는가?
- Damped harmonic oscillation의 물리는 무엇인가?
- Gitman 2019의 QHM(Quasi-Hyperbolic Momentum)은 어떻게 진동을 제어하는가?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

Momentum의 이득은 "가속"이지만, 대가는 **진동**이다. Large batch training에서 높은 momentum (0.99) 을 쓸 때, loss가 최적값 주변에서 "울렁거린다"는 경험은 매우 흔하다. 이는 단순한 "노이즈"가 아니라, **복소 고유값을 갖는 dynamics**로 인한 근본적 현상이다. Gitman의 Quasi-Hyperbolic Momentum이나 현대의 lookahead 기법들은 모두 이 진동을 제어하려는 시도다. 진동의 메커니즘을 정확히 이해하는 것이 optimizer tuning의 핵심이다.

---

## 📐 수학적 선행 조건

- [Ch3-01 Heavy Ball: 특성방정식](./01-heavy-ball.md): 복소 고유값의 개념
- [Quadratic 함수의 dynamics](../ch1-gradient-descent/03-strongly-convex-linear-rate.md): Eigenvalue 기반 분석
- 복소해석: 단위원(unit circle), $|r|$ 분석
- 기초 신호처리: 감쇠 진동(damped oscillation)

---

## 📖 직관적 이해

### 특성방정식과 복소근

Ch3-01의 특성방정식 $r^2 - (1+\beta-\eta\lambda)r + \beta = 0$ 을 다시 보자.

판별식: $\Delta = (1+\beta-\eta\lambda)^2 - 4\beta$

- **$\Delta > 0$**: 실근 → 진동 없음, exponential decay
- **$\Delta < 0$**: 복소근 → 진동, 크기 $|r| = \sqrt{\beta}$

$\Delta < 0$이 되는 조건:

$$(1+\beta-\eta\lambda)^2 < 4\beta$$

대칭적으로:

$$-2\sqrt{\beta} < 1+\beta-\eta\lambda < 2\sqrt{\beta}$$

이를 $\beta$에 대해 정리하면 **진동 발생의 임계값**이 나온다.

### Damped Oscillation의 물리

복소근 $r = |r| e^{i\theta}$ 형태:
- $|r| = \sqrt{\beta}$: 진동의 **크기 감쇠율**
- $\theta = \arg(r)$: 진동의 **각속도** (frequency)

$\beta$ 가 크면 (예: 0.99):
- $|r| \approx 0.995$ — 감쇠 느림, 많은 주기 동안 남아 있음
- $\theta$ — 몇 주기 동안 진동하며 수렴

이는 실생활의 "흔들리는 진자(pendulum with friction)"와 정확히 같다.

---

## ✏️ 엄밀한 정의·정리

### 정의 4.1 — Oscillatory Convergence

Momentum 업데이트의 $\lambda$ 방향 고유 성분:

$$r^2 - (1+\beta-\eta\lambda)r + \beta = 0$$

근 $r_1, r_2$가 **복소수** ⟺ 판별식 $\Delta < 0$ ⟺ **진동적 수렴**.

### 정리 4.2 — 진동 조건 (1D Quadratic)

$f(x) = \frac{1}{2}\lambda x^2$ (단일 고유값 $\lambda$), step size $\eta = 1/L$, momentum $\beta \in [0, 1)$.

복소근(진동) 조건:

$$(1+\beta - \eta\lambda)^2 < 4\beta$$

또는:

$$\beta > \left(\frac{1 - \sqrt{\eta\lambda}}{1 + \sqrt{\eta\lambda}}\right)^2$$

더 간단하게, $\eta\lambda \in (0, 1]$ 범위에서:

$$\beta_{\text{crit}}(\lambda) = \left(\frac{1 - \sqrt{\eta\lambda}}{1 + \sqrt{\eta\lambda}}\right)^2$$

### 정리 4.3 — 진동의 진폭과 주기

복소근 $r = |r|e^{i\theta}$ 일 때:

$$|r| = \sqrt{\beta}$$
$$\cos\theta = \frac{1+\beta-\eta\lambda}{2\sqrt{\beta}}$$

진동 수열: $x_t \propto |r|^t \cos(t\theta + \phi)$

- **진폭 감쇠**: exponential at rate $\sqrt{\beta}$ per step
- **주기**: $T = 2\pi/\theta$ (step)

### 정리 4.4 — Multi-eigenvalue 경우

다양한 $\lambda_i$ 값에 대해 어떤 것은 진동, 어떤 것은 non-oscillatory일 수 있다. 고유값이 넓은 범위에 분포하면 (large $\kappa$) 일부는 반드시 진동한다.

---

## 🔬 수학적 유도

### 유도 1: Quadratic에서의 진동 조건

$f(x) = \frac{1}{2}\lambda x^2$, update:

$$x_{t+1} = (1 - \eta\lambda)x_t + \beta(x_t - x_{t-1})$$

특성방정식:

$$r^2 - [1 + \beta - \eta\lambda]r + \beta = 0$$

근의 공식:

$$r = \frac{(1+\beta-\eta\lambda) \pm \sqrt{(1+\beta-\eta\lambda)^2 - 4\beta}}{2}$$

진동 ⟺ discriminant $< 0$:

$$(1+\beta-\eta\lambda)^2 < 4\beta$$

$u = 1+\beta-\eta\lambda$ 로 놓으면:

$$u^2 < 4\beta \Rightarrow |u| < 2\sqrt{\beta}$$

$$-2\sqrt{\beta} < 1+\beta-\eta\lambda < 2\sqrt{\beta}$$

상한 조건: $1+\beta-\eta\lambda < 2\sqrt{\beta}$

$$1 + \beta - 2\sqrt{\beta} < \eta\lambda$$
$$(1-\sqrt{\beta})^2 < \eta\lambda$$

$\eta\lambda$가 충분히 크지 않으면 (bad conditioning) 진동. 역으로, $\beta$가 특정 값 이상이면 진동. $\square$

### 유도 2: 진폭 감쇠율

복소근:

$$r = |r|e^{i\theta}, \quad |r|^2 = \beta, \quad |r| = \sqrt{\beta}$$

따라서:

$$x_t = |r|^t [A\cos(t\theta) + B\sin(t\theta)]$$

amplitude는 $|r|^t = \beta^{t/2}$ 로 감쇠. $\beta = 0.99$이면:

$$0.99^{t/2} \Rightarrow t = 100 \text{일 때 } \approx 0.37$$

즉 100 step 후 진동 크기가 약 37% 남음.

---

## 💻 실험 재현

### 실험 1 — Quadratic에서 진동 시각화

```python
import numpy as np
import matplotlib.pyplot as plt

# Quadratic f(x) = 0.5 * lambda * x^2
lambda_val = 10.0
L = lambda_val
eta = 1 / L

# 다양한 beta 값
betas = [0.5, 0.8, 0.9, 0.95, 0.99]

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()

for idx, beta in enumerate(betas):
    # 특성방정식의 근
    a = 1 + beta - eta * lambda_val
    disc = a**2 - 4*beta
    
    if disc >= 0:
        r1 = (a + np.sqrt(disc)) / 2
        r2 = (a - np.sqrt(disc)) / 2
        status = f"Real roots: {r1:.4f}, {r2:.4f}"
        osc = False
    else:
        r_mag = np.sqrt(beta)
        r_phase = np.arccos(a / (2*np.sqrt(beta)))
        status = f"Complex: |r|={r_mag:.4f}, θ={r_phase:.4f}"
        osc = True
    
    # 반복
    x0 = 1.0
    x_prev = x0
    trajectory = [x0]
    
    for t in range(150):
        x_curr = (1 - eta*lambda_val)*trajectory[-1] + beta*(trajectory[-1] - x_prev)
        trajectory.append(x_curr)
        x_prev = trajectory[-2]
    
    trajectory = np.array(trajectory)
    
    # 플롯
    ax = axes[idx]
    ax.plot(trajectory, 'b-', linewidth=1.5)
    ax.axhline(0, color='r', linestyle='--', alpha=0.5)
    ax.set_xlabel('Iteration', fontsize=11)
    ax.set_ylabel('$x_t$', fontsize=11)
    ax.set_title(f'β={beta}\n{status}', fontsize=10)
    ax.grid(alpha=0.3)

# 여섯 번째: phase diagram (β vs criticality)
ax = axes[5]
betas_fine = np.linspace(0, 0.999, 200)
beta_crit = ((1 - np.sqrt(eta*lambda_val)) / (1 + np.sqrt(eta*lambda_val))) ** 2

ax.axvline(beta_crit, color='r', linestyle='--', linewidth=2, label=f'Critical β≈{beta_crit:.4f}')
ax.fill_between(betas_fine, 0, 1, where=(betas_fine > beta_crit), 
                 alpha=0.3, color='red', label='Oscillatory')
ax.fill_between(betas_fine, 0, 1, where=(betas_fine <= beta_crit), 
                 alpha=0.3, color='blue', label='Non-oscillatory')
ax.set_xlabel('Momentum β', fontsize=11)
ax.set_ylabel('Region', fontsize=11)
ax.set_title(f'Oscillation Regions (λ={lambda_val})', fontsize=11)
ax.legend(fontsize=10)
ax.set_ylim([0, 1])
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/tmp/momentum_oscillation.png', dpi=100)
plt.close()

print(f"✓ Oscillation 분석 완료 (β_crit = {beta_crit:.4f})")
```

### 실험 2 — 조건수에 따른 영향

```python
# 여러 고유값에서 진동 발생 여부 관찰
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

kappas = [5, 10, 50, 100]

for idx, kappa in enumerate(kappas):
    ax = axes[idx//2, idx%2]
    
    lambda_min = 1.0
    lambda_max = kappa
    lambdas = np.linspace(lambda_min, lambda_max, 50)
    L = lambda_max
    eta = 1 / L
    
    beta_values = np.linspace(0, 0.99, 100)
    
    for lam in lambdas[::5]:  # 일부만 표시
        beta_crit = ((1 - np.sqrt(eta*lam)) / (1 + np.sqrt(eta*lam))) ** 2
        ax.axvline(beta_crit, alpha=0.3, linewidth=0.8)
    
    # Polyak optimal
    beta_opt = ((np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)) ** 2
    ax.axvline(beta_opt, color='r', linestyle='--', linewidth=2.5, 
               label=f'Polyak optimal: {beta_opt:.4f}')
    
    ax.set_xlabel('Momentum β', fontsize=11)
    ax.set_ylabel('λ (Eigenvalue)', fontsize=11)
    ax.set_title(f'κ={kappa}, oscillation boundaries', fontsize=11)
    ax.legend(fontsize=10)
    ax.set_xlim([0, 0.999])
    ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig('/tmp/oscillation_vs_kappa.png', dpi=100)
plt.close()

print("✓ 조건수별 oscillation 경계 분석 완료")
```

### 실험 3 — Quasi-Hyperbolic Momentum (QHM)

```python
# QHM: x_{t+1} = x_t - η∇f(x_t) + β*ν_t
# ν_t = (1-a)*∇f(x_t) + a*ν_{t-1}
# a ∈ [0,1]은 lookahead 가중치

# 단순 momentum과 QHM 비교
def momentum_hb(x0, lambda_val, eta, beta, T):
    x = x0
    x_prev = x0
    traj = [x]
    for _ in range(T):
        x_new = (1 - eta*lambda_val)*x + beta*(x - x_prev)
        x_prev = x
        x = x_new
        traj.append(x)
    return np.array(traj)

def qhm(x0, lambda_val, eta, beta, a, T):
    x = x0
    v = -eta * lambda_val * x0  # initial momentum
    traj = [x]
    for _ in range(T):
        grad = lambda_val * x
        v_new = (1 - a) * grad + a * v
        x = x - eta * grad + beta * v_new
        v = v_new
        traj.append(x)
    return np.array(traj)

lambda_val = 10.0
eta = 1 / lambda_val
beta = 0.95
T = 200

x0 = 1.0

traj_hb = momentum_hb(x0, lambda_val, eta, beta, T)
traj_qhm_a05 = qhm(x0, lambda_val, eta, beta, 0.5, T)
traj_qhm_a09 = qhm(x0, lambda_val, eta, beta, 0.9, T)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(traj_hb, 'b-', linewidth=2, label='HB (β=0.95)')
plt.plot(traj_qhm_a05, 'r-', linewidth=2, label='QHM (a=0.5)')
plt.plot(traj_qhm_a09, 'g-', linewidth=2, label='QHM (a=0.9)')
plt.axhline(0, color='k', linestyle='--', alpha=0.3)
plt.xlabel('Iteration', fontsize=12)
plt.ylabel('$x_t$', fontsize=12)
plt.title('Oscillation Suppression: QHM', fontsize=12)
plt.legend(fontsize=11)
plt.grid(alpha=0.3)

plt.subplot(1, 2, 2)
plt.semilogy(np.abs(traj_hb), 'b-', linewidth=2, label='HB')
plt.semilogy(np.abs(traj_qhm_a05), 'r-', linewidth=2, label='QHM (a=0.5)')
plt.semilogy(np.abs(traj_qhm_a09), 'g-', linewidth=2, label='QHM (a=0.9)')
plt.xlabel('Iteration', fontsize=12)
plt.ylabel('$|x_t|$ (log scale)', fontsize=12)
plt.title('Convergence Speed', fontsize=12)
plt.legend(fontsize=11)
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/tmp/qhm_comparison.png', dpi=100)
plt.close()

print("✓ QHM 분석 완료")
```

---

## 🔗 이론과 실전의 간극

### Large Batch Training에서의 진동

Batch size가 매우 크면 (예: 10K+) gradient estimate의 variance가 매우 작아서, deterministic 분석이 실제 현상과 거의 일치한다. 이 경우 high momentum (0.99+)으로 인한 진동이 명확히 관찰된다.

### Small Batch에서 noise의 역할

반대로 small batch (32-128)에서는 gradient noise가 진동을 "부드럽게" 만든다 (Ch3-05 참고). 따라서 noise가 있을 때는 약간 높은 momentum (0.9-0.95)이 안전.

### Quasi-Hyperbolic Momentum (Gitman 2019)

이 논문은 정확히 "한 개의 추가 파라미터 $a$로 lookahead 정도를 제어"하여 진동을 줄이는 방법을 제안. 실전에서는 간단하지만 effective.

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Quadratic 함수 | 실제 loss는 비선형; 로컬에서만 근사 |
| 고정 $\eta, \beta$ | 실전은 scheduling 필요 |
| Deterministic | SGD는 noise 추가 (Ch3-05) |

---

## 📌 핵심 정리

$$\boxed{\beta > \left(\frac{1-\sqrt{\eta\lambda}}{1+\sqrt{\eta\lambda}}\right)^2 \implies \text{복소 고유값} \implies \text{진동}}$$

| 개념 | 의미 |
|------|------|
| **진동 조건** | 특성방정식 판별식 < 0 |
| **진폭** | $\sqrt{\beta}$ per step 감쇠 |
| **주기** | $\theta = \arccos(\cdots)$ by phase |
| **QHM** | Lookahead 가중치로 진동 제어 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): $\beta = 0.99$일 때 진동의 감쇠는? 100 step 후 진폭의 몇 %?

<details>
<summary>힌트 및 해설</summary>

$\sqrt{0.99}^{100} = 0.99^{50} \approx 0.606$. 약 60% 남음, 40% 감쇠.

</details>

**문제 2** (심화): 고유값이 $\lambda_{\min}$과 $\lambda_{\max}$로 넓게 분포할 때, 모든 방향이 oscillatory일 수 있는가?

<details>
<summary>힌트 및 해설</summary>

아니다. Small $\lambda$ 방향은 $\eta\lambda$ 작으므로 non-oscillatory. Large $\lambda$ 방향만 진동. 따라서 "일부 방향 진동, 일부 non-oscillatory" 혼합.

</details>

**문제 3** (이론-실전): Adam (Ch4-03)이 momentum을 쓰는데도 진동이 적은 이유?

<details>
<summary>힌트 및 해설</summary>

Adam은 좌표마다 다른 adaptive $\eta_i$를 쓰므로, 어떤 좌표는 oscillatory threshold를 피한다. 또한 momentum이 단일 $\beta$가 아니라 제어 가능한 $\beta_1$ 형태. Ch4-03 참고.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ ./03-nag-ode.md](./03-nag-ode.md) | [📚 README로 돌아가기](../README.md) | [다음 ▶](./05-stochastic-momentum.md) |

</div>
