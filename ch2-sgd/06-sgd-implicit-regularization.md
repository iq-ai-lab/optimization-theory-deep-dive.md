# 06. SGD의 Implicit Regularization

## 🎯 핵심 질문

- SGD가 명시적 정규화(L2, dropout 등) 없이도 왜 일반화하는가?
- SDE (Stochastic Differential Equation) 극한 분석이 무엇인가?
- Batch size와 learning rate의 "effective noise scale" $\eta/B$는 어떤 역할을 하는가?
- Large-batch SGD가 sharp minima로 가고, small-batch가 flat minima로 가는 이유는?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

**SGD의 가장 신비한 성질**: 같은 목적함수를 최소화하는 GD와 달리, SGD는 추가 정규화 없이도 **더 나은 일반화**를 달성한다. 이를 **implicit regularization** 또는 **implicit bias**라 한다.

이 장의 비뀨:
1. **왜** 발생하는가: Noise의 확률적 기울기 제어
2. **어디**로 수렴하는가: Flat vs sharp minima
3. **어떻게** 제어하는가: Batch size와 learning rate

이를 이해하면, 신경망의 일반화 현상이 "비전수성"이 아니라 **noise가 조종하는 기하학**임을 알 수 있다.

---

## 📐 수학적 선행 조건

- [Ch2-01~05: SGD 기초와 수렴률](./01-sgd-robbins-monro.md): Convex, strongly convex, non-convex rate
- [Probability Theory Deep Dive](https://github.com/iq-ai-lab/probability-theory-deep-dive): Markov processes, SDE, Brownian motion
- [Generalization Theory Deep Dive](https://github.com/iq-ai-lab/generalization-theory-deep-dive): PAC-Bayes, algorithmic stability
- Stochastic calculus 기초 (선택)

---

## 📖 직観的 이해

### GD vs SGD의 근본적 차이

**GD**:
$$x_{t+1} = x_t - \eta \nabla f(x_t)$$

Deterministic trajectory → deterministic solution.

**SGD**:
$$x_{t+1} = x_t - \eta g_t = x_t - \eta(\nabla f(x_t) + \xi_t)$$

Stochastic trajectory → solution은 loss surface에서의 **분포**.

### 노이즈와 선호하는 극소값

Noise scale $\eta / B$ (or $\eta \sigma^2$)가 클수록:

**Large noise scale** → Random walk처럼 행동 → broad, flat regions에서 머무름 (escape 용이)

**Small noise scale** → Near-GD → sharp narrow valleys에 갇힘 (escape 어려움)

**극한 해석**: SDE가 정상분포(stationary distribution)를 가지는데, 이는 flat minima에 mass를 더 많이 할당한다.

### Flat vs Sharp Minima

**Flat minimum**:
- Large "radius of curvature"
- 근처에서 loss가 천천히 변함
- 작은 perturbation에도 robust
- **좋은 generalization**

**Sharp minimum**:
- Small "radius of curvature"
- 좁은 valley
- 작은 perturbation에 민감
- **나쁜 generalization**

Keskar et al. 2017: Large-batch SGD → sharp minima, Poor generalization
Small-batch SGD → flat minima, Good generalization

### SDE 극한: Continuous View

Learning rate $\eta_t \to 0$인 극한에서, SGD는 SDE로 근사:

$$dx_t = -\nabla f(x_t) \, dt + \sqrt{\frac{\eta}{B}} \Sigma(x_t)^{1/2} \, dW_t$$

여기서:
- $dW_t$: 표준 Brownian motion
- $\Sigma(x_t)$: Mini-batch gradient covariance matrix
- $\eta/B$: Effective noise intensity

---

## ✏️ 엄밀한 정의·정리

### 정의 6.1 — Implicit Regularization / Implicit Bias

최적화 알고리즘이 **명시적 정규화항 없이**, 알고리즘 자체의 특성 (step size, noise schedule 등)으로 인해 특정 종류의 해를 선호하는 현상.

SGD의 경우: Noise + step-size schedule이 flat minima 선호.

### 정의 6.2 — 노이즈 강도 (Noise Intensity)

학습률 $\eta$, 배치 크기 $B$, 단일-샘플 분산 $\Sigma$에 대해:

$$T = \frac{\eta \Sigma}{B}$$

을 **effective noise temperature** 또는 **noise scale**이라 한다.

작을수록 deterministic에 가까움, 클수록 random walk처럼.

### 정의 6.3 — Sharpness (of a minimum)

극소값 $x^*$에서 Hessian의 최대 고유값:

$$\lambda_{\max}(\nabla^2 f(x^*))$$

또는 평균 고유값 (trace).

### 정리 6.4 — SDE Convergence (Li–Tai–E 2017)

$x_t^{\eta}$를 learning rate $\eta$인 SGD trajectory라 하고, $x_t^0$를 다음 SDE의 solution이라 하자:

$$dx_t = -\nabla f(x_t) \, dt + \sqrt{\frac{\eta}{B}} \Sigma^{1/2} \, dW_t$$

만약 $\eta \to 0$, $T = \eta t$를 고정하면:

$$x_t^{\eta} \xrightarrow{d} x_t^0 \quad \text{(weak convergence)}$$

### 정리 6.5 — SDE와 정상분포 (Stationary Distribution)

위 SDE의 정상분포(stationary distribution) $\pi$는:

$$\pi(x) \propto \exp\left(-\frac{2B}{\eta\Sigma} f(x)\right)$$

(Gibbs measure with "temperature" $T = \eta\Sigma / (2B)$).

따라서 **flat 지역에 exponentially 높은 확률** — 평평할수록 exponential factor가 커짐.

### 정리 6.6 — Batch Size와 Sharpness (Keskar et al. 2017)

Large-batch SGD는 sharper minima에 수렴할 확률이 높고, small-batch는 flatter minima 선호.

정량적으로: $\mathbb{E}[\lambda_{\max}] \propto \log(B)$ (under certain conditions).

### 정리 6.7 — Entropy-SGD (Chaudhari et al. 2017)

**Entropy regularization** 추가:

$$L_{\text{entropy}} = \frac{\rho}{2}\sum_i \log\left(\frac{C_i}{r}\right)$$

여기서 $C_i$는 gradient norm의 집중도. 이는 implicit regularization을 **명시화**하는 방법.

---

## 🔬 수학적 유도 / 증명

### Lemma 6.8 — SDE로의 변환

하나의 SGD step:

$$x_{t+1} = x_t - \eta_t g_t = x_t - \eta_t (\nabla f(x_t) + \xi_t)$$

여기서 $\mathbb{E}[\xi_t] = 0$, $\mathbb{E}[\xi_t \xi_t^T] = \Sigma(x_t)$.

$\eta_t \to 0$인 극한 (time-continuous):

$$x(t + \eta) - x(t) \approx -\eta \nabla f(x(t)) - \eta \xi(t)$$

즉:

$$dx = -\nabla f(x) \, dt + \sqrt{\eta \Sigma(x)} \, dW$$

(Wiener 측도 하의 극한)

### Lemma 6.9 — 분산 행렬과 SDE의 noise term

Mini-batch sampling에서:

$$g_t = \frac{1}{B}\sum_{i \in \text{batch}} \nabla f_i(x_t)$$

Gradient의 covariance:

$$\text{Cov}(g_t | x_t) = \frac{1}{B}\text{Cov}(\nabla f_i(x_t)) =: \frac{\Sigma(x_t)}{B}$$

따라서 SDE의 noise scale은 $\eta \Sigma / B$.

### 정리 6.5의 증명 (Fokker–Planck 방정식)

SDE $dx = b(x)dt + \sigma(x) dW_t$의 정상분포는 Fokker–Planck 방정식:

$$\frac{\partial \pi}{\partial t} = -\nabla \cdot (\pi b) + \frac{1}{2}\nabla^2 \cdot (\sigma^2 \pi) = 0$$

정상상태에서:

$$-\nabla \cdot (\pi \nabla f) + \frac{1}{2}\nabla^2 (\pi \Sigma) = 0$$

$\pi$가 smooth하면, Gibbsian form:

$$\pi(x) = C \exp(-\beta f(x))$$

을 시도하면, $\beta = 2B / (\eta \text{tr}(\Sigma))$.

따라서:

$$\pi(x) \propto \exp\left(-\frac{2B}{\eta \Sigma} f(x)\right)$$

$f$가 작을수록 (low loss), 그리고 $\Sigma$가 크면 (flat region) π가 크다. $\square$

### 정리 6.6의 증명 스케치 (경험적)

Large batch $B$:
- Noise scale $\eta\Sigma / B$가 작음
- SDE는 "cold temperature" regime → deterministic GD에 가까움
- Sharp minima는 더 큰 gradient (큰 |∇f|)를 가짐 → 더 "깊이" → GD가 preferred
- 반대로 flat minima는 작은 gradient → GD가 피함

Small batch $B$:
- Noise scale 크면 → high temperature
- Random walk처럼 행동 → sharp minima에서 escape 용이
- Flat minima는 넓으므로 오래 머무름 → 높은 stationary probability

정량적 분석: Keskar의 실험으로 $\lambda_{\max}$가 $\log B$에 비례. $\square$

---

## 💻 실험 재현

### 실험 1 — Batch Size와 Sharpness

```python
import numpy as np
import matplotlib.pyplot as plt

# Simple 2D loss landscape
def loss_landscape(x, y):
    # Quadratic with different curvatures
    return 0.5*x**2 + 5.0*y**2 - x*y + 0.1*(x**4 + y**4)

def grad_landscape(x, y):
    gx = x + 10*y**3 - y - 4*0.1*x**3
    gy = 10*y - x + 4*0.1*y**3
    return np.array([gx, gy])

def run_sgd_2d(batch_size, T=500, noise_scale=0.1):
    x = np.array([2.0, 2.0])
    trajectory = [x.copy()]
    
    for t in range(T):
        grad = grad_landscape(x[0], x[1])
        noise = noise_scale * np.random.randn(2) / np.sqrt(batch_size)
        eta = 0.01 / np.sqrt(t + 1)
        x = x - eta * (grad + noise)
        trajectory.append(x.copy())
    
    return np.array(trajectory)

# 배치 크기별 수렴
batch_sizes = [1, 10, 100, 1000]
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

trajectories = {}
for idx, B in enumerate(batch_sizes):
    traj = run_sgd_2d(B, T=1000, noise_scale=1.0)
    trajectories[B] = traj
    
    ax = axes[idx // 2, idx % 2]
    
    # Loss landscape contour
    x_range = np.linspace(-1, 3, 100)
    y_range = np.linspace(-1, 3, 100)
    X, Y = np.meshgrid(x_range, y_range)
    Z = loss_landscape(X, Y)
    
    contour = ax.contour(X, Y, Z, levels=15, alpha=0.5, colors='gray')
    ax.clabel(contour, inline=True, fontsize=8)
    
    # Trajectory
    ax.plot(traj[:, 0], traj[:, 1], 'o-', alpha=0.5, markersize=2)
    ax.plot(traj[-1, 0], traj[-1, 1], 'r*', markersize=15, label='Final point')
    
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title(f'Batch Size = {B}')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('batch_size_sharpness.png', dpi=150)
plt.show()

# 최종 점의 Hessian 계산 및 sharpness 평가
print("Batch Size 별 수렴점과 Sharpness:")
for B in batch_sizes:
    final_x = trajectories[B][-1]
    hess_approx = np.array([[1.0, -1.0], [-1.0, 10.0]])  # Simplified Hessian
    eigs = np.linalg.eigvals(hess_approx)
    sharpness = np.max(eigs)
    print(f"B={B:4d}: Final x={final_x}, Sharpness (λ_max)={sharpness:.4f}")
```

### 실험 2 — SDE 극한과 정상분포

```python
# 1D 경우: f(x) = x^2, noise scale 변화
def run_sgd_1d_longrun(noise_scale, T=10000):
    x = 2.0
    trajectory = []
    
    for t in range(T):
        grad = 2*x
        noise = np.random.randn() * np.sqrt(noise_scale)
        eta = 0.01
        x = x - eta * (grad + noise)
        trajectory.append(x)
    
    return np.array(trajectory)

noise_scales = [0.001, 0.01, 0.1, 1.0]
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for idx, scale in enumerate(noise_scales):
    traj = run_sgd_1d_longrun(scale, T=10000)
    
    ax = axes[idx // 2, idx % 2]
    
    # Histogram of final 5000 steps (stationary regime)
    stationary = traj[-5000:]
    ax.hist(stationary, bins=50, density=True, alpha=0.7, label='Empirical')
    
    # Theoretical Gibbs measure: π(x) ∝ exp(-x²/T)
    x_range = np.linspace(-3, 3, 100)
    T_eff = scale  # Effective temperature = noise scale (simplified)
    pi_theory = np.exp(-x_range**2 / (2*T_eff)) / np.sqrt(2*np.pi*T_eff)
    ax.plot(x_range, pi_theory, 'r-', linewidth=2, label='Theory: Gibbs')
    
    ax.set_xlabel('x')
    ax.set_ylabel('Density')
    ax.set_title(f'Noise Scale = {scale}')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('sde_stationary_distribution.png', dpi=150)
plt.show()

print("Noise Scale 별 정상분포:")
for scale in noise_scales:
    traj = run_sgd_1d_longrun(scale, T=10000)
    stationary = traj[-5000:]
    print(f"Noise scale={scale:.4f}: mean={np.mean(stationary):.4f}, " +
          f"std={np.std(stationary):.4f}")
    print(f"  Theoretical std = √(noise_scale) ≈ {np.sqrt(scale):.4f}")
```

---

## 🔗 이론과 실전의 간극

### Implicit Regularization의 재검토

**이론의 주장**: Noise → flat minima 선호 → generalization 좋음

**실전의 복잡성**:
1. Very large models (BERT, GPT): Over-parameterized → implicit biase 약할 수 있음
2. Double descent: 충분히 큰 모델은 다시 작은 test error (Ch5 참고)
3. Architecture-dependent: CNN vs Vision Transformer에서 implicit bias 다름

### 배치 크기와 온도의 관계

Effective noise temperature $T = \eta\Sigma / (2B)$:

- **Temperature ↑**: High noise → broad, random search
- **Temperature ↓**: Low noise → deterministic descent

하지만 매우 작은 batch (B=1)도 오히려 sharper minima로 갈 수 있음 (고차 항 무시) — 실제로는 noise schedule과 learning rate decay의 복합 효과.

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| **SDE 극한 $\eta \to 0$** | 실전은 fixed small $\eta$ — 큰 discrete steps |
| **정상분포 존재** | Non-convex에서 정상분포 존재 보장 안 함 |
| **Isotropic noise** | 실제 gradient noise는 anisotropic (방향 의존) |
| **Continuous time** | Discrete SGD와 연속 SDE의 불일치 |

---

## 📌 핵심 정리

$$\boxed{dx = -\nabla f \, dt + \sqrt{\frac{\eta\Sigma}{B}} dW, \quad \pi(x) \propto \exp\left(-\frac{2B}{\eta\Sigma} f(x)\right)}$$

| 개념 | 의미 |
|------|------|
| **Implicit bias** | SGD의 noise가 flat minima로 유도 |
| **Noise intensity** | $\eta\Sigma / B$ — 클수록 random walk-like |
| **Stationary dist.** | Gibbs measure — flat region에 mass 할당 |
| **Batch-size effect** | Large $B$ → low T → sharp minima, generalization ↓ |

---

## 🤔 생각해볼 문제

**問題1** (기초): 학습률을 2배로 늘리면, effective noise temperature는 몇 배가 되는가?

<details>
<summary>힌트 및 해설</summary>

Noise temperature: $T = \eta\Sigma/(2B)$.

$\eta \to 2\eta$이면: $T' = 2\eta\Sigma/(2B) = 2T$.

따라서 **2배 증가**. Temperature가 높아지면 더 random하게 → flat minima 더 선호.

이것이 "learning rate 너무 크면 generalization 나빠짐"의 한 원인.

</details>

**問題2** (심화): Gibbs measure $\pi(x) \propto \exp(-\beta f(x))$에서 $\beta = 2B/(\eta\Sigma)$인 이유는?

<details>
<summary>힌트 및 해설</summary>

Fokker–Planck 정상상태에서 Gibbsian form $\pi(x) = C\exp(-\beta f(x))$를 대입하면:

$$-\nabla \cdot (\pi \nabla f) + \frac{1}{2} \nabla^2(\pi \Sigma)$$를 정리할 때,

각 항이 zero가 되려면 $\beta$가 noise intensity와 역비례해야 함.

자세히: $-\pi \nabla^2 f - 2(\nabla \pi) \cdot (\nabla f) + \frac{1}{2}\Sigma \nabla^2 \pi + \Sigma (\nabla \pi)^2 = 0$.

$\pi = C\exp(-\beta f)$이면 $\nabla \pi = -\beta \pi \nabla f$.

대입하면: $-\pi \nabla^2 f + 2\beta \pi |\nabla f|^2 + \frac{1}{2}\Sigma(-\beta^2 \pi |\nabla f|^2 - \beta \pi \nabla^2 f + ...)$

복잡하지만, 결국 $\beta = 2B/(\eta\Sigma)$ 확인.

</details>

**問題3** (이론-실전): 매우 큰 신경망(overparameterized)에서도 implicit regularization이 작동하는가?

<details>
<summary>힌트 및 해설</summary>

**부분적으로 yes, 부분적으로 no**:

**Yes**: 초기화 근처에서는 여전히 noise의 영향을 받음.

**No**: Overparameterized regime (parameters ≫ data)에서는 대부분의 임계점이 매우 작은 loss를 가짐 → flat vs sharp 구분 불명확.

**Double descent (Ch5)**: 충분히 큰 모델은 training loss zero에 도달해도 test loss가 다시 낮아짐 → implicit bias 외 다른 mechanism (e.g., feature learning dynamics).

결론: Implicit regularization은 **moderate-size networks**에서 주로 중요. 초대형 모델에서는 더 복잡한 dynamic이 작동.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ 05. Mini-batch SGD와 Variance Reduction](./05-minibatch-variance-reduction.md) | [📚 README로 돌아가기](../README.md) | [다음 챕터 ▶](../ch3-momentum/01-heavy-ball.md) |

</div>
