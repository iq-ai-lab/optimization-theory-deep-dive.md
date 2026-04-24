# 05. Mini-batch SGD와 Variance Reduction

## 🎯 핵심 질문

- Mini-batch SGD에서 배치 크기 $B$를 늘리면 수렴 속도가 어떻게 변하는가?
- Linear Scaling Rule는 무엇이고, 언제 성립하는가?
- Critical batch size $B^*$의 개념은?
- SVRG (Stochastic Variance Reduced Gradient)가 $O(1/T)$ rate를 달성하는 이유는?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

현대 딥러닝은 거대한 배치 크기(수천 에서 수백만)로 훈련된다. 배치가 클수록:

1. **병렬화 가능** — 데이터센터의 수백 GPU 활용
2. **Noise 감소** — Variance $\sigma^2 / B$는 배치 크기에 반비례
3. **정책 변경** — 배치가 크면 learning rate도 선형 증가 가능 (Goyal et al. 2017)

그러나 "아무렇게나 늘리면 안 되는" **critical batch size**가 존재. 이 한계를 수학적으로 이해해야 효율적인 스케일링이 가능하다.

---

## 📐 수학적 선행 조건

- [Ch2-01, 02: SGD 기초와 Convex Rate](./01-sgd-robbins-monro.md): Robbins–Monro, O(1/√T) rate
- [Probability Theory Deep Dive](https://github.com/iq-ai-lab/probability-theory-deep-dive): Concentration, variance control
- [Convex Optimization Deep Dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive): Smoothness, gradient bounds

---

## 📖 직观적 이해

### Mini-batch Variance

One-sample gradient: $g_i = \nabla f_i(x)$, 분산 $\text{Var}(g_i) = \sigma_1^2$.

Mini-batch (크기 $B$):
$$g_B = \frac{1}{B}\sum_{i=1}^B \nabla f_i(x)$$

**평균**: $\mathbb{E}[g_B] = \nabla f(x)$ (unbiased)

**분산**:
$$\text{Var}(g_B) = \text{Var}\left(\frac{1}{B}\sum g_i\right) = \frac{1}{B}\text{Var}(g_i) = \frac{\sigma_1^2}{B}$$

배치를 2배로 늘리면 noise는 $\sqrt{2}$배 감소.

### Convex SGD의 Rate 재계산

Convex non-batched: $\mathbb{E}[f(\bar x_T) - f^*] = O(\sigma_1 D G / \sqrt{T})$

Mini-batch로 variance 줄이면: $\mathbb{E}[f(\bar x_T) - f^*] = O(\sigma_1 D G / (\sqrt{B} \sqrt{T}))$

따라서 **같은 정확도**를 원하면:
- 배치 없이: $T$ iterations 필요
- 배치 $B$로: $T/B$ iterations 필요 (하지만 각 iteration이 $B$배 계산)

→ 총 연산: **변화 없음** (communication overhead 무시 시)

하지만 **wall-clock time**에서는 병렬화로 $T/B$ 배 단축 가능!

### Linear Scaling Rule

위 분석에서, learning rate를 그대로 두면:
$$\eta_B \cdot \mathbb{E}[\|g_B\|] = \eta_1 \cdot \mathbb{E}[\|g_1\| / \sqrt{B}]$$

따라서 noise scale 동일하려면:
$$\eta_B = \sqrt{B} \cdot \eta_1$$

**근사적으로** (noise variance만 본다면):
$$\eta_B \approx B \cdot \eta_1 \quad \text{(Linear Scaling Rule)}$$

현실에서는 $\eta_B = B \cdot \eta_1$에서 약간의 warmup/decay가 필요 (Ch6 참고).

### Critical Batch Size

너무 큰 배치는 **generalization 저하**. 직관:

**Noise scale** $\sigma_B \approx \sigma_1 / \sqrt{B}$

**Implicit regularization** = **Noise-induced generalization**

배치가 너무 크면 noise가 너무 작아서 → overfitting 위험.

**Critical batch size**: $B^* \approx \frac{\text{tr}(\text{Cov}(\nabla f))}{\|\nabla f\|^2}$

직관: Gradient magnitude 대비 variance가 클수록 $B^*$ 작음.

---

## ✏️ 엄밀한 정의·정리

### 정의 5.1 — Mini-batch Gradient

Data 집합 $S = \{i_1, \ldots, i_B\}$ (크기 $B$)에 대해:

$$g_B(x) = \frac{1}{B}\sum_{b \in S} \nabla f_{i_b}(x)$$

### 정의 5.2 — Variance

Single-sample variance:
$$\sigma_1^2 := \mathbb{E}_i[\|\nabla f_i(x) - \nabla f(x)\|^2]$$

Mini-batch variance:
$$\sigma_B^2 := \mathbb{E}_S[\|g_B(x) - \nabla f(x)\|^2] = \sigma_1^2 / B$$

### 정리 5.3 — Mini-batch SGD (Convex Case)

$f$ convex, $L$-smooth, learning rate $\eta = D/(G_B \sqrt{T})$ where $G_B = \|\nabla f\|$:

$$\mathbb{E}[f(\bar x_T) - f^*] = O\left(\frac{DG_B}{\sqrt{T}} + \frac{D\sigma_B}{\sqrt{T}}\right) = O\left(\frac{D}{\sqrt{T}}\left(G_B + \frac{\sigma_1}{\sqrt{B}}\right)\right)$$

### 정리 5.4 — Linear Scaling Rule (Goyal et al. 2017)

Distributed training에서, 배치 크기를 $k$배로 늘릴 때, learning rate를 $\sqrt{k}$배 증가시키면 **동일 epoch 후 정확도 유지**:

$$\eta_{\text{new}} = \sqrt{k} \cdot \eta_{\text{old}}$$

**더 강한 형태** (때로 성립): $\eta_{\text{new}} = k \cdot \eta_{\text{old}}$ (with warmup).

### 정리 5.5 — Critical Batch Size (Smith & Le 2018)

최대 학습률 $\eta_{\max}(B)$는 배치 크기의 함수:

$$\eta_{\max}(B) \approx \eta_{\max}(1) \cdot \sqrt{B}$$

그 이상으로 늘리면 정확도 저하 (generalization gap 증가).

**Critical batch**: $B^* \approx \frac{\text{Trace}(\Sigma)}{\|\nabla f(x_0)\|^2}$

여기서 $\Sigma = \mathbb{E}[(\nabla f_i - \nabla f)(\nabla f_i - \nabla f)^T]$.

### 정리 5.6 — SVRG (Johnson–Zhang 2013)

**Control variate** $v_t$를 유지:

$$g_t^{\text{SVRG}} = \nabla f_{i_t}(x_t) - \nabla f_{i_t}(\tilde x) + \nabla f(\tilde x)$$

여기서 $\tilde x$는 주기적으로 갱신된 "anchor" point. Variance:

$$\mathbb{E}[\|g_t^{\text{SVRG}} - \nabla f(x_t)\|^2] = O(\sigma^2 \cdot \|x_t - \tilde x\|^2)$$

**Step 수**:

$$T = O\left((n + \sqrt{n}/\epsilon)\log(1/\epsilon)\right) \quad \text{(sample complexity)}$$

---

## 🔬 수학적 유도 / 증명

### Lemma 5.7 — Mini-batch Descent

Averaging unbiased gradient:

$$\mathbb{E}_{S}[\nabla_{x} f(x)|_{S} | \mathcal{F}] = \nabla f(x)$$

따라서 one-sample SGD의 모든 descent lemma가 적용. 다만 variance scale $1/B$.

### Lemma 5.8 — Variance Reduction by Averaging

$$\mathbb{E}_S\left[\left\|\frac{1}{B}\sum_{b \in S} (\nabla f_b - \nabla f)\right\|^2\right] = \frac{1}{B}\mathbb{E}[\|\nabla f_i - \nabla f\|^2] = \frac{\sigma_1^2}{B}$$

**증명**: Independence. 독립적인 sample들이므로 분산은 $1/B$로 스케일.

### Lemma 5.9 — Learning Rate Scaling

Convex SGD에서 noise가 convergence를 주도 (Ch2-02):

$$\mathbb{E}[f(x_T) - f^*] \propto \eta \cdot \sigma^2 \sim \eta \cdot \sigma_1^2 / B$$

조정 $\eta \propto \sqrt{B}$로 **noise-driven error 불변**:

$$\eta \sqrt{B} \cdot \sigma_1^2 / B = \eta \sqrt{B} \sigma_1^2 / B = \text{const}$$

### 정리 5.6 (SVRG) 증명 스케치

**내부 루프** (fixed $\tilde x$):

$$g_t^{\text{SVRG}} = \nabla f_{i_t}(x_t) - (\nabla f_{i_t}(\tilde x) - \nabla f(\tilde x))$$

$\tilde x$와 $x_t$가 가까우면, control variate term이 variance 대부분 상쇄.

**Variance bound**:

$$\mathbb{E}[\|g_t^{\text{SVRG}}\|^2] \leq c \cdot L^2 \cdot \|x_t - \tilde x\|^2 + L^2\sigma^2$$

SGD로 $\|x_t - \tilde x\|^2 = O(\sigma^2)$에 도달하면, 첫 항이 **제거됨** (단순 constant).

따라서 SVRG는 **variance-free이 아니라 variance-diminishing** — iterate가 가까워질수록 noise factor는 선형 감소.

총 sample complexity:

- **Outer loop** (anchor 갱신): $O(\sqrt{n})$ steps
- **Inner loop** (SVRG steps per anchor): $O(1/\epsilon)$ steps
- **Total**: $O((n + \sqrt{n}/\epsilon) \log(1/\epsilon))$

반면 일반 SGD는 $O(\sigma^2/\epsilon^2)$ sample 필요 (convex). SVRG의 이득은 $\sigma^2/\epsilon$ dependency 제거. $\square$

---

## 💻 실험 재현

### 실험 1 — Mini-batch Size Effect

```python
import numpy as np
import matplotlib.pyplot as plt

# Quadratic: f(x) = 0.5 * x^T A x - b^T x
np.random.seed(42)
d = 50
n_data = 1000
A = np.random.randn(n_data, d)
A = A.T @ A / n_data
b = np.random.randn(d)
A_full = A + 0.1 * np.eye(d)  # Add regularization

def grad_f_batch(x, indices):
    batch_A = np.mean([A_full for _ in indices], axis=0)
    return batch_A @ x - b

def f_batch(x, indices):
    return 0.5 * x @ (batch_A := np.mean([A_full for _ in indices], axis=0)) @ x - b @ x

x_star = np.linalg.solve(A_full, b)

# SGD with different batch sizes
def run_sgd_batches(batch_size, T=1000, sigma_scale=0.1):
    x = np.random.randn(d)
    errors = []
    
    for t in range(T):
        idx = np.random.choice(n_data, size=batch_size, replace=True)
        grad = grad_f_batch(x, idx) + sigma_scale * np.random.randn(d)
        eta = 1.0 / (np.sqrt(t + 1))
        x = x - eta * grad
        errors.append(np.linalg.norm(x - x_star)**2)
    
    return np.array(errors)

batch_sizes = [1, 10, 50, 100, 500]
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

results = {}
for B in batch_sizes:
    errors = run_sgd_batches(B, T=1000)
    results[B] = errors
    axes[0].semilogy(errors, alpha=0.7, label=f'B={B}')

axes[0].set_ylabel(r'$\|x_t - x^*\|^2$')
axes[0].set_xlabel('Iteration')
axes[0].set_title('Effect of Batch Size on Convergence')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Variance vs Batch Size
T_vals = [100, 500, 1000]
final_errors = {B: [] for B in batch_sizes}

for T in T_vals:
    for B in batch_sizes:
        errors = run_sgd_batches(B, T=T)
        final_errors[B].append(errors[-1])

for B in batch_sizes:
    axes[1].loglog(T_vals, final_errors[B], 'o-', label=f'B={B}', markersize=8)

# Theoretical O(1/√T) / √B
T_theory = np.array(T_vals)
for B in [1, 100]:
    theory = 1.0 / (np.sqrt(T_theory) * np.sqrt(B)) if B > 1 else 1.0 / np.sqrt(T_theory)
    axes[1].loglog(T_theory, theory, 'k--', alpha=0.3)

axes[1].set_xlabel('Iteration $T$')
axes[1].set_ylabel('Final Error')
axes[1].set_title('Error vs Batch Size (log-log)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('minibatch_effect.png', dpi=150)
plt.show()

print("Mini-batch SGD 수렴 확인:")
for B in batch_sizes:
    final_err = results[B][-1]
    print(f"B={B:3d}: final error = {final_err:.6e}")
```

### 실험 2 — Linear Scaling Rule

```python
# Learning rate scaling with batch size
batch_sizes = [1, 2, 5, 10, 20, 50]
T = 1000

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# 방법 1: Fixed Learning Rate
print("Fixed Learning Rate (η = 0.01):")
for B in batch_sizes:
    errors = run_sgd_batches(B, T=T)
    axes[0].semilogy(errors, alpha=0.7, label=f'B={B}', marker='o', markersize=2)

axes[0].set_ylabel('Error')
axes[0].set_xlabel('Iteration')
axes[0].set_title('Fixed LR Across Batch Sizes')
axes[0].legend()

# 방법 2: Scaled Learning Rate (Linear Scaling Rule)
print("\nLinear Scaling Rule (η = √B * η₀):")

def run_sgd_with_scaled_lr(batch_size, eta_base=0.01, T=1000):
    x = np.random.randn(d)
    eta = eta_base * np.sqrt(batch_size)  # Linear Scaling
    errors = []
    
    for t in range(T):
        idx = np.random.choice(n_data, size=batch_size, replace=True)
        grad = grad_f_batch(x, idx) + 0.1 * np.random.randn(d)
        x = x - (eta / np.sqrt(t + 1)) * grad
        errors.append(np.linalg.norm(x - x_star)**2)
    
    return np.array(errors)

for B in batch_sizes:
    errors = run_sgd_with_scaled_lr(B, T=T)
    axes[1].semilogy(errors, alpha=0.7, label=f'B={B}', marker='o', markersize=2)

axes[1].set_ylabel('Error')
axes[1].set_xlabel('Iteration')
axes[1].set_title('Linear Scaling (η ∝ √B)')
axes[1].legend()

plt.tight_layout()
plt.savefig('linear_scaling_rule.png', dpi=150)
plt.show()
```

---

## 🔗 이론과 실전의 간극

### Gradual Warmup의 필요성

순수 Linear Scaling Rule ($\eta = B \cdot \eta_0$)는 **첫 배치에서 발산** 가능 — gradient variance가 정확히 줄어들기 전.

**실전**: Learning rate를 처음에 천천히 증가 (warmup phase):

$$\eta_t = \eta_{\text{base}} \cdot \min(t / t_{\text{warmup}}, 1) \cdot \sqrt{B}$$

이는 gradient scale에 네트워크가 적응하는 시간 제공.

### Generalization 문제

배치가 크면 **noise 감소** → **implicit regularization 감소**

따라서:
- Train loss는 빨리 떨어짐
- Test loss는 나빠질 수 있음

**Critical batch size $B^*$** 이상으로 늘리면 generalization gap 증가. 이는 noise-driven implicit regularization의 중요성을 입증.

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| **IID sampling** | 실전에서 data shuffling 불완전, correlated sampling 가능 |
| **Linear Scaling Rule 정확도** | 신경망의 loss landscape가 복잡하면 rule 정확도 떨어짐 |
| **Variance scaling $1/B$** | 배치가 매우 크면 (B = 전체 데이터) 다른 regime 진입 |
| **SVRG 오버헤드** | Anchor point 갱신 비용, 추가 gradient 계산으로 상수 인자 커짐 |

---

## 📌 핵심 정리

$$\boxed{\sigma_B^2 = \sigma_1^2 / B, \quad \mathbb{E}[f(\bar x_T) - f^*] = O\left(\frac{\sigma_1}{\sqrt{BT}}\right), \quad \eta \propto \sqrt{B} \text{ (Linear Scaling)}}$$

| 개념 | 수식 |
|------|------|
| **Mini-batch variance** | $\sigma_B^2 = \sigma_1^2 / B$ |
| **Rate (배치 포함)** | $O(1/(\sqrt{B}\sqrt{T}))$ → 배치로 speedup |
| **Linear Scaling Rule** | $\eta_{\text{new}} = \sqrt{k} \eta_{\text{old}}$ (배치 $k$배 증가) |
| **SVRG** | Variance 감소 + $O(1/T)$ sample complexity |

---

## 🤔 생각해볼 문제

**问题1** (기초): 배치 크기를 4배로 늘리면, 수렴 속도가 몇 배 개선되는가?

<details>
<summary>힌트 및 해설</summary>

Variance: $\sigma_{4B}^2 = \sigma_B^2 / 4$ → noise $\sqrt{4} = 2$배 감소.

Rate: $O(1/(\sqrt{B}\sqrt{T}))$에서 $O(1/(\sqrt{4B}\sqrt{T})) = O(1/(2\sqrt{B}\sqrt{T}))$ → **2배 개선**.

각 iteration의 연산은 4배 증가하므로, total flops는 거의 변화 없음. 하지만 병렬화로 wall-clock time은 $4/2 = 2$배 단축.

</details>

**问题2** (심화): Critical batch size $B^*$를 초과하면 generalization이 악화되는 이유를 설명하라.

<details>
<summary>힌트 및 해설</summary>

**Noise의 정규화 역할**: SGD의 noise는 암시적 정규화 (Ch2-06 참고). 배치가 크면 noise $\sim 1/\sqrt{B}$ → 정규화 약해짐 → overfitting.

**수학적**: Implicit bias가 "flat minima"를 선택하는데, 이는 noise scale에 의존. Large $B$ → flat preference 약해짐 → sharp minima로 이동.

**Critical $B^*$**: Loss landscape의 구조와 gradient scale에 의존. 초과 시 test acc 저하.

</details>

**问题3** (이론-실전): SVRG는 왜 실전 신경망에서 잘 안 쓰이는가?

<details>
<summary>힌트 및 해설</summary>

1. **구현 복잡도**: Anchor point 갱신, 두 gradient 계산 필요 → code complexity 높음.
2. **메모리**: Anchor point 저장, 추가 buffer 필요.
3. **상수 인수**: $O(1/T)$ rate는 좋지만 앞의 상수가 크면 실전에서 표준 SGD에 밀림.
4. **Non-convex**: SVRG 이론이 convex 중심 — 신경망에서의 효과 불명확.

최근 momentum + variance reduction의 혼합 방법들(SAG, SAGA, Finito)이 나옴. 하지만 여전히 표준 SGD + warmup이 더 간단하고 실제로 잘 작동.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ 04. Non-convex SGD와 Saddle Points](./04-nonconvex-sgd-saddle.md) | [📚 README로 돌아가기](../README.md) | [06. SGD의 Implicit Regularization ▶](./06-sgd-implicit-regularization.md) |

</div>
