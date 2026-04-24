# 01. AdaGrad (Duchi–Hazan–Singer 2011)

## 🎯 핵심 질문

- 희소 gradient에서 빈번한 좌표의 학습률을 어떻게 자동으로 감소시킬 수 있는가?
- Online convex optimization에서 coordinate별 regret bound를 어떻게 유도하는가?
- AdaGrad가 $\sqrt{G_T}$ 항을 갖는 이유는 무엇인가?
- 조밀 gradient에서 왜 learning rate decay가 과도한가?

---

## 🔍 왜 이 개념이 중요한가

AdaGrad는 **gradient magnitude별로 learning rate를 자동 조정**하는 첫 번째 adaptive method다. Sparse update 문제(NLP의 빈도 낮은 단어)에서 특히 유용하며, 이후 모든 adaptive optimizer (RMSProp, Adam, AdamW)의 아버지. Online convex regret 분석으로 이론적 보증을 제공하는 것도 특징.

---

## 📐 수학적 선행 조건

- [Convex Optimization Deep Dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive): Online convex optimization, regret
- [Probability Theory Deep Dive](https://github.com/iq-ai-lab/probability-theory-deep-dive): Cauchy–Schwarz, concentration bounds
- Ch2-02: Convex SGD $O(1/\sqrt{T})$ 수렴
- 행렬 놈: $\|\cdot\|_2$ (spectral), $\|\cdot\|_F$ (Frobenius)

---

## 📖 직관적 이해

### Learning Rate를 언제 감소시킬 것인가?

고정 learning rate $\eta$의 문제:
- Sparse gradient: 자주 업데이트되는 좌표는 큰 step이 축적돼 진동
- Dense gradient: 모든 좌표가 자주 움직이면 일괄 감소가 필요

AdaGrad의 아이디어: **각 coordinate를 본 gradient magnitude로 정규화**.

$$x_{t+1} = x_t - \eta \frac{g_t}{\sqrt{G_t + \epsilon}}$$

여기서 $G_t = \sum_{s=1}^t g_s \odot g_s$ (element-wise square).

- $g_i$가 크면 $G_{t,ii}$ 빠르게 증가 → $\eta / \sqrt{G_{t,ii}}$ 감소
- $g_i$가 작으면 $G_{t,ii}$ 천천히 증가 → 학습률 유지

### Sparse 문제에서의 효과

NLP 예시: Word embedding 훈련
- 공통 단어 (the, is): gradient 자주 → 큰 $G_{ii}$ → 작은 step
- 드문 단어 (rare_word): gradient 드물게 → 작은 $G_{ii}$ → 큰 step (상대적)

결과: **같은 횟수의 업데이트로도 드문 단어가 더 빨리 수렴**.

---

## ✏️ 엄밀한 정의·정리

### 정의 1.1 — AdaGrad Algorithm

**Input**: 초기점 $x_1 \in \mathbb{R}^d$, learning rate $\eta > 0$, $\epsilon > 0$ (수치안정성).

**For** $t = 1, 2, \ldots, T$:
1. Gradient $g_t = \nabla f_t(x_t)$ 계산
2. Accumulate: $G_t := G_{t-1} + g_t \odot g_t$ (초기 $G_0 = 0$)
3. Update: $x_{t+1} := x_t - \eta \cdot g_t / \sqrt{G_t + \epsilon}$

여기서 $/$ 는 element-wise division.

### 정리 1.2 — Online Convex Regret Bound (Duchi et al. 2011)

Convex $f_t$들과 $\|g_t\|_\infty \leq G$ (bounded gradient)에 대해:

$$R_T := \sum_{t=1}^T (f_t(x_t) - f_t(x^*)) \leq \frac{D_\infty}{2\eta} \sum_{i=1}^d \sqrt{G_{T,ii}} + \eta \sum_{i=1}^d \sqrt{G_{T,ii}}$$

여기서 $D_\infty := \sup_{x, x'} \|x - x'\|_\infty$ (domain diameter).

**증명 아이디어**: Online gradient descent의 표준 분석에서, regret 항이 $\|g_t\|_2^2$ 대신 **coordinate-wise** $|g_{t,i}|^2$로 누적돼 더 미세한 경계 제공.

---

## 🔬 증명 스케치

### Regret 분해

각 round $t$에서:
$$f_t(x_t) - f_t(x^*) \leq g_t^\top (x_t - x^*) \quad \text{(convexity)}$$

$x_{t+1} = x_t - \eta g_t \odot (G_t)^{-1/2}$ 이므로:

$$\|x_{t+1} - x^*\|^2 = \|x_t - x^*\|^2 - 2\eta g_t^\top (G_t)^{-1/2} (x_t - x^*) + \eta^2 \|g_t \odot (G_t)^{-1/2}\|^2$$

합산하면 망원급수(telescoping) 형태로 정리 가능. 핵심은:

$$\sum_t 2\eta g_t^\top (G_t)^{-1/2} (x_t - x^*) \geq \eta \sum_i \sqrt{G_{T,ii}} - O(\eta D_\infty \sum_i \sqrt{G_{T,ii}})$$

학습률 최적화 ($\eta = D_\infty / \sqrt{\sum G_{T,ii}}$)로 정리 1.2 완성. $\square$

---

## 💻 실험 재현

### 실험 1 — Sparse Gradient에서의 성능

```python
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# Sparse quadratic: min_{x ∈ ℝ^d} 1/2 ||Ax - b||^2
d = 100
n_samples = 500
A = np.random.randn(n_samples, d)
b = np.random.randn(n_samples)

# 하지만 gradient만 sparse: 매번 10개 좌표만 업데이트
def get_sparse_grad(x, sparsity=10):
    grad_full = A.T @ (A @ x - b)
    mask = np.random.choice(d, sparsity, replace=False)
    grad_sparse = np.zeros(d)
    grad_sparse[mask] = grad_full[mask]
    return grad_sparse

# AdaGrad
x_adagrad = np.zeros(d)
G = np.zeros(d)
eta = 0.1
eps = 1e-8
loss_adagrad = []

for t in range(200):
    grad = get_sparse_grad(x_adagrad)
    G += grad ** 2
    x_adagrad -= eta * grad / (np.sqrt(G) + eps)
    loss = 0.5 * np.linalg.norm(A @ x_adagrad - b) ** 2
    loss_adagrad.append(loss)

# Vanilla SGD (고정 learning rate)
x_sgd = np.zeros(d)
loss_sgd = []
for t in range(200):
    grad = get_sparse_grad(x_sgd)
    x_sgd -= 0.01 * grad
    loss = 0.5 * np.linalg.norm(A @ x_sgd - b) ** 2
    loss_sgd.append(loss)

plt.figure(figsize=(10, 6))
plt.semilogy(loss_adagrad, label='AdaGrad', linewidth=2)
plt.semilogy(loss_sgd, label='Vanilla SGD', linewidth=2)
plt.xlabel('Iteration')
plt.ylabel('Loss (log scale)')
plt.legend()
plt.title('AdaGrad vs SGD on Sparse Gradient Problem')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('adagrad_sparse.png', dpi=150)
plt.show()
```

**예상 결과**: AdaGrad가 SGD보다 빠르게 수렴, sparse coordinate의 learning rate 자동 적응.

### 실험 2 — Coordinate별 누적 gradient 측정

```python
# G_t 항의 성장 분석
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# (a) G_t의 diagonal 성분 분포
G_final = np.sqrt(G + eps)
axes[0].hist(G_final, bins=30, edgecolor='black', alpha=0.7)
axes[0].set_xlabel('√(G_T,ii)')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Distribution of sqrt(G_T) Diagonal')
axes[0].set_yscale('log')

# (b) 누적 regret 추정
regret_adagrad = []
x_test = np.zeros(d)
for t in range(200):
    grad = get_sparse_grad(x_test)
    G += grad ** 2
    x_test -= eta * grad / (np.sqrt(G) + eps)
    loss_t = 0.5 * np.linalg.norm(A @ x_test - b) ** 2
    regret_adagrad.append(loss_t)

axes[1].semilogy(np.cumsum(regret_adagrad), label='Cumulative Regret', linewidth=2)
axes[1].set_xlabel('Time t')
axes[1].set_ylabel('Regret (log scale)')
axes[1].set_title('Online Regret Growth: O(√T)')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('adagrad_analysis.png', dpi=150)
plt.show()
```

---

## 🔗 이론과 실전의 간극

### Regret bound의 형태

정리 1.2: $R_T \leq O(\sqrt{d} \cdot \sqrt{G_{\max}} \cdot D_\infty)$

- **Good news**: Sparse feature에서 $G_{\max}$ 작음 → 빠른 수렴
- **Bad news**: Dense gradient에서 모든 $\sqrt{G_{T,ii}}$가 $\sqrt{T}$ 스케일 → $R_T = O(\sqrt{dT})$, vanilla SGD와 같음

**실전**: Text embedding은 sparse해서 AdaGrad 탁월. Image CNN은 dense gradients → learning rate decay 필요.

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Convex $f_t$ | Non-convex loss에서는 regret 분석 불가 |
| Bounded gradient $\|g_t\|_\infty \leq G$ | 실전에서는 rare outlier gradient가 문제 |
| Online setting | Batch 반복(epoch 여러 번)에서 $G$가 지나치게 커짐 |
| $\epsilon$ 고정 | 적응적 $\epsilon$ 없으면 late stage에 step 너무 작음 |

**주의**: AdaGrad는 **convergence하지 않는다** in strongly convex case — learning rate가 단조감소하면서 충분히 빠르지 않음. 이후 RMSProp/Adam이 이를 해결.

---

## 📌 핵심 정리

$$\boxed{G_t = \sum g_s \odot g_s, \quad x_{t+1} = x_t - \eta g_t / \sqrt{G_t + \epsilon}, \quad R_T = O\left(\sqrt{\sum_i G_{T,ii}}\right)}$$

| 개념 | 의미 |
|------|------|
| **Adaptive LR** | Coordinate별로 gradient 누적 크기에 따라 step 조정 |
| **Regret** | Online convex optimization에서 최적해 대비 손실 누적 |
| **Sparse 강점** | Dense gradient에서 모든 좌표가 자주 업데이트 → 모두 decay |
| **Dense 약점** | Dense gradient 환경에서 learning rate decay 과도 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): AdaGrad에서 $\epsilon$ 값이 매우 작으면 어떤 문제가 발생하는가? 수치 안정성 관점에서 설명하라.

<details>
<summary>힌트 및 해설</summary>

$\epsilon$가 작으면 초기에 $\sqrt{G_t + \epsilon} \approx \sqrt{g_t \odot g_t}$로 거의 단위 step 같아진다. 하지만 $G_t$가 천천히 누적되는 좌표 $i$에서는 denominator $\sqrt{G_{t,ii} + \epsilon} \approx \sqrt{\epsilon}$로 정체 → 발산 위험. 

반대로 $\epsilon$가 크면 처음부터 step이 작아져 수렴 느림. 보통 $\epsilon = 10^{-8}$ 정도.

</details>

**문제 2** (심화): AdaGrad의 online regret bound $R_T = O(\sqrt{\sum_i G_{T,ii}})$가 sparse case에서 $O(\sqrt{T})$가 되는 조건은 무엇인가?

<details>
<summary>힌트 및 해설</summary>

매 round에서 정확히 $k$개 좌표만 업데이트되면 $G_{T,ii} = O(T/d)$ (sparse)이고 $\sqrt{\sum G} = \sqrt{d \cdot T/d} = O(\sqrt{T})$. 

하지만 모든 좌표가 매번 업데이트되면 $G_{T,ii} = O(T)$이고 $\sqrt{\sum G} = \sqrt{d \cdot T} = O(\sqrt{dT})$ — vanilla SGD 같음.

**핵심**: Sparsity가 실제 gradient sparsity 아니라 **업데이트 sparsity**에 의존한다는 점.

</details>

**문제 3** (이론-실전): 왜 AdaGrad는 수렴하지만 convergence rate가 vanilla SGD와 다른가? 다중 epoch 훈련에서 문제가 발생하는 이유를 설명하라.

<details>
<summary>힌트 및 해설</summary>

AdaGrad는 $G_t = \sum_{s=1}^t g_s \odot g_s$를 계속 누적한다. Strongly convex case에서도 $R_T = O(\log T)$가 아니라 $R_T = O(\sqrt{T})$ — 이는 learning rate decay가 $O(1/\sqrt{T})$ 수준이기 때문.

다중 epoch: 같은 데이터를 여러 번 보면 $G$가 무한정 커져 learning rate → 0 → 수렴 불가.

이것이 RMSProp ($v_t = \beta v_{t-1} + (1-\beta) g_t^2$)으로 가는 이유 — exponential moving average로 $v_t$를 제한.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ ../ch3-momentum/05-stochastic-momentum.md](../ch3-momentum/05-stochastic-momentum.md) | [📚 README로 돌아가기](../README.md) | [02. RMSProp과 이동평균 ▶](./02-rmsprop.md) |

</div>
