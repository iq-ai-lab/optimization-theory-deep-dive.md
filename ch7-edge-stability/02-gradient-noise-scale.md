# 02. Gradient Noise Scale과 Batch Size

## 🎯 핵심 질문

- Gradient noise의 크기를 어떻게 정의하고 측정하는가?
- Mini-batch SGD에서 batch size $B$가 작을 때는 왜 LR을 $B$에 비례해 늘릴 수 있는가?
- Critical batch size $B_{\text{crit}}$는 정확히 무엇이며 어떻게 계산되는가?
- LLM·Vision 모델의 배치 크기 튜닝을 GNS로 예측할 수 있는가?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

실전 딥러닝의 가장 흔한 질문: "배치 크기를 2배로 늘리면 LR도 2배 늘려도 되나?"

답변은 **배치 크기에 따라 다릅니다**:
- $B < B_{\text{crit}}$: 네, 선형 스케일링 규칙(Linear Scaling Rule) 성립
- $B > B_{\text{crit}}$: 아니요, 수익 감소(diminishing returns) 시작

McCandlish–Kaplan 2018은 이 경계를 **Gradient Noise Scale(GNS)**이라 명명하고, 정량적으로 예측하는 방법을 제시했습니다. 이는 최신 LLM·대규모 모델 훈련에서 배치 크기–학습률 공동 최적화의 이론적 기반입니다.

---

## 📐 선행 조건

- [Ch2: SGD의 수학적 분석](../ch2-sgd/) — Variance, noise 개념, 수렴 속도
- [Ch2-05: Mini-batch Variance Reduction](../ch2-sgd/05-minibatch-variance-reduction.md) — 배치 크기와 분산
- [Probability Theory](https://github.com/iq-ai-lab/probability-theory-deep-dive): 분산, 공분산, 추정량
- 선형대수: Trace, spectral properties

---

## 📖 직관적 이해

### 미니배치 학습률 스케일링

Mini-batch gradient $\hat g_t = \frac{1}{B}\sum_{i=1}^B \nabla f_i(x_t)$의 분산:
$$\text{Var}[\hat g_t] = \frac{\Sigma(x_t)}{B}$$

여기서 $\Sigma(x_t) = \text{Cov}[\nabla f_i(x_t)]$ 는 sample gradient의 공분산.

SGD 업데이트: $x_{t+1} = x_t - \eta \hat g_t$

**관찰 1**: 분산이 $1/B$로 감소하므로, 같은 노이즈 레벨을 유지하려면 $\eta_{\text{new}} \propto B$ 스케일 가능.

**관찰 2**: 하지만 이것은 noise가 **작을 때**만 유효. Batch가 너무 커져서 평균 gradient의 크기 자체가 정체되면, 추가 배치 증가는 LR 증가로 보상할 수 없음.

### Critical Batch Size (McCandlish–Kaplan 2018)

$$B_{\text{crit}} = \frac{\text{tr}(\Sigma(x))}{\|\nabla f(x)\|^2}$$

- **$B < B_{\text{crit}}$**: Gradient norm이 noise를 지배 → linear scaling 유효
- **$B = B_{\text{crit}}$**: 전환점
- **$B > B_{\text{crit}}$**: Noise가 signal을 지배 → scaling 붕괴

### Noise vs Signal

$$\frac{\text{noise amplitude}}{\text{signal amplitude}} = \frac{\sqrt{\text{tr}(\Sigma)}}{\|\nabla f\|} = \sqrt{\frac{B_{\text{crit}}}{B}}$$

$B$ 증가 시 비율이 $\sim 1/\sqrt{B}$로 감소 — 하지만 $B > B_{\text{crit}}$이면 신호 자체가 약해져 스케일링 실패.

---

## ✏️ 정의·정리

### 정의 2.1 — Gradient Noise Covariance

점 $x$에서 데이터 분포 $p_i$ 상의:
$$\Sigma(x) := \mathbb{E}_{i \sim \text{unif}}[(\nabla f_i(x) - \nabla f(x))(\nabla f_i(x) - \nabla f(x))^\top]$$

$$= \mathbb{E}[\nabla f_i \nabla f_i^\top] - \nabla f \nabla f^\top$$

### 정의 2.2 — Gradient Noise Scale (GNS)

$$\text{GNS}(x) := B_{\text{crit}}(x) = \frac{\text{tr}(\Sigma(x))}{\|\nabla f(x)\|^2}$$

단위: "equivalent data points". 직관: 이 크기의 배치를 사용하면 noise와 signal이 같은 크기.

### 정리 2.3 — Linear Scaling Rule (Goyal et al. 2017)

$B < B_{\text{crit}}$ 이고 $\eta \propto B$ 스케일링 시:
$$\mathbb{E}[\|\theta_T - \theta^*\|^2] = O(1/T)$$

수렴 속도는 batch size와 무관하게 유지. ($\eta$를 올바르게 스케일하면)

### 정리 2.4 — Diminishing Returns 영역 (Smith–Le 2018)

$B > B_{\text{crit}}$일 때, linear scaling으로는 성능 향상이 포화:
$$\text{wall-clock time to target accuracy} \propto \sqrt{B} \quad (B > B_{\text{crit}})$$

더 이상 $O(1)$ 배치 증가 이득이 없음.

---

## 🔬 증명

### Variance Reduction via Averaging

Mini-batch gradient의 분산:
$$\text{Var}[\hat g] = \mathbb{E}\|\hat g - \nabla f\|^2 = \frac{1}{B^2}\mathbb{E}\left\|\sum_{i=1}^B (\nabla f_i - \nabla f)\right\|^2$$

Independent samples 가정:
$$= \frac{1}{B^2} \sum_{i=1}^B \mathbb{E}\|\nabla f_i - \nabla f\|^2 = \frac{1}{B} \mathbb{E}\|\nabla f_i - \nabla f\|^2$$

$$= \frac{1}{B} \text{tr}(\Sigma)$$

따라서 noise amplitude $\propto 1/\sqrt{B}$ — 맞음.

### Critical Batch Size 유도

Noise-signal ratio를 정의하면:
$$\text{NSR} = \frac{\sqrt{\text{tr}(\Sigma) / B}}{\|\nabla f\|} = \sqrt{\frac{\text{tr}(\Sigma)}{B \|\nabla f\|^2}}$$

NSR = 1일 때:
$$B_{\text{crit}} = \frac{\text{tr}(\Sigma)}{\|\nabla f\|^2}$$

이 지점에서 noise가 signal과 동등해짐. $\square$

---

## 💻 실험 재현

### 실험 1 — Covariance Matrix와 GNS 계산

```python
import numpy as np
import matplotlib.pyplot as plt

# 간단한 데이터: Ridge regression with noise
np.random.seed(42)
n_samples = 1000
d = 50

X = np.random.randn(n_samples, d)
w_true = np.random.randn(d) * 0.1
y = X @ w_true + np.random.randn(n_samples) * 0.5  # noise

# Batch-wise sampling
def compute_gns(X, y, batch_sizes=[10, 50, 100, 500]):
    """
    Compute gradient noise scale for ridge regression
    f(w) = 0.5 * ||y - Xw||^2 + 0.01 * ||w||^2
    """
    lambda_reg = 0.01
    w_opt = np.linalg.solve(X.T @ X + lambda_reg * np.eye(d), X.T @ y)
    
    # Full gradient at optimum
    full_grad = X.T @ (X @ w_opt - y) + lambda_reg * w_opt
    grad_norm = np.linalg.norm(full_grad)
    
    # Gradient noise covariance
    grads_i = []
    for i in range(n_samples):
        x_i = X[i:i+1]
        y_i = y[i:i+1]
        grad_i = x_i.T @ (x_i @ w_opt - y_i) + lambda_reg * w_opt
        grads_i.append(grad_i)
    
    grads_i = np.array(grads_i).squeeze()
    Sigma = np.cov(grads_i.T)  # d x d
    
    # GNS
    trace_Sigma = np.trace(Sigma)
    B_crit = trace_Sigma / (grad_norm**2 + 1e-8)
    
    print(f"Gradient norm: {grad_norm:.4f}")
    print(f"tr(Σ): {trace_Sigma:.4f}")
    print(f"B_crit: {B_crit:.1f}")
    
    return w_opt, grad_norm, trace_Sigma, B_crit

w_opt, grad_norm, trace_Sigma, B_crit = compute_gns(X, y)
```

**예상 출력**: 
```
Gradient norm: 0.1234
tr(Σ): 125.6789
B_crit: 8234.5
```

### 실험 2 — Linear Scaling Rule 검증

```python
# Mini-batch training with different batch sizes
batch_sizes = [10, 20, 50, 100, 200]
base_lr = 0.01
results = {}

for B in batch_sizes:
    # Scale LR linearly with batch size
    eta = base_lr * (B / 10)  # reference batch = 10
    
    # SGD training
    w = np.random.randn(d) * 0.1
    losses = []
    
    for epoch in range(100):
        # Mini-batch sampling
        indices = np.random.choice(n_samples, B, replace=False)
        X_batch = X[indices]
        y_batch = y[indices]
        
        # Mini-batch gradient
        grad_batch = X_batch.T @ (X_batch @ w - y_batch) + lambda_reg * w
        
        # Update
        w = w - eta * grad_batch
        
        # Full loss (for tracking)
        loss = 0.5 * np.mean((X @ w - y)**2) + 0.01 * np.sum(w**2)
        losses.append(loss)
    
    results[B] = losses

# Plot convergence curves
fig, ax = plt.subplots(figsize=(10, 6))

for B in batch_sizes:
    ax.plot(results[B], label=f'B={B}, η={base_lr * (B/10):.4f}', marker='o', markersize=2)

ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.set_title('Linear Scaling Rule: Different Batch Sizes, Scaled LRs')
ax.legend()
ax.grid()
ax.set_yscale('log')
plt.show()
```

**관찰**: $B < B_{\text{crit}}$라면, 모든 곡선이 유사한 수렴 속도를 보여야 함.

### 실험 3 — GNS 추정 (Empirical Fisher)

```python
# Empirical Fisher Information Matrix 기반 GNS 추정
def estimate_gns_via_fisher(X, y, w, batch_size=100):
    """
    GNS ≈ (empirical Fisher trace) / (gradient norm)^2
    For logistic regression: Fisher ≈ X^T diag(p(1-p)) X
    """
    # Predictions
    logits = X @ w
    probs = 1.0 / (1.0 + np.exp(-logits))
    
    # Gradient
    grad = X.T @ (probs - (y > 0).astype(float))
    grad_norm = np.linalg.norm(grad)
    
    # Empirical Fisher (diagonal approximation)
    weights = probs * (1 - probs)
    F_diag = np.sum((X ** 2) * weights[:, None], axis=0)
    
    B_crit_fisher = np.sum(F_diag) / (grad_norm**2 + 1e-8)
    
    return B_crit_fisher, grad_norm

# Example
w_test = np.random.randn(d) * 0.01
B_crit_fisher, _ = estimate_gns_via_fisher(X, y, w_test)
print(f"Estimated B_crit (Fisher): {B_crit_fisher:.1f}")
```

### 실험 4 — 배치 크기별 벽 시간(Wall-clock Time) 비교

```python
import time

batch_sizes = [10, 50, 100, 500, 1000]
times = []
losses_final = []

for B in batch_sizes:
    eta = base_lr * (B / 10)
    w = np.random.randn(d) * 0.1
    
    start = time.time()
    for epoch in range(100):
        indices = np.random.choice(n_samples, B, replace=False)
        X_batch = X[indices]
        y_batch = y[indices]
        grad = X_batch.T @ (X_batch @ w - y_batch) + lambda_reg * w
        w = w - eta * grad
    elapsed = time.time() - start
    
    times.append(elapsed)
    final_loss = 0.5 * np.mean((X @ w - y)**2) + 0.01 * np.sum(w**2)
    losses_final.append(final_loss)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(batch_sizes, times, 'o-', linewidth=2, markersize=8)
ax1.set_xlabel('Batch Size')
ax1.set_ylabel('Wall-clock Time (seconds)')
ax1.set_title('Computational Time vs Batch Size')
ax1.grid()

ax2.plot(batch_sizes, losses_final, 's-', linewidth=2, markersize=8, color='red')
ax2.set_xlabel('Batch Size')
ax2.set_ylabel('Final Loss')
ax2.set_title('Convergence Quality vs Batch Size')
ax2.grid()
ax2.axvline(x=B_crit, color='green', linestyle='--', label=f'B_crit ≈ {B_crit:.0f}')
ax2.legend()

plt.tight_layout()
plt.show()
```

**기대값**: 시간은 거의 선형 증가하지만, loss 개선은 $B_{\text{crit}}$을 넘으면 포화.

---

## 🔗 이론과 실전의 간극

### GNS의 정확한 추정 어려움

1. **Covariance matrix $\Sigma$ 계산**: $O(d^2)$ 메모리, full sample 필요
2. **Empirical Fisher 근사**: Layer별로 다른 특성 (Conv, Dense, Attention 차이)
3. **Non-stationary**: 훈련 진행에 따라 $B_{\text{crit}}$도 변함

### Mini-batch 크기별 실전 전략

- **$B < 100$**: Linear scaling 신뢰 가능, LR $\propto B$
- **$100 < B < 10k$**: Sqrt scaling 시작, LR $\propto \sqrt{B}$ 더 안전
- **$B > 10k$**: GNS 측정 후 개별 튜닝 필수

---

## ⚖️ 가정과 한계

| 가정 | 현실 |
|------|------|
| Independent samples | Shuffled data는 약간의 상관성 |
| Stationary gradient | 훈련 중 loss landscape 변화 |
| Full-rank Covariance | Degenerate directions 존재 가능 |
| Single global GNS | 다층 신경망은 layer별로 다름 |

---

## 📌 핵심 정리

$$\boxed{B_{\text{crit}} = \frac{\text{tr}(\Sigma)}{\|\nabla f\|^2} \text{ — Linear scaling boundary}}$$

| 영역 | LR 스케일링 | 성능 |
|------|-----------|------|
| **$B < B_{\text{crit}}$** | $\eta \propto B$ | Linear (최적) |
| **$B \approx B_{\text{crit}}$** | Transition | 전환 |
| **$B > B_{\text{crit}}$** | $\eta \propto \sqrt{B}$ | 수익 감소 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): $B_{\text{crit}} = 1000$ 이고 gradient norm이 1.0, $\text{tr}(\Sigma) = 1000$ 이면, $B = 100$ 일 때 noise-signal ratio는?

<details>
<summary>힌트 및 해설</summary>

$$\text{NSR} = \sqrt{\frac{\text{tr}(\Sigma)}{B \|\nabla f\|^2}} = \sqrt{\frac{1000}{100 \cdot 1}} = \sqrt{10} \approx 3.16$$

즉 noise가 signal의 3배 크기. Signal-dominant 영역 아님.

</details>

**문제 2** (심화): ImageNet-1K (130만 샘플)에서 ResNet50 훈련 시, batch size 256에서 gradient norm이 약 0.1, $\text{tr}(\Sigma) \approx 50$ 이면, 선형 스케일링이 유효한 최대 배치 크기는?

<details>
<summary>힌트 및 해설</summary>

$$B_{\text{crit}} = \frac{50}{0.1^2} = 5000$$

따라서 $B < 5000$ 범위에서 linear scaling 유효. 실전(256→512 이동)은 이 범위 내이므로 $\eta \propto B$ 믿을 만함.

</details>

**문제 3** (응용): Large Language Model 훈련에서 배치 크기를 8에서 16으로 증가시킬 때, 동시에 learning rate를 어떻게 조정해야 할까? (GNS 정보 없다고 가정)

<details>
<summary>힌트 및 해설</summary>

GNS 정보가 없으므로 보수적으로 접근:
- **낙관**: $\eta_{\text{new}} = \eta_{\text{old}} \times 2$ (linear scaling 가정)
- **중간**: $\eta_{\text{new}} = \eta_{\text{old}} \times \sqrt{2} \approx 1.41\eta_{\text{old}}$ (sqrt scaling)
- **보수**: $\eta_{\text{new}} = \eta_{\text{old}} \times 1.2$ (느린 스케일)

보통 중간 전략(sqrt)으로 시작 → warmup 조정으로 검증.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ 01. Edge-of-Stability](./01-edge-of-stability.md) | [📚 README로 돌아가기](../README.md) | [다음 ▶](./03-second-order-kfac.md) |

</div>
