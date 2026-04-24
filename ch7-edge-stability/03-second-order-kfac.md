# 03. 2차 방법 — Newton, Gauss–Newton, K-FAC

## 🎯 핵심 질문

- Newton method는 왜 convex에서 quadratic convergence를 달성하는가?
- 딥러닝에서 full Hessian을 쓸 수 없는 이유는 단순히 메모리 문제인가?
- Gauss–Newton approximation $H \approx J^\top J$ (대신 $H$)는 언제 정당한가?
- K-FAC은 어떻게 Hessian을 근사하고, 왜 실전에서 Adam과 비교해 경쟁력이 있는가?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

Chapter 1–6에서 배운 1차 방법(GD, SGD, Adam 등)은 gradient만 사용. 하지만 Hessian 정보가 있으면:
- Quadratic convergence 가능 (Newton)
- Ill-conditioning 자동 교정 (condition number $\kappa$ 의존성 제거)
- 적응적 학습률을 더 정교하게 설계 가능

그런데 Hessian은 $O(p^2)$ 메모리·계산이 필수 → 딥러닝에서 불가능해 보임. **K-FAC (Kronecker-Factored Approximate Curvature)**는 layer-wise Kronecker 구조를 이용해 이를 $O(p^{2/3})$ 수준으로 단순화하면서도 실전 성능은 Adam과 경쟁할 수 있음을 보여줍니다.

---

## 📐 선행 조건

- [Convex Optimization Deep Dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive): Hessian, convexity, condition number
- [Ch1: Gradient Descent 기초](../ch1-gradient-descent/) — descent lemma, step size
- 선형대수: Eigenvalue, matrix inversion, Kronecker product $A \otimes B$
- 미분: Jacobian matrix, chain rule, backprop

---

## 📖 직관적 이해

### Newton Method의 기하학

2차 Taylor 근사:
$$f(x + s) \approx f(x) + \nabla f(x)^\top s + \frac{1}{2} s^\top H(x) s$$

우변을 $s$에 대해 최소화:
$$\nabla f(x) + H(x) s = 0 \quad \Rightarrow \quad s = -H(x)^{-1} \nabla f(x)$$

이것이 **Newton step**:
$$x_{t+1} = x_t - H(x_t)^{-1} \nabla f(x_t)$$

**기하학적 의미**: Quadratic 함수에서는 한 번의 step으로 optimum 도달. General convex에서는 2차 Taylor가 정확하지 않지만, optimum 근처에서는 거의 quadratic이므로 매우 빠른 수렴.

### Gauss–Newton: Hessian 회피

Full Hessian $H = \nabla^2 f$ 계산은 비싼 반면, loss가 squared error 형태면:
$$f(x) = \frac{1}{2}\|y - h(x)\|^2$$

Hessian을 근사:
$$H \approx J(x)^\top J(x) \quad (\text{Gauss–Newton})$$

여기서 $J = \nabla_x h$ 는 Jacobian. Positive semi-definite 보장!

### K-FAC: Layer-wise Kronecker Factorization

신경망 $\ell = \sigma(W^{(\ell)} a^{(\ell-1)})$ 형태에서, Fisher 정보:
$$F = \mathbb{E}[(\nabla_\theta \log p)(\nabla_\theta \log p)^\top]$$

K-FAC의 핵심 가정:
$$F^{(\ell)} \approx A^{(\ell)} \otimes G^{(\ell)}$$

여기서:
- $A = \mathbb{E}[a a^\top]$ — activation의 outer product (input side)
- $G = \mathbb{E}[\delta \delta^\top]$ — backprop error (output side)

**장점**: 
- Full Fisher $O(p_\ell^2)$ 대신 $O(p_{\ell-1} \cdot p_\ell)$ (Kronecker 인수분해의 이득)
- 여러 층에서 합쳐도 $O(p^{2/3})$ 정도 복잡도

---

## ✏️ 정의·정리

### 정의 3.1 — Newton Method

초기값 $x_0$, 반복:
$$x_{t+1} = x_t - H(x_t)^{-1} \nabla f(x_t)$$

여기서 $H(x) = \nabla^2 f(x)$ 는 Hessian.

### 정리 3.2 — Newton의 Quadratic Convergence (Self-concordant 경우)

$f$가 self-concordant convex 함수이면, Newton step에서:
$$\|x_{t+1} - x^*\| \leq C \|x_t - x^*\|^2$$

증명은 생략하나, 직관: optimum 근처에서 2차 Taylor가 정확 → step하나에 error제곱으로 수렴.

### 정의 3.3 — Gauss–Newton Approximation

Least-squares 손실 $f(x) = \frac{1}{2}\|y - h(x)\|^2$ 에서:
$$H = J(x)^\top J(x) + \text{(second-order term)}$$

2차 항을 무시:
$$H_{\text{GN}} := J(x)^\top J(x)$$

### 정리 3.4 — Fisher Information & Natural Gradient

로그 우도 $L(\theta)$의 Fisher 정보:
$$F(\theta) = \mathbb{E}_{y \sim p_\theta(y|x)}[(\nabla_\theta \log p_\theta)(\nabla_\theta \log p_\theta)^\top]$$

Natural gradient:
$$\theta_{t+1} = \theta_t - \eta F(\theta_t)^{-1} \nabla L(\theta_t)$$

(자세한 내용은 다음 문서 Ch7-04)

### 정의 3.5 — K-FAC (Kronecker-Factored Approximate Curvature)

Layer $\ell$에서 Kronecker factorization:
$$F^{(\ell)} \approx A^{(\ell)} \otimes G^{(\ell)}$$

- $A^{(\ell)} = \mathbb{E}[a^{(\ell-1)} (a^{(\ell-1)})^\top] + \lambda I$
- $G^{(\ell)} = \mathbb{E}[\delta^{(\ell)} (\delta^{(\ell)})^\top] + \lambda I$

Inverse:
$$(A^{(\ell)} \otimes G^{(\ell)})^{-1} = A^{(\ell)^{-1}} \otimes G^{(\ell)^{-1}}$$

복잡도: $O(n_{\ell-1}^2 + n_\ell^2)$ (대신 $O((n_{\ell-1} n_\ell)^2)$)

---

## 🔬 증명

### Newton Method의 수렴 (Quadratic Case)

$f(x) = \frac{1}{2} x^\top A x$, $A \succ 0$ (positive definite), optimum $x^* = 0$ 라 하자.

Newton step:
$$x_{t+1} = x_t - A^{-1}(Ax_t) = x_t - x_t = 0$$

즉 1 step에 도달! General convex에서도 optimum 근처에서 Taylor 전개가 정확하므로 유사한 speed.

### Kronecker Product의 Inverse 성질

$(A \otimes B)^{-1} = A^{-1} \otimes B^{-1}$ 임을 보이자.

$(A \otimes B)(A^{-1} \otimes B^{-1}) = (A A^{-1}) \otimes (B B^{-1}) = I \otimes I = I$ ✓

따라서 Kronecker factorization이면 역행렬 계산이 각 인수에서 독립적.

### K-FAC의 정당성 (Martens–Grosse 2015)

Conv/Dense layer에서 Fisher 정보의 Kronecker 근사가 타당한 이유:
1. **Activation의 독립성**: 다른 위치의 activation이 대체로 독립 → $\mathbb{E}[a_i a_j^\top] \approx 0$ (i≠j)
2. **Error의 인수분해성**: Backprop error $\delta$ 또한 layer를 거치며 대체로 activation과 독립적 특성

이 가정들이 만족되면:
$$F^{(\ell)} = \mathbb{E}[\nabla_W \ell \cdot (\nabla_W \ell)^\top] \approx A \otimes G$$

근사 오차는 실험적으로 무시할 수 있는 수준. $\square$

---

## 💻 실험 재현

### 실험 1 — Newton vs GD on Quadratic

```python
import numpy as np
import matplotlib.pyplot as plt

# Quadratic: f(x) = 0.5 * x^T A x
A = np.diag(np.logspace(0, 2, 10))  # eigenvalues: 1, ..., 100
condition_number = 100

x0 = np.ones(10)
x_opt = np.zeros(10)

# GD
eta = 1.0 / np.linalg.norm(A, 2)  # 1/L
x_gd = x0.copy()
losses_gd = []

for t in range(100):
    losses_gd.append(0.5 * x_gd @ A @ x_gd)
    grad = A @ x_gd
    x_gd = x_gd - eta * grad

# Newton
x_newton = x0.copy()
losses_newton = []

for t in range(20):
    losses_newton.append(0.5 * x_newton @ A @ x_newton)
    grad = A @ x_newton
    H_inv = np.linalg.inv(A)
    x_newton = x_newton - H_inv @ grad

# Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.semilogy(losses_gd, 'b-', label=f'GD (η=1/L)', linewidth=2)
ax1.semilogy(losses_newton, 'r-', label='Newton', marker='o', markersize=6)
ax1.set_xlabel('Iteration')
ax1.set_ylabel('Loss (log scale)')
ax1.set_title(f'Newton vs GD (κ={condition_number})')
ax1.legend()
ax1.grid()

# Convergence rate
iters_gd = np.arange(len(losses_gd))
iters_newton = np.arange(len(losses_newton))

ax2.semilogy(iters_gd, losses_gd / losses_gd[0], 'b-', label='GD: exp(-ct)', linewidth=2)
ax2.semilogy(iters_newton, losses_newton / losses_newton[0], 'r-', label='Newton: quadratic', marker='o')

# Overlay theoretical rates
ax2.semilogy(iters_gd, np.exp(-iters_gd * 0.05), 'b--', alpha=0.5, label='exp(-0.05t)')
# Quadratic: x_t = C * (x_0)^(2^t)
newton_rate = np.array([1.0] + [losses_newton[0]**2 for _ in range(len(iters_newton)-1)])
newton_quad = np.cumprod([1.0] + [0.5**2 for _ in range(len(iters_newton)-1)])
ax2.semilogy(iters_newton, newton_quad, 'r--', alpha=0.5, label='quadratic')

ax2.set_xlabel('Iteration')
ax2.set_ylabel('Relative Loss (log scale)')
ax2.set_title('Convergence Rates: Linear vs Quadratic')
ax2.legend()
ax2.grid()

plt.tight_layout()
plt.show()
```

**관찰**: Newton은 극소수의 iteration으로 convergence (quadratic), GD는 condition number에 의존해 느림.

### 실험 2 — Hessian 계산의 메모리 비용

```python
# Memory cost comparison: Full Hessian vs Kronecker factored

def memory_cost(layer_input_dim, layer_output_dim):
    """
    Compare memory for storing Hessian approximations
    """
    # Full Hessian
    p = layer_input_dim * layer_output_dim  # total params
    full_hessian_params = p * p
    
    # Kronecker factored: A (n_in x n_in) + G (n_out x n_out)
    kfac_params = layer_input_dim**2 + layer_output_dim**2
    
    # Ratio
    ratio = full_hessian_params / kfac_params
    
    return full_hessian_params, kfac_params, ratio

# Typical layer sizes
layer_configs = [
    ('Input→Hidden (1000→1000)', 1000, 1000),
    ('Conv layer (32→64, 3×3)', 32*9, 64),
    ('Transformer (768→3072)', 768, 3072),
    ('Large (10000→10000)', 10000, 10000),
]

print("Layer | Full Hessian | K-FAC | Ratio (compression)")
print("------|--------------|-------|--------------------")

for name, n_in, n_out in layer_configs:
    full, kfac, ratio = memory_cost(n_in, n_out)
    print(f"{name:30s} | {full:.2e} | {kfac:.2e} | {ratio:.1f}x")
```

**예상 출력**:
```
Input→Hidden (1000→1000)      | 1.00e+12 | 2.00e+06 | 500000.0x
Conv layer (32→64, 3×3)        | 5.83e+09 | 6.08e+03 | 956862.4x
Large (10000→10000)            | 1.00e+14 | 2.00e+08 | 500000.0x
```

**결론**: Kronecker factorization은 메모리를 수백만 배 압축!

### 실험 3 — Gauss–Newton Hessian 근사

```python
# Small neural network: 정확한 Hessian vs Gauss–Newton 근사

import torch
import torch.nn as nn

torch.manual_seed(42)

# 작은 네트워크
class SmallNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(5, 2)
    
    def forward(self, x):
        return self.fc(x)

model = SmallNet()
x_sample = torch.randn(3, 5)
y_sample = torch.randn(3, 2)

# Full Hessian (expensive!)
def compute_full_hessian(model, x, y):
    """Compute exact Hessian of MSE loss"""
    params = list(model.parameters())
    loss = ((model(x) - y)**2).mean()
    
    grad = torch.autograd.grad(loss, params, create_graph=True)
    
    # Flatten gradients
    grad_vec = torch.cat([g.flatten() for g in grad])
    p = grad_vec.shape[0]
    
    # Compute Hessian (row by row)
    H = torch.zeros(p, p)
    for i in range(p):
        grad2 = torch.autograd.grad(grad_vec[i], params, create_graph=False, retain_graph=True)
        grad2_vec = torch.cat([g.flatten() for g in grad2])
        H[i, :] = grad2_vec
    
    return H

# Gauss–Newton approximation
def compute_gauss_newton(model, x, y):
    """Approximate Hessian as J^T J"""
    # Jacobian: d(output)/d(params)
    outputs = model(x)
    J_rows = []
    
    for i in range(outputs.numel()):
        model.zero_grad()
        outputs.flatten()[i].backward(retain_graph=True)
        
        grad = torch.cat([p.grad.flatten() for p in model.parameters()])
        J_rows.append(grad)
    
    J = torch.stack(J_rows)  # [n_outputs, n_params]
    H_gn = J.T @ J / x.shape[0]  # Gauss–Newton
    
    return H_gn

H_exact = compute_full_hessian(model, x_sample, y_sample)
H_gn = compute_gauss_newton(model, x_sample, y_sample)

# Compare eigenvalues
eigs_exact = torch.linalg.eigvalsh(H_exact)
eigs_gn = torch.linalg.eigvalsh(H_gn)

print(f"Exact Hessian eigenvalues: {eigs_exact}")
print(f"Gauss–Newton eigenvalues: {eigs_gn}")
print(f"Max relative difference: {torch.max(torch.abs(eigs_exact - eigs_gn) / (torch.abs(eigs_exact) + 1e-8)):.4f}")
```

### 실험 4 — K-FAC 역행렬 비용

```python
# K-FAC inverse computation time
import time

dims = [10, 50, 100, 500, 1000]
times_kfac = []
times_full = []

for d in dims:
    A = np.random.randn(d, d)
    A = A @ A.T + np.eye(d)  # Make PSD
    G = np.random.randn(d, d)
    G = G @ G.T + np.eye(d)
    
    # K-FAC: two small inversions
    start = time.time()
    A_inv = np.linalg.inv(A)
    G_inv = np.linalg.inv(G)
    # Kronecker product inverse: (A ⊗ G)^{-1} can be represented as A_inv ⊗ G_inv
    # For application: just use the factors
    times_kfac.append(time.time() - start)
    
    # Full Hessian: one large inversion
    H = np.kron(A, G)  # d^2 x d^2
    start = time.time()
    H_inv = np.linalg.inv(H)
    times_full.append(time.time() - start)

fig, ax = plt.subplots(figsize=(10, 6))

ax.loglog(dims, times_kfac, 'o-', linewidth=2, markersize=8, label='K-FAC (two inversions)')
ax.loglog(dims, times_full, 's-', linewidth=2, markersize=8, label='Full Hessian (one inversion)')

ax.set_xlabel('Dimension d')
ax.set_ylabel('Time (seconds, log scale)')
ax.set_title('K-FAC vs Full Hessian: Computational Cost')
ax.legend()
ax.grid(True, which='both', alpha=0.3)

plt.show()
```

**기대값**: K-FAC은 $O(d^3)$, full은 $O((d^2)^3) = O(d^6)$ → K-FAC이 훨씬 빠름.

---

## 🔗 이론과 실전의 간극

### Newton의 한계

1. **Hessian 계산**: $O(p^2)$ 메모리, backprop만으로는 불가능 → 수치미분 필요
2. **Non-convex**: Hessian이 indefinite → 업데이트 방향 신뢰 불가
3. **Step size**: Quadratic convergence는 optimum 근처에서만 (필요한 준비 작업 많음)

### K-FAC의 현실

- **Approximation error**: Kronecker 가정이 완벽하지 않음 → 수렴 속도 약간 감소
- **Multi-GPU 확장성**: Layer-wise 계산이 Sequential → 병렬화 어려움
- **배치 의존성**: $A, G$ 추정에 배치 필요 → warmup 단계 필요

### 실전: Adam vs K-FAC

- **Adam**: Simple, 안정적, 대부분 잘 작동
- **K-FAC**: 더 정교한 2차 정보 활용, 때때로 더 빠른 수렴, 하지만 세팅이 복잡

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Hessian이 positive definite | Non-convex: saddle point, negative curvature 존재 |
| Kronecker factorization 정확성 | Layer에 따라 다름 (Conv vs Dense vs Attention) |
| Activation 독립성 (K-FAC) | Correlated activation (normalization 이후) 존재 |
| Damping ($\lambda I$ 추가) | 하이퍼파라미터 추가 (재조정 필요) |

---

## 📌 핵심 정리

$$\boxed{x_{t+1} = x_t - H^{-1}\nabla f(x_t) \text{ — Quadratic convergence near optimum}}$$

$$\boxed{F^{(\ell)} \approx A^{(\ell)} \otimes G^{(\ell)} \text{ — K-FAC Kronecker factorization}}$$

| 방법 | 수렴 속도 | 메모리 | 실전성 |
|------|---------|--------|--------|
| **GD** | $O(1/t)$ | $O(p)$ | 매우 좋음 |
| **Newton** | Quadratic | $O(p^2)$ | 불가능 (큰 $p$) |
| **Gauss–Newton** | Super-linear | $O(p^2)$ | 어려움 |
| **K-FAC** | ~Super-linear | $O(p^{2/3})$ | 좋음 (특정 구조) |
| **Adam** | $O(1/\sqrt{t})$ | $O(p)$ | 매우 좋음 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): $d=100$ 차원 문제에서 full Hessian inversion은 약 $10^6$ 연산, K-FAC은 약 $10^3$ 연산이다. 왜 이런 차이가 나는가?

<details>
<summary>힌트 및 해설</summary>

Full Hessian: $d \times d = 100 \times 100$ 행렬, inversion $O(d^3) = 10^6$

K-FAC (균등 분할): 각 인수 $50 \times 50$, inversion $2 \times O(50^3) \approx 2.5 \times 10^5$ (여전히 크지만)

더 효율적으로는, 각 layer가 작으면 (e.g., $10 \times 10$ 각각) $2 \times O(10^3) = 2000$ 정도까지 단순화 가능.

</details>

**문제 2** (심화): Conv layer에서 K-FAC의 Kronecker 가정이 왜 더 정확한가? (Hint: activation spatial correlation)

<details>
<summary>힌트 및 해설</summary>

Conv layer는 activation이 **위치별로 독립적**에 가깝다 (각 pixel/patch). 반면 fully connected는 모든 뉴런이 이전 모든 뉴런과 연결되어 activation 간 상관성 높음.

따라서 Conv에서 $\mathbb{E}[a_i a_j^\top] \approx 0$ (i ≠ j) 가정이 더 잘 성립 → Kronecker 근사 오차 작음.

</details>

**문제 3** (응용): ResNet50 (26M params)을 Newton으로 훈련 불가능한 이유를 정량적으로 설명하라. (배치 크기 128, float32)

<details>
<summary>힌트 및 해설</summary>

Hessian 크기: $26 \times 10^6 \times 26 \times 10^6 \approx 6.8 \times 10^{14}$ 원소

Float32 per element: 4 bytes

총 메모리: $6.8 \times 10^{14} \times 4 \approx 2.7 \times 10^{15}$ bytes = 2.7 petabytes

현대 GPU (100GB): 필요 GPU 개수 ≈ $2.7 \times 10^{15} / 10^{11} = 27,000$ 개 ← 불가능!

K-FAC이라도 $(26 \times 10^6)^{2/3} \approx 7 \times 10^8$ 원소 → 3GB 정도로 가능.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ 02. Gradient Noise Scale](./02-gradient-noise-scale.md) | [📚 README로 돌아가기](../README.md) | [다음 ▶](./04-natural-gradient.md) |

</div>
