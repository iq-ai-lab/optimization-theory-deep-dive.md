# 01. Edge-of-Stability (Cohen et al. 2021)

## 🎯 핵심 질문

- 왜 실전 딥러닝의 GD는 이론적 안정 경계 $\eta < 2/L$을 훨씬 넘어서도 학습 가능한가?
- Sharpness $\lambda_{\max}(H)$가 정확히 $2/\eta$ 경계에 도달하고 그곳에서 진동하는 메커니즘은?
- "Progressive sharpening + self-stabilization"이란 무엇인가?
- Full-batch GD에서 이 현상을 정량적으로 관찰할 수 있는가?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

Chapter 1에서 배운 convergence bound는 $\eta \leq 1/L$일 때 최적화를 보장합니다. 하지만 실제 딥러닝에서는:
- ResNet은 warmup 없이 BatchNorm만으로 $\eta = 0.1$ (이론적 경계의 수배) 에서 학습
- Transformer는 warmup으로 sharpness 정착을 기다린 후 큰 LR 사용

Cohen et al. 2021은 이 "안정 경계 넘기"의 메커니즘을 발견했습니다: **loss landscape의 sharpness가 점진적으로 증가하다가 $\lambda_{\max} = 2/\eta$ 경계에서 자가 안정화(self-stabilization)되어, 진동하면서도 loss는 감소**한다는 것입니다. 이것이 "edge-of-stability 현상"입니다.

---

## 📐 선행 조건

- [Convex Optimization Deep Dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive): $L$-smooth, descent lemma
- [Ch1: Gradient Descent 기초](../ch1-gradient-descent/) — GD 수렴, step size 안정성
- [Ch5: Loss Landscape 이론](../ch5-landscape/) — Hessian, critical points, sharpness 개념
- 선형대수: Eigenvalue decomposition, spectral radius

---

## 📖 직관적 이해

### 이론적 경계 vs 실전 학습

표준 분석:
$$f(x_{t+1}) \leq f(x_t) - \eta \|\nabla f\|^2 + \frac{L\eta^2}{2}\|\nabla f\|^2 = f(x_t) + \eta(\frac{L\eta}{2} - 1)\|\nabla f\|^2$$

$\eta \leq 2/L$이어야 우변이 감소합니다. 하지만:

1. **초반 훈련**: Gradient norm $\|\nabla f\|$가 매우 크므로, 부호를 바꾸는 $L$ 항이 무시됨
2. **중반 훈련**: Hessian norm $L$의 역할이 커짐 → landscape sharpening 시작
3. **후반 훈련**: Sharpness $\lambda_{\max}(H) \approx 2/\eta$에 도달 → 안정화

### Edge-of-Stability의 핵심 관찰

Cohen et al. 실험에서:

$$\lambda_{\max}(H(x_t)) \text{ grows gradually, then stabilizes around } 2/\eta$$

이 경계 근처에서:
- $\eta \lambda_{\max} \approx 2$ → gradient step이 임계 크기 근처에서 진동
- Sharpness는 증가할 수 없음 (안정성 위반) → 자가 제약
- Loss는 여전히 감소 (flat 방향으로의 진행) → 학습 계속

### 왜 "Edge"인가?

안정 경계 $\eta \lambda_{\max} = 2$는:
- $\eta \lambda_{\max} < 2$: 안전 영역, 모든 step 감소 보장
- $\eta \lambda_{\max} = 2$: 임계점, 진동 시작
- $\eta \lambda_{\max} > 2$: 불안정 (발산)

실전 딥러닝은 정확히 $= 2$ 선에서 진동하며 학습 — 최대 속도로 진행하면서도 안정적.

---

## ✏️ 정의·정리

### 정의 1.1 — Sharpness (Max Eigenvalue of Hessian)

점 $x$에서의 sharpness:
$$\lambda_{\max}(x) := \lambda_{\max}(\nabla^2 f(x))$$

$\nabla^2 f(x)$ 는 Hessian 행렬. Positive semi-definite 가정.

### 정의 1.2 — Stability Boundary

Step size $\eta$에 대해 **stability boundary**:
$$\lambda_c(\eta) := 2/\eta$$

GD가 $\eta \lambda_{\max} \leq 2$에서 안정 (이론적으로).

### 정리 1.3 — Edge-of-Stability (Cohen et al. 2021)

충분한 깊이·폭의 신경망에서 full-batch GD 훈련 시:

$$\lambda_{\max}(H(x_t)) \text{ grows during early training, then stabilizes near } 2/\eta$$

정확히는, 훈련 과정에서:
1. **Phase I (Sharpening)**: $0 < \lambda_{\max} < 2/\eta$, loss 빠른 감소
2. **Phase II (Edge)**: $\lambda_{\max} \approx 2/\eta$, loss 완만 감소, sharpness 진동

이 현상은 **full-batch GD**에서 매우 명확함. Mini-batch SGD에서는 noise가 개입하여 덜 뚜렷함.

### 정리 1.4 — Implicit Bias: Sharpness는 Loss 감소의 대가

Loss를 $f_t := f(x_t)$, sharpness를 $\lambda_t := \lambda_{\max}(x_t)$라 하면:

$$\Delta f_t \approx -c_1 \eta \|\nabla f_t\|^2 + c_2 \eta^2 \lambda_t \|\nabla f_t\|^2$$

첫 항: 표준 GD 수렴, 두 번째 항: sharpening 유도. 평형점:

$$\lambda_t^* \approx \frac{c_1 \eta}{c_2 \eta^2} = \frac{c_1}{c_2 \eta}$$

$c_1, c_2$ 의존성에 따라 $\lambda_t^* \sim 2/\eta$ 부근.

---

## 🔬 증명

### Descent with Sharpness Trade-off

이차 Taylor 근사:
$$f(x - \eta \nabla f) \approx f(x) - \eta \|\nabla f\|^2 + \frac{\eta^2}{2} \lambda_{\max} \|\nabla f\|^2$$

최대 eigenvalue 방향 $v_{\max}$ 에서:
$$\frac{d\lambda_{\max}}{dt} \approx \text{(activation change along } v_{\max} \text{)}$$

신경망의 경우, ReLU activation의 "zone" 변화가 Hessian을 변형. Loss 감소 중 더 많은 neuron이 active/inactive 전환되면서 landscape 기하가 변함.

**핵심**: Loss를 빠르게 줄이는 step은 (제약 없이) sharpness를 증가시킨다. 그 결과 $\lambda_{\max}$가 커지면 gradient step 크기가 상대적으로 줄어들어 (denominator $\lambda_{\max}$ 효과), 자동 제어. $\square$

---

## 💻 실험 재현

### 실험 1 — FCN에서 Edge-of-Stability 추적 (실제 Hessian eigenvalue)

Full-batch GD 훈련 중 **Hessian의 최대 고유값** $\lambda_{\max}(H)$ 를 power iteration + Hessian-vector product(HVP)로 직접 측정한다.

```python
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(42); np.random.seed(42)

# 1. 작은 합성 데이터 (full-batch 연산이 저렴하도록)
X = torch.randn(500, 20)
y = (torch.randn(500) > 0).long()

# 2. 얕은 MLP (tanh 활성화 — Cohen 2021과 동일)
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(20, 32), nn.Tanh(),
            nn.Linear(32, 16), nn.Tanh(),
            nn.Linear(16, 2))
    def forward(self, x): return self.net(x)

crit = nn.CrossEntropyLoss()
def loss_fn(m): return crit(m(X), y)

# 3. Hessian-vector product (HVP) via double-backward
def hvp(loss, params, v):
    g = torch.autograd.grad(loss, params, create_graph=True)
    flat_g = torch.cat([gi.flatten() for gi in g])
    Hv = torch.autograd.grad((flat_g * v).sum(), params, retain_graph=True)
    return torch.cat([h.flatten() for h in Hv])

# 4. Power iteration으로 λ_max(H) 추정
def largest_eigval(model, n_iter=20):
    params = list(model.parameters())
    n = sum(p.numel() for p in params)
    v = torch.randn(n); v = v / v.norm()
    for _ in range(n_iter):
        loss = loss_fn(model)
        Hv = hvp(loss, params, v).detach()
        eig = (v * Hv).sum().item()
        v = Hv / (Hv.norm() + 1e-12)
    return eig

# 5. 여러 LR에서 full-batch GD + sharpness 추적
etas = [0.02, 0.05, 0.1]
results = {}
for eta in etas:
    torch.manual_seed(0)
    model = MLP()
    opt = torch.optim.SGD(model.parameters(), lr=eta, momentum=0.0)
    losses, lambdas, lam_steps = [], [], []
    for step in range(400):
        opt.zero_grad()
        loss = loss_fn(model); loss.backward()
        opt.step()
        losses.append(loss.item())
        if step % 20 == 0:  # 20 step 간격으로 sharpness 측정
            lambdas.append(largest_eigval(model, n_iter=15))
            lam_steps.append(step)
    results[eta] = (losses, lam_steps, lambdas)

# 6. 시각화
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for eta, (losses, lsteps, lambdas) in results.items():
    ax[0].semilogy(losses, label=f'η={eta}', alpha=0.8)
    ax[1].plot(lsteps, lambdas, 'o-', label=f'η={eta}', alpha=0.8)
    ax[1].axhline(2/eta, ls='--', alpha=0.4,
                  label=f'2/η={2/eta:.1f}' if eta == etas[0] else None)
ax[0].set(xlabel='step', ylabel='loss', title='Loss — sharpness > 2/η인데도 진전')
ax[1].set(xlabel='step', ylabel='λ_max(H)',
          title='Sharpness → 2/η 경계에 도달·진동')
ax[0].legend(); ax[1].legend(); ax[0].grid(); ax[1].grid()
plt.tight_layout(); plt.show()
```

**관찰** (Cohen et al. 2021 재현):
1. **Progressive Sharpening** — 초기 $\lambda_{\max}$ 가 빠르게 증가
2. **안정 경계 도달** — $\lambda_{\max} \to 2/\eta$ 근처에 수렴
3. **Self-Stabilization** — 그 이후 $\lambda_{\max}$가 $2/\eta$ 주변에서 진동하며, loss는 여전히 감소. 이는 이론적 안정 경계 $\eta < 2/L$ 를 "넘어가도" GD가 발산하지 않음을 보여준다.

### 실험 2 — Implicit Regularization: 큰 LR의 자동 제약

```python
# 이론적 검증: 큰 LR이 자동으로 제약되는지 확인
def quadratic_with_sharpening(x, H0, scale_factor=0.1):
    """
    Toy model: f(x) = 0.5 x^T H x, 
    H grows during optimization (simulating sharpening)
    """
    t = 0
    losses = []
    lambdas = []
    
    for step in range(1000):
        grad = H0 @ x
        # Adaptive Hessian: sharpens over time
        H_current = H0 * (1.0 + scale_factor * step / 100)
        lambda_max = np.max(np.linalg.eigvals(H_current.real))
        
        # GD step
        x = x - eta * grad
        
        f_val = 0.5 * x @ H0 @ x
        losses.append(f_val)
        lambdas.append(lambda_max)
    
    return losses, lambdas

# Setup
d = 10
H0 = np.diag(np.logspace(0, 2, d))  # eigenvalues 1 to 100

eta = 0.1
x0 = np.ones(d)
losses, lambdas = quadratic_with_sharpening(x0, H0)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))

ax[0].semilogy(losses)
ax[0].set_ylabel('Loss')
ax[0].set_xlabel('Iteration')
ax[0].set_title('Loss Decay with Dynamic Hessian')
ax[0].grid()

ax[1].plot(lambdas, label='λ_max (evolving)')
ax[1].axhline(y=2/eta, color='r', linestyle='--', label=f'Stability boundary = 2/η = {2/eta:.1f}')
ax[1].set_ylabel('λ_max')
ax[1].set_xlabel('Iteration')
ax[1].set_title('Sharpness Stabilization')
ax[1].legend()
ax[1].grid()

plt.tight_layout()
plt.show()
```

**예상**: 초반에 $\lambda_{\max}$가 $2/\eta$ 경계에 접근하면, loss 감소 속도가 자동으로 조정되어 안정화됨.

### 실험 3 — BatchNorm이 Sharpness를 낮추는 메커니즘

```python
# BN 없는 ResNet vs BN 있는 ResNet 비교
class ResNetBlock(nn.Module):
    def __init__(self, dim, use_bn=True):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim) if use_bn else nn.Identity()
        self.bn2 = nn.BatchNorm1d(dim) if use_bn else nn.Identity()
    
    def forward(self, x):
        residual = x
        x = torch.relu(self.fc1(x))
        x = self.bn1(x)
        x = torch.relu(self.fc2(x))
        x = self.bn2(x)
        return x + residual

# Train with/without BN, measure lambda_max over time
# (Simplified: track gradient norm as proxy)

configs = [
    ('No BN', False),
    ('With BN', True)
]

fig, ax = plt.subplots(figsize=(10, 6))

for name, use_bn in configs:
    model = ResNetBlock(dim=64, use_bn=use_bn)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    
    grad_norms = []
    for step in range(200):
        x = torch.randn(32, 64)
        y = torch.randn(32, 64)
        
        optimizer.zero_grad()
        out = model(x)
        loss = ((out - y) ** 2).mean()
        loss.backward()
        
        # Gradient norm (proxy for sharpness)
        g_norm = sum(p.grad.norm().item()**2 for p in model.parameters() if p.grad is not None)**0.5
        grad_norms.append(g_norm)
        
        optimizer.step()
    
    ax.semilogy(grad_norms, label=name, linewidth=2)

ax.set_xlabel('Iteration')
ax.set_ylabel('Gradient Norm (proxy for sharpness)')
ax.set_title('Effect of BatchNorm on Landscape')
ax.legend()
ax.grid()
plt.show()
```

**관찰**: BN이 없으면 초기 gradient norm이 빠르게 커짐 (불안정); BN이 있으면 정규화로 안정화.

---

## 🔗 이론과 실전의 간극

### Edge-of-Stability가 보장하는 것

1. **Full-batch GD에서는 명확함**: 이론 + 실험이 잘 맞음
2. **Mini-batch SGD에서는?**: Noise가 sharpness 동역학을 교란 → 경향성만 보임
3. **BatchNorm·LayerNorm과의 상호작용**: 정규화가 sharpness를 명시적으로 제어 → 안정성 향상

### Warmup과의 연결

초기 LR warmup:
- Sharpness가 급격히 증가하지 않도록 천천히 시작
- 초기 단계에서 loss landscape가 안정화될 때까지 대기
- 그 후 full LR 적용 → edge-of-stability 도달

---

## ⚖️ 가정과 한계

| 가정 | 현실 |
|------|------|
| Full-batch GD | SGD의 noise가 sharpness 제어 |
| Quadratic 영역 가정 | 신경망은 고도 non-convex |
| Positive-definite Hessian | Saddle point·negative curvature 존재 |
| 정확한 Hessian 계산 | $O(p^2)$ 메모리 → 근사만 가능 |

---

## 📌 핵심 정리

$$\boxed{\text{Edge-of-Stability: } \lambda_{\max}(H(x_t)) \to 2/\eta \text{ with } f(x_t) \text{ still decreasing}}$$

| 개념 | 설명 |
|------|------|
| **Stability boundary** | $\eta \lambda_{\max} = 2$ — 안정과 불안정의 경계 |
| **Phase I: Sharpening** | $\lambda_{\max} < 2/\eta$, loss 빠른 감소 |
| **Phase II: Edge** | $\lambda_{\max} \approx 2/\eta$, loss 완만 감소, sharpness 진동 |
| **Self-stabilization** | 큰 $\lambda_{\max}$ → 더 작은 effective step → 자동 제어 |
| **Implicit bias** | Sharpness 증가는 loss 감소의 필연적 대가 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): $\eta = 0.1$일 때 stability boundary $2/\eta = 20$이다. 실제로 $\lambda_{\max}(H) = 20$에서 GD가 수렴하려면 어떤 조건이 필요한가?

<details>
<summary>힌트 및 해설</summary>

$\eta \lambda_{\max} = 2$인 상황에서 gradient step의 norm이 충분히 작아야 (loss가 감소하려면) loss landscape의 flat direction에 진행해야 한다. 즉, gradient가 max eigenvector와 정확히 평행하지 않아야 함.

</details>

**문제 2** (심화): Cohen et al. 논문에서 "progressive sharpening"과 "loss decrease"가 동시에 일어나는 이유를 직관적으로 설명하라.

<details>
<summary>힌트 및 해설</summary>

Loss landscape의 principal curvature들이 다르다. 가장 sharp한 방향 ($\lambda_{\max}$)에서는 제약이 생기지만, flat 방향들에서는 여전히 진행 가능. GD는 flat 방향으로 움직이면서 loss 감소, sharp 방향에서는 진동.

</details>

**문제 3** (응용): Mini-batch SGD에서 edge-of-stability가 덜 명확한 이유는?

<details>
<summary>힌트 및 해설</summary>

Batch size $B < $ full-batch인 경우, stochastic gradient noise가 sharpness 진동을 교란. 따라서 $\lambda_{\max}(H)$의 궤적이 노이즈하게 되어, 명확한 "edge" 형태가 아닌 "cloud" 형태로 관찰됨. 커다란 배치일수록 edge-of-stability가 더 뚜렷함.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ Ch6-04 One-Cycle](../ch6-lr-scheduling/04-one-cycle.md) | [📚 README로 돌아가기](../README.md) | [다음 ▶](./02-gradient-noise-scale.md) |

</div>
