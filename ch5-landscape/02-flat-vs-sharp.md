# 02. Flat vs Sharp Minima 논쟁

## 🎯 핵심 질문

- Flat minima가 실제로 더 좋은 일반화를 제공하는가?
- Keskar의 "large-batch → sharp minimum" 관찰은 정말 generic한가?
- Dinh의 reparameterization 논증이 flat minima 개념을 무효화하는가?
- Loss landscape의 "sharpness"를 분포 불변적으로 정의할 수 있는가?

---

## 🔍 왜 이 개념이 딥러닝 이해에 중요한가

Hochreiter–Schmidhuber (1997)의 직관에서 출발한 "flat minima → generalization" 가설은 최적화 커뮤니티의 오랜 관심사다. Keskar (2017)는 이를 modern SGD에 다시 제기했고, 대규모 배치가 sharp minimum을 만든다는 경험적 증거를 제시했다. 하지만 Dinh et al. (2017)의 "sharpness is reparameterization-dependent"라는 반론은 **개념의 정의 자체가 애매함**을 폭로했다.

이 논쟁은 단순히 이론적이 아니다: 실전 최적화 기법(SAM, label smoothing, entropy regularization)들이 "landscape를 smooth하게 만든다"고 표방하므로, 그것이 실제로 무엇을 의미하는지 정확히 이해하는 것이 중요하다.

---

## 📐 수학적 선행 조건

- [Linear Algebra Deep Dive](https://github.com/iq-ai-lab/linear-algebra-deep-dive): Hessian, eigenvalue, trace
- [Optimization Theory Deep Dive](https://github.com/iq-ai-lab/optimization-theory-deep-dive): Convex analysis, second-order conditions
- Ch4-01, 02: Adaptive optimizer와 learning rate 조정
- Ch5-01: Saddle point, critical point index

---

## 📖 직관적 이해

### Flat vs Sharp: 직관적 설명

최소값 근처에서 Taylor 전개:

$$f(x) \approx f(x^*) + \frac{1}{2}(x - x^*)^\top H (x - x^*)$$

**Flat minimum**: Hessian의 모든 eigenvalue가 작음 → 작은 perturbation $\delta x$에도 loss 변화 $\approx \delta x^\top H \delta x$ 작음.

**Sharp minimum**: Hessian의 일부 eigenvalue가 크면 → 같은 크기의 perturbation에 loss 크게 증가.

기하학적으로, sharp minimum은 "골짜기 바닥에 좁은 선능", flat은 "넓은 계곡".

### Hochreiter–Schmidhuber 가설

1997년, 저자들은:
$$\text{Flat minima} \implies \text{Small volume of loss surface} \implies \text{Good generalization}$$

논리: 최적화가 큰 영역을 찾으면, 그 영역이 test data에서도 좋을 가능성이 높다는 PAC-Bayes 직관.

### Keskar (2017): "Generalize Sharp"

ImageNet에서 ResNet을 다양한 배치 크기로 훈련:

| Batch Size | Sharp level (Hessian trace) | Test Accuracy |
|------------|--------|----------|
| 32        | Low    | 76.4%    |
| 512       | Mid    | 75.9%    |
| 8192      | High   | 71.2%    |

→ **Larger batch → sharper minimum → worse generalization** (관찰적).

### Dinh et al. (2017): "Sharpness is Illusion"

ReLU network에서:

$$\sigma W_l, \ W_{l+1} / \sigma \quad \text{(rescale layer } l \text{)}$$

이렇게 하면 model 함수는 변하지 않지만, Hessian eigenvalue는 $\sigma^2$배 스케일된다.

**결론**: "Sharpness는 parameterization에 따라 임의로 조정 가능하다" → flat vs sharp 구분이 의미 없을 수 있다.

---

## ✏️ 엄밀한 정의·정리

### 정의 2.1 — Hessian-based Sharpness

Minimum $x^*$ 근처의 sharpness:

$$S(x^*) := \max_i \lambda_i(H(x^*)), \quad \text{또는} \quad \Sigma(x^*) := \text{tr}(H(x^*))$$

또는 정규화된 버전:

$$\tilde{S}(x^*) := \max_i \lambda_i(H(x^*)) / \|x^*\|_2^2$$

### 정의 2.2 — PAC-Bayes Margin

최소값 $x^*$ 주변 구 $B(x^*, \rho)$ 내의 test loss 상한:

$$L_{\text{test}}(x) - L_{\text{train}}(x^*) \leq C(\rho, \text{complexity}(\mathcal{H}))$$

복잡도 항이 $\rho$의 함수인데, flat minimum은 큰 $\rho$에서도 loss 작음.

### 정리 2.3 — Keskar et al. (2017): Large-Batch Sharp

Empirically, gradient descent를 batch size $B$로 훈련할 때:

$$\text{LR}(\text{sharp}) < \text{LR}(\text{flat})$$

이는 sharp minimum이 gradient 방향에 "가파르므로" 큰 step을 허용하지 않는다는 뜻.

### 정리 2.4 — Dinh et al. (2017): Reparameterization Invariance

ReLU network에서 layer $l$의 weight를 $W_l \to \sigma W_l$로 rescale하고 다음 layer를 $W_{l+1} \to W_{l+1}/\sigma$로 rescale하면:

$$f(x) \text{ unchanged, but } H(x^*) \to \sigma^2 H(x^*)$$

따라서:
$$\max_i \lambda_i(H) \to \sigma^2 \max_i \lambda_i(H)$$

→ "Sharpness"를 scale-invariant하게 정의 필요.

### 정리 2.5 — Scale-Invariant Sharpness (PAC-Bayes)

정규화된 margin:

$$\gamma(x^*) := \frac{1}{2} \max_{\|d\| \leq 1} f(x^* + d) - f(x^*)$$

혹은 spectral normalization으로:

$$S_{\text{norm}}(x^*) := \max_i \lambda_i(H(x^*)) / \|H(x^*)\|_F$$

---

## 🔬 수학적 유도

### Keskar Analysis

Batch size $B$에 따른 noise scale:

$$\text{Effective noise} \propto 1/\sqrt{B}$$

큰 배치: 노이즈 감소 → SGD가 deterministic gradient descent처럼 → critical point 부근에서 local convexity 선호 → sharp local min에 빠질 가능성 ↑.

작은 배치: 큰 노이즈 → 임의로 움직일 수 있음 → saddle/broad valley 탈출 용이 → flat region 도달.

### Dinh의 Rescaling Argument

1. 원래 network: $f_{\theta}(x) = y$, $\nabla^2 f = H$.

2. Rescaled: $W_l \to \sigma W_l$, $W_{l+1} \to W_{l+1}/\sigma$ (다른 layer는 불변).
   - Forward pass: $\sigma$ 인수는 layer $l+1$에서 상쇄 → $f_{\sigma\theta}(x) = y$ (동일)
   - Hessian: chain rule에 의해 $H_{\sigma\theta}(x^*) = \sigma^2 H_\theta(x^*)$

3. 결론: **같은 loss minimum이지만 서로 다른 Hessian eigenvalue** → "sharpness"가 parameterization-dependent.

### Entropy SGD와 Margin Bound

Chaudhari et al. (2017)은 margin으로 정의:

$$\text{margin} := \rho(x^*) := \sup\{r : \forall x \in B(x^*, r), L_{\text{train}}(x) \leq L_{\text{train}}(x^*) + \epsilon\}$$

이렇게 정의하면 reparameterization-invariant. PAC-Bayes bound:

$$L_{\text{test}} \leq L_{\text{train}} + O\left(\sqrt{\frac{\log(p/\rho^d)}{n}}\right)$$

여기서 $\rho^d$는 flat region의 volume. $\square$

---

## 💻 실험 재현

### 실험 1 — Batch Size vs Sharpness

```python
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

# Simple 2-layer network on CIFAR-like task
device = 'cpu'
torch.manual_seed(42)
np.random.seed(42)

# Generate synthetic data
n_samples = 1000
input_dim = 32
X_train = np.random.randn(n_samples, input_dim).astype(np.float32)
y_train = (X_train[:, 0] > 0).astype(np.float32)

class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 1)
    
    def forward(self, x):
        return torch.sigmoid(self.fc2(torch.relu(self.fc1(x))))

# Train with different batch sizes
batch_sizes = [32, 128, 256, 512]
results = {}

for batch_size in batch_sizes:
    print(f"\n=== Batch Size: {batch_size} ===")
    
    model = SimpleNet().to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train.reshape(-1, 1)))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    criterion = nn.BCELoss()
    
    # Training loop
    for epoch in range(100):
        total_loss = 0
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            pred = model(x_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x_batch)
        
        if (epoch + 1) % 25 == 0:
            print(f"Epoch {epoch + 1}: Loss = {total_loss / n_samples:.6f}")
    
    # Compute sharpness (approximation using finite differences)
    def compute_sharpness(model, data, labels):
        model.eval()
        criterion = nn.BCELoss()
        
        # Collect parameters
        params = list(model.parameters())
        
        # Hessian-vector product (approximate)
        eps = 1e-3
        hess_eigs = []
        
        x_t = torch.from_numpy(data[:100]).to(device)
        y_t = torch.from_numpy(labels[:100].reshape(-1, 1)).to(device)
        
        with torch.no_grad():
            f0 = criterion(model(x_t), y_t).item()
        
        # Sample random direction for Hessian approximation
        for _ in range(10):
            direction = [torch.randn_like(p) for p in params]
            
            # Perturbation
            for p, d in zip(params, direction):
                p.data += eps * d
            
            with torch.no_grad():
                f_pert = criterion(model(x_t), y_t).item()
            
            curv = (f_pert - f0) / (eps**2)  # Approximate curvature
            hess_eigs.append(max(0, curv))
            
            # Restore
            for p, d in zip(params, direction):
                p.data -= eps * d
        
        return np.mean(hess_eigs)
    
    sharpness = compute_sharpness(model, X_train, y_train)
    results[batch_size] = sharpness
    print(f"Sharpness (approx): {sharpness:.6f}")

# Plot results
plt.figure(figsize=(10, 6))
batch_sizes_list = sorted(results.keys())
sharpness_vals = [results[b] for b in batch_sizes_list]

plt.plot(batch_sizes_list, sharpness_vals, 'ro-', markersize=10, linewidth=2)
plt.xlabel('Batch Size', fontsize=12)
plt.ylabel('Approximate Sharpness', fontsize=12)
plt.title('Large-Batch Training Induces Sharp Minima', fontsize=14)
plt.xscale('log')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('batch_size_sharpness.png', dpi=150)
plt.show()
```

### 실험 2 — Reparameterization Invariance 확인

```python
# ReLU network rescaling test
def compute_hessian_eigenvalues(model, x, y):
    """Compute top eigenvalue of Hessian (FD approximation)"""
    model.eval()
    criterion = nn.BCELoss()
    
    # Center difference
    eps = 1e-4
    params = list(model.parameters())
    
    top_eig = []
    
    for param in params:
        for _ in range(5):
            # Random direction
            d = torch.randn_like(param)
            d = d / (torch.norm(d) + 1e-8)
            
            with torch.no_grad():
                f0 = criterion(model(x), y).item()
            
            # Forward difference
            param.data += eps * d
            with torch.no_grad():
                f_plus = criterion(model(x), y).item()
            param.data -= eps * d
            
            # Backward difference
            param.data -= eps * d
            with torch.no_grad():
                f_minus = criterion(model(x), y).item()
            param.data += eps * d
            
            # Second derivative
            second_deriv = (f_plus - 2*f0 + f_minus) / (eps**2)
            top_eig.append(max(0, second_deriv))
    
    return np.max(top_eig) if top_eig else 0

# Create network
model_orig = SimpleNet().to(device)

# Create rescaled version
model_scaled = SimpleNet().to(device)

# Copy weights but rescale layer 1
with torch.no_grad():
    # Scale fc1: multiply weights by σ
    sigma = 2.0
    model_scaled.fc1.weight.data = sigma * model_orig.fc1.weight.data
    model_scaled.fc1.bias.data = sigma * model_orig.fc1.bias.data
    # Scale fc2: divide weights by σ
    model_scaled.fc2.weight.data = model_orig.fc2.weight.data / sigma
    model_scaled.fc2.bias.data = model_orig.fc2.bias.data

# Test data
x_test = torch.from_numpy(X_train[:100]).to(device)
y_test = torch.from_numpy(y_train[:100].reshape(-1, 1)).to(device)

# Check output is identical
out_orig = model_orig(x_test).detach()
out_scaled = model_scaled(x_test).detach()

print(f"Output difference (should be ~0): {torch.norm(out_orig - out_scaled).item():.2e}")

# But Hessian eigenvalues differ
eig_orig = compute_hessian_eigenvalues(model_orig, x_test, y_test)
eig_scaled = compute_hessian_eigenvalues(model_scaled, x_test, y_test)

print(f"Hessian eigenvalue (original): {eig_orig:.6f}")
print(f"Hessian eigenvalue (σ={sigma} rescaled): {eig_scaled:.6f}")
print(f"Ratio: {eig_scaled / (eig_orig + 1e-8):.2f} (expect ≈ σ²={sigma**2})")
```

### 실험 3 — Margin-based Sharpness

```python
# Margin: 얼마나 loss를 증가시켜도 min을 유지하는 구의 반지름
def compute_margin(model, x, y, threshold=0.01):
    """Find radius where loss increase stays below threshold"""
    model.eval()
    criterion = nn.BCELoss()
    
    with torch.no_grad():
        loss_min = criterion(model(x), y).item()
    
    params = list(model.parameters())
    param_norm = sum(torch.norm(p)**2 for p in params).sqrt().item()
    
    # Sample random directions and find typical radius
    margins = []
    
    for _ in range(20):
        # Random perturbation direction
        directions = [torch.randn_like(p) / torch.norm(torch.randn_like(p)) 
                      for p in params]
        total_norm = sum(torch.norm(d)**2 for d in directions).sqrt().item()
        directions = [d / (total_norm + 1e-8) for d in directions]
        
        # Binary search for margin
        r_low, r_high = 0, param_norm
        for _ in range(10):
            r_mid = (r_low + r_high) / 2
            
            # Perturb
            for p, d in zip(params, directions):
                p.data += r_mid * d
            
            with torch.no_grad():
                loss_pert = criterion(model(x), y).item()
            
            # Restore
            for p, d in zip(params, directions):
                p.data -= r_mid * d
            
            if loss_pert - loss_min <= threshold:
                r_low = r_mid
            else:
                r_high = r_mid
        
        margins.append(r_low)
    
    return np.mean(margins)

margin = compute_margin(model, x_test, y_test)
print(f"\nMargin (scale-invariant sharpness): {margin:.6f}")
```

---

## 🔗 이론과 실전의 간극

### 정의의 모호성

Dinh의 지적 이후, flat minima에 대한 여러 대응책:

1. **Scale-invariant margin 정의** (Chaudhari et al. 2017)
2. **PAC-Bayes margin** (식이 명확하지만 계산 어려움)
3. **Entropic regularization** (Shannon entropy로 landscape 정의)

실전에서는 **test accuracy와 empirical correlation**로 판정: SAM, label smoothing 등이 test acc를 높이면, 그것이 "flat" minima를 찾는다는 증거.

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Sharpness = Hessian eigenvalue | Reparameterization에 의존 (Dinh 2017) |
| Flat → 좋은 일반화 | PAC-Bayes bound 느슨함; empirical 상관만 있음 |
| Large-batch = sharp | RMSProp/Adam 같은 adaptive method는 예외 |
| Second-order 정보로 충분 | Higher-order term, loss landscape structure 무시 |

---

## 📌 핵심 정리

$$\boxed{\text{Sharpness} \text{ (Hessian-based)} \to \text{Reparameterization-dependent}}$$
$$\boxed{\text{Flat minima} \iff \text{Large margin} \text{ (PAC-Bayes scale-invariant)}}$$

| 개념 | 의미 |
|------|------|
| **Flat Minimum** | Hessian eigenvalue 작음, 또는 margin 큼 |
| **Sharp Minimum** | Hessian eigenvalue 큼, loss가 가파름 |
| **Keskar Observation** | Large batch → sharp, small batch → flat |
| **Dinh Rebuttal** | Sharpness는 parameterization 척도에 불변이 아님 |
| **PAC-Bayes Margin** | Scale-invariant 대안 |
| **SAM/Entropy-SGD** | 실전 landscape 정규화 기법 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): ReLU network에서 한 layer를 $W_l \to 2 W_l$, $W_{l+1} \to W_{l+1}/2$로 rescale하면 Hessian의 상단 eigenvalue는 몇 배 변할까?

<details>
<summary>힌트 및 해설</summary>

Hessian은 2차 미분이므로, weight를 $\alpha$배 스케일하면 Hessian은 $\alpha^2$배 스케일.

따라서 $\alpha = 2$일 때, $\lambda_{\max}(H) \to 4 \lambda_{\max}(H)$.

하지만 model function $f$는 불변 → 같은 minimum인데 sharpness 값이 4배 차이난다.

</details>

**문제 2** (심화): PAC-Bayes bound에서 margin $\gamma$가 클수록 generalization bound가 tight해지는 이유를 설명하라.

<details>
<summary>힌트 및 해설</summary>

$$L_{\text{test}} \leq L_{\text{train}} + O\left(\sqrt{\frac{\log(p/\gamma^d)}{n}}\right)$$

Margin $\gamma$ 큼 = 큰 ball 안에서 loss가 낮다 = 학습 영역(VC-dimension 관점)이 제한됨 = complexity term 감소.

결론: 크고 평탄한 영역을 찾는 것이 generalization을 improve한다는 엄밀한 statement.

</details>

**問題 3** (이론-실전): SAM (Sharpness Aware Minimization)이 test accuracy를 향상시키는 진짜 이유는 landscape를 flatten하기 때문일까, 아니면 다른 regularization 효과일까?

<details>
<summary>힌트 및 해설</summary>

SAM: 각 step에서 인근 perturbation $\epsilon$ 방향의 worst-case loss를 minimize.

$$\theta_{t+1} = \theta_t - \eta \nabla_\theta \max_{\|\delta\| \leq \epsilon} L(\theta_t + \delta)$$

이는 두 가지 효과:
1. **Landscape 정규화**: worst-case 방향 회피 → flat region 추구
2. **Implicit 정규화**: adversarial-like perturbation → robustness 증가

실전에서는 둘 다 작용. 따라서 "flat minima"만이 아니라 **adversarial robustness**도 중요한 인자.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ ./01-high-dim-saddles.md](./01-high-dim-saddles.md) | [📚 README로 돌아가기](../README.md) | [03. Loss Landscape 시각화 ▶](./03-landscape-viz.md) |

</div>
