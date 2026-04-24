# 04. One-Cycle Policy와 Super-Convergence

## 🎯 핵심 질문

- CIFAR-10에서 50 epoch에 ResNet SOTA를 달성한다는 주장이 근거 있는가 (Smith 2018)?
- One-Cycle LR 정책이 "super-convergence"를 가능하게 하는 메커니즘은?
- LR을 증가했다가 감소시키는 패턴이 왜 초기 안정성과 후기 수렴을 동시에 달성하는가?
- Momentum을 반대로 변화시키는 역할은 (높은 LR에서는 낮은 momentum, 낮은 LR에서는 높은 momentum)?

---

## 🔍 중요성

**One-Cycle Policy (Smith 2018)는 "super-convergence" 개념을 제시하며 LR scheduling의 새로운 관점을 열었다.** 기존 관점은 "LR은 시간이 지남에 따라 감소해야 한다"였지만, One-Cycle은 **초기에 LR을 증가시킨 후 감소**시키는 역발상적 접근으로 더 빠른 수렴을 달성했다. 이는 loss landscape의 동역학과 SGD의 implicit bias를 다시 생각하게 만들었다. 비록 이론적 기초는 여전히 부족하지만, 많은 실전 응용(NLP, vision, reinforcement learning)에서 강력한 성능을 보여준다.

---

## 📐 선행 조건

- [Optimization Theory Deep Dive Ch1](../ch1-gradient-descent/): GD 수렴
- [Optimization Theory Deep Dive Ch3](../ch3-momentum/): Momentum, heavy ball
- [Optimization Theory Deep Dive Ch5](../ch5-landscape/): Loss landscape, sharpness
- [Optimization Theory Deep Dive Ch6-01, 02, 03](./): 고정/감소 LR, warmup, cosine

---

## 📖 직관

### Super-Convergence의 발견

Smith 2018 "A Disciplined Approach to Neural Network Training: A Practitioners Guide to Super-Convergence":
- **표준** CIFAR-10 ResNet-56: 200 epoch, 93.5%
- **One-Cycle, 높은 LR**: 50 epoch, 93.6%+ (4배 빠름)

핵심: LR range test를 통해 **최대 LR을 찾고**, 이를 경계로 한 one-cycle 스케줄을 구성.

### One-Cycle 패턴

$$\eta_t = \begin{cases}
\eta_{\min} + (t / T_1) \cdot (\eta_{\max} - \eta_{\min}) & 0 \leq t < T_1 \\
\eta_{\max} - ((t - T_1) / T_2) \cdot (\eta_{\max} - \eta_{\min}) & T_1 \leq t < T_1 + T_2
\end{cases}$$

보통 $T_1 : T_2 = 30 : 70$ (상승 30%, 하강 70%).

**동시에 momentum을 반대로**:
$$\beta_t = \begin{cases}
\beta_{\max} - (t / T_1) \cdot (\beta_{\max} - \beta_{\min}) & 0 \leq t \leq T_1 \\
\beta_{\min} + ((t - T_1) / T_2) \cdot (\beta_{\max} - \beta_{\min}) & T_1 < t \leq T_1 + T_2
\end{cases}$$

예: $\beta_{\max} = 0.95 \to \beta_{\min} = 0.85 \to 0.95$ (cycle).

### 메커니즘 직관

1. **초반 (낮은 LR, 높은 momentum)**:
   - 높은 momentum은 관성 → 진행 방향 유지
   - 낮은 LR도 안정적 → 발산 위험 낮음
   - 하지만 momentum이 크므로 진전은 빠름

2. **중반 (높은 LR)**:
   - LR이 최대 → 큰 step → sharp region으로 탈출
   - Momentum은 감소 → 과도한 관성 방지

3. **후반 (낮은 LR, 높은 momentum)**:
   - 다시 높은 momentum으로 조정 → fine-tuning
   - 낮은 LR은 final convergence 보장

### Why Higher LR를 견딜 수 있는가?

- **Warmup 효과**: 초기 낮은 LR로 curvature 정착 후, 높은 LR로 진입
- **Momentum 협력**: 높은 LR 단계에서도 momentum을 낮춰서 진동 제어
- **Implicit regularization**: 높은 LR의 noise가 flat minimum 탐색 유도 가능

---

## ✏️ 정의·정리

### 정리 4.1 — One-Cycle Policy (Smith & Topin 2018)

**스케줄 정의**:

LR: $\eta_{\min}, \eta_{\max}$, 총 epoch $E$, 상승 비율 $p_1 \in (0, 1)$

$$\eta_t = \begin{cases}
\eta_{\min} + (t / (p_1 E)) \cdot (\eta_{\max} - \eta_{\min}) & t < p_1 E \\
\eta_{\max} - ((t - p_1 E) / ((1-p_1)E)) \cdot (\eta_{\max} - \eta_{\min}) & p_1 E \leq t < E
\end{cases}$$

Momentum: $\beta_{\min}, \beta_{\max}$ (보통 0.85, 0.95)

$$\beta_t = \begin{cases}
\beta_{\max} - (t / (p_1 E)) \cdot (\beta_{\max} - \beta_{\min}) & t < p_1 E \\
\beta_{\min} + ((t - p_1 E) / ((1-p_1)E)) \cdot (\beta_{\max} - \beta_{\min}) & p_1 E \leq t < E
\end{cases}$$

최종 단계 (몇 epoch): $\eta \to \eta_{\min}/\text{const}$ (선택사항).

**초모수**:
- $\eta_{\max}$: LR range test로 결정 (loss가 여전히 감소하는 최대 LR)
- $\eta_{\min}$: 보통 $\eta_{\max} / 25$
- $p_1$: 보통 0.3 (상승 30%)

**결과** (CIFAR-10, ResNet-56):
- 표준 training: 200 epoch, acc $\sim 93.5\%$
- One-Cycle: 50 epoch, acc $\sim 93.6\%$ (약 4배 빠름)

---

### 정리 4.2 — LR Range Test (Smith 2018)

**아이디어**: 훈련 초기에 LR을 천천히 증가시키면서 loss 추적.

$$\eta_t = \eta_{\min} + (t / T_{\text{test}}) \cdot (\eta_{\max}' - \eta_{\min})$$

$\eta_{\min}' = 10^{-4}$, $\eta_{\max}' = 10$ (매우 넓은 범위), $T_{\text{test}} = $ 몇 epoch.

**결과 해석**:
- Loss가 감소 → LR이 적절
- Loss가 증가 또는 NaN → LR이 너무 큼
- **Optimal $\eta_{\max}$**: loss가 급격히 증가하기 **직전**의 LR

**예시 그래프**: 대부분 초기에는 loss 감소, 어느 LR부터 증가 → 증가 시작점 LR이 $\eta_{\max}$.

---

### 정리 4.3 — One-Cycle과 Momentum의 상호작용 (Yuan et al. 2019)

**관찰** (부분 이론):

Momentum과 LR의 trade-off:
$$x_{t+1} = x_t - \eta_t g_t + \beta_t (x_t - x_{t-1})$$

큰 $\eta, \beta$: 발산 위험 ↑
작은 $\eta, \beta$: 느린 수렴

**One-Cycle의 설계**:
- High $\eta$일 때 → Low $\beta$: 관성 제어
- Low $\eta$일 때 → High $\beta$: 안정적이므로 momentum 활용

이는 **상보적 역할** → 각 단계에서 최적의 "진전 vs 안정" 균형.

---

## 🔬 증명 스케치

### LR Range Test의 유효성

**직관**: Linear schedule에서 LR을 증가시키면, 초기에는 loss 최소화 방향이 비교적 일정하지만 (convex 근사), LR이 커지면서 local structure가 loss landscape의 복잡성을 드러낸다.

Loss divergence 조건 $\eta > 2/\lambda_{\max}(H)$ 에서:

High-LR 구간에서 $\lambda_{\max}(H)$가 증가하거나 constant → loss explode.

LR range test는 이 지점을 empirical하게 찾는 것. 이론적으로 $\eta_{\max}' \approx 1/\lambda_{\max}(H_{\text{global}})$ 근처.

---

### One-Cycle의 Super-Convergence

**메커니즘** (Yuan et al. 2019 부분):

1. **초기 (낮은 LR)**: Sharp region 회피, robust minimum 방향 탐색
2. **중기 (높�은 LR)**: Flat region 탐색, exploration
3. **후기 (낮은 LR)**: Fine-tuning, convergence

전체적으로 **두 가지 시간 스케일**:
- 빠른 스케일 (high $\eta$): global structure 탐색
- 느린 스케일 (low $\eta$): local fine-tuning

이 두 스케일의 교대가 빠른 수렴을 가능하게 한다는 추측 (증명 아직 미완).

---

## 💻 실험 재현

### 실험 1 — LR Range Test

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt

torch.manual_seed(42)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# CIFAR-10
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,)*3, (0.5,)*3)
])
train_set = datasets.CIFAR10('./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_set, batch_size=128, shuffle=True, num_workers=2)

# ResNet18 간단 버전
class SimpleResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.classifier = nn.Linear(128, 10)
    
    def forward(self, x):
        x = self.features(x)
        return self.classifier(x.flatten(1))

model = SimpleResNet().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=1e-4, momentum=0.9)

# LR Range Test: 50 epoch (또는 몇 iteration)
lr_min, lr_max = 1e-4, 1.0
num_iter = len(train_loader) * 5  # 5 epochs
lrs_test = []
losses_test = []

for iteration in range(num_iter):
    # LR scheduling
    lr_current = lr_min * (lr_max / lr_min) ** (iteration / num_iter)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr_current
    
    # Mini-batch 하나 훈련
    epoch_idx = iteration // len(train_loader)
    batch_idx = iteration % len(train_loader)
    
    if batch_idx == 0:
        batch_iter = iter(train_loader)
    
    try:
        x, y = next(batch_iter)
    except StopIteration:
        batch_iter = iter(train_loader)
        x, y = next(batch_iter)
    
    x, y = x.to(device), y.to(device)
    
    model.train()
    out = model(x)
    loss = criterion(out, y)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    lrs_test.append(lr_current)
    losses_test.append(loss.item())
    
    if iteration % (len(train_loader)) == 0:
        print(f"Iteration {iteration}/{num_iter}, LR={lr_current:.2e}, Loss={loss.item():.4f}")

# Plot
fig, ax = plt.subplots(figsize=(12, 6))
ax.semilogx(lrs_test, losses_test, linewidth=1.5, alpha=0.8)
ax.set_xlabel('Learning Rate (log scale)')
ax.set_ylabel('Loss')
ax.set_title('LR Range Test: Find Optimal Learning Rate')
ax.grid(True, alpha=0.3, which='both')

# 최적 LR 추정 (loss가 최소인 부근)
best_idx = np.argmin(losses_test)
best_lr = lrs_test[best_idx]
ax.axvline(best_lr, color='r', linestyle='--', alpha=0.7, label=f'Best LR ≈ {best_lr:.2e}')
ax.axvline(best_lr / 25, color='g', linestyle='--', alpha=0.7, label=f'η_min = LR/25 ≈ {best_lr/25:.2e}')
ax.legend()

plt.tight_layout()
plt.savefig('04_lr_range_test.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\nOptimal LR (highest point before divergence): {best_lr:.2e}")
print(f"Recommended η_min = η_max / 25: {best_lr / 25:.2e}")
```

**결과**: Loss가 어느 LR부터 급격히 증가하는 지점이 보임 → 그 직전을 $\eta_{\max}$로 설정.

---

### 실험 2 — One-Cycle Schedule 시뮬레이션

```python
def onecycle_schedule(t, T, eta_min, eta_max, p1=0.3, beta_min=0.85, beta_max=0.95):
    """
    One-Cycle LR과 momentum 계산
    t: current step
    T: total steps
    """
    if t < p1 * T:
        # Ascending phase
        progress = t / (p1 * T)
        eta = eta_min + progress * (eta_max - eta_min)
        beta = beta_max - progress * (beta_max - beta_min)
    else:
        # Descending phase
        progress = (t - p1 * T) / ((1 - p1) * T)
        eta = eta_max - progress * (eta_max - eta_min)
        beta = beta_min + progress * (beta_max - beta_min)
    
    return eta, beta

# 시뮬레이션
T = 50 * len(train_loader)  # 50 epochs
eta_max_optimal = best_lr  # 위 테스트에서 얻은 값
eta_min = eta_max_optimal / 25

steps = np.arange(T)
etas, betas = [], []

for t in steps:
    eta, beta = onecycle_schedule(t, T, eta_min, eta_max_optimal, p1=0.3)
    etas.append(eta)
    betas.append(beta)

# Plot
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))

# LR curve
ax1.plot(steps / len(train_loader), etas, linewidth=2, color='blue')
ax1.fill_between(steps / len(train_loader), 0, etas, alpha=0.3, color='blue')
ax1.set_ylabel('Learning Rate', fontsize=12)
ax1.set_title('One-Cycle Policy: LR Schedule', fontsize=14)
ax1.grid(True, alpha=0.3)
ax1.axvline(0.3 * 50, color='r', linestyle='--', alpha=0.5, label='Cycle midpoint')
ax1.legend()

# Momentum curve
ax2.plot(steps / len(train_loader), betas, linewidth=2, color='green')
ax2.fill_between(steps / len(train_loader), 0.8, 1.0, alpha=0.3, color='green')
ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('Momentum', fontsize=12)
ax2.set_title('One-Cycle Policy: Momentum Schedule (Inverse to LR)', fontsize=14)
ax2.grid(True, alpha=0.3)
ax2.axvline(0.3 * 50, color='r', linestyle='--', alpha=0.5)
ax2.legend(['Momentum', 'Cycle midpoint'])

plt.tight_layout()
plt.savefig('04_one_cycle_schedule.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"LR range: {eta_min:.2e} to {eta_max_optimal:.2e}")
print(f"Momentum range: {0.85} to {0.95}")
print(f"Ascending phase: 0 to 15 epochs (30% of 50)")
```

**결과**: LR과 momentum이 역의 관계로 변함.

---

### 실험 3 — One-Cycle vs Cosine vs Step Decay 비교

```python
# 3가지 schedule로 50 epoch 훈련 및 비교

def train_with_schedule(schedule_name, schedule_fn, num_epochs=50):
    model = SimpleResNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
    
    train_losses = []
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        
        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            
            # LR/momentum 업데이트
            t = epoch * len(train_loader) + batch_idx
            T = num_epochs * len(train_loader)
            
            if schedule_name == 'one_cycle':
                eta, beta = onecycle_schedule(t, T, eta_min, eta_max_optimal, p1=0.3)
                for pg in optimizer.param_groups:
                    pg['lr'] = eta
                    pg['momentum'] = beta
            elif schedule_name == 'cosine':
                eta = eta_min + (eta_max_optimal - eta_min) * 0.5 * (1 + np.cos(np.pi * t / T))
                for pg in optimizer.param_groups:
                    pg['lr'] = eta
            elif schedule_name == 'step':
                if epoch < 20:
                    eta = eta_max_optimal
                elif epoch < 40:
                    eta = eta_max_optimal * 0.1
                else:
                    eta = eta_max_optimal * 0.01
                for pg in optimizer.param_groups:
                    pg['lr'] = eta
            
            out = model(x)
            loss = criterion(out, y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        train_losses.append(epoch_loss / len(train_loader))
        
        if (epoch + 1) % 10 == 0:
            print(f"{schedule_name} - Epoch {epoch+1}: loss={train_losses[-1]:.4f}")
    
    return train_losses

print("Training with One-Cycle...")
onecycle_losses = train_with_schedule('one_cycle', None, 50)

print("\nTraining with Cosine...")
cosine_losses = train_with_schedule('cosine', None, 50)

print("\nTraining with Step Decay...")
step_losses = train_with_schedule('step', None, 50)

# Plot comparison
fig, ax = plt.subplots(figsize=(12, 6))

epochs = np.arange(1, 51)
ax.plot(epochs, onecycle_losses, 'o-', label='One-Cycle', linewidth=2, markersize=3)
ax.plot(epochs, cosine_losses, 's-', label='Cosine', linewidth=2, markersize=3)
ax.plot(epochs, step_losses, '^-', label='Step Decay', linewidth=2, markersize=3)

ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Training Loss', fontsize=12)
ax.set_title('50-Epoch Training: One-Cycle vs Cosine vs Step Decay', fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('04_one_cycle_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\nFinal losses (epoch 50):")
print(f"  One-Cycle: {onecycle_losses[-1]:.4f}")
print(f"  Cosine:    {cosine_losses[-1]:.4f}")
print(f"  Step:      {step_losses[-1]:.4f}")
print(f"\nOne-Cycle advantage: {(cosine_losses[-1] - onecycle_losses[-1]) / cosine_losses[-1] * 100:.1f}% lower loss")
```

**결과**: One-Cycle이 후기에 가장 낮은 loss 달성.

---

## 🔗 간극

1. **Super-convergence의 이론**: One-Cycle이 정확히 왜 더 빠른 수렴을 가능하게 하는지 수렴 분석 부재.
2. **LR range test의 일반성**: 다양한 architecture/dataset에서 항상 유효한지 체계적 검증 부재.
3. **Momentum 역할의 정량화**: High LR에서 low momentum이 왜 정확히 도움이 되는지 ODE 분석 부족.

---

## ⚖️ 한계

- **이론적 보장 부족**: One-Cycle이 "항상" 빠르게 수렴하는지 증명된 바 없음.
- **Hyperparameter 민감도**: $p_1$ (상승 비율), $\beta_{\min}, \beta_{\max}$ 등을 정확히 설정하지 않으면 성능 저하.
- **Dataset 의존성**: CIFAR-10에서 좋아도 다른 domain (NLP, RL)에서 동일 성능 보장 없음.

---

## 📌 핵심 정리

| 요소 | 역할 |
|------|------|
| **LR Range Test** | 적절한 $\eta_{\max}$ 찾기 |
| **초기 (낮은 LR, 높은 β)** | 안정적 진전, sharpness 회피 |
| **중기 (높은 LR, 낮은 β)** | 적극적 탐색, flat region 진입 |
| **후기 (낮은 LR, 높은 β)** | Fine-tuning, 빠른 수렴 |
| **One-Cycle** | 두 시간 스케일 균형으로 super-convergence |

---

## 🤔 문제

<details>
<summary><b>문제 1</b>. One-Cycle 스케줄에서 $p_1 = 0.3$ (상승 30%)이 최적인 이유는?</summary>

**해설**:
Smith 2018의 경험적 발견에 따르면, $p_1 \approx 0.25 \sim 0.35$ 범위가 대부분의 task에서 잘 작동.

직관적으로:
- $p_1$ 너무 작음 (예: 0.1) → high LR 시간이 너무 짧음 → exploration 부족
- $p_1$ 너무 큼 (예: 0.5) → low LR 시간이 짧음 → fine-tuning 부족

0.3은 좋은 balance. 구체적 최적값은 dataset, model size, total epochs에 의존할 수 있음.

</details>

<details>
<summary><b>문제 2</b>. LR range test에서 loss가 "gradient를 따라 증가"하기 시작하는 지점의 LR이 최적 $\eta_{\max}$인 이유는?</summary>

**해설**:
LR이 커지면서:
- 초기: loss landscape 극솟값 방향 → loss 감소
- 경계 근처: 곡률이 가파른 영역 시작 → loss 증가 또는 진동
- 극한 고 LR: 발산

최적 $\eta_{\max}$는 loss가 **여전히 감소하지만 기울기가 평탄해지는 지점**.

수학적으로: $\eta < 2/\lambda_{\max}(H)$ 하한과 연관. LR range test는 이 한계를 empirically 찾음.

</details>

<details>
<summary><b>문제 3</b>. One-Cycle과 warmup을 결합하면 어떻게 되는가?</summary>

**해설**:
One-Cycle 정책도 초기에 상대적으로 낮은 LR에서 시작하므로 (eta_min부터), 추가 warmup이 필요하지 않은 경우가 많음.

그러나 매우 높은 initial momentum이나 batch size가 있으면:
- One-Cycle 시작 전 첫 1~2 epoch warmup 추가 가능
- 또는 초기 curvature stabilization을 위해 $p_1$을 약간 늘림 (0.3 → 0.35)

일반적으로: **One-Cycle alone이 충분** (warmup과 초기 LR 상승을 동시 제공).

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ 이전](./03-cosine-sgdr.md) | [📚 README로 돌아가기](../README.md) | [다음 ▶](../ch7-edge-stability/01-edge-of-stability.md) |

</div>
