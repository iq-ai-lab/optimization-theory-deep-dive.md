# 03. Cosine Annealing과 SGDR

## 🎯 핵심 질문

- Cosine annealing $\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})(1 + \cos(\pi t/T_i))$는 왜 작동하는가?
- Warm restart는 단순 반복이 아닌데, 왜 더 나은 모델을 찾는가 (Loshchilov–Hutter 2017)?
- Snapshot Ensemble에서 각 restart 직전 weight를 저장하면, 서로 다른 local minimum들의 앙상블이 왜 free lunch인가?
- Mode connectivity와의 관계는?

---

## 🔍 중요성

**Cosine annealing with warm restart (SGDR)는 현대 딥러닝의 표준 스케줄러이다.** 고정 decay나 step decay보다 일관되게 좋은 성능을 주고, 특히 warm restart를 통해 **같은 총 epoch 수로 여러 local minimum을 탐색**할 수 있다는 점이 매력적이다. 이는 단순한 heuristic이 아니라, loss landscape의 구조(여러 좋은 local minimum 존재)와 SGD의 implicit regularization(noise-induced exploration)을 활용하는 설계다.

---

## 📐 선행 조건

- [Optimization Theory Deep Dive Ch1](../ch1-gradient-descent/): GD 수렴
- [Optimization Theory Deep Dive Ch5](../ch5-landscape/): Loss landscape, mode connectivity
- [Optimization Theory Deep Dive Ch6-01](./01-fixed-vs-decay.md): 고정 vs 감소 LR
- PyTorch scheduler 기초

---

## 📖 직관

### Cosine 함수의 이점

$$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})(1 + \cos(\pi t/T))$$

를 선택하는 이유:
1. **초기 빠른 감소**: $\cos(\pi \cdot 0) = 1$ → $\eta_0 = \eta_{\max}$
2. **중기 점진적 감소**: $\cos(\pi \cdot 0.5) = 0$ → $\eta_{T/2} \approx$ 중간값
3. **후기 천천한 감소**: $\cos(\pi \cdot 1) = -1$ → $\eta_T = \eta_{\min}$

Step decay나 exponential decay보다 **부드러운 곡선** → learning dynamics 더 안정.

### Warm Restart의 핵심

훈련을 여러 "phase"로 나누되, 각 phase 시작에서 LR을 다시 높인다:
- Phase 1: $\eta_{\max} \to \eta_{\min}$ (cosine over $T_1$ steps)
- **Restart**: $\eta_{\min} \to \eta_{\max}$ (갑자기 올림)
- Phase 2: $\eta_{\max} \to \eta_{\min}$ (cosine over $T_2 = 2T_1$ steps)
- ...

**효과**:
1. 각 phase에서 low-LR 영역에 도달 → local minimum 근처 거주
2. Restart 시 높은 LR → 현재 minimum에서 탈출, 인근 다른 minimum 탐색
3. 반복으로 **여러 distinct minima 수집**

### Snapshot Ensemble의 기대값

Restart 직전 ($\eta_t \approx \eta_{\min}$)에 weight를 저장하면, 각 snapshot은:
- 서로 다른 local minimum 근처 (또는 명확한 minimum)
- 같은 architecture, 다른 initialization 효과 유사

**앙상블**: 평균 또는 투표로 여러 모델을 결합하면, 과합(overfitting)이 상쇄되고 generalization 향상 (no free lunch이 아님, 여러 독립 모델의 자연스러운 이득).

### Mode Connectivity의 의미

Garipov et al. 2018: 서로 다른 랜덤 초기화로 훈련한 두 해 $\theta_A, \theta_B$ 사이에 **저손실 경로** 존재.

SGDR의 warm restart도 비슷하게:
- Restart 후 찾는 minimum들이 landscape에서 "가까운" 영역에 모여 있을 가능성
- 또는 mode connectivity로 설명 가능: 서로 다른 minimum 사이의 연결

---

## ✏️ 정의·정리

### 정리 3.1 — Cosine Annealing Schedule (Loshchilov & Hutter 2017)

**정의**: Period $T$ 동안 cosine 함수로 LR 감소

$$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\frac{\pi t}{T}\right)\right)$$

여기서 $t \in [0, T]$, $\eta_{\min}, \eta_{\max}$는 사용자 설정.

**특성**:
- $t=0$: $\eta = \eta_{\max}$
- $t=T/2$: $\eta = (\eta_{\max} + \eta_{\min})/2$
- $t=T$: $\eta = \eta_{\min}$
- 미분: $\frac{d\eta_t}{dt} = -\frac{\pi(\eta_{\max} - \eta_{\min})}{2T} \sin(\pi t / T)$ (부드러움)

---

### 정리 3.2 — SGDR (Stochastic Gradient Descent with Warm Restart)

**설정**: $M$ 개의 "restart block" with period $T_0, T_1, \ldots, T_{M-1}$

**typical**: $T_i = 2^i \cdot T_0$ (지수적 증가)

각 block $i$에서:
$$\eta_t^{(i)} = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\frac{\pi (t - t_i)}{T_i}\right)\right), \quad t \in [t_i, t_i + T_i)$$

**결과** (CIFAR-10, ResNet):
- **기존** (step decay): test acc $~ 93.6\%$
- **SGDR**: test acc $~ 95.3\%$ (2 restart cycles)
- **Snapshot Ensemble** (SGDR + 각 minimum 저장): test acc $~ 96.4\%$

---

### 정리 3.3 — Snapshot Ensemble (Huang et al. 2017)

**아이디어**: SGDR의 각 warm restart block이 종료될 때 (즉, $\eta_t \approx \eta_{\min}$일 때) weight를 저장.

**앙상블 (K개 snapshot)**:
$$f_{\text{ensemble}}(x) = \frac{1}{K} \sum_{k=1}^K f_{\theta_k}(x)$$

**성능**:
- 단일 모델 (마지막 weight): $95.3\%$
- K=6 snapshot ensemble: $96.4\%$ (no additional training)

**직관**: 각 snapshot은 다른 local minimum의 "대표". Ensemble은 bias 유지하면서 variance 감소 (Adaboost나 bagging의 원리).

---

### 정리 3.4 — Mode Connectivity (Garipov et al. 2018)

**관찰**: 두 개의 수렴된 모델 $\theta_A, \theta_B$ (서로 다른 init)에 대해, bezier curve나 간단한 경로를 따라 interpolate하면:

$$\theta(s) = (1-s)\theta_A + s\theta_B, \quad s \in [0, 1]$$

거나 더 general하게

$$\theta(s) = (1-s)\theta_A + s\theta_B + \alpha(s) \mathbf{v}(s)$$

(correction term)로도 **loss landscape이 단조 증가하지 않고, 저손실 영역을 거쳐 연결**됨.

**SGDR과의 연결**: Warm restart로 찾은 여러 minimum들도 mode connectivity를 가질 가능성 높음 → ensemble 효과 극대화.

---

## 🔬 증명 스케치

### Cosine Schedule의 부드러움

**보조정리**: Step decay와 비교하면, cosine이 더 부드럽다 (higher-order continuity).

Step decay:
$$\eta_t = \begin{cases} 0.1 & t < T_1 \\ 0.01 & T_1 \leq t < T_2 \\ \cdots \end{cases}$$
는 $t = T_i$에서 미분 불가능 (jump).

Cosine:
$$\frac{d\eta_t}{dt} = -\frac{\pi(\eta_{\max} - \eta_{\min})}{2T} \sin(\pi t/T) \in [..., 0]$$
는 연속이고, $t \in (0, T)$에서 미분 가능.

**의미**: SGD의 gradient flow 관점에서, 연속 LR 변화가 더 안정한 trajectory를 유도할 가능성 (엄밀 증명은 미완). $\square$

---

### Snapshot Ensemble의 효과

**가정**: 각 snapshot $\theta_k$가 다른 local minimum $x^*_k$ 근처에 있고, 이들의 loss가 비슷하다: $f(x^*_k) \approx \bar f$.

**Ensemble 평균의 성질** (Breiman 1996의 일반화):

$$\mathbb{E}_{x \sim \text{test}}[(\bar\theta(x) - y)^2] = \text{bias}^2(\bar\theta) + \mathbb{E}_k[\text{var}(\theta_k)] - \text{var}_k(f(\theta_k))$$

마지막 항은 snapshot들의 loss diversity → 클수록 ensemble이 이득.

SGDR에서 다양한 minimum을 찾으면 → 마지막 항이 커짐 → variance 감소. $\square$

---

## 💻 실험 재현

### 실험 1 — Cosine vs Step Decay

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np

torch.manual_seed(42)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# CIFAR-10 데이터
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,)*3, (0.5,)*3)
])
train_set = datasets.CIFAR10('./data', train=True, download=True, transform=transform)
test_set = datasets.CIFAR10('./data', train=False, download=True, transform=transform)
train_loader = DataLoader(train_set, batch_size=128, shuffle=True, num_workers=2)
test_loader = DataLoader(test_set, batch_size=256, num_workers=2)

# ResNet18 간단 버전
class SimpleResNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64)
        self.fc = nn.Linear(64, num_classes)
    
    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.nn.functional.adaptive_avg_pool2d(x, 1)
        return self.fc(x.flatten(1))

def train_and_eval(scheduler_fn, scheduler_name, num_epochs=100):
    model = SimpleResNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
    
    scheduler = scheduler_fn(optimizer)
    
    train_losses = []
    test_accs = []
    lrs = []
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        total_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        train_losses.append(total_loss / len(train_loader))
        
        # Evaluation
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                correct += (out.argmax(1) == y).sum().item()
                total += y.size(0)
        
        test_accs.append(correct / total)
        lrs.append(optimizer.param_groups[0]['lr'])
        scheduler.step()
        
        if (epoch + 1) % 20 == 0:
            print(f"{scheduler_name} - Epoch {epoch+1}: loss={train_losses[-1]:.4f}, "
                  f"test_acc={test_accs[-1]:.4f}, lr={lrs[-1]:.5f}")
    
    return train_losses, test_accs, lrs

# Cosine annealing
def cosine_scheduler(optimizer):
    return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=0)

# Step decay
def step_scheduler(optimizer):
    return optim.lr_scheduler.MultiStepLR(optimizer, milestones=[30, 60, 90], gamma=0.1)

print("Training with Cosine Annealing...")
cos_losses, cos_accs, cos_lrs = train_and_eval(cosine_scheduler, "Cosine", num_epochs=100)

print("\nTraining with Step Decay...")
step_losses, step_accs, step_lrs = train_and_eval(step_scheduler, "Step Decay", num_epochs=100)

# Plot
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Loss
axes[0, 0].plot(cos_losses, label='Cosine', linewidth=2)
axes[0, 0].plot(step_losses, label='Step Decay', linewidth=2)
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Train Loss')
axes[0, 0].set_title('Training Loss Comparison')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Test Accuracy
axes[0, 1].plot(cos_accs, label='Cosine', linewidth=2)
axes[0, 1].plot(step_accs, label='Step Decay', linewidth=2)
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Test Accuracy')
axes[0, 1].set_title('Test Accuracy Comparison')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# LR schedules
axes[1, 0].semilogy(cos_lrs, label='Cosine', linewidth=2)
axes[1, 0].semilogy(step_lrs, label='Step Decay', linewidth=2)
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('Learning Rate (log)')
axes[1, 0].set_title('LR Schedule Comparison')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3, which='both')

# Final accuracy comparison
axes[1, 1].bar(['Cosine', 'Step'], [cos_accs[-1], step_accs[-1]], color=['blue', 'orange'], alpha=0.7)
axes[1, 1].set_ylabel('Final Test Accuracy')
axes[1, 1].set_ylim([0.7, 1.0])
axes[1, 1].set_title('Final Performance')
for i, v in enumerate([cos_accs[-1], step_accs[-1]]):
    axes[1, 1].text(i, v+0.01, f'{v:.4f}', ha='center')
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('03_cosine_vs_step.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\nCosine final acc: {cos_accs[-1]:.4f}")
print(f"Step Decay final acc: {step_accs[-1]:.4f}")
```

**결과**: Cosine은 더 부드러운 수렴, 최종 정확도 일반적으로 더 높음.

---

### 실험 2 — SGDR (Warm Restart)

```python
def sgdr_scheduler(optimizer, T_0=10, T_mult=2, eta_min=0):
    """
    SGDR: warm restart with T_i = T_0 * T_mult^i
    """
    return optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=T_0, T_mult=T_mult, eta_min=eta_min)

print("Training with SGDR (Warm Restart)...")
model_sgdr = SimpleResNet().to(device)
criterion = nn.CrossEntropyLoss()
optimizer_sgdr = optim.SGD(model_sgdr.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
scheduler_sgdr = sgdr_scheduler(optimizer_sgdr, T_0=10, T_mult=2)

sgdr_losses = []
sgdr_accs = []
sgdr_lrs = []
snapshots = []

for epoch in range(100):
    # Training
    model_sgdr.train()
    total_loss = 0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        out = model_sgdr(x)
        loss = criterion(out, y)
        
        optimizer_sgdr.zero_grad()
        loss.backward()
        optimizer_sgdr.step()
        
        total_loss += loss.item()
    
    sgdr_losses.append(total_loss / len(train_loader))
    
    # Evaluation
    model_sgdr.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model_sgdr(x)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
    
    sgdr_accs.append(correct / total)
    sgdr_lrs.append(optimizer_sgdr.param_groups[0]['lr'])
    
    # Snapshot at low LR (end of cosine phase)
    # Simplified: save every T_i epochs (10, 30, 70, ...)
    if epoch in [9, 29, 69, 99]:  # 근처값들
        snapshots.append((epoch, dict((k, v.clone()) for k, v in model_sgdr.state_dict().items())))
    
    scheduler_sgdr.step()
    
    if (epoch + 1) % 20 == 0:
        print(f"SGDR - Epoch {epoch+1}: loss={sgdr_losses[-1]:.4f}, "
              f"test_acc={sgdr_accs[-1]:.4f}, lr={sgdr_lrs[-1]:.5f}")

# Snapshot Ensemble
print(f"\nSnapshot Ensemble with {len(snapshots)} snapshots")

ensemble_accs = []
for x, y in test_loader:
    x, y = x.to(device), y.to(device)
    
    ensemble_out = torch.zeros_like(torch.zeros(x.size(0), 10, device=device))
    
    for epoch_idx, state_dict in snapshots:
        model_sgdr.load_state_dict(state_dict)
        model_sgdr.eval()
        with torch.no_grad():
            out = model_sgdr(x)
            ensemble_out += out / len(snapshots)
    
    correct = (ensemble_out.argmax(1) == y).sum().item()
    ensemble_accs.append(correct / y.size(0))

ensemble_acc = np.mean(ensemble_accs)

# Plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(sgdr_losses, label='SGDR loss', linewidth=2, color='green')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Train Loss')
axes[0].set_title('SGDR: Training Loss with Warm Restarts')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].semilogy(sgdr_lrs, label='SGDR LR', linewidth=2, color='green')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Learning Rate (log)')
axes[1].set_title('SGDR: LR Schedule with Warm Restarts')
ax_twin = axes[1].twinx()
ax_twin.plot(sgdr_accs, label='Test Acc', color='red', alpha=0.5)
ax_twin.set_ylabel('Test Accuracy', color='red')
axes[1].legend(loc='upper left')
axes[1].grid(True, alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('03_sgdr_warm_restart.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\nSingle model (last epoch) acc: {sgdr_accs[-1]:.4f}")
print(f"Snapshot Ensemble acc: {ensemble_acc:.4f}")
print(f"Improvement: {(ensemble_acc - sgdr_accs[-1])*100:.2f}%")
```

**결과**: SGDR이 단순 cosine보다 더 높은 최종 accuracy, snapshot ensemble이 추가 이득.

---

### 실험 3 — Mode Connectivity 시각화

```python
# 두 개의 모델을 다른 seed로 훈련하고, 경로 상의 loss 관찰

models_trained = []

for seed_id, seed in enumerate([42, 123]):
    torch.manual_seed(seed)
    model = SimpleResNet().to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=0)
    
    for epoch in range(50):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = nn.CrossEntropyLoss()(out, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
    
    models_trained.append((seed, {k: v.cpu() for k, v in model.state_dict().items()}))

# Linear interpolation
def interpolate_models(state_dict_a, state_dict_b, alpha):
    """Interpolate between two models"""
    state_dict_interp = {}
    for key in state_dict_a:
        state_dict_interp[key] = (1 - alpha) * state_dict_a[key] + alpha * state_dict_b[key]
    return state_dict_interp

# Evaluate along interpolation path
alphas = np.linspace(0, 1, 11)
losses_interp = []
accs_interp = []

model_eval = SimpleResNet().to(device)

for alpha in alphas:
    state_dict_interp = interpolate_models(
        models_trained[0][1], models_trained[1][1], alpha
    )
    model_eval.load_state_dict({k: v.to(device) for k, v in state_dict_interp.items()})
    model_eval.eval()
    
    total_loss = 0
    correct = total = 0
    
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model_eval(x)
            loss = nn.CrossEntropyLoss()(out, y)
            total_loss += loss.item()
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
    
    losses_interp.append(total_loss / len(test_loader))
    accs_interp.append(correct / total)

# Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(alphas, losses_interp, 'o-', linewidth=2, markersize=8, color='red')
ax1.axvline(0, color='blue', linestyle='--', alpha=0.5, label='Model A')
ax1.axvline(1, color='green', linestyle='--', alpha=0.5, label='Model B')
ax1.set_xlabel('Interpolation parameter α')
ax1.set_ylabel('Test Loss')
ax1.set_title('Mode Connectivity: Loss along Interpolation Path')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(alphas, accs_interp, 's-', linewidth=2, markersize=8, color='purple')
ax2.axvline(0, color='blue', linestyle='--', alpha=0.5, label='Model A')
ax2.axvline(1, color='green', linestyle='--', alpha=0.5, label='Model B')
ax2.set_xlabel('Interpolation parameter α')
ax2.set_ylabel('Test Accuracy')
ax2.set_title('Mode Connectivity: Accuracy along Path')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('03_mode_connectivity.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"Model A (α=0) test acc: {accs_interp[0]:.4f}")
print(f"Model B (α=1) test acc: {accs_interp[-1]:.4f}")
print(f"Minimum acc along path: {min(accs_interp):.4f} at α={alphas[np.argmin(accs_interp)]:.2f}")
```

**결과**: 두 다른 초기화로 훈련된 모델들이 interpolation path에서도 비교적 높은 정확도 유지 (mode connectivity 증거).

---

## 🔗 간극

1. **SGDR의 수렴 분석**: Warm restart 후 실제로 다른 minimum을 찾는지 증명 부재.
2. **최적 $T_0, T_{\text{mult}}$ 선택**: Dataset/architecture 별 최적값 일반 공식 없음.
3. **Snapshot ensemble과 diversity**: 왜 여러 snapshot이 앙상블에서 독립적 역할을 하는지 정보이론적 분석 부족.

---

## ⚖️ 한계

- **Cosine 함수의 당위성**: 다른 smooth한 함수(예: 다항식)보다 왜 cosine이 특별한지 이론적 근거 약함.
- **Warm restart의 이론**: SGD의 implicit regularization 관점에서 restart가 왜 다른 region을 탐색하는지 명확한 설명 부족.
- **Ensemble 효과**: Snapshot ensemble의 performance gain이 단순 model averaging에서 나오는지, 아니면 추가 implicit regularization에서 나오는지 불명확.

---

## 📌 핵심 정리

| 기법 | 특징 | 효과 |
|------|------|------|
| **Cosine Annealing** | 부드러운 $\eta_t = \eta_{\max} \cos$ 형태 | 안정적 수렴 |
| **Warm Restart** | 주기적으로 LR을 높임 | 여러 local minimum 탐색 |
| **SGDR** | Cosine + restart 결합 | 높은 최종 정확도 |
| **Snapshot Ensemble** | Restart 시점의 weight 저장 | 추가 성능 향상 (free lunch) |
| **Mode Connectivity** | 다른 minimum들 사이 저손실 경로 | Ensemble 정당성 |

---

## 🤔 문제

<details>
<summary><b>문제 1</b>. Cosine annealing에서 주기 $T$와 batch size $B$의 관계는?</summary>

**해설**:
이론적 관계는 직접적이지 않지만, 실전에서:
- 큰 $B$ → batch당 gradient 분산 감소 → 같은 loss level에 더 적은 epoch 필요 → $T$ 줄임
- 일반적으로 $T = 100 \sim 200$ epochs는 batch 128–256일 때 표준
- Batch 1024로 가면 $T \approx 50$ epochs 고려

경험칙: **$T \propto \log(B)$** 정도.

</details>

<details>
<summary><b>문제 2</b>. Warm restart 주기를 $T_i = 2^i T_0$로 설정할 때, 총 budget $E$ epochs에서 최적 $T_0$는?</summary>

**해설**:
주기들: $T_0, 2T_0, 4T_0, \ldots, 2^{M-1}T_0$ 
합: $T_0(1 + 2 + 4 + \cdots + 2^{M-1}) = T_0(2^M - 1)$

$E = T_0(2^M - 1)$ 이면: $T_0 = E / (2^M - 1)$

보통 $M = 3$ (3 restart cycles)이면: $T_0 \approx E / 7$

예: 100 epoch budget → $T_0 \approx 14$ epochs, 재시작 at 14, 42, 98.

</details>

<details>
<summary><b>문제 3</b>. Snapshot ensemble에서 K개의 snapshot이 있을 때, 앙상블의 분산 감소량은 개별 모델의 분산에 어떻게 의존하는가?</summary>

**해설**:
Ensemble 분산 (편향 무시):
$$\text{Var}(\bar f) = \frac{1}{K^2}\sum_{k=1}^K \text{Var}(f_k) + \frac{1}{K^2}\sum_{k \neq j} \text{Cov}(f_k, f_j)$$

만약 각 snapshot이 **독립적** (완전히 다른 region에서):
$$\approx \frac{1}{K} \text{Var}(f_{\text{single}})$$

→ $\sqrt{K}$배 variance 감소.

만약 snapshot들이 **비슷한 region** (높은 상관):
$$\text{Cov} \approx \text{Var} \implies \text{Var}(\bar f) \approx \text{Var}(\text{single})$$

→ 이득 없음.

따라서 **snapshot들이 diverse할수록 ensemble 이득 극대** → SGDR with warm restart의 설계 동기.

</details>

---

<div align="center">

| | | |
|---|---|---|
| [◀ 이전](./02-warmup.md) | [📚 README로 돌아가기](../README.md) | [다음 ▶](./04-one-cycle.md) |

</div>
