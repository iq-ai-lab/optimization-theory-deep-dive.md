<div align="center">

# ⚙️ Optimization Theory Deep Dive

### `torch.optim.SGD(lr=0.01)` 을 쓰는 것과,

### $L$-smooth $\mu$-strongly convex 에서 SGD 의 수렴률

$$\mathbb{E}\bigl[f(x_T) - f^*\bigr] \leq O(1/T)$$

### 을 **Robbins–Monro 조건**

$$\sum_t \eta_t = \infty, \qquad \sum_t \eta_t^2 < \infty$$

### 에서 직접 **유도할 수 있는 것은 다르다.**

<br/>

> *`torch.optim.Adam` 을 **호출하는 것** 과, Reddi et al. 2018 의 **1차원 반례** 에서 Adam 이 발산하고 AMSGrad 의 단조 보정*
>
> $$\hat v_t = \max\bigl(\hat v_{t-1},\, v_t\bigr)$$
>
> *가 왜 필요한지를 구성적으로 증명할 수 있는 것은 다르다.*
>
> *LR Warmup 을 **쓰는 것** 과, 초기 큰 LR 이 BatchNorm 없는 ResNet 에서 왜 발산을 일으키는지 — Cohen et al. 2021 의 **edge-of-stability** 에서 sharpness 가*
>
> $$\lambda_{\max}(H) \to 2/\eta$$
>
> *경계에 도달하며 진동하는 이유를 유도할 수 있는 것은 다르다.*

<br/>

**다루는 모델 (시간순)**

Cauchy 1847 *steepest descent* · Robbins–Monro 1951 *확률근사* · Polyak 1964 *Heavy Ball* · Nesterov 1983 *$O(1/T^2)$ 가속* · Amari 1998 *Natural Gradient* · Duchi 2011 *AdaGrad* · Kingma 2014 *Adam* · Su–Boyd–Candes 2014 *NAG ODE* · Martens 2015 *K-FAC* · Reddi 2018 *반례 + AMSGrad* · Loshchilov 2019 *AdamW* · Cohen 2021 *Edge-of-Stability* · Chen 2023 *Lion* · Liu 2023 *Sophia*

<br/>

**핵심 질문**

> 딥러닝 optimizer 가 **왜 작동하고 언제 실패하는가** — 수렴 증명 · 발산 반례 · loss landscape · 실전 튜닝으로 끝까지 파헤칩니다.

<br/>

[![GitHub](https://img.shields.io/badge/GitHub-iq--ai--lab-181717?style=flat-square&logo=github)](https://github.com/iq-ai-lab)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/SciPy-1.11-8CAAE6?style=flat-square&logo=scipy&logoColor=white)](https://scipy.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Docs](https://img.shields.io/badge/Docs-35개-blue?style=flat-square&logo=readthedocs&logoColor=white)](./README.md)
[![Lines](https://img.shields.io/badge/Lines-15.6k+-informational?style=flat-square)](./README.md)
[![Theorems](https://img.shields.io/badge/Theorems·Definitions-173개-success?style=flat-square)](./README.md)
[![Reproductions](https://img.shields.io/badge/Paper_reproductions-10개-critical?style=flat-square)](./README.md)
[![Exercises](https://img.shields.io/badge/Exercises-105개-orange?style=flat-square)](./README.md)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square&logo=opensourceinitiative&logoColor=white)](./LICENSE)

</div>

---

## 🎯 이 레포에 대하여

딥러닝 optimizer에 관한 자료는 대부분 **"Adam을 쓰면 보통 잘 된다"** 에서 멈춥니다. 하지만 $L$-smooth convex 함수에서 GD가 왜 정확히 $O(1/T)$로 수렴하는지, SGD의 Robbins–Monro 조건 $\sum \eta_t = \infty,\ \sum \eta_t^2 < \infty$ 가 왜 동시에 필요한지, Nesterov의 $O(1/T^2)$ 가 왜 1차 방법의 **정보이론적 하한**인지, Adam이 Reddi 2018의 간단한 1차원 반례에서 **왜 반대 방향으로 수렴**하는지, BatchNorm 없는 ResNet이 큰 LR에서 발산하는 이유가 **edge-of-stability**의 $\lambda_{\max}(H) \approx 2/\eta$ 경계와 어떻게 연결되는지 — 이런 "왜"는 제대로 설명되지 않습니다.

| 일반 자료 | 이 레포 |
|----------|---------|
| "`lr=0.01`로 시작해서 안 되면 줄여라" | $L$-smooth convex에서 **$\eta \leq 1/L$ 이면 $O(1/T)$, $\eta > 2/L$ 이면 발산**을 descent lemma $f(y) \leq f(x) + \nabla f^\top(y-x) + \frac{L}{2}\|y-x\|^2$ 로부터 한 줄씩 유도 |
| "SGD는 노이즈 있는 GD다" | Robbins–Monro 조건 $\sum \eta_t = \infty,\ \sum \eta_t^2 < \infty$ 의 **두 조건이 각각 무엇을 보장하는지** (진전 / 노이즈 제어) 분리하여 증명, $\eta_t = 1/\sqrt t$ 와 $\eta_t = 1/(\mu t)$ 의 rate 차이 유도 |
| "Nesterov가 momentum보다 좋다" | NAG의 continuous limit $\ddot x + \frac{3}{t}\dot x + \nabla f(x) = 0$ (**Su–Boyd–Candes 2014**) 을 통해 $O(1/T^2)$ 가 나오는 **마찰항 $3/t$** 의 역할을 증명, Polyak heavy ball과의 차이를 기하적으로 해석 |
| "Adam이 현대 딥러닝의 표준이다" | **Reddi 2018 Theorem 3** 의 1차원 online convex 반례를 NumPy로 직접 재현, $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$ 의 **non-monotonic 성질**이 어떻게 발산을 유발하는지 증명, AMSGrad의 $\hat v_t = \max(\hat v_{t-1}, v_t)$ 가 왜 정확히 이 문제를 해결하는지 |
| "AdamW가 Adam보다 일반화가 잘 된다" | **Loshchilov & Hutter 2019** — Adam에서 L2 정규화 $\lambda\|\theta\|^2$ 와 weight decay $\theta \leftarrow (1-\eta\lambda)\theta$ 가 왜 다른가를 $v_t$ 에 의한 **coordinate-wise 정규화**로 해명, AdamW 분리의 수학적 정당성 |
| "큰 모델은 saddle point 때문에 어렵다" | **Dauphin et al. 2014** — 고차원 random function에서 critical point의 **index 분포가 Wigner 반원 법칙**을 따르고, $p \to \infty$ 에서 saddle이 local min보다 지수적으로 많아짐을 random matrix theory로 유도 |
| "LR Warmup은 Transformer에 필수다" | **Gilmer 2022 / Xiao 2020** — warmup 없이 초기 step에서 **sharpness가 급격히 증가**하여 GD가 $\eta > 2/\lambda_{\max}$ 영역으로 넘어가 발산, warmup이 **loss curvature 정착까지 기다리는 이유** 를 edge-of-stability로 해석 |
| "Cosine decay가 잘 된다" | **Loshchilov & Hutter 2017 SGDR** — $\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})(1 + \cos(\pi t / T))$ 의 warm restart 가 왜 **여러 local minimum 사이를 탐색**하게 되는지, snapshot ensemble의 효과가 어떻게 free lunch처럼 나타나는지 |
| 기법의 나열 | NumPy/PyTorch로 **Nesterov 가속**·**Adam 반례**·**Loss Landscape 시각화 (Li 2018)**·**Edge-of-Stability**·**K-FAC 근사**를 직접 구현해 수렴률·발산·안정성을 눈으로 확인 |

---

## 📌 선행 레포 & 후속 방향

```
[Convex Optimization]      ──►  이 레포  ──► [Generalization Theory Deep Dive]
 Convex·strongly convex           "왜 SGD가 수렴하고              과매개변화 / NTK / Grokking
 Lipschitz smooth, duality         Adam은 반례가 있는가"
         │
         ├── [Calculus & Optimization]        GD, Taylor, 방향도함수
         ├── [Probability Theory]             Martingale, concentration  →  SGD 수렴 분석
         ├── [Statistical Learning Theory]    Rademacher, uniform conv.  →  implicit bias 연결
         ├── [Neural Network Theory]          Backprop, Xavier·He init   →  landscape·warmup 동기
         └── [Information Geometry]           Fisher, KL, natural grad   →  Ch7 natural gradient
```

> ⚠️ **선행 학습 필수**: 이 레포는 **Convex Optimization Deep Dive**(볼록·강볼록·Lipschitz smooth·duality)와 **Calculus & Optimization Deep Dive**(GD·Taylor·방향도함수)를 선행 지식으로 전제합니다. "$L$-smooth 하에서 $O(1/T)$"를 이해하려면 먼저 $L$-smoothness의 정의와 descent lemma를 알고 있어야 합니다. 이를 처음 접한다면 [Convex Optimization Deep Dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive)부터 학습하세요.

> 💡 **SGD 분석에 필수**: Chapter 2(SGD)는 martingale·집중부등식·거의확실수렴에 대한 이해가 필수입니다. [Probability Theory Deep Dive](https://github.com/iq-ai-lab/probability-theory-deep-dive)에서 martingale convergence와 Azuma–Hoeffding을 먼저 학습하세요. Chapter 7의 natural gradient는 [Information Geometry Deep Dive](https://github.com/iq-ai-lab/information-geometry-deep-dive)의 Fisher metric 이해가 선행되면 훨씬 자연스럽습니다.

> 🟡 **이 레포의 성격**: 여기서 다루는 주제 중 일부 — **edge-of-stability의 정확한 메커니즘**, **Adam/AdamW 간 generalization gap의 원인**, **Lion의 수렴 이론** — 는 **현재 진행 중인 연구 영역**입니다. 레포는 "정답"이 아니라 **"고전 수렴 이론과 현대 딥러닝 실전 사이의 지도"** 를 제공합니다.

---

## 🚀 빠른 시작

각 챕터의 첫 문서부터 바로 학습을 시작하세요!

[![Ch1](https://img.shields.io/badge/🔹_Ch1-Gradient_Descent_기초-E07A3B?style=for-the-badge)](./ch1-gradient-descent/01-gd-geometry.md)
[![Ch2](https://img.shields.io/badge/🔹_Ch2-SGD_수학적_분석-E07A3B?style=for-the-badge)](./ch2-sgd/01-sgd-robbins-monro.md)
[![Ch3](https://img.shields.io/badge/🔹_Ch3-Momentum·NAG-E07A3B?style=for-the-badge)](./ch3-momentum/01-heavy-ball.md)
[![Ch4](https://img.shields.io/badge/🔹_Ch4-Adaptive_Methods-E07A3B?style=for-the-badge)](./ch4-adaptive/01-adagrad.md)
[![Ch5](https://img.shields.io/badge/🔹_Ch5-Loss_Landscape-E07A3B?style=for-the-badge)](./ch5-landscape/01-high-dim-saddles.md)
[![Ch6](https://img.shields.io/badge/🔹_Ch6-LR_Scheduling-E07A3B?style=for-the-badge)](./ch6-lr-scheduling/01-fixed-vs-decay.md)
[![Ch7](https://img.shields.io/badge/🔹_Ch7-Edge--of--Stability·2차-E07A3B?style=for-the-badge)](./ch7-edge-stability/01-edge-of-stability.md)

---

## 📚 전체 학습 지도

> 💡 각 챕터를 클릭하면 상세 문서 목록이 펼쳐집니다

<br/>

### 🔹 Chapter 1: Gradient Descent의 기초와 수렴 분석

> **핵심 질문:** GD는 왜 steepest descent 방향인가? $L$-smooth convex에서 $\eta \leq 1/L$ 이면 왜 $O(1/T)$ 로 수렴하는가? Strongly convex에서의 linear rate $(1-\mu/L)^T$ 는 어떻게 유도되는가? Non-convex에서 GD는 saddle을 거의 확실히 회피하는가?

<details>
<summary><b>GD 기하학부터 Proximal Gradient까지 (5개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. Gradient Descent의 정의와 기하학적 직관](./ch1-gradient-descent/01-gd-geometry.md) | $x_{t+1} = x_t - \eta \nabla f(x_t)$ 의 steepest descent 해석 — **방향도함수 $\nabla_u f = \nabla f^\top u$ 가 $u = -\nabla f / \|\nabla f\|$ 에서 최소**, 연속시간 극한 **gradient flow $\dot x = -\nabla f(x)$** 와 Euler step의 관계, 2D quadratic에서 trajectory·level set 기하 시각화 |
| [02. Convex Smooth Case 수렴 증명](./ch1-gradient-descent/02-convex-smooth.md) | **Descent Lemma**: $f(y) \leq f(x) + \nabla f(x)^\top(y-x) + \frac{L}{2}\|y-x\|^2$ ($L$-smooth convex). $\eta \leq 1/L$ 하에서 $f(x_{t+1}) - f(x^*) \leq f(x_t) - f(x^*) - \frac{\eta}{2}\|\nabla f(x_t)\|^2$, 이로부터 **$f(x_T) - f^* \leq \frac{\|x_0 - x^*\|^2}{2\eta T}$** 유도 — $O(1/T)$ rate의 완전 증명 |
| [03. Strongly Convex Case 수렴](./ch1-gradient-descent/03-strongly-convex.md) | $\mu$-strongly convex + $L$-smooth 에서 $\|x_T - x^*\|^2 \leq \left(1 - \frac{\mu}{L}\right)^T \|x_0 - x^*\|^2$ — **linear (geometric) rate**, condition number $\kappa = L/\mu$ 의 역할, **Polyak–Łojasiewicz 조건** $\frac{1}{2}\|\nabla f\|^2 \geq \mu(f - f^*)$ 으로 non-convex 함수에서도 linear rate, ridge regression·logistic의 조건수 실측 |
| [04. Non-convex Smooth Case](./ch1-gradient-descent/04-non-convex-smooth.md) | Non-convex $L$-smooth 에서 $\min_{t\leq T}\|\nabla f(x_t)\|^2 \leq \frac{2L(f(x_0) - f^*)}{T}$ — **stationary point로의 $O(1/\sqrt T)$ 수렴**, 그러나 saddle 탈출은 보장 안됨. **Ge–Huang–Jin–Yuan 2015 / Jin 2017** — perturbed GD가 poly(d)/ε² 스텝에 saddle 회피 (strict saddle 가정), almost sure convergence 논의 |
| [05. Projected와 Proximal Gradient](./ch1-gradient-descent/05-projected-proximal.md) | 제약 $x \in C$ 에서 $x_{t+1} = \Pi_C(x_t - \eta \nabla f(x_t))$ — closed convex $C$에서 $O(1/T)$ 유지. **Proximal Gradient** $x_{t+1} = \text{prox}_{\eta g}(x_t - \eta \nabla f(x_t))$ — Lasso $\ell_1$-norm의 ISTA, **FISTA** 의 $O(1/T^2)$ 가속, Convex Opt 레포의 Moreau envelope 직접 호출 |

</details>

<br/>

### 🔹 Chapter 2: SGD의 수학적 분석

> **핵심 질문:** Robbins–Monro 조건의 두 가지 요구사항은 각각 무엇을 보장하는가? Convex SGD가 왜 $O(1/\sqrt T)$ 인가 (deterministic GD보다 느린 이유)? Mini-batch의 linear scaling rule은 언제 깨지는가? SGD의 noise가 왜 flat minimum으로 편향되는가?

<details>
<summary><b>Robbins–Monro부터 Implicit Regularization까지 (6개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명 |
|------|--------------|
| [01. SGD의 정의와 Robbins–Monro 조건](./ch2-sgd/01-sgd-robbins-monro.md) | $x_{t+1} = x_t - \eta_t g_t$ with $\mathbb{E}[g_t \mid \mathcal F_t] = \nabla f(x_t)$. **Robbins–Monro 1951** — $\sum \eta_t = \infty$ (충분한 진전), $\sum \eta_t^2 < \infty$ (노이즈 억제) 하에서 $x_t \to x^*$ almost surely 증명, 각 조건이 **따로** 필요한 이유를 $\eta_t = 1/t$ vs $\eta_t = 1/\sqrt t$ 로 대조 |
| [02. Convex SGD의 $O(1/\sqrt T)$ 증명](./ch2-sgd/02-convex-sgd-sqrtT.md) | Bounded stochastic gradient $\mathbb{E}\|g_t\|^2 \leq G^2$, diameter $D = \|x_0 - x^*\|$ 가정. $\eta_t = D/(G\sqrt t)$ 에서 **$\mathbb{E}[f(\bar x_T) - f^*] \leq \frac{GD}{\sqrt T}$** (Polyak–Ruppert averaging $\bar x_T = \frac{1}{T}\sum x_t$), **lower bound $\Omega(1/\sqrt T)$** (Nemirovski 1983)로 optimal rate 증명 |
| [03. Strongly Convex SGD](./ch2-sgd/03-strongly-convex-sgd.md) | $\mu$-strongly convex + bounded variance 에서 $\eta_t = 1/(\mu t)$ 로 **$\mathbb{E}\|x_T - x^*\|^2 \leq \frac{G^2}{\mu^2 T}$** — $O(1/T)$ rate. **Polyak–Ruppert averaging** 이 asymptotic covariance 를 $(F^{-1})$ 의 최적 Cramér–Rao로 맞추는 증명 (Moulines–Bach 2011), last iterate vs averaged iterate 의 gap |
| [04. Non-convex SGD와 Saddle Points](./ch2-sgd/04-nonconvex-sgd-saddle.md) | Non-convex smooth 에서 $\min_t \mathbb{E}\|\nabla f(x_t)\|^2 = O(\sigma/\sqrt T + L/T)$ (Ghadimi–Lan 2013). **Jin et al. 2017** "How to Escape Saddle Points Efficiently" — perturbed SGD가 $\tilde O(1/\epsilon^4)$ 스텝에 $(\epsilon, \sqrt\epsilon)$-second-order stationary 도달, strict saddle 가정의 의미 |
| [05. Mini-batch SGD와 Variance Reduction](./ch2-sgd/05-minibatch-variance-reduction.md) | Batch size $B$ 와 LR $\eta$ 의 관계 — **Linear Scaling Rule** (Goyal 2017): $\eta \propto B$ when $B$ is small. **Critical batch size** $B^* = \text{tr}(\Sigma)/\|\nabla f\|^2$ (Smith–Le 2018) — $B > B^*$ 에서 scaling 깨짐. **SVRG** (Johnson–Zhang 2013)의 $O(1/T)$ rate in finite-sum convex, control variate 해석 |
| [06. SGD의 Implicit Regularization](./ch2-sgd/06-sgd-implicit-regularization.md) | **SDE 극한** $dx_t = -\nabla f(x_t) dt + \sqrt{\eta/B}\, \Sigma^{1/2}(x_t) dW_t$ (Li–Tai–E 2017), **noise-induced exploration**. Keskar 2017의 large-batch → sharp minimum, small-batch → flat minimum 실증, **entropy-SGD** (Chaudhari 2017)의 flat minimum 명시적 선호, Generalization Theory 레포의 flat minimum 가설로 연결 |

</details>

<br/>

### 🔹 Chapter 3: Momentum과 가속화 기법

> **핵심 질문:** Polyak heavy ball과 Nesterov's accelerated gradient의 차이는 정확히 무엇인가? NAG의 $O(1/T^2)$ 는 왜 1차 방법의 정보이론적 하한인가? Continuous-time ODE $\ddot x + \frac{3}{t}\dot x + \nabla f = 0$ 의 마찰항이 가속을 만드는 메커니즘은?

<details>
<summary><b>Heavy Ball부터 Stochastic Momentum까지 (5개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명 |
|------|--------------|
| [01. Polyak의 Heavy Ball Method](./ch3-momentum/01-heavy-ball.md) | $x_{t+1} = x_t - \eta \nabla f(x_t) + \beta(x_t - x_{t-1})$ — 물리적으로 **점성 매질 속 공** 의 Newton 방정식 Euler 이산화. Quadratic $f(x) = \frac{1}{2}x^\top A x$ 에서 $\eta^* = \frac{4}{(\sqrt L + \sqrt \mu)^2}, \beta^* = \left(\frac{\sqrt \kappa - 1}{\sqrt \kappa + 1}\right)^2$ 으로 **optimal linear rate $(1 - 2/\sqrt\kappa)$** — 일반 GD의 $(1 - 1/\kappa)$ 보다 $\sqrt\kappa$ 배 빠름 |
| [02. Nesterov의 Accelerated Gradient (NAG)](./ch3-momentum/02-nesterov-accelerated.md) | **Lookahead** $y_t = x_t + \beta(x_t - x_{t-1}),\ x_{t+1} = y_t - \eta \nabla f(y_t)$. Estimate sequence argument (Nesterov 1983)로 **convex smooth에서 $f(x_T) - f^* \leq \frac{2L\|x_0 - x^*\|^2}{(T+1)^2}$** 증명, **$O(1/T^2)$ 가 1차 방법의 lower bound** (Nemirovski–Yudin 1983) — NAG가 정보이론적으로 optimal |
| [03. NAG의 ODE 해석과 Nesterov–Su–Boyd–Candes](./ch3-momentum/03-nag-ode.md) | **Su–Boyd–Candes 2014** — NAG의 continuous limit $\ddot X + \frac{3}{t}\dot X + \nabla f(X) = 0$, $3/t$ **시변 마찰항**이 $O(1/t^2)$ 수렴의 핵심, Lyapunov $\mathcal{E}(t) = t^2(f(X) - f^*) + \frac{1}{2}\|2X + t\dot X - 2x^*\|^2$ 으로 증명, $\alpha/t$ 마찰의 $\alpha > 3$ 체제에서 rate 향상 (Attouch 2018) |
| [04. Momentum과 Optimum Oscillation](./ch3-momentum/04-momentum-oscillation.md) | 큰 $\beta$ 는 minimum 근처에서 진동·오버슈트 유발. Quadratic에서 **진동 조건 $\beta > \left(\frac{1 - \sqrt{\eta \mu}}{1 + \sqrt{\eta \mu}}\right)^2$** 유도, damped oscillation의 물리적 해석. **Gitman 2019** — step-size adaptive momentum (QHM, Aggmo)의 수렴 |
| [05. SGD with Momentum의 수렴](./ch3-momentum/05-stochastic-momentum.md) | Stochastic setting에서 momentum: $v_t = \beta v_{t-1} + g_t,\ x_{t+1} = x_t - \eta v_t$. Non-convex smooth에서 **Yan–Yang–Li–Lin–Yang 2018** $O(1/\sqrt T)$ — noise가 heavy ball의 이득을 **부분적으로 상쇄**, bias–variance 관점에서 $\beta$ 선택, PyTorch `momentum=0.9` 의 실전 기원 |

</details>

<br/>

### 🔹 Chapter 4: 적응적 학습률 (Adaptive Methods)

> **핵심 질문:** AdaGrad의 좌표별 LR은 왜 sparse data에 강한가? Adam이 Reddi 2018의 반례에서 왜 정확히 발산하는가? $\beta_2$ 의 non-monotonic 업데이트가 구조적 문제인 이유는? AdamW의 weight decay 분리가 수학적으로 정당한 이유는?

<details>
<summary><b>AdaGrad부터 Lion까지 (6개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. AdaGrad (Duchi–Hazan–Singer 2011)](./ch4-adaptive/01-adagrad.md) | $G_t = \sum_{s=1}^t g_s \odot g_s$, $x_{t+1} = x_t - \eta g_t / \sqrt{G_t + \epsilon}$ — 좌표별 누적. **Online convex regret** $R_T \leq \frac{D_\infty}{2\eta} \sum_i \sqrt{G_{T,ii}} + \eta \sum_i \sqrt{G_{T,ii}}$, sparse gradient에서 $\sum \sqrt{G}$ 가 작아 $O(\sqrt T)$ 의 **좋은 상수**, 조밀한 gradient에서는 LR decay 과도 문제 |
| [02. RMSProp과 이동평균](./ch4-adaptive/02-rmsprop.md) | AdaGrad의 $G_t$ 단조증가 문제 → **지수가중 이동평균** $v_t = \beta v_{t-1} + (1-\beta) g_t^2$. Hinton의 Coursera 강의에서 유래, effective window size $1/(1-\beta)$ 해석, stationary 환경에서 $v_t \to \mathbb{E}[g^2]$ 수렴, non-stationary 환경에서의 adaptation |
| [03. Adam (Kingma & Ba 2014)](./ch4-adaptive/03-adam.md) | $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$ (1차), $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$ (2차), **bias correction** $\hat m_t = m_t / (1 - \beta_1^t),\ \hat v_t = v_t / (1 - \beta_2^t)$ — 초기 zero-init 편향 제거 이유를 $\mathbb{E}[v_t]$ 전개로 유도. $\beta_1 = 0.9, \beta_2 = 0.999, \eta = 10^{-3}$ 의 실전적 기원 |
| [04. Adam의 수렴 반례 (Reddi et al. 2018)](./ch4-adaptive/04-adam-counterexample.md) | **"On the Convergence of Adam and Beyond" Theorem 3** — 1차원 online convex $f_t(x) = C x$ (prob 1/3, $C$ 큼) / $f_t(x) = -x$ (prob 2/3) 구성, 평균 gradient $-1/3 + C/3 > 0$ 이면 optimum $x^* = -1$, **그런데 Adam은 $x \to +1$**. $v_t$ 의 non-monotonic 업데이트가 긴 음의 gradient 시퀀스를 과소평가하는 메커니즘 증명, NumPy로 재현 |
| [05. AMSGrad와 AdamW](./ch4-adaptive/05-amsgrad-adamw.md) | **AMSGrad**: $\hat v_t = \max(\hat v_{t-1}, v_t)$ — monotone → 정확히 Reddi 반례 해소, $O(\sqrt T)$ regret 증명. **AdamW** (Loshchilov–Hutter 2019): Adam에서 L2 $\lambda\|\theta\|^2$ 는 $m_t, v_t$ 를 거쳐 $\lambda\theta / \sqrt{v_t}$ 로 **coord-wise 정규화된 decay** 로 변형되어 큰 $v$ 인 파라미터는 decay가 약해짐. Weight decay 를 $\theta \leftarrow (1 - \eta\lambda)\theta$ 로 **분리**하는 수학적 정당성 |
| [06. Lion, Sophia와 최신 Optimizer](./ch4-adaptive/06-lion-sophia.md) | **Lion** (Chen et al. 2023) — sign-based update $x_{t+1} = x_t - \eta\,\text{sign}(\beta_1 m_{t-1} + (1-\beta_1) g_t)$, AdamW 대비 2–15% 성능 향상, memory 절반 (1차 moment만). **Sophia** (Liu et al. 2023) — Hutchinson's estimator 로 diagonal Hessian 근사, clipping 으로 불안정성 제어, pre-training speedup 2×. 각 optimizer의 수렴 가정과 실전 hyperparameter |

</details>

<br/>

### 🔹 Chapter 5: Loss Landscape 이론

> **핵심 질문:** 고차원 random function에서 saddle이 local min보다 얼마나 많은가? Flat minimum 가설은 왜 논쟁적인가 (Dinh 2017의 reparameterization 반론)? Mode connectivity는 SGD가 찾는 해들이 서로 "연결된" 것을 어떻게 보여주는가?

<details>
<summary><b>High-dim Saddle부터 NTK Lazy Regime까지 (5개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·재현 |
|------|--------------|
| [01. High-dimensional Saddle Points](./ch5-landscape/01-high-dim-saddles.md) | **Dauphin et al. 2014** — 고차원 random smooth function에서 critical point의 **index distribution** 이 Wigner 반원 법칙을 따름. $p$-dim에서 local min 의 비율 $\approx e^{-cp}$ — 지수적으로 희귀. **Bray–Dean 2007** 의 spin glass 분석 호출, Kac–Rice 공식으로 critical point 개수 유도, NumPy로 random Gaussian function의 critical point 분류 실험 |
| [02. Flat vs Sharp Minima 논쟁](./ch5-landscape/02-flat-vs-sharp.md) | **Hochreiter–Schmidhuber 1997** 의 flat minima 가설, **Keskar 2017** — large-batch SGD 가 sharp minimum 으로 수렴, generalization 저하 실증. **Dinh et al. 2017** "Sharp Minima Can Generalize" — ReLU homogeneity $\alpha W_l, W_{l+1}/\alpha$ 로 **Hessian eigenvalue 를 임의 scale 가능** → "sharpness" 의 reparameterization 의존성 반론 |
| [03. Loss Landscape 시각화 (Li et al. 2018)](./ch5-landscape/03-landscape-viz.md) | **"Visualizing the Loss Landscape of Neural Nets"** — 2D 랜덤 직교 방향 projection, **filter normalization** 으로 ReLU scale 문제 해결. ResNet의 skip connection 이 landscape 를 smooth 하게 만드는 정량적 비교, BatchNorm 의 landscape smoothing (Santurkar 2018 "How Does BN Help Optimization?") 재현 |
| [04. Mode Connectivity (Garipov et al. 2018)](./ch5-landscape/04-mode-connectivity.md) | **"Loss Surfaces, Mode Connectivity, and Fast Ensembling"** — 서로 다른 랜덤 시드로 훈련된 두 해 $\theta_A, \theta_B$ 사이에 **low-loss path** 존재 (Bezier curve, 다각형). 고차원 정비볼록성의 흔적, **Linear Mode Connectivity** (Frankle 2020) 와의 연결, Lottery Ticket 과의 관계 |
| [05. Neural Tangent Kernel과 Lazy Regime](./ch5-landscape/05-ntk-lazy.md) | 무한폭 NN 에서 훈련이 kernel regression 으로 환원: $f(x; \theta_t) - f(x; \theta_0) \approx \nabla_\theta f(x; \theta_0)^\top (\theta_t - \theta_0)$. Linearization이 정당한 조건 — NTK parametrization $\alpha \to \infty$, **$\|\theta_t - \theta_0\| = O(1/\sqrt n)$** (Chizat–Oyallon–Bach 2019). Optimization 관점에서 **loss landscape이 quadratic** 으로 환원되는 체제, Generalization 레포 Ch3 으로 연결 |

</details>

<br/>

### 🔹 Chapter 6: Learning Rate Scheduling

> **핵심 질문:** Warmup이 Transformer 훈련에 왜 필수이고 ResNet에서는 덜 중요한가? Cosine annealing의 warm restart가 여러 minimum을 탐색하는 메커니즘은? One-cycle policy의 super-convergence 주장은 이론적으로 뒷받침되는가?

<details>
<summary><b>고정 LR부터 One-Cycle까지 (4개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·재현 |
|------|--------------|
| [01. 고정 LR vs 감소 LR](./ch6-lr-scheduling/01-fixed-vs-decay.md) | Convex smooth 에서 $\eta = 1/L$ 고정 → $O(1/T)$, Strongly convex에서 $\eta_t = 2/(\mu t + L)$ → $O(1/T)$. **Stochastic** 에서 $\eta_t = 1/\sqrt t$ → $O(1/\sqrt T)$ vs $\eta_t = 1/(\mu t)$ → $O(1/T)$. Non-convex 실전에서 **step decay** (`lr *= 0.1 at epochs [60, 120, 160]`)의 heuristic 과 이론적 정당성, Ge–Kakade–Kidambi–Netrapalli 2019의 stagewise |
| [02. Warmup의 이론과 실전](./ch6-lr-scheduling/02-warmup.md) | **Goyal et al. 2017 "Accurate, Large Minibatch SGD"** — $B = 8192$ 의 ImageNet 훈련에서 linear warmup 필수. **Gilmer et al. 2022 "Loss Curvature Perspective"** — 초기 훈련에서 sharpness 급등 → $\eta > 2/\lambda_{\max}$ 발산, warmup이 **curvature 정착 대기**. Transformer의 **Xiong et al. 2020** pre-LN vs post-LN 차이로 warmup 필요성 변화, Attention 초기 gradient 폭발과의 연결 |
| [03. Cosine Annealing과 SGDR](./ch6-lr-scheduling/03-cosine-sgdr.md) | **Loshchilov & Hutter 2017** $\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})(1 + \cos(\pi t / T_i))$, **warm restart** $T_i \to 2 T_{i-1}$ 로 여러 cycle. **Snapshot Ensemble** (Huang 2017) — 각 restart 직전 weight 저장 → 서로 다른 minimum 의 ensemble, free-lunch 없는 이득의 출처를 mode connectivity 와 연결 |
| [04. One-Cycle Policy와 Super-Convergence](./ch6-lr-scheduling/04-one-cycle.md) | **Smith 2018** "Super-Convergence" — LR 을 $\eta_{\min} \to \eta_{\max} \to \eta_{\min}$ 로 증가 후 감소, momentum 은 **반대 방향** ($\beta_{\max} \to \beta_{\min} \to \beta_{\max}$). CIFAR-10 에서 50 epoch 내 SOTA 도달 주장, ResNet·Transformer 에서 재현 실험, Yuan–Wu 2019의 부분적 이론 정당화 |

</details>

<br/>

### 🔹 Chapter 7: Edge-of-Stability와 2차 방법

> **핵심 질문:** 왜 실전 GD는 이론적 안정 경계 $\eta < 2/L$ 을 훨씬 넘어서도 학습 가능한가? Gradient noise scale은 최적 batch size를 어떻게 예측하는가? Newton method는 왜 딥러닝에서 잘 안 쓰이는가, K-FAC은 이를 어떻게 우회하는가?

<details>
<summary><b>Edge-of-Stability부터 Natural Gradient까지 (4개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·재현 |
|------|--------------|
| [01. Edge-of-Stability (Cohen et al. 2021)](./ch7-edge-stability/01-edge-of-stability.md) | **"Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability"** — 딥러닝 훈련에서 sharpness $\lambda_{\max}(H)$ 가 **$2/\eta$ 에 도달** 하고 그 경계에서 진동하며 loss 감소. 이론적 안정 경계를 넘는데도 발산하지 않는 이유를 "progressive sharpening + self-stabilization" 으로 해석, full-batch GD 로 FCN/CNN에서 재현, $\lambda_{\max}$ 동역학 추적 |
| [02. Gradient Noise Scale과 Batch Size](./ch7-edge-stability/02-gradient-noise-scale.md) | **McCandlish–Kaplan 2018** "An Empirical Model of Large-Batch Training" — GNS $B_\text{crit} = \text{tr}(\Sigma)/\|\nabla f\|^2$ 정의, 실제 batch size $B < B_\text{crit}$ 에서 **linear scaling**, $B > B_\text{crit}$ 에서 **return diminishes**. Empirical Fisher 기반 추정과 한계, LLM 스케일링에서의 BS–LR 튜닝 |
| [03. 2차 방법 — Newton, Gauss–Newton, K-FAC](./ch7-edge-stability/03-second-order-kfac.md) | **Newton**: $x_{t+1} = x_t - H^{-1} \nabla f$ — convex에서 **quadratic convergence** $\|x_{t+1} - x^*\| \leq C\|x_t - x^*\|^2$. 딥러닝에서 $H$ 저장 $O(p^2)$ 문제. **Gauss–Newton** $H \approx J^\top J$ (PSD). **K-FAC** (Martens–Grosse 2015) — layer-wise Kronecker factored $F \approx A \otimes G$, inverse $O(p^{2/3})$ 메모리, 실험적으로 Adam 과 비슷/더 좋음 |
| [04. Natural Gradient Descent (Amari 1998)](./ch7-edge-stability/04-natural-gradient.md) | **Fisher Information Metric** $F(\theta) = \mathbb{E}_{x \sim p_\theta}[\nabla_\theta \log p_\theta \nabla_\theta \log p_\theta^\top]$, update $\theta_{t+1} = \theta_t - \eta F^{-1} \nabla L$. KL divergence 가 **locally Fisher quadratic** → natural gradient 가 KL 구 내 최속하강. Reparameterization invariance 증명, Information Geometry 레포의 Fisher metric 호출, policy gradient (TRPO)·Bayesian inference·K-FAC 과의 연결 |

</details>

---


> 🆕 **2025-04 최신 업데이트**: Ch3-02의 NAG Lyapunov 증명에서 estimate sequence 부등식 $f(x_k) \leq \phi_k^*$ 귀납 증명이 완전히 보완되었고, Ch7-01 Edge-of-Stability 실험이 실제 **power iteration + Hessian-vector product** 로 $\lambda_{\max}(H)$를 계산하도록 개선되었으며, Ch5-05 NTK의 Jacobian을 **파라미터에 대한** 미분으로 명확히 재구현했습니다. Ch4-04 구조도 🔬 수학적 유도 · 💻 실험 재현으로 분리되어 11-섹션 골격이 전체 문서에서 일관됩니다.

## 🏆 핵심 정리 인덱스

이 레포에서 **완전한 증명** 또는 **원 논문 실험 재현**을 제공하는 대표 결과 모음입니다. 각 챕터 문서에서 $\square$로 종결되는 엄밀한 증명 또는 `results/` 하의 플롯을 확인할 수 있습니다. (전체 78개 정리 중 핵심만 발췌)

| 정리·결과 | 서술 | 출처 문서 |
|----------|------|----------|
| **Descent Lemma** | $L$-smooth convex $f$: $f(y) \leq f(x) + \nabla f(x)^\top(y-x) + \frac{L}{2}\|y-x\|^2$ | [Ch1-02](./ch1-gradient-descent/02-convex-smooth.md) |
| **GD Convex $O(1/T)$** | $\eta \leq 1/L$ 에서 $f(x_T) - f^* \leq \|x_0 - x^*\|^2 / (2\eta T)$ | [Ch1-02](./ch1-gradient-descent/02-convex-smooth.md) |
| **GD Strongly Convex Linear Rate** | $\|x_T - x^*\|^2 \leq (1 - \mu/L)^T \|x_0 - x^*\|^2$ | [Ch1-03](./ch1-gradient-descent/03-strongly-convex.md) |
| **Ge–Jin 2015 Strict Saddle Escape** | Perturbed GD가 poly(d)/ε² 스텝에 saddle 회피 | [Ch1-04](./ch1-gradient-descent/04-non-convex-smooth.md) |
| **Robbins–Monro 1951** | $\sum \eta_t = \infty,\ \sum \eta_t^2 < \infty$ 에서 SGD almost sure 수렴 | [Ch2-01](./ch2-sgd/01-sgd-robbins-monro.md) |
| **Convex SGD $O(1/\sqrt T)$** | Polyak–Ruppert averaging으로 $\mathbb{E}[f(\bar x_T) - f^*] \leq GD/\sqrt T$ | [Ch2-02](./ch2-sgd/02-convex-sgd-sqrtT.md) |
| **Nemirovski 1983 Lower Bound** | 1차 stochastic 방법의 lower bound $\Omega(1/\sqrt T)$ | [Ch2-02](./ch2-sgd/02-convex-sgd-sqrtT.md) |
| **Ghadimi–Lan 2013** | Non-convex SGD: $\min_t \mathbb{E}\|\nabla f\|^2 = O(\sigma/\sqrt T + L/T)$ | [Ch2-04](./ch2-sgd/04-nonconvex-sgd-saddle.md) |
| **SDE 극한 (Li–Tai–E 2017)** | SGD $\to dx = -\nabla f\,dt + \sqrt{\eta/B}\,\Sigma^{1/2} dW$ | [Ch2-06](./ch2-sgd/06-sgd-implicit-regularization.md) |
| **Heavy Ball Optimal Rate** | Quadratic에서 $\eta^*, \beta^*$ 로 linear rate $1 - 2/\sqrt\kappa$ | [Ch3-01](./ch3-momentum/01-heavy-ball.md) |
| **Nesterov $O(1/T^2)$** | Convex smooth에서 $f(x_T) - f^* \leq 2L\|x_0 - x^*\|^2 / (T+1)^2$ | [Ch3-02](./ch3-momentum/02-nesterov-accelerated.md) |
| **1차 방법 Lower Bound** | Nemirovski–Yudin: $\Omega(1/T^2)$ 이 optimal | [Ch3-02](./ch3-momentum/02-nesterov-accelerated.md) |
| **Su–Boyd–Candes 2014 ODE** | NAG $\to \ddot X + (3/t)\dot X + \nabla f = 0$, Lyapunov 증명 | [Ch3-03](./ch3-momentum/03-nag-ode.md) |
| **AdaGrad Regret $O(\sqrt T)$** | $R_T \leq \frac{D_\infty}{2\eta}\sum_i \sqrt{G_{T,ii}} + \eta\sum_i\sqrt{G_{T,ii}}$ | [Ch4-01](./ch4-adaptive/01-adagrad.md) |
| **Reddi 2018 Adam 반례** | 1차원 online convex에서 Adam이 $x \to +1$ (optimum $-1$) 로 발산 | [Ch4-04](./ch4-adaptive/04-adam-counterexample.md) |
| **AMSGrad $O(\sqrt T)$ Regret** | $\hat v_t = \max(\hat v_{t-1}, v_t)$ 로 Reddi 반례 해소 | [Ch4-05](./ch4-adaptive/05-amsgrad-adamw.md) |
| **Dauphin 2014 Saddle 지배** | 고차원 random에서 local min 비율 $e^{-cp}$ — 지수적 희귀 | [Ch5-01](./ch5-landscape/01-high-dim-saddles.md) |
| **Dinh 2017 Sharpness Rescaling** | ReLU homogeneity로 Hessian eigenvalue 임의 scale 가능 | [Ch5-02](./ch5-landscape/02-flat-vs-sharp.md) |
| **Garipov 2018 Mode Connectivity** | 두 independent SGD 해 사이에 low-loss path 존재 | [Ch5-04](./ch5-landscape/04-mode-connectivity.md) |
| **Cohen 2021 Edge-of-Stability** | 실전 GD sharpness가 $2/\eta$ 경계에서 진동 | [Ch7-01](./ch7-edge-stability/01-edge-of-stability.md) |
| **Newton Quadratic Convergence** | Self-concordant 가정 하 $\|x_{t+1} - x^*\| \leq C \|x_t - x^*\|^2$ | [Ch7-03](./ch7-edge-stability/03-second-order-kfac.md) |
| **Amari 1998 Natural Gradient** | KL에 대한 locally 최속하강 = $F^{-1}\nabla L$ 방향 | [Ch7-04](./ch7-edge-stability/04-natural-gradient.md) |

> 💡 **챕터별 문서·정리/정의 수**: Ch1(5문서, 27 정리·정의) · Ch2(6문서, 49) · Ch3(5문서, 18) · Ch4(6문서, 16) · Ch5(5문서, 27) · Ch6(4문서, 18) · Ch7(4문서, 18) — 합계 **35문서 + 173 정리·정의 + 43 엄밀한 $\square$ 증명 + 100+ NumPy/PyTorch 실험**, 약 **15,627 라인** 분량 (최초 목표 16k에 근접).

---

## 💻 실험 환경

모든 챕터의 실험은 아래 환경에서 재현 가능합니다.

```bash
# requirements.txt
numpy==1.26.0
scipy==1.11.0
matplotlib==3.8.0
tqdm==4.66.0
torch==2.1.0
torchvision==0.16.0
jupyter==1.0.0
# 선택 사항 (Ch7 K-FAC 실험)
kfac-pytorch==0.4.2
```

```bash
# 환경 설치
pip install numpy==1.26.0 scipy==1.11.0 matplotlib==3.8.0 \
            tqdm==4.66.0 torch==2.1.0 torchvision==0.16.0 jupyter==1.0.0

# 실험 노트북 실행
jupyter notebook
```

```python
# 대표 실험 ① — Rosenbrock 위에서 SGD / Momentum / Adam 궤적 비교 (Ch1~Ch4 기초)
import numpy as np
import matplotlib.pyplot as plt

def rosen(x):      return (1 - x[0])**2 + 100*(x[1] - x[0]**2)**2
def rosen_grad(x): return np.array([
    -2*(1-x[0]) - 400*x[0]*(x[1] - x[0]**2),
    200*(x[1] - x[0]**2),
])

def sgd(x0, lr=0.002, T=500):
    x = x0.copy(); hist = [x.copy()]
    for _ in range(T):
        x = x - lr * rosen_grad(x); hist.append(x.copy())
    return np.array(hist)

def momentum(x0, lr=0.001, beta=0.9, T=500):
    x = x0.copy(); v = np.zeros_like(x); hist = [x.copy()]
    for _ in range(T):
        v = beta*v + rosen_grad(x); x = x - lr*v; hist.append(x.copy())
    return np.array(hist)

def adam(x0, lr=0.1, b1=0.9, b2=0.999, eps=1e-8, T=500):
    x = x0.copy(); m = np.zeros_like(x); v = np.zeros_like(x); hist = [x.copy()]
    for t in range(1, T+1):
        g = rosen_grad(x)
        m = b1*m + (1-b1)*g; v = b2*v + (1-b2)*g*g
        mh, vh = m/(1-b1**t), v/(1-b2**t)
        x = x - lr * mh / (np.sqrt(vh) + eps); hist.append(x.copy())
    return np.array(hist)

x0 = np.array([-1.5, 1.5])
trajs = {'SGD': sgd(x0), 'Momentum': momentum(x0), 'Adam': adam(x0)}

xs, ys = np.linspace(-2, 2, 200), np.linspace(-1, 3, 200)
X, Y = np.meshgrid(xs, ys); Z = (1-X)**2 + 100*(Y-X**2)**2
plt.contour(X, Y, Z, levels=np.logspace(-2, 3.5, 25), cmap='gray', alpha=0.4)
for name, h in trajs.items():
    plt.plot(h[:,0], h[:,1], '-o', markersize=2, label=name)
plt.scatter([1], [1], marker='*', s=160, c='crimson', label='optimum')
plt.legend(); plt.title('Rosenbrock 위 optimizer 궤적 비교'); plt.show()

# 대표 실험 ② — Reddi 2018 Adam 반례 재현 (Ch4-04)
def adam_reddi(T=10**6, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, C=1010):
    x, m, v, hist = 0.0, 0.0, 0.0, []
    for t in range(1, T+1):
        g = C if t % 3 == 1 else -1        # 3-주기 gradient — 평균은 음수 → 참 optimum x* = -1
        m = b1*m + (1-b1)*g; v = b2*v + (1-b2)*g*g
        mh, vh = m/(1-b1**t), v/(1-b2**t)
        x -= lr * mh / (np.sqrt(vh) + eps)
        x = float(np.clip(x, -1, 1))       # [-1, 1] 로 projection
        if t % 1000 == 0: hist.append(x)
    return np.array(hist)

xh = adam_reddi()
plt.plot(xh); plt.axhline(-1, ls='--', c='r', label='true optimum x* = -1')
plt.title('Adam이 평균 gradient 방향과 반대로 수렴 (Reddi 2018 반례)')
plt.xlabel('step (×1000)'); plt.ylabel('x'); plt.legend(); plt.show()
# → x가 -1이 아니라 +1로 수렴 → Adam의 수렴 실패가 재현됨

# 대표 실험 ③ — Edge-of-Stability 관찰 (Ch7-01)
# 간단한 2-layer NN으로 full-batch GD, sharpness λ_max(H) 추적
# → λ_max가 2/η에 도달하고 그 경계에서 진동하는 현상 확인
```

---

## 📖 각 문서 구성 방식

모든 문서는 다음 **11-섹션 골격**으로 작성됩니다.

| # | 섹션 | 내용 |
|:-:|------|------|
| 1 | 🎯 **핵심 질문** | 이 문서가 답하는 3~5개의 본질적 질문 |
| 2 | 🔍 **왜 이 기법이 딥러닝에 중요한가** | 수렴률·실전 hyperparameter·landscape와의 연결 |
| 3 | 📐 **수학적 선행 조건** | Convex Opt · Calc · Prob · NN Theory 레포의 어떤 정리를 전제하는지 |
| 4 | 📖 **직관적 이해** | 물리학적 비유 (공·골짜기·momentum·damping·점성) |
| 5 | ✏️ **엄밀한 정의·정리** | smoothness·strong convexity·PL 조건·Rade–Mart 정의 |
| 6 | 🔬 **증명 또는 수학적 유도** | descent lemma·Robbins–Monro·Nesterov estimate sequence·Reddi 반례 |
| 7 | 💻 **실험 재현** | Rosenbrock 궤적·Adam 반례·Loss landscape 2D·Edge-of-Stability |
| 8 | 🔗 **이론과 실전의 간극** | 이 결과가 실제 딥러닝(ResNet·Transformer·LLM)을 얼마나 설명하는가 |
| 9 | ⚖️ **가정과 한계** | convex? smooth? bounded gradient? stationary? |
| 10 | 📌 **핵심 정리** | 한 장으로 요약 |
| 11 | 🤔 **생각해볼 문제 (+ 해설)** | 손 계산·증명 재구성·구현·논문 비평 문제 |

> 📚 **연습문제 총 105개**: 35문서 × 문서당 3문제(기초/심화/논문 비평), 모든 문제에 `<details>` 펼침 해설 포함. Descent lemma 손 증명부터 Nesterov Lyapunov 재유도, Reddi 반례 변형 구성, K-FAC 유도까지 단계적으로 심화됩니다.
>
> 🧭 **푸터 네비게이션**: 각 문서 하단에 `◀ 이전 / 📚 README / 다음 ▶` 링크가 항상 제공됩니다. 챕터 경계에서도 다음 챕터 첫 문서로 자동 연결됩니다.
>
> ⏱️ **학습 시간 추정**: 문서당 평균 약 446줄(정의·증명·코드·연습문제 포함) 기준 **약 50분~1시간 10분**. 전체 35문서는 약 **29~40시간** 상당 (증명 재구성·실험 재현 포함 시 50시간+).

---

## 🗺️ 추천 학습 경로

<details>
<summary><b>🟢 "Adam 쓰지만 왜 되는지 이론적으로 이해하고 싶다" — 입문 투어 (1주, 약 10~12시간)</b></summary>

<br/>

```
Day 1  Ch1-01  GD의 기하학적 의미
       Ch1-02  Convex smooth에서 O(1/T) 증명
Day 2  Ch1-03  Strongly convex linear rate
       Ch2-01  SGD와 Robbins–Monro
Day 3  Ch2-02  Convex SGD O(1/√T)
       Ch3-01  Heavy ball momentum
Day 4  Ch3-02  Nesterov의 O(1/T²)
       Ch4-01  AdaGrad
Day 5  Ch4-03  Adam 기본
       Ch4-04  Reddi 반례 재현
Day 6  Ch5-02  Flat vs Sharp 논쟁
       Ch6-02  Warmup의 이유
Day 7  Ch7-01  Edge-of-Stability
```

</details>

<details>
<summary><b>🟡 "수렴 증명의 수학을 완전히 정복한다" — 증명 집중 (2주, 약 20~24시간)</b></summary>

<br/>

```
1주차 — 결정론적 수렴 이론
  Day 1-2  Ch1-02~03  Descent lemma + convex/strongly convex 증명 꼼꼼히
  Day 3    Ch1-04~05  Non-convex + Proximal
  Day 4-5  Ch3-01     Heavy ball의 quadratic 수렴 증명
  Day 6-7  Ch3-02~03  Nesterov estimate sequence + Su–Boyd–Candes ODE

2주차 — 확률론적 수렴 이론
  Day 1    Ch2-01     Robbins–Monro 조건 증명
  Day 2-3  Ch2-02~03  Convex/strongly convex SGD
  Day 4    Ch2-04     Ghadimi–Lan non-convex
  Day 5-6  Ch4-01     AdaGrad regret 증명
  Day 7    Ch4-04~05  Reddi 반례 + AMSGrad 증명
```

</details>

<details>
<summary><b>🔴 "딥러닝 optimizer의 수학을 완전 정복한다" — 전체 정복 (10주, 약 30~40시간 + 실험 재현 10~15시간)</b></summary>

<br/>

```
1주차   Chapter 1 전체 — GD 결정론적 수렴
         → Descent lemma 손 증명, PL 조건 탐구

2주차   Chapter 2 전체 — SGD 확률론적 수렴
         → Robbins–Monro a.s. 수렴 증명 재구성
         → Polyak–Ruppert asymptotic optimality 읽기

3주차   Chapter 3 전체 — Momentum과 가속
         → Nesterov estimate sequence 증명
         → Su–Boyd–Candes ODE Lyapunov 유도
         → Rosenbrock 궤적 비교 실험

4주차   Chapter 4 (1~3) — AdaGrad·RMSProp·Adam
         → Duchi regret 재유도, Kingma bias correction 증명

5주차   Chapter 4 (4~6) — Adam 반례와 후속 optimizer
         → Reddi 2018 반례 재현 (NumPy 1차원)
         → AMSGrad 수렴 증명
         → AdamW L2 vs weight decay 수학적 분리
         → Lion / Sophia 구현

6주차   Chapter 5 전체 — Loss Landscape
         → Dauphin Kac–Rice critical point 개수
         → Dinh 2017 rescaling 반론 체감
         → Li 2018 2D 시각화 구현
         → Mode connectivity Bezier path 실험

7주차   Chapter 6 전체 — LR Scheduling
         → Warmup 필수성을 sharpness 급등으로 체감
         → Cosine annealing + snapshot ensemble
         → One-cycle super-convergence 재현

8주차   Chapter 7 (1~2) — Edge-of-Stability와 GNS
         → Cohen 2021 FCN/CNN 재현, λ_max(H) 추적
         → McCandlish–Kaplan GNS 측정

9주차   Chapter 7 (3~4) — 2차 방법과 Natural Gradient
         → Newton quadratic convergence 증명
         → K-FAC Kronecker factored 구현
         → Amari natural gradient ↔ Fisher

10주차  종합 — "optimization의 지도" 다시 그리기
         → 각 챕터 한 장 요약
         → Generalization Theory 레포로의 연결점 정리
```

</details>

---

## 🔗 연관 레포지토리

| 레포 | 주요 내용 | 연관 챕터 |
|------|----------|-----------|
| [convex-optimization-deep-dive](https://github.com/iq-ai-lab/convex-optimization-deep-dive) | 볼록·강볼록·Lipschitz smooth·duality | **Ch1 전체**(수렴 증명의 전제), Ch3(가속의 convex 이론) |
| [calculus-optimization-deep-dive](https://github.com/iq-ai-lab/calculus-optimization-deep-dive) | Taylor, 방향도함수, GD 기초 | Ch1-01(steepest descent), Ch3-03(ODE 해석) |
| [probability-theory-deep-dive](https://github.com/iq-ai-lab/probability-theory-deep-dive) | Martingale, concentration, SDE | **Ch2 전체**(SGD 분석의 수학적 기초), Ch2-06(SDE 극한) |
| [statistical-learning-theory-deep-dive](https://github.com/iq-ai-lab/statistical-learning-theory-deep-dive) | Rademacher, PAC, uniform conv. | Ch2-06(implicit reg↔generalization), Ch5-02(flat↔generalize) |
| [neural-network-theory-deep-dive](https://github.com/iq-ai-lab/neural-network-theory-deep-dive) | Backprop, Xavier·He init, 아키텍처 | Ch5-03(BatchNorm↔landscape), Ch6-02(warmup↔초기화) |
| [information-geometry-deep-dive](https://github.com/iq-ai-lab/information-geometry-deep-dive) | Fisher metric, KL, 통계적 다양체 | **Ch7-04**(natural gradient의 Fisher 배경) |
| [generalization-theory-deep-dive](https://github.com/iq-ai-lab/generalization-theory-deep-dive) *(다음)* | 과매개변화·NTK·Double Descent·Grokking | Ch2-06(implicit reg), Ch5-05(NTK), Ch5-02(flat↔generalize) |

> 💡 이 레포는 **"딥러닝 optimizer의 수렴·발산·실전 튜닝"** 에 집중합니다. Convex Opt에서 smoothness·strong convexity의 정의를 익히고, Probability에서 martingale과 concentration을 익힌 후 오면 Ch2 (SGD) 의 증명이 훨씬 자연스럽습니다. Generalization Theory (다음 레포) 는 이 레포의 Ch2-06 (implicit regularization) 과 Ch5 (landscape) 를 전제로 시작합니다.

---

## 📖 Reference

### 🏛️ 결정론적 1차 방법 · 수렴 이론
- **Introductory Lectures on Convex Optimization** (Nesterov, 2004) — 1차 방법의 표준 교과서
- **Convex Optimization** (Boyd & Vandenberghe, 2004) — 표준 참고서
- **First-Order Methods in Optimization** (Beck, 2017) — ISTA·FISTA·proximal
- **A Method of Solving a Convex Programming Problem with Convergence Rate $O(1/k^2)$** (Nesterov, 1983) — **NAG 원전**
- **A Differential Equation for Modeling Nesterov's Accelerated Gradient Method** (Su, Boyd, Candes, 2014) — ODE 해석
- **Gradient Descent Only Converges to Minimizers** (Lee, Simchowitz, Jordan, Recht, 2016) — saddle 회피 a.s.

### 🎲 확률적 최적화 (SGD)
- **A Stochastic Approximation Method** (Robbins & Monro, 1951) — **SGD의 기원**
- **Acceleration of Stochastic Approximation by Averaging** (Polyak & Juditsky, 1992) — Polyak–Ruppert
- **Stochastic Approximation Approach to Stochastic Programming** (Nemirovski, Juditsky, Lan, Shapiro, 2009)
- **Non-Asymptotic Analysis of Stochastic Approximation Algorithms** (Moulines & Bach, 2011) — 현대적 분석
- **Accelerating Stochastic Gradient Descent using Predictive Variance Reduction** (Johnson & Zhang, 2013) — SVRG
- **How to Escape Saddle Points Efficiently** (Jin, Ge, Netrapalli, Kakade, Jordan, 2017)

### 🚀 Adaptive Methods
- **Adaptive Subgradient Methods for Online Learning and Stochastic Optimization** (Duchi, Hazan, Singer, 2011) — **AdaGrad 원전**
- **Adam: A Method for Stochastic Optimization** (Kingma & Ba, 2014) — **Adam 원전**
- **On the Convergence of Adam and Beyond** (Reddi, Kale, Kumar, 2018) — **AMSGrad**
- **Decoupled Weight Decay Regularization** (Loshchilov & Hutter, 2019) — **AdamW**
- **Symbolic Discovery of Optimization Algorithms** (Chen et al., 2023) — **Lion**
- **Sophia: A Scalable Stochastic Second-order Optimizer for Language Model Pre-training** (Liu et al., 2023)

### 🏔️ Loss Landscape
- **Identifying and Attacking the Saddle Point Problem in High-Dimensional Non-Convex Optimization** (Dauphin, Pascanu, Gulcehre, Cho, Ganguli, Bengio, 2014)
- **On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima** (Keskar et al., 2017)
- **Sharp Minima Can Generalize For Deep Nets** (Dinh, Pascanu, Bengio, Bengio, 2017) — **flat↔generalize 반론**
- **Visualizing the Loss Landscape of Neural Nets** (Li, Xu, Taylor, Studer, Goldstein, 2018)
- **Loss Surfaces, Mode Connectivity, and Fast Ensembling of DNNs** (Garipov, Izmailov, Podoprikhin, Vetrov, Wilson, 2018)
- **How Does Batch Normalization Help Optimization?** (Santurkar, Tsipras, Ilyas, Madry, 2018)

### 📉 LR Scheduling · Warmup · Edge-of-Stability
- **SGDR: Stochastic Gradient Descent with Warm Restarts** (Loshchilov & Hutter, 2017)
- **Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour** (Goyal et al., 2017) — **linear scaling rule**
- **A Disciplined Approach to Neural Network Hyper-Parameters** (Smith, 2018) — **One-Cycle Policy**
- **An Empirical Model of Large-Batch Training** (McCandlish, Kaplan, Amodei, 2018) — **Gradient Noise Scale**
- **Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability** (Cohen, Kaur, Li, Kolter, Talwalkar, 2021) — **Edge-of-Stability**
- **A Loss Curvature Perspective on Training Instabilities of Deep Learning Models** (Gilmer et al., 2022)
- **Snapshot Ensembles: Train 1, Get M for Free** (Huang, Li, Pleiss, Liu, Hopcroft, Weinberger, 2017)

### 🧮 2차 방법 · Natural Gradient
- **Natural Gradient Works Efficiently in Learning** (Amari, 1998) — **natural gradient 원전**
- **Optimizing Neural Networks with Kronecker-factored Approximate Curvature** (Martens & Grosse, 2015) — **K-FAC**
- **Exact natural gradient in deep linear networks and its application to the nonlinear case** (Bernacchia, Lengyel, Hennequin, 2018)
- **Deep Learning via Hessian-free Optimization** (Martens, 2010)
- **Fast Approximate Natural Gradient Descent in a Kronecker-factored Eigenbasis** (George, Laurent, Bouthillier, Ballas, Vincent, 2018)

### 🌀 SGD Noise · Implicit Regularization
- **Stochastic Modified Equations and Adaptive Stochastic Gradient Algorithms** (Li, Tai, E, 2017) — **SDE 극한**
- **Three Factors Influencing Minima in SGD** (Jastrzebski et al., 2017)
- **Don't Decay the Learning Rate, Increase the Batch Size** (Smith, Kindermans, Le, 2018)
- **A Bayesian Perspective on Generalization and Stochastic Gradient Descent** (Smith & Le, 2018)
- **Entropy-SGD: Biasing Gradient Descent Into Wide Valleys** (Chaudhari et al., 2017)

---

<div align="center">

**⭐️ 도움이 되셨다면 Star를 눌러주세요!**

Made with ❤️ by [IQ AI Lab](https://github.com/iq-ai-lab)

<br/>

*"`torch.optim.Adam(lr=1e-3)` 을 호출하는 것과 — descent lemma로 GD의 $O(1/T)$ · Robbins–Monro로 SGD의 a.s. 수렴 · Nesterov estimate sequence로 $O(1/T^2)$ · Reddi 반례로 Adam의 발산 · Cohen 2021 edge-of-stability로 실전 GD의 안정 경계 — 이 모든 '왜'를 직접 유도할 수 있는 것은 다르다"*

</div>
