# Agent 3 — Numerical & PyTorch Zero-GPU Stress-Test Report (`FReD-Mamba2+`)

- **Date**: 2026-12-18
- **Script**: `/tmp/coscientist_stress.py` (CPU execution: **8.91 s** total; **0** sealed test files accessed)
- **Machine-readable output**: `/working_dir/c_8ac294438850b6ab/artifacts/co_scientist/stress_test.json`

---

## 1. Test 1 — `CosineAnnealingLR(T_max = budget // 3)` + `pres_gate * sx` Saturation Path

### Root-Cause Mathematical Mechanism
1. **Unachievable KL Target Ratio (`95x` vs `4.0x` hard cap)**: Under `_organ_density_kl` with $(w_{\text{bg}}, w_{\text{sm}}, w_{\text{lg}}) = (0.05, 8.0, 1.0)$, target 1D column density $q_x \propto 0.5\,\text{mean}(w) + 0.5\,\max(w)$ demands a **`95.0x`** small-organ/background ratio and a **`14.0x`** large-organ/background ratio, whereas `FoveaWarp._axis` (`MAX_1D_RATIO = 4.0`, $\tau = \frac{1}{2}\ln 4 = 0.6931$) caps $du_{\max}/du_{\min} \le e^{2\tau} = 4.0\times$. Consequently, $\partial \text{KL}/\partial \tanh(s_x) = \tau(p_x - q_x)$ **never vanishes**, driving $|s_x| \to \infty$.
2. **`pres_gate * sx` + Unmasked Empty-Slice KL Feedback Loop**: On the 75% small-organ-empty (large-organ-only) slices, `PRES_BCE_W` drives `pres_gate` $g \to 0.08\text{--}0.15$, while unmasked `_organ_density_kl` still demands a `14.0x` density peak over large organs. Because $g \cdot s_{x,\text{raw}}$ remains inside the unsaturated `tanh` knee until $|s_{x,\text{raw}}| \sim 1/g$, scale-invariant AdamW updates pump $\|W_{\text{head\_x}}\|_2$ across all body/large-organ columns.
3. **`100x` Cosine Rebound (`T_max = budget // 3`)**: PyTorch's recursive `CosineAnnealingLR` is $2 T_{\max}$-periodic. At $t = T_{\max}$ (ep 50 for 150ep; ep 17 for 51ep), $\text{lr} = \eta_{\min} = 10^{-5}$; at $t = 2 T_{\max}$ (ep 100 / ep 34), $\text{lr}$ **rebounds `100.0x` back to $10^{-3}$**, driving `head_x` deep into rail saturation across the entire abdominal cross-section and destroying small-vs-large focal selectivity.

### Quantitative Simulation Results (`AdamW(lr=1e-3)`, 75% Empty / 25% Small-Organ Mix)

| Arm / Schedule | LR Rebound | `\|\|head_x.w\|\|` (2-step / 1-step) | `max \|tanh(sx_raw)\|` | `max \|tanh(sx_gated)\|` | Small-Organ 1D `1/Jx` | Small-Organ 2D `1/J` (Grid-224) | Small/Large 2D Selectivity | Empty-Slice Max 1D Zoom |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **(a) Legacy 150ep (`T_max=50`) + `FM2JFG`** | **100.0x** (ep 100) | **1.267** / 0.759 | **0.99980** | **0.99889** | 1.583x | 3.018x (3.027x) | **1.045x** (collapsed) | 1.468x |
| **(b) Legacy 51ep (`T_max=17`) + `FM2JFG`** | **100.0x** (ep 34) | **0.580** / 0.338 | **0.98833** | 0.87656 | 1.485x | 2.478x (2.485x) | 1.269x | 1.411x |
| **(c1) Single 51ep (`T_max=51`) + `JFG2` (KL-masked `y_pres==0`, `g_min=0.35`)** | **1.0x** (none) | **0.555** / 0.314 | **0.93760** | 0.81837 | **1.751x** | **3.281x** (3.289x) | **1.839x** | **1.301x** |
| **(c2) Single 51ep (`T_max=51`) + `JFG2` (All-organ-empty gate + KL-masked, `g_min=0.35`)** | **1.0x** (none) | **0.555** | **0.93760** | 0.93399 | **1.953x** | **3.989x** (3.991x) | **1.918x** | 1.366x |

- **Key Takeaway**: Legacy 150ep `FM2JFG` blows up `||head_x.weight||` by **2.28x** (`1.267` vs `0.555`), rail-saturates `tanh(sx)` (`0.9998`), and collapses small-over-large 2D magnification selectivity to **`1.045x`** (turning `FoveaWarp` into an unselective body crop). Single-descent `T_max=51` + `JFG2` eliminates saturation (`0.0%` columns $>0.99$), lifts small-organ 2D magnification from **`2.48x` to `3.28x–3.99x` (+32% to +61%)**, and nearly doubles small/large focal selectivity (**`1.84x–1.92x`**).

---

## 2. Test 2 — Exact `ADN` Step-0 Initialization Fidelity Against Real `VSSD-Tiny` `Mamba2`

### Exact `dt.mean(dim=1)` vs `F.softplus(m.dt_bias)` Ratio on Real `VSSD-Tiny` (14 `Mamba2` Mixers, 84 Heads)
In `VSSD` (`mamba2.py:502`), $\Delta t = \text{softplus}(\Delta t_{\text{proj}}(u) + b_{\Delta t})$ precedes `non_casual_linear_attn`, which sums $\text{KV}(\Delta t) + D \odot V$ (`mamba2.py:477`). Because $\text{softplus}$ is strictly convex and $b_{\Delta t} < 0$, Jensen's inequality guarantees $\mathbb{E}[\text{softplus}(\Delta t_{\text{proj}} + b_{\Delta t})] > \text{softplus}(b_{\Delta t})$:
- **Fresh-init `VSSD-Tiny` (14 mixers, 84 heads)**: Global mean ratio $\Delta t.\text{mean}(\text{dim}=1) / \text{softplus}(b_{\Delta t}) = \mathbf{1.0981\times}$, ranging across heads from **`0.5406x` to `1.9696x`** (`2.4%` inter-sample deviation).
- **Pretrained `in_proj` Logit Scale Sweep (Stage-1 `Mamba2`, `dim=128, nheads=4`)**:
  - $\sigma(\Delta t_{\text{raw}}) = 0.25 \implies$ mean ratio **`1.0313x`** (max head `1.0492x`)
  - $\sigma(\Delta t_{\text{raw}}) = 0.50 \implies$ mean ratio **`1.1294x`** (max head `1.1765x`)
  - $\sigma(\Delta t_{\text{raw}}) = 1.00 \implies$ mean ratio **`1.6080x`** (max head `1.7876x`)
  - $\sigma(\Delta t_{\text{raw}}) = 1.50 \implies$ mean ratio **`2.6963x`** (max head **`3.1437x`**)

### Step-0 Relative L2 Output Perturbation `||y_adn - y_fm2full|| / ||y_fm2full||`

| `ADN` Initialization & Scale Variant | Fresh Per-Mixer Mean L2 | Fresh Stage-2 Out L2 | Pretrained Scale ($\sigma=1.0$) Mixer L2 | Pretrained Scale ($\sigma=1.5$) Mixer L2 | Step-0 `grad(alpha, damp)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Current `FM2ADN`** ($\alpha_0=0.30, d_0=0.30$, `softplus(dt_bias)`) | **20.71%** (`2.07e-1`) | **12.62%** (`1.26e-1`) | **38.46%** (`3.85e-1`) | **62.65%** (`6.26e-1`) | Alive, but **corrupts init** |
| **Ablation: `softplus(dt_bias)` only** ($\alpha_0=0, d_0=0$) | **20.70%** (`2.07e-1`) | **12.61%** (`1.26e-1`) | **38.44%** (`3.84e-1`) | **62.61%** (`6.26e-1`) | Proves **99.9% of shock is `dt_bias`** |
| **Ablation: Gate init only** ($\alpha_0=0.30, d_0=0.30$, `dt_orig.mean` detached) | **0.035%** (`3.51e-4`) | **0.040%** (`4.05e-4`) | ~0.1–0.4% | ~0.2–0.6% | Alive |
| **Batch-EMA Baseline** ($\alpha_0=0, d_0=0$, batch-mean EMA) | **0.023%** (`2.31e-4`) | **0.013%** (`1.34e-4`) | ~0.02–0.1% | ~0.03–0.2% | Non-exact due to inter-slice $\Delta t$ var |
| **Naive Zero-Init + Hard `.clamp(0.0, 2.0)`** (`dt_orig.mean` detached) | **0.000047%** (`4.74e-7`) | **0.000083%** (`8.31e-7`) | **`7.84e-8`** | **`7.05e-8`** | **DEAD (`grad = 0.0` at `0.0` clamp!)** |
| **Recommended `ADN2` (`shifted_softplus` / interior clamp + `dt_orig.mean` detached)** | **0.000047%** (`4.74e-7`) | **0.000083%** (`8.31e-7`) | **`7.84e-8`** | **`7.05e-8`** | **ALIVE (`grad != 0` at Step 0!)** |

- **Critical PyTorch Bug Caught**: Setting `ADN_ALPHA_INIT = 0.0, ADN_DAMP_INIT = 0.0` while keeping `.clamp(0.0, ADN_ALPHA_MAX)` (`fm2.py:1061-1062`) hits ATen's strict `clamp_backward` boundary (`x > min_val`), permanently zeroing `grad(alpha) == 0.0` and `grad(damp) == 0.0`! Parameterizing $\alpha = \text{softplus}(\theta_\alpha) - \ln 2$ at $\theta_{\alpha,0}=0$ (or clamping to `(-0.25, 2.0)`) achieves **FP32-exact Step-0 identity (`4.7e-7`) AND live non-zero Step-0 gradients**.

---

## 3. Test 3 — `FM2-DIAG` Small-Organ State Write Share Gain (`0.0%` Step-0 Distortion)

Calibrated to exact `FM2-DIAG` M1 observables (`small_write_share = 4.30%`, `small_token_frac = 3.21%`, `pancreas = 2.85%`, `gallbladder = 1.49%`, `bg_to_fg_amp_ratio = 1.053x`, `p99_bg_to_fg_ratio = 1.603x`, where unconstrained `FM2FULL` had $\bar{\beta} = -0.00085$ and `0.989x` FG write multiplier):
- **Zero Step-0 Distortion Proof**: At Epoch 0, `FoveaWarp` zero-init yields $J \equiv 1.0 \implies J^{\beta_0} \equiv 1.0$ even for sign-locked $\beta_0 = -0.35$, while `ADN2` yields $\text{gate} \equiv 1.0$ and $\text{ref\_scale} \equiv \Delta t_{\text{orig}}.\text{mean}(\text{dim}=1)$. Combined Step-0 activation perturbation is **`0.0000%`**.
- **Trained Operating-Point Gains** (at unsaturated `JFG2` 2D Jacobian $J_{\text{sm}} = 0.25$, conserving total $\sum \Delta t_i = 1.000000\times$):
  - **Baseline `FM2FULL`**: `4.30%` $\Delta t$-write share (`4.02%` amplitude-weighted share).
  - **Sign-Locked `J-SSD` alone** ($\beta = -0.35 \to -0.60$): lifts small-organ write share to **`6.84%` (`1.59x`) $\to$ `9.44%` (`2.20x`)**.
  - **`ADN2` alone** ($\alpha = d = 0.30 \to 0.60$): lifts small-organ write share to **`5.42%` (`1.26x`) $\to$ `6.80%` (`1.58x`)** while suppressing `1.60x` p99 background spikes by **`15.7%` $\to$ `29.4%`**.
  - **Combined `ADN2` + Sign-Locked `J-SSD`**:
    - *Conservative* ($\beta=-0.35, \alpha=d=0.30$): **`8.56%`** $\Delta t$-share (**`1.99x`**; amplitude-weighted **`8.12%` / `2.02x`**; pancreas `5.61%`, gallbladder `2.94%`), `-21.8%` BG spike share.
    - *Moderate* ($\beta=-0.60, \alpha=d=0.60$): **`14.43%`** $\Delta t$-share (**`3.36x`**; amplitude-weighted **`13.83%` / `3.44x`**; pancreas `9.47%`, gallbladder `4.96%`), `-39.9%` BG spike share.
    - *Unsaturated `JFG2` ($J_{\text{sm}}=0.22$) vs Saturated Legacy Warp ($J_{\text{sm}}=0.42$)* at moderate $(\beta=-0.60, \alpha=d=0.60)$: fixing Test 1 warp saturation adds another **`+4.44` percentage points** of small-organ write share (**`15.40%` / `3.58x`** vs **`10.96%` / `2.55x`**).
