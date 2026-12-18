# FReD-Mamba2+ Phase 2 Pure-2D 51-Epoch Candidate Specification
**Agent 1 — Generation & Architecture Strategist**  
**Date:** `2026-12-18`  
**Target:** Synapse Multi-Organ CT Small-Organ Segmentation (`512x512 -> 224x224` foveated compute grid, `VSSD-Tiny` + scan-free `CMLD` decoder; `12 TEST_IDS` strictly sealed)

---

## 1. Executive Synthesis & Forensics of Prior Screens (`FM2_DIAG`, `FM2MW3`, `FM2JFG`)

### 1.1 Mechanistic Targets from `FM2_DIAG` (Zero-Training Look-Inside Across 6 Folds / 18 Validation Volumes)
1. **M1 — Unnormalized Non-Causal Write Dilution & High-Norm Background Spikes:** While non-causal `NC-SSD` in `FM2FULL` eliminated the stage-wise residual contrast compression of causal `SS2D` (`-5.7%` vs `29.1%` in `DSG` and `27.2%` in `DSGHO`), small organs account for only **`4.30%`** of global non-causal state write Frobenius norm (`||w_i B_i^T V_i||_F`), while background outlier artifacts (bone edges, bowel gas boundaries, body-wall transitions) exhibit **`p99 BG / p50 FG Norm = 1.60x`** (`BG/FG Amp = 1.05x`).
2. **M2 — `J-SSD` Under-Activation & Area Cancellation (`84` Heads Across `14` Mixers):** Unconstrained zero-initialized `jssd_betas` at `1.0x` LR remained **`UNDER_ACTIVATED`** (`mean(beta) = -0.0009`, `mean(|beta|) = 0.0484`, range `[-0.1954, +0.1577]`): `59.5%` under-activated (`|beta| <= 0.05`), `20.6%` **area-cancelling** (`beta > +0.05`, suppressing zoomed small organs!), and only `19.8%` anti-dilution (`beta < -0.05`), yielding net `w_eff / w_raw = 0.9888x` on zoomed foreground (`J < 1`) vs `1.0073x` on compressed background (`J > 1`).
3. **M3 — Empty-Slice `FoveaWarp` Hallucinations (`2.42x` Zoom on ~80% Small-Organ-Empty Slices):** On slices containing no Gallbladder or Pancreas, `FoveaWarp` still applies mean peak magnification `1/J = 2.42x` (`p95 = 1.85x`) onto small-organ mimics (duodenum, portal cleft, fluid pockets), driving raw Gallbladder 3D `HD95` to `27.38 px` across 6 folds (`85.49 px` on Fold 2) vs `6.51 px` in-GT-slice XY `HD95` (`27.6%` empty-slice HD95 share). Post-hoc `NativeSeg(0.22)` reduces GB HD95 only by amputating polar tails on `1` GB and `4` PC volumes (`PC HD95: 8.45 -> 9.13 px`).
4. **M4 & PC1 — Polar Z-Cap Drop (`+27.04 pts`) & Low Single-Window Preview Recall (`26.7%`):** Small-organ 2D Dice drops from `72.01%` (interior 60%) to `44.97%` (outer 20% Z-caps: `-24.72` PC, `-29.50` GB). Compressing the full CT Hounsfield range into a single linear `[0, 1]` channel starves soft-tissue contrast between Pancreas (`+30..+60 HU`), Gallbladder bile (`0..+25 HU`), duodenum, and retroperitoneal fat (`-100..-50 HU`), causing `<50%` Pancreas preview recall on **`17/18` validation volumes** (down to `26.7%`).

### 1.2 Why `FM2MW3` and `FM2JFG` Peaked at Epoch 50 and Degraded Thereafter
1. **The Schedule Trap (`T_max = budget // 3` Oscillating Cosine Rebound):**
   - In `fred/config.py:99,174` and `fred/train.py:88`, `CosineAnnealingLR(opt, T_max=budget // 3, eta_min=1e-5)` runs a **3-segment oscillating cosine** (`0 -> T` decay `1e-3 -> 1e-5`, `T -> 2T` **100x rebound** `1e-5 -> 1e-3`, `2T -> 3T` decay `1e-3 -> 1e-5`).
   - At `budget = 150` (`T_max = 50`), Epoch 50 was the end of **one monotonic 50-epoch cosine descent**: `FM2MW3` hit **`77.15% / 70.71%` (mean `73.93%`, PC HD95 `6.79 / 6.41 px`)** and `FM2JFG` hit **`69.23%` Fold 2 (`+1.52 pts` over 150ep `FM2FULL`)** before the Epoch `50 -> 100` `100x` LR rebound (`1e-5 -> 1e-3`) destabilized them.
   - At the new **51-epoch budget**, `T_max = 51 // 3 = 17` is even more destructive: it rushes `1e-3 -> 1e-5` in **17 epochs** (starving `FoveaWarp` and `CMLD`), shocks the network with a **100x LR rebound to `1e-3` at Epoch 34**, and rushes back down in 17 epochs.
2. **`FM2MW3` Failure Modes:** `tri_slice=True` (`3 x 512x512` `StrongAug` + unwarped `256` Haar/conv Z-bridges) inflated A100 runtime by `+75%` (`2.02 / 1.99 h` @ 150ep, `~0.69 h` @ 51ep, violating `<= 0.60 h/fold`) and overfit 15-patient heterogeneous inter-slice Z-spacing during the LR rebound (`Fold 2 PC: 68.75% @ ep50 -> 54.17% @ ep100 -> 64.80% @ ep150`). Crucially, the **28-param `AWE-4`** soft-tissue HU decomposer was confounded with `TriSlice` and never tested in pure 2D.
3. **`FM2JFG` Failure Modes (Three Coupled Bugs in `fred/fm2.py`):**
   - **Bug JFG-A1 (`KL` vs `pres_gate` Runaway Saturation):** `fm2.py:591-595` multiplied `sx = sx * g_col` *before* `self._axis`, and `fm2.py:1145` fed the **post-gate** `du_x, du_y` into `_organ_density_kl` on all slices. On small-organ-empty slices containing large organs (`~55–65%` of abdominal slices), `PRES_BCE_W` drove `g -> 0` (`du_x -> uniform`) while `_organ_density_kl` demanded a `10:1` (`1.5 : 0.15`, or `20:1` `1.0 : 0.05`) large-organ marginal, creating an unbounded tug-of-war that drove `||sx_raw||` into severe `tanh` saturation on positive slices (`Fold 2 Dice: 69.23% -> 61.51%`).
   - **Bug JFG-A2 (Unfloored False-Negative Starvation on `26.7%`-Recall Slices):** With `pres_gate in (0, 1)` having **no floor (`g_min = 0`)**, preview false negatives on faint Z-cap Pancreas (`Fold 1 ep50 PC: 61.30%`) or Fold 2 `case0009` Gallbladder switched off both foveal magnification (`J -> 1`) and `J-SSD` (`1^beta = 1`) on the exact slices needing zoom most.
   - **Bug JFG-B (`5x` LR Mismatch + Aggressive Init on `jssd_betas`):** `jssd_betas` (`JFG_INIT_MAG = 0.35`) sat in `base_no_wd` at **`1.0x` LR (`1e-3`)** while the pretrained `VSSD-Tiny` `NC-SSD` projections (`dt_bias`, `A_log`, `in_proj`) moved at **`0.2x` LR (`2e-4`)**, causing phase-lagged write-scale oscillations during high-LR epochs.
4. **Hidden Step-0 Scale Bug Audited in Existing `FM2ADN` Code (`fm2.py:1066-1068`):**
   - `fm2.py:1067` currently sets `ref_scale = F.softplus(m.dt_bias.detach().float()) * torch.exp(tau)`. Because incoming `dt = F.softplus(dt_proj(x) + dt_bias)` has non-zero variance in `dt_proj(x)` and `softplus` is strictly convex, by Jensen's inequality $\mathbb{E}_i[\text{softplus}(z_i + b_{\Delta})] > \text{softplus}(b_{\Delta})$ by **`2x–4x`** on negative-bias VSSD heads (e.g., at $b_\Delta = -3$, $\text{softplus}(-3) = 0.0486$ vs $\mathbb{E}[\text{softplus}(\mathcal{N}(0, 1.5^2) - 3)] \approx 0.18$). Thus `softplus(dt_bias)` shrinks effective pretrained step sizes by `2x–4x` at Epoch 0 (`tau = 0`), forcing `adn_tau` to spend early epochs fighting an artificial scale drop. Replacing `softplus(dt_bias)` with the **detached pre-gate geometric mean (log-mean)** eliminates this step-0 shock completely while retaining strict AM-GM outlier-spike suppression.

---

## 2. Hard Screening Invariants & Standardized 51-Epoch Evaluation Protocol

All 5 candidates (`C1`–`C5`) strictly enforce:
- **Pure 2D Input & Compute Grid:** Raw `512x512` single center slice (`tri_slice=False`, 1-slice DataLoader + 1-slice `StrongAug`), internal `224x224` `VSSD-Tiny` + scan-free `CMLD` compute grid (`MAX_1D_RATIO = 4.0`).
- **Pretrained Encoder Integrity:** Zero modifications, additions, or renamings inside `model.encoder.*` (`vssd.init_check` strictly verifies **`changed == 393`**); Common Random Numbers (`fork_rng`, `seed + 7919`) preserved by appending any new Phase 2 modules *after* the base `CMLD` decoder in `add_modules()`.
- **51-Epoch Speed Cap:** `~0.44–0.46 h/fold` on `NVIDIA A100` (strictly `<= 0.60 h/fold`).
- **Fair Comparators (Folds 1 & 2, Seed 1):**
  1. **Primary like-for-like 51-epoch baseline:** Saved 51-epoch `FM2FULL` (`75.53%` Fold 1 [GB `85.82`, PC `65.25`], `66.18%` Fold 2 [GB `62.40`, PC `69.96`], mean **`70.86%`**, `0.45 h/fold`).
  2. **Schedule-controlled 51-epoch anchor:** `C1 (FM2MONO51)` (`51` epochs, single monotonic cosine).
  3. **Full-budget & high-res reference anchors:** 150-epoch `FM2FULL` (`77.80% / 67.71%`, mean **`72.75%`**, `1.15 h/fold`) and uniform-`448` `CM3DGHO` (`79.42% / 69.49%`, mean **`74.46%`**).

---

## 3. Detailed Architectural Specifications (`C1`–`C5`)

### `C1 (FM2MONO51)` — Pure 51-Epoch Monotonic Single-Cosine Schedule Control

- **Hypothesis & Role:** Isolates the exact Dice and `HD95` gain from replacing the `T_max = 17` 3-segment oscillating cosine (with its premature Epoch-17 freeze and destructive Epoch-34 `100x` LR rebound) by a single 51-epoch monotonic cosine decay with a 3-epoch linear warmup (`W = 3, B = 51`), matching the single-descent regime where `FM2MW3` (`73.93%`) and `FM2JFG` (`69.23%` Fold 2) peaked.
- **Architecture:** 100% identical to `FM2FULL` (`FEATURES = _FULL_F | {"mono"}`).
- **Exact Schedule Equations (`k in {0, ..., 50}` for Epoch `k + 1`):**
  Using `recipe_lr_factor(k, B=51, W=3, f_min=0.01)` (`train.py:74-83`) via `LambdaLR` so every parameter group scales proportionally from its own base rate (`1.0x` or `0.2x`) to `0.01x` at Epoch 51 without erasing the `5:1` decoder-to-encoder LR ratio at late epochs:
  $$f(k) = \begin{cases} \dfrac{k + 1}{W}, & 0 \le k < W \\[8pt] f_{\min} + \dfrac{1 - f_{\min}}{2}\!\left(1 + \cos\!\left(\pi\,\dfrac{k + 1 - W}{B - W}\right)\right), & W \le k < B \end{cases}$$
  with $B = 51$, $W = 3$, $f_{\min} = \eta_{\min} / \eta_0 = 10^{-5} / 10^{-3} = 0.01$.
  - Epochs 1–3 (`k = 0, 1, 2`): linear warmup $\frac{1}{3}, \frac{2}{3}, 1.0$ stabilizes AdamW second moments ($v_t, \beta_2 = 0.999$) on freshly initialized `DySample` and `FoveaWarp` layers before full `2e-4` updates hit pretrained `VSSD-Tiny`.
  - Epochs 3–51 (`k = 2..50`): smooth 48-epoch single cosine descent to exact $f(50) = 0.01$ (`1e-5` base, `2e-6` encoder), **zero LR rebound**.
  - *(Implementation Warning on `fred/train.py:44`):* Do **not** pass a non-`None` `recipe` dict to unmodified `make_optimizer(model, lr, recipe)`, because `if recipe is None and hasattr(model, "_make_param_groups"):` would skip `_make_param_groups` and put `VSSD-Tiny` at `1.0x` LR! Keep `make_optimizer(model, lr, recipe=None)` and trigger `LambdaLR` in `make_scheduler` when `"mono" in model._feat`.
- **Parameter Count & LR Groups:**
  - $\Delta\text{Params} = \mathbf{0}$ (`26.067M` total, `changed == 393`, `~0.44 h/fold`).
  - `base_decay` (`1.0x`, `wd=1e-2`), `base_no_wd` (`1.0x`, `wd=0.0`), `enc_slow` (`0.2x`, `wd=1e-2`).
- **Mechanism Coverage:** Eliminates schedule rebound damage across all modules; leaves structural M1 (`4.30%` write share), M2 (`under-activated/cancelling beta`), M3 (`empty-slice 2.42x zoom`), and PC1 (`single-window preview`) untouched as the clean causal baseline.

---

### `C2 (FM2ADN51)` — Pure-2D VNCT Write-Sum Normalized & Spike-Damped Anti-Dilution `NC-SSD`

- **Hypothesis & Mechanism (`M1` Without Touching `FoveaWarp`):** Directly cures `M1` (`4.30%` small-organ write share and `1.60x` high-norm background spikes) inside the 14 `VSSD-Tiny` `NC-SSD` mixers while leaving `FoveaWarp` coordinates and `_organ_density_kl` 100% untouched (**zero false-negative zoom loss on `26.7%`-recall slices**).
- **Exact Equations (Per Mixer $m \in \{0,\dots,13\}$, Head $h \in \{1,\dots,H_m\}$, $L = H_s W_s$ Tokens):**
  1. **Detached Warped Semantic Prior (`fm2.py:928-936`):** From `FoveaWarp`'s $128\times 128$ `aux_logits` (detached):
     $$p_{\text{raw}} = \text{clamp}\!\big(p_{\text{small}} + 0.25\, p_{\text{large}},\, 0,\, 1\big), \qquad p_{\text{fg}} = \text{Pool}_{H_s, W_s}\!\big(\text{GridSample}(\text{Upsample}_{512}(p_{\text{raw}}),\, \mathcal{G}_{\text{warp}})\big) \in [0, 1]^{B \times L \times 1}$$
  2. **Detached Token L2-Norm Spike Detector (`fm2.py:1057-1060`):**
     $$r_i = \frac{\|x_i^{\text{det}}\|_2}{\frac{1}{L}\sum_{j=1}^L \|x_j^{\text{det}}\|_2 + 10^{-6}}, \qquad s_i = \text{ReLU}(r_i - 1.0)$$
     On normal soft tissue ($r_i \le 1$), $s_i = 0 \implies$ even if a faint Pancreas slice has preview false negative $p_{\text{fg}, i} = 0$, $g_{i,h} = \exp(0) = 1.0$ (zero suppression!). Only high-norm background spikes ($p_{\text{fg}, i} \approx 0, r_i > 1$, targeting `p99 BG / p50 FG = 1.60x`) are damped.
  3. **Repaired Geometric-Mean Reference VNCT Write-Sum Normalization:**
     With learnable head scalars $\alpha_h \in [0, 2.0]$ ($\alpha_h^{(0)} = 0.30$), $d_h \in [0, 2.0]$ ($d_h^{(0)} = 0.30$), and $\tau_h \in [-1.5, 1.5]$ ($\tau_h^{(0)} = 0.0$):
     $$g_{i,h} = \exp\!\Big(\alpha_h\, p_{\text{fg}, i} - d_h\,(1 - p_{\text{fg}, i})\, s_i\Big), \qquad \tilde{\Delta}_{i,h} = \Delta_{i,h}\, g_{i,h}$$
     $$\Delta_{\text{ref}, h}^{\text{geo}}(x) = \exp\!\left(\frac{1}{L}\sum_{j=1}^L \ln\!\big(\max(\Delta_{j,h}^{\text{orig, det}},\, 10^{-6})\big)\right)$$
     $$\hat{\Delta}_{i,h} = \frac{\tilde{\Delta}_{i,h}}{\frac{1}{L}\sum_{j=1}^L \tilde{\Delta}_{j,h} + 10^{-6}} \cdot \Delta_{\text{ref}, h}^{\text{geo}}(x)\, e^{\tau_h}$$
     - **Why $\Delta_{\text{ref}, h}^{\text{geo}}(x)$ improves over `softplus(m.dt_bias)`:** Stateless and batch-size invariant (passes all `fm2.gates`), preserves exact pretrained post-projection step-size scale at Epoch 0 (`tau = 0`, eliminating the `2x–4x` Jensen shrinkage shock of `softplus(dt_bias)`), and by AM-GM ($\text{GM}(\Delta) \le \text{AM}(\Delta)$) automatically clamps slice-wide write-sum inflation whenever outlier background tokens spike.
- **Evaluation of `0.2x` vs `1.0x` LR & 3-Seg vs Single-Cosine 51ep:**
  - **LR Group Placement (`0.2x` `enc_slow_no_wd` WINS with $\Delta_{\text{ref}}^{\text{geo}}$; why `1.0x` was previously tempting):** Under stock `softplus(dt_bias)`, `adn_tau` needed `1.0x` LR just to climb `+0.8..+1.2` quickly in 51 epochs to undo the step-0 Jensen scale drop—at the cost of oscillating `5x` faster than the `0.2x` `VSSD-Tiny` weights. With $\Delta_{\text{ref}, h}^{\text{geo}}(x)$ removing the step-0 scale error, placing `adn_alpha`, `adn_damp`, and `adn_tau` (`252` params) in **`enc_slow_no_wd` (`lr = 0.2x = 2e-4`, `wd = 0.0`)** synchronizes head-gate adaptation with the pretrained `0.2x` `NC-SSD` projections and prevents late-epoch head overshoot.
  - **Schedule (`MONO51` single-cosine WINS decisively over 3-seg 51ep):** In a 3-seg 51-epoch run (`T_max = 17`), `FoveaWarp`'s `aux_logits` prior $p_{\text{fg}}$ is still coarse at Epoch 17 when LR hits `1e-5`, and the Epoch-34 `100x` LR rebound (`1e-3`) shifts `aux_logits` calibration abruptly while `adn_alpha/damp` are already non-zero. Single-cosine 51ep (`W = 3, B = 51`) lets `aux_logits` and `ADN` co-converge monotonically.
- **Parameter Count & LR Groups:**
  - $\Delta\text{Params} = 3 \times 84 = \mathbf{+252}$ parameters (`26.067M`, `+0.001%`, `changed == 393`, `~0.45 h/fold`).
  - 4 optimizer groups: `base_decay` (`1.0x, wd=1e-2`), `base_no_wd` (`1.0x, wd=0.0`), `enc_slow` (`0.2x, wd=1e-2`), **`enc_slow_no_wd` (`0.2x, wd=0.0`: `adn_alpha`, `adn_damp`, `adn_tau`)**.

---

### `C3 (FM2JFG2_51)` — Repaired Pure-2D Sign-Locked `J-SSD` + Two-Tier Safe-Floored Empty-Slice Relaxation

- **Hypothesis & Exact Dual Bug Fix (`M2` + `M3` Without `FM2JFG`'s Overlap Collapse):** Preserves `FM2JFG`'s causal `-68.2%` small-organ 3D `HD95` drop (`-83.6%` Fold 2 GB `85.49 -> 14.04 px`) while eliminating all three causes of its Dice degradation (`KL/gate` saturation, unfloored false-negative zoom loss on `26.7%`-recall slices, and `1.0x` `jssd_betas` LR mismatch).
- **Exact Equations:**
  1. **Fix (a1) — Decouple `_organ_density_kl` from Gated Warp Logits:**
     Let $s_x^{\text{raw}}, s_y^{\text{raw}} \in \mathbb{R}^{B \times 128}$ be the raw 1D outputs of `head_x, head_y`. Compute **ungated** 1D densities for KL supervision:
     $$du_x^{\text{raw}} = \text{softmax}\!\big(\tau \tanh(s_x^{\text{raw}})\big), \qquad du_y^{\text{raw}} = \text{softmax}\!\big(\tau \tanh(s_y^{\text{raw}})\big)$$
     and weight `_organ_density_kl` per slice $b$ by GT foreground presence $\omega_b$ (`1.0` if GT small organ present, `0.20` if only GT large organs present, **`0.0` if all 8 organs absent**):
     $$\mathcal{L}_{\text{KL}} = \frac{\sum_{b=1}^B \omega_b\,\big(\text{KL}(q_{x,b} \,\|\, du_{x,b}^{\text{raw}}) + \text{KL}(q_{y,b} \,\|\, du_{y,b}^{\text{raw}})\big)}{\sum_{b=1}^B \omega_b + 10^{-6}}$$
     *Causal effect:* $\partial \mathcal{L}_{\text{KL}} / \partial s^{\text{raw}}$ no longer passes through $g_{\text{eff}}$, **mathematically eliminating the `1/g` runaway gradient and `tanh` saturation** on small-empty / large-positive slices!
  2. **Fix (a2) — Two-Tier Anatomy-Aware Safe Floor $g_{\text{eff}} \in [g_0, 1]$ (`Never Lose Zoom on Low-Recall Pancreas`):**
     Why gating *solely* when all 8 organs (including Aorta!) are absent is insufficient on its own: Aorta/Liver/Kidneys span `~85–95%` of abdominal CT slices, including slices `50–85 px` away from Gallbladder where Fold 2's `85.49 px` GB `HD95` outliers occur. Conversely, hard-gating to `0` on small-organ absence starves `26.7%`-recall Pancreas slices.
     We solve **both** simultaneously with a smooth two-tier floor driven by detached peak any-organ probability $p_{\text{any}, b} = \max_{y,x}(1 - P_{0, b}^{\text{det}}(y,x)) \in [0, 1]$ and detached stop-grad small-organ presence gate $\tilde{g}_{\text{sm}, b} = \sigma(z_{\text{pres}, b}) \in (0, 1)$ (`JFG_PRES_BIAS_INIT = 2.0`, trained via `0.10 * BCE(z_pres, has_sm)`):
     $$g_{\text{floor}, b} = g_0 + (g_{\min} - g_0)\, p_{\text{any}, b}, \qquad g_0 = 0.10,\quad g_{\min} = 0.40$$
     $$g_{\text{eff}, b} = g_{\text{floor}, b} + (1 - g_{\text{floor}, b})\, \tilde{g}_{\text{sm}, b} \in [0.10,\, 1.00]$$
     $$s_x = g_{\text{eff}} \cdot s_x^{\text{raw}}, \qquad s_y = g_{\text{eff}} \cdot s_y^{\text{raw}}$$
     - **All-organ-empty slices** ($p_{\text{any}} \to 0, \tilde{g}_{\text{sm}} \to 0$): $g_{\text{eff}} \to \mathbf{0.10} \implies 1/J \approx \mathbf{1.05\times}$ (near-identity uniform grid).
     - **Large-organ-only slices** ($p_{\text{any}} \approx 1, \tilde{g}_{\text{sm}} \to 0$): $g_{\text{eff}} \to \mathbf{0.40}$. With non-saturated $|s^{\text{raw}}| \approx 0.5$ on small-organ-absent slices, $1/J$ drops from `2.42x` to `~1.25x`, suppressing empty-slice GB/PC hallucinations (`M3`).
     - **Worst-case `26.7%`-recall faint Pancreas / Z-cap GB slice** ($p_{\text{any}} \approx 1$ because adjacent Liver/Stomach/Kidney/Aorta are always present, even if $\tilde{g}_{\text{sm}} \to 0$): $g_{\text{eff}} \ge \mathbf{0.40}$ (and typically `0.55–0.80`), preserving **`1.69x–2.10x` foveal magnification** (`~380–470 px` effective resolution) so faint polar tips **never** lose zoom!
  3. **Fix (b) — Sign-Locked Mean-Normalized `J-SSD` at `0.2x` Encoder LR (`M2`):**
     $$\beta_{\text{eff}, h} = -\text{clamp}\!\big(\text{softplus}(\theta_h),\, 0.0,\, 1.00\big) \le 0, \qquad \theta_h^{(0)} = \ln(e^{0.20} - 1) = -1.5078 \;\;(\beta_{\text{eff}, h}^{(0)} = -0.20)$$
     $$w_{i,h}^{(J)} = \frac{\text{clamp}(J_i, 0.04, 25.0)^{\beta_{\text{eff}, h}}}{\frac{1}{L}\sum_{j=1}^L \text{clamp}(J_j, 0.04, 25.0)^{\beta_{\text{eff}, h}} + 10^{-6}}, \qquad \Delta_{i,h} \leftarrow \Delta_{i,h}\, w_{i,h}^{(J)}$$
     Guarantees $100\%$ of the 84 heads stay strictly anti-dilutive ($\beta_{\text{eff}, h} \le 0$, zero area-cancelling heads!) with a smooth initial $1.18\times$ zoomed-organ write boost and synchronized `0.2x` LR updates under 51-epoch single-cosine (`MONO51`).
- **Parameter Count & LR Groups:**
  - $\Delta\text{Params} = \mathbf{+1,249}$ parameters (`presence_head`: `Linear(50, 24)` [1,224] + `Linear(24, 1)` [25]; `p_any` computed parameter-free from `probs_d`; `26.068M` total, `+0.0048%`, `changed == 393`, `~0.45 h/fold`).
  - `presence_head.*` in `base_decay` (`1.0x, wd=1e-2`); **`jssd_betas` (`84` scalars) moved to `enc_slow_no_wd` (`0.2x, wd=0.0`)**.

---

### `C4 (FM2AWE2D_51)` — Pure-2D 28-Param `AWE-4` Hounsfield Soft-Tissue Decomposer (`tri_slice=False`)

- **Hypothesis & Mechanism (`PC1` & `M4` in Pure 2D Without `TriSlice`):** Tests whether decomposing the single center slice $x_c \in [0, 1]^{B \times 1 \times 512 \times 512}$ into 4 learnable asymmetric-tanh Hounsfield soft-tissue bands resolves `PC1` (`26.7%` Pancreas `128x128` preview recall across 17/18 volumes) and unlocks `VSSD-Tiny`'s RGB opponent-channel stem filters—**at pure-2D speed (`0.45 h/fold`) and zero 2.5D inter-slice Z-spacing overfitting**.
- **Exact Equations (`28` Scalar Parameters in `AdaptiveWindowExtractor4`, `fm2.py:475-500`):**
  1. **4 Asymmetric-Tanh Soft-Tissue Windows + Total-Pass-Through Residual (TPR):**
     For $k \in \{1, 2, 3, 4\}$ with $\mu^{(0)} = (0.24, 0.37, 0.50, 0.65)$, $\sigma_{\text{min}} = 0.03$, $\sigma^{(0)} = 0.14$, $\lambda_k = \sigma(\zeta_k)$ ($\zeta_k^{(0)} = 0 \implies \lambda_k^{(0)} = 0.5$):
     $$\sigma_k(x_c) = \mathbb{1}[x_c < \mu_k]\big(\text{softplus}(\ell_{\text{lo}, k}) + 0.03\big) + \mathbb{1}[x_c \ge \mu_k]\big(\text{softplus}(\ell_{\text{hi}, k}) + 0.03\big)$$
     $$b_{\text{win}, k}(x_c) = \frac{1}{2}\!\left(\tanh\!\left(\frac{x_c - \mu_k}{\sigma_k(x_c)}\right) + 1\right), \qquad B_k(x_c) = (1 - \lambda_k)\, b_{\text{win}, k}(x_c) + \lambda_k\, x_c$$
  2. **Pure-2D `FoveaWarp` Multi-Window Preview (`in_ch = 6`, Zero Z-Differences):**
     $$\mathbf{P}_{128} = \text{AvgPool}_{4\times 4}\!\big([B_1(x_c), B_2(x_c), B_3(x_c), B_4(x_c)]\big) \in [0, 1]^{B \times 4 \times 128 \times 128}$$
     Concatenated with 2D CoordConv $[c_x, c_y]$ $\implies 6$ channels into `FoveaWarp.enc1 = Conv2d(6, 24, 3, 1, 1)` (eliminating `dz_prev, dz_next` and all three `z_enc112 / z_enc56 / z_enc256` bridges from `FM2MW3`).
  3. **Convex 3-Channel Opponent-Activating `VSSD-Tiny` Stem Input (`changed == 393`):**
     $$W = \text{softmax}(F_{\text{logits}},\, \text{dim}=-1) \in \Delta^{3 \times 4}, \qquad \mathbf{X}_{3, \text{raw}} = W \mathbf{B}(x_c) \in [0, 1]^{B \times 3 \times 512 \times 512}$$
     Warped via `mipmap_warp_sample` onto $224\times 224$. Unlike `FM2FULL`'s `x_center.repeat(1, 3, 1, 1)` (which zeroes out every RGB color-opponent kernel in ImageNet-pretrained `encoder.patch_embed.conv1`), $\mathbf{X}_{3, \text{raw}}$ feeds 3 distinct convex HU combinations (bile/fluid vs parenchyma vs vascular/border) while keeping pixel range in $[0, 1]$ and `encoder.patch_embed.conv1` 100% unmodified (`changed == 393`). Unwarped `haar2d(x_center)` (`haar_fr`) remains unchanged.
- **Parameter Count & LR Groups (51-Epoch Single-Cosine `MONO51`):**
  - $\Delta\text{Params} = 28 \text{ (`awe4`) } + 648 \text{ (`fovea.enc1`: }(6-3)\times 24 \times 9\text{)} = \mathbf{+676}$ parameters (`26.068M`, `+0.0026%`, `changed == 393`, `~0.45 h/fold`).
  - `awe4.*` (`28` scalars) in `base_no_wd` (`1.0x = 1e-3, wd=0.0`, allowing window widths $\sigma_k$ sufficient travel over 51 epochs without weight decay pulling window centers $\mu_k \to 0$); `fovea.enc1` in `base_decay` (`1.0x, wd=1e-2`); `jssd_betas` unchanged from `FM2FULL` to keep `C4` a clean single-factor `AWE-4` screen.

---

### `C5 (FM2PLUS51)` — Orthogonal 4-Stage Pure-2D Synthesis (`MONO51 + AWE2D + JFG2 + ADN-Geo`)

- **Hypothesis & Causal Synergy Chain:** Combines the four compatible, non-overlapping mechanisms into a single pure-2D `~0.46 h/fold` architecture where upstream contrast sharpening directly amplifies downstream geometric gating and anti-dilution:
  1. **`AWE-4` (`PC1` $\to$ upstream amplifier):** Sharpens bile (`0..+25 HU`) and pancreas (`+30..+60 HU`) contrast in `FoveaWarp`'s $128\times 128$ preview, boosting `aux_logits` recall on faint polar Z-caps (`M4`). Higher-recall `aux_logits` simultaneously makes **`JFG2`'s `presence_head`** cleaner (`M3`) and **`ADN-Geo`'s `p_fg` foreground prior** sharper (`M1`).
  2. **`JFG2` (`M3` + `M2` $\to$ safe-floored geometry):** Decoupled ungated `du_raw` KL prevents `head_x/y` `tanh` saturation; the two-tier floor $g_{\text{eff}} \in [0.10 + 0.30\, p_{\text{any}},\, 1.0]$ cuts empty-slice 3D `HD95` outliers while guaranteeing $\ge 1.69\times$ zoom even on borderline polar slices.
  3. **Unified Single-Pass `J-SSD + ADN-Geo` Boltzmann Write Kernel (`M1` + `M2`, Zero Double-Counting):**
     Inside `_wrap_nc_ssd`, `J-SSD` and `ADN-Geo` compose into a **single** denominator-normalized write modulation using the pre-modulation detached geometric-mean reference $\Delta_{\text{ref}, h}^{\text{geo}}(\Delta^{\text{orig}})$:
     $$\tilde{\Delta}_{i,h} = \Delta_{i,h}^{\text{orig}} \cdot \text{clamp}(J_i, 0.04, 25.0)^{\beta_{\text{eff}, h}} \cdot \exp\!\Big(\alpha_h\, p_{\text{fg}, i} - d_h\,(1 - p_{\text{fg}, i})\,\text{ReLU}(r_i - 1.0)\Big)$$
     $$\hat{\Delta}_{i,h} = \frac{\tilde{\Delta}_{i,h}}{\frac{1}{L}\sum_{j=1}^L \tilde{\Delta}_{j,h} + 10^{-6}} \cdot \Delta_{\text{ref}, h}^{\text{geo}}(\Delta^{\text{orig}})\, e^{\tau_h}$$
     - **Anti-Stacking Bounds (Protecting the Large-Organ Guard `>= -1.00`):** To prevent multiplicative FG/BG gain stacking between $J_i^{\beta_{\text{eff}}}$ and $e^{\alpha p_{\text{fg}}}$ from over-concentrating global state $S_h$ on 5–10 pixels at the expense of the 6 large organs, `C5` uses gentle calibrated initializations and caps:
       - $\beta_{\text{eff}, h} = -\text{clamp}(\text{softplus}(\theta_h), 0, \mathbf{0.75})$ with $\beta_{\text{eff}, h}^{(0)} = \mathbf{-0.15}$ (`1.37x` initial zoomed-vs-compressed geometric bias).
       - $\alpha_h \in [0, \mathbf{1.00}]$ with $\alpha_h^{(0)} = \mathbf{0.20}$, $d_h \in [0, \mathbf{1.50}]$ with $d_h^{(0)} = \mathbf{0.30}$, $\tau_h \in [-1.0, 1.0]$ with $\tau_h^{(0)} = 0.0$ (`1.46x` initial semantic-vs-`1.6x`-spike bias).
       - Combined Epoch-1 FG-vs-spiky-BG write advantage $= 1.37 \times 1.46 = \mathbf{2.00\times}$, smoothly lifting small-organ write share from `4.30%` into the `~7.5–9.0%` sweet spot while keeping normal soft-tissue large organs fully represented.
  4. **`MONO51` Schedule:** 3-epoch linear warmup + 48-epoch single monotonic cosine decay (`W = 3, B = 51`), zero mid-run LR rebound.
- **Exact Parameter Count & 4-Group LR Placement:**
  - $\Delta\text{Params} = +676 \text{ (`AWE-4` + `enc1`) } + 1,249 \text{ (`presence_head`) } + 252 \text{ (`adn_alpha/damp/tau`) } = \mathbf{+2,177}$ parameters (`26.067M -> 26.069M`, **`+0.0084%`**, `changed == 393`, `~0.46 h/fold`).
  - **Group 0 `base_decay` (`1.0x = 1e-3, wd = 1e-2`):** `CMLD` decoder, `FoveaWarp` (including `enc1` & `presence_head`), `hf_enc256`, `sg_frb256` convs, `ihaar_head`.
  - **Group 1 `base_no_wd` (`1.0x = 1e-3, wd = 0.0`):** `awe4.*` (`28` scalars) and zero-init `sg_frb256` gamma.
  - **Group 2 `enc_slow` (`0.2x = 2e-4, wd = 1e-2`):** All `393` pretrained `VSSD-Tiny` encoder tensors.
  - **Group 3 `enc_slow_no_wd` (`0.2x = 2e-4, wd = 0.0`):** All `336` NC-SSD head-modulation scalars (`jssd_betas` [84], `adn_alpha` [84], `adn_damp` [84], `adn_tau` [84]).

---

## 4. Master Comparison & Failure-Mode Immunity Matrix

| Candidate | Active Mechanisms | $\Delta$Params (Total) | Est. A100 Time (51ep) | `init_check` `changed` | Solves M1 (`4.3%` write, `1.6x` BG spike) | Solves M2 (`beta` under-act / cancel) | Solves M3 (`85.5px` F2 GB HD95) | Solves PC1/M4 (`26.7%` recall) | Immune to `MW3` & `JFG` Failure Modes? |
|---|---|---:|---:|---:|---|---|---|---|---|
| **Saved `FM2FULL (e51)`** | 3-seg `T_max=17` baseline | `+0` (`26.067M`) | `0.45 h` | `393` | No | No | No | No | Suffers `T_max=17` rush + ep-34 `100x` rebound (`70.86%` mean) |
| **`C1 (FM2MONO51)`** | `W=3` + 48ep single cosine | **`+0`** (`26.067M`) | **`0.44 h`** | **`393`** | No | No | No | No | **Yes:** Pure schedule anchor eliminating `100x` LR rebound |
| **`C2 (FM2ADN51)`** | `MONO51` + `ADN-Geo` (`0.2x` LR) | **`+252`** (`26.067M`) | **`0.45 h`** | **`393`** | **Yes** (VNCT + spike damp) | Partial (via `p_fg`) | Indirect (BG spike damp) | Safe (`gate=1` when `p_fg=0, r<=1`) | **Yes:** Zero warp/KL touch + fixes `softplus(dt_bias)` step-0 shock |
| **`C3 (FM2JFG2_51)`** | `MONO51` + decoupled KL + `g in [0.10..0.40, 1]` + `beta<=0` (`0.2x`) | **`+1,249`** (`26.068M`) | **`0.45 h`** | **`393`** | Partial (area write boost) | **Yes** (`100%` heads `<= 0` @ `0.2x`) | **Yes** (`1/J: 2.42x -> ~1.05–1.25x` empty) | **Protected** (`g >= 0.40` keeps `>=1.69x` zoom) | **Yes:** Fixes KL/gate `tanh` saturation, polar zoom loss, & `5x` LR mismatch |
| **`C4 (FM2AWE2D_51)`** | `MONO51` + pure-2D `AWE-4` (`preview_in=4+2`, `X3=W B`) | **`+676`** (`26.068M`) | **`0.45 h`** | **`393`** | Partial (stem contrast) | No | Indirect (fewer preview FPs) | **Yes** (4 soft-tissue HU bands) | **Yes:** Drops `TriSlice` (`-75%` I/O cost) & Z-spacing overfitting |
| **`C5 (FM2PLUS51)`** | `MONO51` + `AWE2D` + `JFG2` + `ADN-Geo` (bounded joint kernel) | **`+2,177`** (`26.069M`) | **`0.46 h`** | **`393`** | **Yes** | **Yes** | **Yes** | **Yes** (`AWE-4` sharpens `JFG2` & `ADN`) | **Yes:** Full 4-stage orthogonality + bounded FG gain protects large organs |

---

## 5. Preliminary Tournament Ranking & Execution Strategy

### 5.1 Expected 51-Epoch Small-Organ Dice + 3D `HD95` Performance Ranking
1. **Rank 1 — `C5 (FM2PLUS51)` (`+2,177` params, `0.46 h/fold`):** Highest expected joint small-organ Dice and 3D `HD95`. Uniquely closes the causal loop where `AWE-4` raises `128x128` Pancreas/Gallbladder preview recall (`PC1`), directly improving both `JFG2`'s empty-slice relaxation (`M3`) and `ADN-Geo`'s warped `p_fg` token prior (`M1`), while bounded single-pass Boltzmann normalization (`beta_max=0.75, alpha_max=1.0`) at `0.2x` LR protects the 6 large organs.
2. **Rank 2 — `C3 (FM2JFG2_51)` (`+1,249` params, `0.45 h/fold`):** Highest single-mechanism impact on Fold 2 (`85.49 px` GB `HD95` + `62.40%` 51ep GB Dice). Decoupling `_organ_density_kl` onto ungated `du_raw` and enforcing the two-tier floor $g_{\text{eff}} \ge 0.10 + 0.30\, p_{\text{any}}$ recovers `FM2JFG`'s Epoch-50 Fold 2 surge (`69.23%`) while curing its Fold 1 Pancreas drop.
3. **Rank 3 — `C2 (FM2ADN51)` (`+252` params, `0.45 h/fold`):** Safest pure-encoder Dice gain (`zero` warp/coordinate risk), rendered initialization-exact at `0.2x` LR by replacing `softplus(dt_bias)` with the detached geometric-mean reference $\Delta_{\text{ref}, h}^{\text{geo}}(x)$.
4. **Rank 4 — `C4 (FM2AWE2D_51)` (`+676` params, `0.45 h/fold`):** Cleanest low-cost (`28` window scalars + `648` preview conv params) test of pure-2D multi-window Hounsfield contrast on `PC1` (`26.7%` Pancreas recall) and VSSD stem opponent-channel activation without `TriSlice` overhead.
5. **Rank 5 (Mandatory Gate-0 Control in Execution Order) — `C1 (FM2MONO51)` (`+0` params, `0.44 h/fold`):** Must be run **first** (`~0.88 A100-h` across Folds 1–2) so every architectural candidate (`C2`–`C5`) is judged cleanly against both saved 3-seg 51ep `FM2FULL` (`70.86%`) and un-rebounded 51ep `FM2MONO51`, alongside 150ep `FM2FULL` (`72.75%`) and `448` `CM3DGHO` (`74.46%`).
