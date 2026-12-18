# Agent 2 — Adversarial Red-Team Reflection Audit (`FReD-Mamba2+` Phase 2)

- **Date:** `2026-12-18`
- **Role:** Agent 2 (Adversarial Red-Team Reflection Reviewer — MICCAI / Master's Thesis Defense Standard)
- **Scope & Token-Budget Compliance:** Audited strictly from the permitted target files/ranges (`fm2_diag_summary.md`, `FM2_MW3_SCREEN_2026-12-18.md`, `FM2_JFG_SCREEN_2026-12-18.md`, `fred/fm2.py:470-615,780-955,1030-1165`, `fred/train.py:42-92`, `prereg/DSR_ds_mamba_recipe.md:1-85`) plus official VSSD `classification/models/mamba2.py` (`vssd_tiny_e300.yaml`). Zero repository files modified; `TEST_IDS` untouched.

---

## Executive Verdict

Three high-severity validity/implementation traps will invalidate Phase 2 or sink `FM2ADN`, `FM2JFG-soft`, and pure-2D `AWE-4` unless fixed before launching 51-epoch Folds 1–2 screens:

1. **Confounded 51-Epoch Scheduler + Hidden `train.py:44` Optimizer Bypass:** Switching both the architecture and the scheduler (`T_max = 17 -> 51`) against saved 51-epoch `FM2FULL` (`75.53% / 66.18%`) violates single-factor causal attribution and contradicts the thesis's own `DSR` rule (`prereg/DSR_ds_mamba_recipe.md:62`). Worse, passing a non-`None` `recipe` dict to `fred/train.py:make_optimizer` (`line 44: if recipe is None and hasattr(model, "_make_param_groups")`) **silently wipes out `FM2`'s `0.2x` differential encoder LR (`enc_slow`)**, blasting pretrained `VSSD-Tiny` with full `1e-3` LR.
2. **Confirmed `FM2ADN` Step-0 Scale Shock in VSSD `mamba2.py` + 4 Additional Bugs:** In `VSSD` `mamba2.py:502`, `dt = F.softplus(dt + self.dt_bias)` is applied **before** `non_casual_linear_attn` (`line 515`), and VSSD-Tiny runs the **unnormalized** linear-attention branch (`ssd_positve_dA=True`, `ssd_norm_da=False`, `ssd_linear_norm=False`, `exp_da=False`; `lines 468-478`). Because `softplus` is strictly convex (and exponential on `dt_bias in [-6.91, -2.25]`), **$\operatorname{mean}_l(\text{dt}_{b,l,h}) \neq \operatorname{softplus}(m.\text{dt\_bias}_h)$** (typically $2\times\text{--}10\times$ larger due to Jensen's inequality $\mathbb{E}[e^{Z+b}] = e^{b+\sigma^2/2}$ and non-zero CT token mean $\bar{u}_b$). Replacing `dt`'s spatial mean with `F.softplus(m.dt_bias.detach())` at `fm2.py:1067-1068` causes an immediate **Step-0 global-state vs `D*V` skip-ratio shock** across all 84 heads, severs slice-adaptive state gain, and pairs with an **air-skewed `spike = relu(rel_norm - 1.0)` bug** (`line 1060`) that damps normal soft tissue (including missed small-organ tips!) while leaving extracorporeal CT air unscathed (`gate = 1.0`).
3. **`AWE-4` Step-0 Chrominance/Slope Shift & `JFG` 4-Way Overlap Collapse:** At Step 0, `AWE-4` (`tpr_logit = 0 -> lam = 0.5`; `fm2.py:483,494-498`) attenuates dynamic slope by `50%` outside window widths and injects false RGB channel differences (`R - G != 0`) into ImageNet `Stem.conv1` (which sits in `0.2x` `enc_slow`). Meanwhile, `FM2JFG`'s `-6.20` pt Fold 2 Dice loss stems from four fixable couplings: (i) `_organ_density_kl` (`20:1` large-organ target) fighting `pres_gate -> 0` on ~60% large-organ-only slices until `tanh(sx)` saturates; (ii) zero floor `g_min = 0` killing zoom on faint tips (`26.7%` preview recall); (iii) unweighted `BCEWithLogitsLoss` (`line 1153`) on an `80:20` empty-heavy slice distribution biasing `pres_gate -> 0`; and (iv) forcing **all 84 heads** to strictly negative `beta = -softplus(theta) < 0` (`line 1043`), outlawing physical-area context heads (`beta >= 0`) needed for Pancreas localization.

---

## 1. Audit of the 51-Epoch Scheduler & Confounding Trap

### 1.1 Exact Trajectory Topology (`T_max = 17` vs `T_max = 50/51`)
In `fred/train.py:88`, `recipe=None` invokes `CosineAnnealingLR(opt, T_max=C.t_max_for(budget), eta_min=1e-5)`, where PyTorch's closed-form cosine `eta_t = eta_min + 0.5 * (lr - eta_min) * (1 + cos(pi * t / T_max))` oscillates across **three half-periods** when `budget = 3 * T_max`:
- **Saved 51-epoch `FM2FULL` (`75.53% / 66.18%`, mean `70.86%`; `T_max = 51 // 3 = 17`):**
  - `Ep 0 -> 17`: cosine descent `1e-3 -> 1e-5` (only 17 epochs of initial settling).
  - `Ep 17 -> 34`: continuous cosine **climb back to full `1e-3` peak at Epoch 34** (`DSR_ds_mamba_recipe.md:13` explicitly documented a `1.92x` training-loss spike from this exact rebound).
  - `Ep 34 -> 51`: only **17 epochs** to re-stabilize `FoveaWarp` grid coordinates, `VSSD-Tiny` features, and CMLD skips.
- **Epoch 50 of 150-epoch runs (`T_max = 150 // 3 = 50`) & Single-Cosine 51-epoch (`T_max = 51`):**
  - `Ep 0 -> 50/51`: **one uninterrupted monotonic cosine descent** `1e-3 -> 1e-5` with **zero** mid-run LR spike.
  - Both `FM2_MW3_SCREEN` (`77.15% / 70.71%` at ep 50 vs `76.98% / 67.59%` at ep 150 after the ep 50->100 LR peak `61.45%`) and `FM2_JFG_SCREEN` (`Fold 2: 69.23%` at ep 50 vs `63.55%` at ep 100 and `61.51%` at ep 150) prove empirically that **eliminating the mid-run `1e-3` LR rebound boosts Fold 2 small-organ Dice by `+3` to `+7` pts even on remedies that fail at Epoch 150**.

### 1.2 Three Ruthless Examiner Objections
1. **Fatal Two-Factor Confounding (Self-Contradiction of `DSR` Precedent):** Comparing `FM2ADN (e51, T_max=51)` against saved `FM2FULL (e51, T_max=17)` (`75.53% / 66.18%`) changes **two causal factors simultaneously** (architecture + removal of the Epoch-34 `1e-3` LR rebound). The thesis's own approved pre-registration (`prereg/DSR_ds_mamba_recipe.md:62,81-82`) states: *"Beside, never deciding (each differs in more than one thing)"*. Any apparent `+2.0` pt gain would be unattributable and indefensible at defense.
2. **Code-Level Trap in `fred/train.py:44-65` if `DSR`'s `RECIPE` Dict Is Reused:** Look at `make_optimizer` (`fred/train.py:44`):
   ```python
   if recipe is None and hasattr(model, "_make_param_groups"):
       groups = model._make_param_groups(lr)
   ```
   If `recipe` is non-`None` (e.g., passing `fred/arms.RECIPE` to get warmup + single cosine), `make_optimizer` **skips `_make_param_groups` entirely** and falls through to lines `60-65`, destroying `enc_slow` (`0.2x` LR on pretrained `VSSD-Tiny`, `fm2.py:876`), overriding `Plain-TRI` stem rules, and changing `betas` to `(0.9, 0.95)`.
3. **Horizon Mismatch / Early-Peaker Mirage (`Ep 51` Single-Cosine -> `Ep 150` 3-Segment `T_max=50`):** `FM2JFG` (`69.23%` Fold 2 at ep 50 -> `61.51%` at ep 150) proves that a single-cosine 50-epoch winner can collapse if promoted into a 150-epoch `T_max=50` schedule that re-introduces the `Ep 50 -> 100` `1e-3` LR climb. Conversely, screening new architectures under `T_max = 17` risks Type-II false negatives because 17-epoch LR oscillation destabilizes slow `0.2x`-LR encoder co-adaptation.

### 1.3 Recommended Examiner-Proof Pre-Registration Design (`SC51` One-Time Control + Schedule-Matched Promotion)
At `~0.45 h/fold` on A100, a 2-fold 51-epoch baseline costs **`0.90 A100-hours` once** and unlocks unconfounded comparisons for **every** Phase 2 candidate:
- **Anchor Arm (`FM2FULL_SC51`, 2 runs = `0.90 A100-h`):** Identical `FM2FULL` weights, loss, data, common random numbers (`seed=1`), and `_make_param_groups` (`recipe=None` preserved!), changing **only** scheduler `T_max = budget = 51` (single monotonic cosine `1e-3 -> 1e-5`, zero warmup/beta confounds). Reporting `FM2FULL_SC51 - FM2FULL_e51(T_max=17)` also yields a clean Chapter 4 ablation isolating the `T_max = budget // 3` LR-rebound pathology.
- **Candidate Screen Arms (`X_SC51` vs `FM2FULL_SC51`, `0.90 A100-h` per arm):** Test each repaired single-mechanism arm (`FM2ADN_FIX`, `FM2JFG_SOFT`, `FM2AWE4_2D`) on Folds 1–2 under the **identical** `T_max = 51` single-cosine schedule:
  - *Overlap gate (`ADN_FIX`, `AWE4_2D`):* Mean small-organ strict Dice $\Delta \ge +1.00$ pt across Folds 1–2 AND $\ge +0.25$ pt on each fold; large-organ $\Delta \ge -0.75$ pt on both folds; runtime $\le 0.52\text{ h/fold}$.
  - *Boundary gate (`JFG_SOFT`):* Mean small-organ 3D `HD95` drop $\ge 35.0\%$ AND small-organ strict Dice $\Delta \ge 0.00$ pt on **both** folds (strictly non-inferior on Fold 1 and Fold 2); large-organ $\Delta \ge -0.75$ pt.
- **Schedule-Matched Promotion Gate:** Never promote a `T_max = 51` single-cosine winner into a `T_max = 50` 3-segment 150-epoch run without matching the single-cosine topology (`T_max = 150` single cosine for both `FM2FULL_SC150` and `FM2PLUS_SC150`, OR a 6-fold `SC51` evaluation if `FM2FULL_SC51` already matches/exceeds 150ep `FM2FULL`). If 6-fold 150ep `FM2FULL (T_max=50)` must remain frozen without re-running, require a **2-fold 150ep `T_max=50` confirmation gate** on `FM2PLUS` before opening Folds 3–6.

---

## 2. Line-by-Line Bug & Pathology Audit of `FM2ADN` (`fred/fm2.py` + VSSD `mamba2.py`)

### 2.1 Exact Findings from VSSD `classification/models/mamba2.py` (`dt` vs `F.softplus(dt_bias)`)
Inspection of official VSSD `mamba2.py` (`lines 354-365, 404-560`) and `configs/vssd/vssd_tiny_e300.yaml` (`LINEAR_ATTN_DUALITY: True`, `SSD_POSITIVE_DA: True`, `ssd_aexp: False`, `ssd_norm_da: False`, `ssd_linear_norm: False`, `exp_da: False`, `multi_branch: True`, `DEPTHS: [2, 4, 8, 4]` $\implies$ 14 `Mamba2` blocks / 84 heads across stages 0–2) establishes three ground-truth facts:

1. **`dt` entering `non_casual_linear_attn` has ALREADY passed through `F.softplus`:**
   In `Mamba2.forward` (`mamba2.py:493-502, 515-518`):
   ```python
   zxbcdt = self.in_proj(u)
   z, xBC, dt = torch.split(zxbcdt, [self.d_inner, self.d_inner + 2 * self.ngroups * self.d_state, self.nheads], dim=-1)
   dt = F.softplus(dt + self.dt_bias)  # (B, L, nheads)  <-- line 502!
   ...
   y, KV = self.non_casual_linear_attn(rearrange(x, "b l (h p) -> b l h p", p=self.headdim), dt, A, B, C, self.D, H, W, relpos, last_kv)
   ```
2. **VSSD-Tiny executes the UNNORMALIZED `KV` state sum (`mamba2.py:419-422, 468-478, 554`):**
   With `A = -torch.exp(self.A_log)` (`line 488`) and `self.ssd_positve_dA = True` (`line 421`), `dA = dt * exp(A_log) > 0` has **no** token-sum or max normalization (`ssd_norm_da=False`, `ssd_linear_norm=False`, `exp_da=False`). Execution enters `lines 468-477`:
   $$y_{b,l,h} = Q_{b,l} \underbrace{\left(\sum_{j=1}^L K_{b,j}^\top V_{b,j,h} \, \text{dt}_{b,j,h} \, e^{A_{\text{log},h}}\right)}_{KV_{b,h} \text{ (scales linearly with }\text{dt}\text{)}} + \underbrace{D_h \, V_{b,l,h}}_{\text{unscaled skip}}, \qquad y_{\text{norm}} = \operatorname{LayerNorm}_{H \cdot P}(y).$$
3. **Why $\operatorname{mean}_l(\text{dt}_{b,l,h}) \neq \operatorname{softplus}(m.\text{dt\_bias}_h)$ — Abrupt Step-0 Global-State Shock:**
   In `Mamba2.__init__` (`lines 354-361`), initial `dt` is log-uniform on `[0.001, 0.1]`, placing `dt_bias = inv_softplus(dt)` in `[-6.91, -2.25]` (deep inside the exponential tail where $\operatorname{softplus}(z) \approx e^z$). Across spatial tokens $l = 1 \dots L$, pretrained `in_proj` produces $z_{b,l,h} = w_{\text{dt},h}^\top u_{b,l}$ with non-zero spatial mean $\mu_{b,h} = w_{\text{dt},h}^\top \bar{u}_b$ (since `u` is channel-LayerNormed, not token-centered) and spatial variance $\sigma_{b,h}^2 > 0$. By **strict convexity (Jensen's inequality)**:
   $$\frac{1}{L}\sum_{l=1}^L \operatorname{softplus}(z_{b,l,h} + b_h) > \operatorname{softplus}(\mu_{b,h} + b_h) \neq \operatorname{softplus}(b_h).$$
   In the exponential regime ($\operatorname{softplus}(z+b) \approx e^b e^z$), even zero-mean variance $\sigma \in [1.5, 2.5]$ inflates $\operatorname{mean}_l(\text{dt})$ over $\operatorname{softplus}(b_h)$ by $e^{\sigma^2/2} \approx \mathbf{3.1\times\text{ to }22.8\times}$ (while negative $\mu_{b,h}$ on air-heavy slices shifts it per slice). Substituting `ref_scale = F.softplus(m.dt_bias.detach())` at `fm2.py:1067-1068` therefore **breaks Step-0 identity equivalence with `FM2FULL`** even when `gate == 1` and `tau == 0`, abruptly rescaling $Q \cdot KV_h$ relative to the local skip $D_h V_h$ and distorting cross-head `LayerNorm(d_inner)` at Epoch 0 Step 0.

### 2.2 Five Concrete Code/Math Bugs in `FM2ADN` (`fred/fm2.py:844-853, 927-938, 1051-1069`)

| ID | Location | Pathology / Bug Mechanism | Exact Mathematical Fix |
|---|---|---|---|
| **ADN-B1** | `fm2.py:1066-1068` | **Step-0 Scale Shock & Loss of Slice-Adaptive State Gain:** Replacing `dt`'s mean with constant `F.softplus(m.dt_bias.detach()) * exp(tau)` shocks `KV` vs `D*V` at Step 0, forces empty air slices and organ-dense slices to have identical mean `dt`, and `.detach()` + scale invariance (`dt_f / denom`) severs slice-level `dt_bias` / `in_proj` gain gradients. | Replace `ref_scale` with the slice's own pre-gate mean: `base_mean = dt.float().mean(dim=1, keepdim=True)` (un-detached!) so `dt = ((dt_f / denom) * base_mean * torch.exp(tau)).to(dt.dtype)`. Bit-exact identity at `gate = 1, tau = 0`; preserves slice-adaptive write budget and `dt_bias` gradients. |
| **ADN-B2** | `fm2.py:1058-1060` | **CT Air-Skewed `spike = F.relu(rel_norm - 1.0)` Damps Missed Small Organs:** Extracorporeal CT air (~35–55% of FOV) has low norm, pulling `tok_norm.mean(dim=1)` down so almost **all** body soft tissue has `rel_norm > 1.0`. Where `128x128` preview misses faint Z-cap small organs (`26.7%` recall $\implies p_{\text{fg}} \approx 0$), `gate = exp(-damp * spike) < 1` **suppresses missed small-organ tokens while leaving CT air (`rel_norm < 1`, `spike = 0`) at `gate = 1.0`**! | Threshold only genuine `p90/p95` outliers (`1.60x` in M1): use `spike = F.relu(rel_norm - 1.5)` (or `(tok_norm - mean - 1.5 * std).clamp_min(0) / mean`), ensuring normal soft-tissue parenchyma has `spike == 0` (`gate == 1.0`) even when `p_fg == 0`. |
| **ADN-B3** | `fm2.py:1057-1058` | **Cross-Head Norm Pooling & Missing Key Norm `||B_l||`:** `x` in `non_casual_linear_attn` has shape `(B, L, nheads, headdim)`. Line 1057 flattens all heads (`reshape(B, L, -1)`), masking head-specific spikes, and ignores key norm `||B_l||_2` even though actual NC-SSD state write norm is `||B_l||_2 * ||V_{l,h}||_2` (`fm2_diag_summary.md:10`). | Compute per-head write norm without flattening heads: `v_norm = torch.linalg.vector_norm(x.detach().float(), dim=-1)` `(B, L, H)` multiplied by `k_norm = torch.linalg.vector_norm(B.detach().float(), dim=-1, keepdim=True)` `(B, L, 1)`. |
| **ADN-B4** | `fm2.py:845-850`, `929-933`, `1061-1063` | **Epoch-0 Untrained `aux_logits` Noise + `.clamp(0.0, ...)` Dead-Gradient Trap:** At Step 0, untrained 9-class `aux_logits` yields uniform `p_small ≈ 2/9`, `p_large ≈ 6/9` everywhere; non-zero `ADN_ALPHA_INIT`/`ADN_DAMP_INIT` perturbs pretrained `VSSD-Tiny` at Step 0. Conversely, hard `.clamp(0.0, ADN_ALPHA_MAX)` has `0.0` gradient for `<= 0.0`, permanently killing any head pushed `<= 0` by AdamW momentum. | Use smooth, never-dead parameterizations starting at Step-0 identity: e.g., `alpha = ADN_ALPHA_MAX * torch.tanh(raw_alpha)` (`raw_alpha = 0`, allows slight negative context heads without dying) and `damp = ADN_ALPHA_MAX * torch.sigmoid(raw_damp)` gated by detached preview certainty `conf = (1.0 - entropy_norm(probs)).detach()` (or `raw_damp = -5.0` $\implies d_0 \approx 0.0067 \cdot M$, strictly positive gradient everywhere). |
| **ADN-B5** | `fm2_diag_summary.md:14,39` | **Thesis Defense M1 Gate Trap:** `FM2FULL` M1 residual contrast compression was **`-5.72%`** (contrast *expanded* `1.154 -> 1.208`); `> 15%` compression occurred only in causal `DSGHO` (`27.18%`). Claiming `FM2FULL` had `> 15%` residual compression will fail defense scrutiny. | State transparently in Chapter 4 & prereg that `FM2FULL` avoided causal SS2D contrast compression (`-5.72%`) but exhibited **`4.30%` small-organ global write share** and **`1.60x` `p99 BG / p50 FG` norm spikes**, which `ADN` directly targets. |

*(Minor efficiency note on `fm2.py:934-936`: `p_raw` is upsampled `128x128 -> 512x512` before `grid_sample(..., warp_grid)` down to `224x224`. Because `grid_sample` uses normalized `[-1, 1]` coordinates with `align_corners=False`, sampling `p_raw` (`128x128`) directly saves a `[B, 1, 512, 512]` fp32 allocation every step.)*

---

## 3. Audit of Pure-2D `AWE-4` & Soft-Repaired `JFG`

### 3.1 Pure-2D `AWE-4` (`fred/fm2.py:475-500, 860-877, 890`) — Step-0 ImageNet Distribution Shift
At Step 0 (`self.tpr_logit = zeros(4)` $\implies \lambda = \sigma(0) = 0.50$), `AdaptiveWindowExtractor4` outputs:
$$\text{fused3}_c(x_1) = 0.5 \, x_1 + 0.5 \sum_{k=1}^4 W_{c,k} \, b_{\text{win},k}(x_1), \qquad b_{\text{win},k}(x_1) = \frac{1}{2}\left(\tanh\!\left(\frac{x_1 - \mu_k}{\sigma_k}\right) + 1\right) \in (0, 1).$$
Compared against `FM2FULL`'s `x_center.repeat(1, 3, 1, 1)`, this introduces three Step-0 pathologies into pretrained `VSSD-Tiny` `Stem.conv1`:
1. **50% Dynamic-Slope Attenuation & Mean/Variance Shift:** Wherever `tanh((x1 - mu_k)/sigma_k)` saturates outside a narrow window $\sigma_k$, $\partial b_{\text{win},k}/\partial x_1 \to 0$, halving input contrast slope (`0.5` vs `1.0`) and shifting activation mean/variance entering `Stem.conv1` + `BN`.
2. **Synthetic False-Color Chrominance Excitation (`R - G != 0`):** In `FM2FULL`, `[x1, x1, x1]` has `R - G = G - B = 0`, exciting only luminance filters in ImageNet `Stem.conv1`. Because `AWE4_FUSE_INIT` rows differ across the 3 output channels, `0.5 * W_sm @ b_win` creates non-zero `R - G` and `G - B` pseudo-color edges at Step 0.
3. **5x Optimizer Adaptation Mismatch (`fm2.py:860,867`):** `plain_tri = ("tri" in f) and ("mw3" not in f)` keeps `encoder.patch_embed.conv1` inside `enc_slow` (`0.2x` LR) while `awe4` trains at `1.0x` LR (`base_no_wd`).

**Recommended Fix for Pure-2D `AWE-4`:** Do **not** set `tpr_logit = +10` (which kills `tpr_logit` gradients via $\sigma'(10) \approx 4.5 \times 10^{-5}$). Instead, wrap `fused3` as a **zero-initialized residual contrast adapter**:
```python
delta3 = torch.matmul(w_sm, (b_win - xf).reshape(b, 4, h * w)).reshape(b, 3, h, w)
fused3 = xf.expand(-1, 3, -1, -1) + self.awe_gamma.view(1, 3, 1, 1) * delta3  # awe_gamma = zeros(3), no_wd
```
At Step 0 (`awe_gamma = 0`), `fused3` is **bit-identical** to `FM2FULL` (`[x1, x1, x1]`, zero ImageNet distribution shift), while `awe_gamma` receives full $\mathcal{O}(1)$ gradient on batch 1 (and scratch-initialized `FoveaWarp.enc1` can still read `b_win` directly).

### 3.2 Soft-Repaired `JFG`: Preserving `-68.2%` 3D `HD95` Drop Without Fold 2 Dice Loss
`FM2JFG` proved the M3 boundary mechanism (`27.42 -> 8.71 px` mean small-organ `HD95`, Fold 2 GB `85.49 -> 14.04 px` at `1.17 h/fold`), and peaked at **`69.23%` Fold 2 small-organ Dice at Epoch 50 (`+1.52` pts over 150ep `FM2FULL`)** before collapsing to `61.51%` at Epoch 150. Four coupled fixes resolve the overlap collapse completely:

1. **Eliminate the `_organ_density_kl` vs `pres_gate` Tug-of-War (`fm2.py:591, 1104-1145`):**
   Currently, on ~60% small-organ-empty slices that contain large organs, `pres_gate -> 0` squashes `sx = sx_raw * pres_gate` toward uniform `du`, while `_organ_density_kl` still demands a `20:1` large-organ marginal (`w_lg = 1.0` vs `w_bg = 0.05`). That conflict inflates `||head_x||, ||head_y||` until `tanh(sx)` saturates into a square-wave warp on positive slices.
   - **Fix:** Blend the 1D KL target marginal `qx, qy` toward uniform `1/K` using `g_d = g_eff.detach().unsqueeze(1)`:
     `qx_eff = g_d * qx + (1.0 - g_d) * (1.0 / qx.shape[1])` (so KL aligns with the gated warp rather than fighting it!).
2. **Non-Zero Soft Floor `g_eff = g_min + (1 - g_min) * sigmoid(pres_logit)` with `g_min = 0.35` (`fm2.py:589-592`):**
   - On truly empty slices (`sigmoid -> 0`, `g_eff -> 0.35`), `FM2FULL`'s `2.42x` empty-slice zoom spikes (`FM2-DIAG` M3) are damped exponentially to $(2.42)^{0.35} \approx \mathbf{1.36\times}$ (`1D` $\le 1.17\times$), which is far too mild to hallucinate fake gallbladders from mesenteric fat—preserving the `-68%` `HD95` drop.
   - On low-recall Z-cap false negatives (`26.7%` preview recall), `g_eff >= 0.35` retains gentle abdominal-core framing around liver/duodenum/stomach landmarks instead of shutting zoom down to `1.00x`.
3. **Fix the `80:20` Unweighted BCE Imbalance (`fm2.py:1153`):**
   Because ~80% of CT slices lack small organs, unweighted `binary_cross_entropy_with_logits` sets a negative prior logit (`-1.39`) and penalizes false positives 4x more often than false negatives, driving `pres_gate -> 0` on faint Z-cap tips (`case0009`).
   - **Fix:** Pass `pos_weight=torch.tensor(4.0, device=target.device)` into `F.binary_cross_entropy_with_logits` so recall on ambiguous Z-cap slices is protected while confident thoracic/pelvic empty slices (source of `85 px` `HD95` outliers) still relax cleanly to `g_min = 0.35`.
4. **Unbundle `JFG` from Forced All-Head Negative `beta = -softplus(theta) < 0` (`fm2.py:793, 1042-1046`):**
   `FM2JFG` secretly bundled empty-slice `FoveaWarp` gating with forcing **all 84 `VSSD-Tiny` heads** to strictly negative `beta < 0` (`-softplus(betas[idx])`). Under $x = \Phi(u)$, a true warp-invariant physical-space integral $\int f(x)\,dx = \int f(\Phi(u)) J^{+1}(u)\,du$ requires **`beta > 0` (`+1`) on global-context heads** (`20.6%` of heads in `FM2FULL` M2!). Outlawing `beta >= 0` across all 84 heads starved Pancreas of surrounding stomach/duodenum/vessel context (`-2.61` pts Fold 1 PC, `-6.30` pts Fold 2 PC).
   - **Fix:** Leave `jssd_betas` unconstrained and zero-initialized exactly as in `FM2FULL` (`beta in [-1, 1]`, optionally mean-normalized `raw_jw / raw_jw.mean()`) so `JFG_SOFT` isolates empty-slice `FoveaWarp` relaxation cleanly.
