# 15_FM2PLUS_SPRINT_FINDINGS_AND_HUB_RECORD (2026-12-14)

- **Project:** FReD-Mamba2+ — Small-Organ Abdominal CT Segmentation (Master's Thesis, ZJNU)
- **Owner:** Ali Zayid Ali Jama · **Supervisor:** Prof. Wu Jianbin · **Final Defense:** March 2027
- **Primary Dataset:** Synapse Multi-Organ CT (18 training/validation volumes across 6 frozen patient folds; 12 test volumes strictly **SEALED**)
- **Architecture Anchor:** `FM2FULL` (FReD-Mamba2, raw 512x512 CT -> 224x224 foveated compute grid, VSSD-Tiny Mamba-2 encoder + J-SSD + unwarped Haar SG-FRB & 512x512 iHaar head + scan-free CMLD decoder, 26.067M params, 1.12 h/fold on NVIDIA A100)

## 1. Non-Negotiable Engineering & Thesis Rules

- **Sealed Test Set (`TEST_IDS`):** The 12 Synapse test volumes (`fred/config.py: TEST_IDS`) are strictly sealed. Never touch, inspect, or tune on them. All development screens use Folds 1 and 2 (seed 1), and thesis claims use all 6 frozen folds (`folds/folds.json`, SHA-256 `5467b4c5d3d9...`).
- **Pre-Registration Before Numbers:** Every diagnostic study, 2-fold screen, or 6-fold claim requires a committed `prereg/*.md` specification with explicit pass/fail gates before training or reading metrics. Every result enters the T1-T5 thesis ledger (T3 negative/null results are reported transparently, never hidden).
- **Git Branch-and-PR Discipline:**
  - **Experiment Code Repository (`amaanoA/fredmamba-thesis`):** NEVER push directly to `main`. Always create a `gemini/<feature>` branch (e.g., `gemini/fm2-diag`), run syntax and unit checks, push the branch, open a Pull Request via `gh pr create`, and report the exact 40-character commit SHA and PR URL for Ali's approval.
  - **Live Command Hub Repository (`amaanoA/fredmamba-hub`):** Public Pages-enabled tracking repo serving `docs/index.html`, `docs/hub_state.json`, and `findings/15_FM2PLUS_SPRINT_FINDINGS.md` on `main` so GitHub Pages (`https://amaanoa.github.io/fredmamba-hub/`) always renders the latest dashboard and state on refresh.
- **Script-Only Numbers & Wording Ladder:** Every reported number must be produced by a committed script from `run_log.json` and `per_volume.csv` (never typed by hand). Obey the wording ladder:
  - Look-inside study: *"we observed, in N models"*
  - 2-fold screen (seed 1): *"a screen suggests"* (always stating screen detection power)
  - 6-fold CV (95% CI > 0 by pre-registered rule): *"we show, on six folds"*

## 2. Verified Baseline & 6-Fold Reference Numbers (on Google Drive `/MyDrive/FReD-Mamba`)

| Model Anchor | Resolution / Input | Params | Epochs | Small Organ (Fold 1 / Fold 2 / 6-Fold) | All-8 Dice (F1 / F2 / 6-Fold) | Notes / Boundary Dynamics |
|---|---|---:|---:|---|---|---|
| `DSG` (VM-UNet) | 224 | ~27M | 51 | — / — / 60.6% | — / — / 77.0% | Baseline reference |
| `CM3DGO` | 224 (VMamba-S) | 39.79M | 51 | 72.74% / 58.67% / — | 84.83% / 81.64% / — | 0.65 h/fold runtime |
| `DSGHO` (VM-UNet) | 448 | 27.43M | 51 | 74.21% / 56.06% / — | 84.74% / 80.62% / — | GB HD95 8.83 px, PC HD95 10.47 px |
| `CM3DGHO` | 448 (VMamba-S) | 39.79M | 51 | 79.42% / 69.49% / 72.8% | 87.96% / 85.45% / 87.3% | GB HD95 15.34 px, PC HD95 7.43 px |
| `FM2FULL` | Raw 512 -> 224 | 26.07M | 150 | 77.80% / 67.71% / ~70.3% | 86.38% / 84.66% / ~85.9% | Beats `DSGHO` by +3.71; GB HD95 27.38 px |

- **6-Fold CV (`fm2cv_verdict.txt`):** Beats 448 `DSGHO` across all 6 folds by `+3.71` (95% CI `[+0.70, +7.09]`, Pancreas `+5.09`), inconclusive on Folds 3-6 alone (`+1.75 [-1.37, +5.05]`), and trails uniform-448 `CM3DGHO` by `-2.50 [-4.67, -0.41]` on small organs (`-3.36` GB, `-1.48` PC) and `-1.39` on all 8 organs (6-fold GB HD95 = `27.38 px`, PC HD95 = `8.45 px`).
- **PC1 Look-Inside Clue (`pc1_look_inside.md`):** `FoveaWarp` magnifies pancreas `1.94x-3.05x` (`0%` squeezed), **but preview recall on pancreas is `0.0%-12.5%` on 5 of 6 dev volumes** due to single-window CT low contrast headroom (median pancreas vs 5px rim separation = `0.157`).

## 3. Five Key Findings from Our Two 2024-2026 Deep Research Reports

### 1. `J-SSD` Novelty Confirmed + Critical Sign/Cancellation Discovery
- Zero 2024-2026 papers modulate Mamba-2 / VSSD discretization step size `dt` using the Jacobian determinant `J = det(dx/du)` of a spatial coordinate warp. Closest neighbors to cite honestly: **PathoMamba** (MICCAI 2026, external tumor SDF prior scaling `dt` for 3D registration), **S3Mamba** (ICLR 2026 sub, scalar SR scale MLP), and **Telescope** (analytical warp Jacobian for DETR bounding boxes).
- **Cancellation Trap:** Where `FoveaWarp` zooms into a small organ, `J < 1` (`1/J ~ 2-3x`). In VSSD's unnormalized global state sum `H = sum_j w_j B_j^T V_j`, multiplying state **write** weight by `J^(+beta)` (`beta > 0`) restores Euclidean area invariance — downweighting zoomed small-organ tokens (`J < 1`) and upweighting compressed background tokens (`J > 1`), cancelling out the zoom's anti-dilution boost!
- **Decoupled Rule:** State decay (`dt_decay = dt * J^(+beta_d)`, `beta_d >= 0`, slowing decay across magnified organs) and state write (`dt_write = dt * J^(-beta_w)`, `beta_w >= 0`, preserving or boosting zoomed organ writes) act in opposite directions and must be audited against the exact `non_casual_linear_attn` parameterization in `fred/fm2.py`.

### 2. Replace Plain `Mamba-R` Registers with Denominator-Normalized + Anti-Dilution `NC-SSD` (`FM2-ADN`)
- Plain `Mamba-R` registers yield only `+0.4 mIoU` on ADE20K (`45.3%` vs VSSD-T `47.9%`) because 6-12 registers cannot stop 190+ background outer products from flooding an unnormalized VSSD sum.
- **DeepMine-Mamba** (Jun 2026) measured 4-way Mamba propagation amplifying background amplitude **1.8x faster** than foreground (`1.86 -> 1.03` contrast compression), fixed by a foreground **Anti-Dilution Gate** (**Reload-Mamba**, `+2.2 mIoU`). **VNCT** (Jul 2026) showed explicit **denominator normalization** (`sum_j w_j B_j^T V_j / (sum_j w_j + eps)`) + 2D RoPE adds `+3.7` Boundary IoU over VSSD-T.

### 3. Unoccupied Synapse Gap — 4-Branch Differentiable HU Windowing (`AWE-4`)
- Zero 2023-2026 studies report a controlled per-organ Pancreas/Gallbladder ablation of learnable multi-window HU normalization on Synapse/BTCV. Zhang et al. (2025) show a single window is absorbed by backbones, whereas `N = 4` parallel asymmetric-Tanh **Adaptive Window Extractors (`AWE-4`, 28 scalar params + TPR + softmax channel fusion)** preserve soft-tissue sub-bands (`N=4` matches `N=8`).

### 4. Tri-Slice (`s = 1`) Optimum & High-Resolution (`/2`) Cross-Slice Interaction (`FM2-MW3`)
- **MOSformer** proved `s = 1` (`[z-1, z, z+1]`, 5-10 mm span) lifts Synapse Dice by `+1.90 pp` and cuts HD95 by `-5.19 mm` (`-27.9%`), whereas `s = 2` (5 slices) worsens HD95 by `+3.38 mm`. High-resolution (`/2`, `/4`) cross-slice fusion drives `-8.14 mm` HD95 improvement over bottleneck-only (`/16`) fusion — fitting `FM2FULL`'s unwarped `256x256` (`/2`) Haar SG-FRB branch.

### 5. Safe Empty-Slice Outlier Suppression (`27.38 px` GB HD95 Fix in `FM2-JFG`)
- Joint slice-presence BCE on a shared encoder hurts recall on >80% empty-slice CT, and hard Top-1 LCC amputates split pancreas tails. Safe two-stage defense (**NativeSeg**, Nov 2026): (a) **stop-gradient** presence head relaxing `FoveaWarp` toward uniform `J -> 1` on empty slices, and (b) zero-parameter **3D Axial Continuity + Soft Dominance Filter** pruning isolated 1-slice false alarms (empty `z +- 1`) and 3D islands with size-weighted confidence `< 0.22` of the dominant organ component.

## 4. Pre-Registration File (`prereg/FM2_DIAG_look_inside.md`)

```markdown
# FM2_DIAG: Paired Mechanistic Look-Inside of Small-Organ State Dilution, J-SSD Sign Dynamics, Empty-Slice Warp Outliers, and Z-Cap Error (`VM-UNet` vs `FM2FULL`)

Status: DRAFT 2026-12-14 (awaiting Ali's approval line before running on Colab)
Level: zero-training paired look-inside diagnostic across saved 6-fold validation checkpoints (`DSG` 224, `DSGHO` 448, `FM2FULL` e150). Not a training screen or test-set touch. Sealed Synapse test set (`TEST_IDS`) is untouched.

## In plain words (the 5 lines Ali approves)
1. Without training any new network (~15 min on Colab GPU), we probe our saved 6-fold baseline `VM-UNet` (`DSG` 224 and `DSGHO` 448, causal `SS2D`) checkpoints side-by-side against our saved 6-fold `FM2FULL` (150-epoch `VSSD-Tiny` non-causal `NC-SSD` + `FoveaWarp` + `J-SSD`) checkpoints across all 18 validation volumes.
2. **R-0 Sanity Controls (must pass before reading M1-M4):** (a) Positive control: reloading `FM2FULL` and `DSGHO` checkpoints reproduces their logged `per_volume.csv` small-organ Dice within `1e-4`; (b) Negative control: replacing input slices with Gaussian noise or permuting spatial tokens collapses foreground-background contrast ratio toward `1.00 +- 0.05`.
3. **Four Mechanistic Measurements (M1-M4):**
   - **M1 (State Dilution & High-Norm Background Artifacts):** Per-stage foreground-to-background L2 amplitude contrast ratio BEFORE vs AFTER each `SS2D` / `NC-SSD` mixer (testing the `1.8x` background amplification law on abdominal CT), 99th-percentile background-to-foreground token norm ratio, and organ share of `NC-SSD` global state write energy `||w_i B_i^T V_i||_F`.
   - **M2 (`J-SSD` Sign & Learned `jssd_betas` Audit):** Read learned `jssd_betas` across all 14 `NC-SSD` mixers in all 6 `FM2FULL` checkpoints and compute effective write weights `w_i` on magnified pancreas/gallbladder tokens (`J < 1`) vs compressed background (`J > 1`) to test whether single-exponent `dt *= avg_pool(J)^beta_h` suffered Euclidean area cancellation.
   - **M3 (Empty-Slice Warp Outliers & Soft-Dominance HD95 Decomposition):** Measure `FoveaWarp` max magnification `1/J` on organ-empty slices (~80% of slices), partition 3D `HD95` into empty-slice false-positive islands vs in-slice XY boundary error, and measure zero-training `NativeSeg` `0.22` soft-dominance + 1-slice continuity filtering on saved 6-fold predictions (verifying zero pancreas tail amputation).
   - **M4 (Z-Cap vs Interior Slice Error Split):** Partition each defined ground-truth organ volume into superior/inferior 20% Z-cap slices vs middle 60% interior slices, comparing 2D Dice/recall drop across `DSG` (224), `DSGHO` (448), and `FM2FULL` (512->224).
4. **Decision Rule for Phase 2 Remedies:** Each Phase 2 module (`FM2-MW3`, `FM2-ADN`, `FM2-JFG`) is activated for 2-fold screening ONLY if its corresponding diagnostic bottleneck is confirmed in `FM2_DIAG` (M1 contrast compression > 15% -> `FM2-ADN`; M2 beta under-activation/cancellation or M3 empty-slice HD95 share > 35% -> `FM2-JFG`; `PC1` low preview recall + M4 Z-cap Dice drop > 10 points -> `FM2-MW3`).
5. All raw per-volume JSON and human-readable Markdown tables are written by `scripts/analyze_fm2_diag.py` directly to `/content/drive/MyDrive/FReD-Mamba/results/FM2_DIAG/` with zero hand-typed numbers.
```
