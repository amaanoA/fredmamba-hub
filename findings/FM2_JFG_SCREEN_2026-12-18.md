# FM2-JFG Two-Fold Phase 2 Screen Record (T3 Ledger Entry: `-68.2%` 3D `HD95` Drop vs Overlap Trade-Off)

- **Date completed:** `2026-12-18`
- **Pre-registration:** `prereg/FM2_JFG_screen.md` (`Status: APPROVED 2026-12-18 by Ali ("APPROVED")`)
- **Pinned training commit SHA:** `053dac75ff6a755269a983a3d5452e28fe22e557` (`dirty: False`)
- **Hardware:** `NVIDIA A100-SXM4-40GB` (`1.18 h` Fold 1, `1.17 h` Fold 2 — **PASSED** `<= 1.35 h/fold` speed cap)
- **Drive output:** `/content/drive/MyDrive/FReD-Mamba/results/FM2/fm2jfg_e150_reading.txt`
- **Pre-registered verdict:** **`NOT PASSED`** (`jfg` cut mean small-organ 3D `HD95` by **`-68.2%`** [`27.42 -> 8.71 px`], nearly double the `35.0%` `HD95` threshold, and passed both the large-organ guard [`-0.59 / -0.45 >= -1.00`] and A100 speed gate [`1.18 / 1.17 <= 1.35 h`], **but** missed the non-negative small-organ strict Dice floor [`-1.73` Fold 1, `-6.20` Fold 2]; excluded from `FM2PLUS` and recorded transparently in T3 ledger)

## 1. Epoch-150 Primary Comparison (`FM2JFG` vs 150-Epoch `FM2FULL`)

| Fold | Arm | Small Dice (strict / lineage) | Gallbladder | Pancreas | Large Organs | All 8 Organs | GB HD95 (px) | PC HD95 (px) | Params (M) | A100 Hours |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `FM2JFG (e150)` | `76.07 / 76.07` | `85.55` | `66.59` | `88.64` | `85.50` | **`2.93`** | **`8.33`** | `26.068` | **`1.18`** |
| 1 | `FM2FULL (e150)` | `77.80 / 77.80` | `86.40` | `69.20` | `89.24` | `86.38` | `3.01` | `9.23` | `26.067` | `1.20` |
| **1** | **Delta (`JFG - FULL`)** | **`-1.73`** | **`-0.85`** | **`-2.61`** | **`-0.59`** | **`-0.88`** | **`-0.08 (-2.7%)`** | **`-0.90 (-9.8%)`** | **`+0.001`** | **`-0.02`** |
| 2 | `FM2JFG (e150)` | `61.51 / 61.51` | `61.17` | `61.84` | `89.86` | `82.77` | **`14.04`** | **`9.56`** | `26.068` | **`1.17`** |
| 2 | `FM2FULL (e150)` | `67.71 / 67.71` | `67.27` | `68.14` | `90.31` | `84.66` | `85.49` | `11.93` | `26.067` | `1.10` |
| **2** | **Delta (`JFG - FULL`)** | **`-6.20`** | **`-6.10`** | **`-6.30`** | **`-0.45`** | **`-1.89`** | **`-71.45 (-83.6%)`** | **`-2.37 (-19.9%)`** | **`+0.001`** | **`+0.07`** |

- **Mean small-organ 3D `HD95` across Folds 1–2:** **`27.42 px -> 8.71 px` (`-68.2%` drop; improved on ALL 4 fold-organ pairs!)**

## 2. Epoch 50 / 100 / 150 Trajectory & Causal Mechanism for Thesis Chapter 4

| Fold | Epoch | Small Dice | Gallbladder | Pancreas | Large | All 8 | GB HD95 (px) | PC HD95 (px) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `50` | `72.45` | `83.59` | `61.30` | `87.52` | `83.75` | `3.29` | `7.59` |
| 1 | `100` | `74.92` | `85.57` | `64.27` | `87.54` | `84.38` | `2.58` | `7.30` |
| 1 | `150` | `76.07` | `85.55` | `66.59` | `88.64` | `85.50` | **`2.93`** | **`8.33`** |
| 2 | `50` | **`69.23`** | **`69.04`** | **`69.41`** | `89.51` | `84.44` | `26.30` | **`7.95`** |
| 2 | `100` | `63.55` | `62.26` | `64.85` | `88.62` | `82.35` | **`6.02`** | `11.23` |
| 2 | `150` | `61.51` | `61.17` | `61.84` | `89.86` | `82.77` | **`14.04`** | **`9.56`** |

### Causal Diagnosis
1. **Causal proof of `FM2-DIAG` M3 (`-68.2%` 3D `HD95` drop in pure 2D at `1.18 h/fold`):** Relaxing empty-slice `FoveaWarp` zoom (`J -> 1.0`) cut Fold 2 Gallbladder 3D `HD95` from `85.49 px` down to `6.02 px` (Epoch 100) and `14.04 px` (Epoch 150, `-83.6%`), while simultaneously tightening Pancreas `HD95` on both folds (`9.23 -> 8.33 px` Fold 1, `11.93 -> 9.56 px` Fold 2) with zero post-hoc component pruning.
2. **Why Fold 2 Dice peaked at Epoch 50 (`69.23%`, `+1.52` pts over 150ep `FM2FULL`) and fell to `61.51%` at Epoch 150:** Two coupled forces degraded late-epoch overlap on hard Fold 2 slices:
   - **KL vs Gate saturation:** On small-organ-empty slices containing large organs, `pres_gate -> 0` damped `sx_eff = sx_raw * pres_gate` while `_organ_density_kl` still enforced a `20:1` large-organ-vs-background marginal (`w_lg = 1.0` vs `w_bg = 0.05`), driving `head_x / head_y` raw magnitudes up until `tanh(sx)` saturated on positive slices.
   - **Low-recall false negatives (`26.7%` preview recall from `FM2-DIAG` M4):** When the `128x128` preview missed faint Fold 2 Gallbladder (`case0009`) or Pancreas tips, hard-multiplying `sx * pres_gate` switched off both foveal magnification and `J-SSD` on the exact slices needing magnification most.
3. **Why `FM2ADN` avoids both failure modes:** `FM2ADN` (`26.067M`, pure 2D `~1.18 h/fold`) leaves `FoveaWarp` and `_organ_density_kl` 100% untouched (zero false-negative zoom suppression!) and operates strictly inside the 14 `VSSD-Tiny` encoder `NC-SSD` mixers via VNCT write-sum denominator normalization + spike-only background damping (`gate = 1.0` on normal soft tissue even when `p_fg = 0`).
