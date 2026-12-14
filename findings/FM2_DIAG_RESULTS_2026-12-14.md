# FM2_DIAG: Paired Zero-Training Mechanistic Look-Inside (`VM-UNet` vs `FM2FULL`)

- **Pre-registration:** `prereg/FM2_DIAG_look_inside.md` (Amendment 1, `batch=32`, GPU `NVIDIA L4`)
- **Git commit:** `ec5077e16d9e78edcaa825b332765b1dacac2bc3` (dirty: `False`)
- **UTC timestamp:** `2026-12-14T21:25:40Z`
- **Wording level (look-inside):** We observed, in `6` `DSG` (224), `6` `DSGHO` (448), and `6` `FM2FULL` (512->224, e150) saved validation checkpoints across `18` validation volumes (`TEST_IDS` untouched).
- **R-0 Sanity Gate:** **PASSED** (max checkpoint Dice diff = `0.0168 pts` [`0.000168`] <= `0.50 pts` [`0.0050`]; Gaussian noise contrast = `0.998`; permuted token contrast = `1.006` in `1.00 +- 0.05`).

## 1. M1 — Residual-Stream Foreground–Background State Dilution & High-Norm Background Artifacts
| Arm | Mixer Type | Models | Stage-0 Residual Contrast In | Deep-Stage Residual Contrast Out | Contrast Compression | BG/FG Amp Ratio | p99 BG / p50 FG Norm | Post-LN Mixer Branch Out | Small-Organ Write Share (`||w_i B_i^T V_i||_F`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `DSG` | Causal SS2D (224) | 6 | 1.005 | 0.712 | 29.1% | 0.88x | 1.70x | 1.828 | n/a |
| `DSGHO` | Causal SS2D (448) | 6 | 1.005 | 0.732 | 27.2% | 0.88x | 1.77x | 1.296 | n/a |
| `FM2FULL` | Non-Causal NC-SSD (512->224) | 6 | 1.154 | 1.208 | -5.7% | 1.05x | 1.60x | 1.366 | 4.30% |

## 2. M2 — `J-SSD` Sign & Learned `jssd_betas` Audit (`FM2FULL`, 14 NC-SSD Mixers / 84 Heads per Fold)
- We observed, in `6` `FM2FULL` models: status = **`UNDER_ACTIVATED`**, mean `beta_h` = `-0.0009`, `mean(|beta_h|)` = `0.0484`, range = `[-0.1954, +0.1577]`.
- Head distribution: `19.8%` anti-dilution (`beta < -0.05`), `59.5%` under-activated (`|beta| <= 0.05`), `20.6%` area-cancelling (`beta > +0.05`).
- Effective write modulation `w_eff / w_raw`: zoomed small organs (`J < 1`) = `0.9888x` vs compressed background (`J > 1`) = `1.0073x`.

## 3. M3 — Empty-Slice Warp Outliers & Zero-Training `NativeSeg` (`0.22`) HD95 Decomposition (`FM2FULL`)
- Empty-slice `FoveaWarp` max magnification `1/J` (across ~80% small-organ-empty slices): mean max `1/J` = `2.42x` (p95 = `1.85x`).

| Organ | Raw Dice (%) | Raw HD95 (px) | In-GT-Slice XY HD95 (px) | Empty-Slice HD95 Share | `NativeSeg` (`0.22`) Dice (%) | `NativeSeg` (`0.22`) HD95 (px) | Tail Amputations |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gallbladder` | 69.58 | 27.38 | 6.51 | 27.6% | 70.44 | 7.98 | `1` vols |
| `pancreas` | 71.12 | 8.45 | 6.56 | 12.7% | 71.69 | 9.13 | `4` vols |

## 4. M4 — Z-Cap (Outer 20% Sup/Inf) vs Interior (Middle 60%) Slice Error Split
| Arm | Small-Organ Interior 2D Dice (%) | Small-Organ Z-Cap 2D Dice (%) | Z-Cap Dice Drop (pts) | Pancreas Z-Cap Drop (pts) | Gallbladder Z-Cap Drop (pts) |
|---|---:|---:|---:|---:|---:|
| `DSG` | 60.95 | 34.08 | +26.87 | +21.48 | +32.58 |
| `DSGHO` | 68.46 | 40.43 | +28.04 | +28.02 | +28.06 |
| `FM2FULL` | 72.01 | 44.97 | +27.04 | +24.72 | +29.50 |

## 5. Pre-Registered Phase 2 Remedy Activation Gates
| Phase 2 Arm | Decision | Pre-Registered Gate Rule | Observed Diagnostic Evidence |
|---|---|---|---|
| `FM2-ADN` | **ACTIVATE_2FOLD_SCREEN** | M1 residual-stream contrast compression > 15.0% | `{'fm2_compression_pct': -5.719080640863358, 'dsgho_compression_pct': 27.177437476962595}` |
| `FM2-JFG` | **ACTIVATE_2FOLD_SCREEN** | M2 beta under-activation/cancellation OR M3 empty-slice HD95 share > 35.0% | `{'m2_beta_status': 'UNDER_ACTIVATED', 'm3_gb_empty_hd95_share_pct': 27.5810926197546}` |
| `FM2-MW3` | **ACTIVATE_2FOLD_SCREEN** | Low pancreas preview recall (<50% on >=2 vols) AND M4 small-organ Z-cap Dice drop > 10.0 pts | `{'pc_low_preview_recall_volumes': 17, 'm4_fm2_small_zcap_drop_pts': 27.044657738512743}` |
