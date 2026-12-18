# FM2PLUS25D_six_fold: Six-Fold Cross-Validation Thesis Record (`FM2PLUS25D`, 51 Epochs, Raw `512` 2.5D `[z-1, z, z+1]` -> `224` Compute Grid)

- **Date completed:** `2026-12-18` (UTC `19:18:30`) / `2026-12-19` (JST `04:18:30`)
- **Pre-registration:** `prereg/FM2PLUS25D_six_fold.md` (`Status: APPROVED 2026-12-19 by Ali`, independently reviewed prior to execution)
- **Pinned commits (`dirty: False`, 24 of 24 runs valid across all 4 systems):**
  - `FM2PLUS25D` Folds 1–2: `c7aa5a633f06c38f8df52d4b6fd4b7ff6cc21c87` (`prereg/FM2_25D51_screen.md`)
  - `FM2PLUS25D` Folds 3–6: `2bd30b044eb7390876b434f01a865863eb7f3415` (`prereg/FM2PLUS25D_six_fold.md`)
  - `DSGHO` (`448`, 51ep): `219a54535fc0e1a8b0890db7e328a9a33527a76d` (Folds 1–2), `38e6cbde9676664974893f21f408e121d8f91a09` (Folds 3–6)
  - `CM3DGHO` (`448`, 51ep): `055ed207d26f8834237bfde424c7ba4d929a680a` (Folds 1–2), `3f600dc9c97ad1084e6f9bffbb18b6cfb872537c` (Folds 3–6)
  - `FM2FULL` (`512 -> 224` pure 2D, 150ep): `fb1d1a29b51a2b148b448c0749870cfd67469570` (Folds 1–2), `96bfbcbdeec3b29447dc3f4184529d7bce580385` (Folds 3–6)
- **Hardware & Speed Gate (`<= 0.75 h/fold` on NVIDIA A100):** **`OK`** (`f1: 0.53 h`, `f2: 0.53 h`, `f3: 0.52 h`, `f4: 0.51 h`, `f5: 0.51 h`, `f6: 0.53 h` — **mean `0.52 h/fold`, `3.13 h` total across all 6 folds** on `NVIDIA A100-SXM4-80GB`).
- **Drive artifacts:** `/content/drive/MyDrive/FReD-Mamba/results/FM2P25DCV/fm2p25dcv_verdict.json` and `fm2p25dcv_verdict.txt` (archived in repo at `results/FM2P25DCV/fm2p25dcv_verdict_output_20261219.txt`).
- **Wording level (6-fold CV):** *"we show, on six folds"* (strictly qualified per Option B block results below).

## 1. Locked Six-Fold Verdicts (`Q1` Main, `Q2` & `Q3` Beside)

1. **`Q1` (Main, Equal-Epoch 51ep — `FM2PLUS25D` vs `448x448` VM-UNet Reference `DSGHO`):**
   - **Label:** **`POSITIVE ON ALL SIX, NOT SHOWN ON NEW FOLDS`** (Speed gate: **`OK`**, `0.52 h` vs `1.92 h/fold` — **`3.69x` faster** with `1.34M` fewer parameters).
   - **All 6 folds (`n = 18` scans):** **`+4.27` small-organ Dice points** (`95%` CI **`[+0.98, +8.22]`**, `12/18` scans above `0`; **`70.96%` vs `66.69%`**; lineage `+4.21 [+0.91, +8.18]`; without `case0009` `+2.86 [+0.37, +5.64]` — all 18 leave-one-out `95%` CIs stay strictly above zero!).
   - **Unseen folds 3–6 alone (`n = 12` scans):** **`+1.93` small-organ Dice points** (`95%` CI `[-0.94, +5.40]`, `7/12` scans above `0`, median `+1.54`).
   - **Pancreas, Large Organs & All-8 Organs (all 6 folds, `n = 18`):**
     - **Pancreas:** **`+5.23` points** (`95%` CI **`[+2.10, +8.77]`**, `14/18` scans above `0`; **`71.27%` vs `66.04%`**) + **`-32.9%` lower 3D `HD95`** (`10.47 -> 7.03 px`).
     - **Large organs:** **`+2.49` points** all 6 (`95%` CI **`[+0.37, +5.39]`**; **`91.19%` vs `88.70%`**) and **`+3.09` points** on unseen folds 3–6 (`95%` CI **`[+0.10, +7.34]`**, `9/12` above `0`).
     - **All 8 organs:** **`+3.06` points** (`95%` CI **`[+0.91, +5.69]`**, `14/18` scans above `0`; **`86.19%` vs `83.13%`**).
2. **`Q2` (Beside, Equal-Epoch 51ep — `FM2PLUS25D` [`0.52 h`, `26.086M`] vs Heavy Uniform-`448` `CM3DGHO` [`2.69 h`, `39.788M`]):**
   - **Label:** **`INCONCLUSIVE`** (up from 150-epoch `FM2FULL`'s `NEGATIVE` `-2.50 [-4.67, -0.41]`!).
   - **Small organs:** `-1.94` all 6 (`95%` CI `[-4.38, +0.40]`, `7/18` scans above `0`; lineage `-1.68 [-4.03, +0.53]`; Pancreas `-1.34 [-3.82, +0.98]`; Gallbladder `-2.14 [-6.16, +1.08]`), `-2.72 [-5.94, +0.17]` on folds 3–6, while training **`5.17x` faster** (`0.52 h` vs `2.69 h/fold`) with **`34.4%` fewer parameters** and achieving **better Pancreas 3D `HD95` (`7.03` vs `7.43 px`)** and **identical Gallbladder 3D `HD95` (`15.33` vs `15.34 px`)**!
3. **`Q3` (Beside, Phase-2 Synthesis Attribution — `FM2PLUS25D` [51ep 2.5D, `0.52 h`] vs Pure-2D `FM2FULL` [150ep, `1.12 h`]):**
   - **Label:** **`INCONCLUSIVE`** (`+0.56 [-2.00, +3.07]` all 6, **`11/18` scans above `0`**, median **`+1.38` pts**; `+0.18 [-1.53, +1.64]` folds 3–6, **`7/12` scans above `0`**, median **`+1.38` pts**).
   - **Boundary & Efficiency Advance Over 150-Epoch `FM2FULL`:** At **`2.15x` faster training** (`0.52 h` vs `1.12 h/fold`, `51` vs `150` epochs), `FM2PLUS25D` raises small-organ mean Dice from `70.40%` to **`70.96%`** (`+1.22` Gallbladder, `+0.14` Pancreas, `+0.28` All-8), **cuts 6-fold Gallbladder 3D `HD95` by `-44.0%` (`27.38 -> 15.33 px`)**, and **cuts 6-fold Pancreas 3D `HD95` by `-16.8%` (`8.45 -> 7.03 px`)**.

## 2. Master Six-Fold Pareto Efficiency, Overlap & 3D Boundary Table (`n = 18` Scans)

| System (Input -> Compute Grid) | Epochs | Params (M) | Mean A100 Time / Fold (Total 6-Fold) | Small Dice (%) | Gallbladder (`n=17`) | Pancreas (`n=18`) | Large Dice (%) | All-8 Dice (%) | GB 3D `HD95` (`px`) | PC 3D `HD95` (`px`) | GB / PC `NSD` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DSGHO` (`448` uniform 2D VM-UNet ref) | `51` | `27.429` | `1.92 h` (`11.49 h`) | `66.69` | `67.42` | `66.04` | `88.70` | `83.13` | **`8.83`** | `10.47` | `0.69 / 0.65` |
| `FM2FULL` (`512 -> 224` foveated 2D) | `150` | **`26.067`** | `1.12 h` (`6.71 h`) | `70.40` | `69.58` | `71.13` | `91.06` | `85.91` | `27.38` | `8.45` | `0.73 / 0.69` |
| **`FM2PLUS25D` (`512 -> 224` foveated 2.5D)** | **`51`** | `26.086` | **`0.52 h` (`3.13 h`)** | **`70.96`** | **`70.80`** | **`71.27`** | **`91.19`** | **`86.19`** | `15.33` | **`7.03`** | `0.72 / 0.69` |
| `CM3DGHO` (`448` uniform 2D 27-blk ref) | `51` | `39.788` | `2.69 h` (`16.16 h`) | **`72.90`** | **`72.94`** | **`72.61`** | **`92.10`** | **`87.30`** | `15.34` | `7.43` | **`0.75 / 0.70`** |

## 3. Six-Fold Per-Organ Strict Dice (`%`) Across All 8 Abdominal Organs

| Organ (`n` defined scans) | `DSGHO` (`448`, `51ep`) | `FM2FULL` (`512->224`, `150ep`) | **`FM2PLUS25D` (`512->224`, `51ep`)** | `CM3DGHO` (`448`, `51ep`) | `FM2PLUS25D - DSGHO` (`95%` CI) | `FM2PLUS25D - CM3DGHO` (`95%` CI) |
|---|---:|---:|---:|---:|---:|---:|
| **Gallbladder** (`n = 17`) | `67.42` | `69.58` | **`70.80`** | `72.94` | `+3.38 [-2.11, +10.48]` | `-2.14 [-6.16, +1.08]` |
| **Pancreas** (`n = 18`) | `66.04` | `71.13` | **`71.27`** | `72.61` | **`+5.23 [+2.10, +8.77]`** | `-1.34 [-3.82, +0.98]` |
| **Aorta** (`n = 18`) | `89.65` | `90.13` | **`90.40`** | `91.14` | `+0.75 [-0.74, +2.60]` | `-0.74 [-1.44, -0.08]` |
| **Kidney_L** (`n = 18`) | `86.34` | `91.88` | **`92.12`** | `92.22` | `+5.78 [-0.23, +15.68]` | `-0.10 [-0.89, +0.67]` |
| **Kidney_R** (`n = 18`) | `88.30` | `91.94` | **`92.68`** | `93.44` | **`+4.38 [+0.62, +10.28]`** | `-0.77 [-2.20, +0.28]` |
| **Liver** (`n = 18`) | `94.86` | `95.35` | **`95.64`** | `95.69` | **`+0.78 [+0.07, +1.64]`** | `-0.05 [-0.59, +0.46]` |
| **Spleen** (`n = 18`) | `90.10` | `93.04` | **`92.02`** | `94.43` | `+1.92 [-0.30, +4.81]` | `-2.41 [-4.71, -0.73]` |
| **Stomach** (`n = 18`) | `82.96` | `84.04` | **`84.30`** | `85.69` | `+1.34 [-1.88, +4.19]` | `-1.39 [-3.29, +0.36]` |

## 4. Per-Fold Small-Organ Strict Dice (`%`, Volume-Unit Mean, 3 Scans / Fold)

| Fold (Validation Scans) | `DSGHO` (`448`, `51ep`) | `FM2FULL` (`150ep`) | **`FM2PLUS25D` (`51ep`)** | `CM3DGHO` (`448`, `51ep`) | `FM2PLUS25D - DSGHO` | `FM2PLUS25D - FM2FULL` | `FM2PLUS25D - CM3DGHO` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Fold 1** (`case0006, case0031, case0033`) | `74.21` | `77.81` | **`78.59`** | `79.42` | **`+4.38`** | `+0.78` | `-0.83` |
| **Fold 2** (`case0005, case0009, case0039`) | `56.06` | `67.70` | **`69.58`** | `69.49` | **`+13.52`** | `+1.88` | **`+0.09`** |
| **Fold 3** (`case0007, case0010, case0034`) | `61.34` | `62.20` | **`62.19`** | `59.26` | `+0.85` | `-0.01` | **`+2.92`** |
| **Fold 4** (`case0021, case0026, case0037`) | `73.49` | `73.68` | **`76.10`** | `78.36` | **`+2.61`** | **`+2.42`** | `-2.26` |
| **Fold 5** (`case0023, case0024, case0030`) | `63.76` | `65.80` | `62.89` | `70.81` | `-0.87` | `-2.91` | `-7.92` |
| **Fold 6** (`case0027, case0028, case0040`) | `71.28` | `75.19` | **`76.41`** | `80.04` | **`+5.13`** | **`+1.22`** | `-3.63` |
| **All 6 Folds (`n = 18` scans)** | `66.69` | `70.40` | **`70.96`** | `72.90` | **`+4.27 [+0.98, +8.22]`** | `+0.56 [-2.00, +3.07]` | `-1.94 [-4.38, +0.40]` |
