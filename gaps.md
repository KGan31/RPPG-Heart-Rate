# Implementation vs. Paper: Gap Analysis

This file checks each pulse-extraction method in `rppg/methods/` against the paper it claims to implement, step by step. Every gap names the paper location (page / equation), what our code does instead, how much it matters, and a suggested fix.

**Severity**

| Level | Meaning |
|---|---|
| **High** | Changes what the algorithm computes; results cannot be called "method X from paper Y" until fixed. |
| **Medium** | A real departure from the paper that plausibly affects accuracy; should be fixed or stated in the report. |
| **Low** | Detail, parameter choice, or project-wide convention; document it, fixing is optional. |
| **Scope** | Part of the paper we deliberately do not implement; say so in the report. |

**Status:** `open` · `fixed` · `accepted` (deviation kept on purpose and documented)

Methods covered so far: [PBV](#pbv--de-haan--van-leest-2014), [LGI](#lgi--pilz-et-al-2018), [ICA](#ica--poh-mcduff--picard-2010). To add a paper, copy the [template](#template-for-the-next-paper) at the end.

> **Update (2026-11-27):** PBV and LGI were rewritten to follow their papers. Every `open` gap below is now `fixed`, `accepted` or `scope`, with a **Resolution** line. Results on real data are in [After the fixes](#after-the-fixes).

---

## Evidence used

Besides reading the code against the papers, the key claims were checked on real data: **MCD-rPPG subject 1020, resting, FullHDwebcam (front), 180 s, 29.9 fps**. Ground truth is the synchronised finger PPG, converted to 10 s / 1 s windowed HR (median ≈ 76 bpm). The MAE values below come from small variants of each method run on the same pooled RGB trace.

> ⚠️ This is **one subject, one condition, compressed video**. The numbers show which direction each gap pushes; they are not a benchmark. Re-check on several subjects (including post-exercise) before adopting a fix, and don't tune parameters to this single video.

---

## PBV — de Haan & van Leest (2014)

*"Improved motion robustness of remote-PPG by using the blood volume pulse signature", Physiol. Meas. 35, 1913–1926.* Source: [docs/pbv.pdf](docs/pbv.pdf). Code: [rppg/methods/pbv.py](rppg/methods/pbv.py).

### Procedure checklist

| # | Paper step | Where | Ours | Match |
|---|---|---|---|---|
| 1 | Spatial mean RGB of the skin region per frame | p.1915, below eq. 2 | `extract.py` pooling | ✅ |
| 2 | Mean-centred normalised channels `Cn = X/μ(X) − 1` | eq. 2 | `rgb/mean`, then subtract mean (equivalent) | ✅ |
| 3 | Band-pass `Rn, Gn, Bn` to the pulse band (FFT zeroing, 0.5–3.5 Hz) **before** solving | p.1916, top | Not done; only the output is filtered | ❌ [PBV-2](#pbv-2) |
| 4 | Done per analysis window of length N (N > 32), overlap-add | p.1916; p.1920; p.1924 | One solve over the whole video | ❌ [PBV-3](#pbv-3) |
| 5 | Signature `Pbv` = normalised std of the band-passed `Cn` on a stationary subject (eq. 7), or predicted from the camera/light/skin spectra (eq. 8) | p.1917–1918 | Hard-coded `[0.5123, 0.6017, 0.6120]` | ❌ [PBV-1](#pbv-1) |
| 6 | `Q = Cn·Cnᵀ`, `W = k·Pbv·Q⁻¹`, k such that ‖W‖ = 1 | eq. 9–10 | `solve(Q, pbv)`, not normalised | ⚠️ [PBV-4](#pbv-4) |
| 7 | Pulse `S = W·Cn` | eq. 1 | `weights @ x` | ✅ |
| 8 | Guided ICA/PCA variants (component selection by `W_REF`, sign fix eq. 13) | §2.2, eq. 11–13 | Not implemented | — [PBV-7](#pbv-7) |
| 9 | Evaluation: Butterworth order 6, 0.5–3.5 Hz; 256-frame FFT peak; SNR template with fundamental + 2nd harmonic | §2.3, eq. 14 | Butterworth order 4, 0.7–4 Hz; 10 s Welch; SNR ±0.2 Hz at f₀ and 2f₀ | ⚠️ [PBV-5](#pbv-5), [PBV-6](#pbv-6) |

### Gaps

#### PBV-1
**High · fixed — The signature vector does not come from the paper and is physically implausible.**

> **Resolution:** the default is now `PBV_SIGNATURE = [0.33, 0.77, 0.53]` (unit-normalised), the authors' own measurement. This is confirmed in Wang et al., TBME 2017, footnote 3: *"As specified in [5], u_pbv used by PBV is measured as [0.33, 0.77, 0.53]ᵀ for RGB channels, based on the condition of a halogen lamp and the optical RGB-filters of an UI-2220SE-C camera."* `pbv(..., signature=...)` accepts another vector, and `estimate_signature()` implements eq. 7 for calibrating a different camera. Tests now inject the pulse along the realistic optical direction (not along the vector under test), check the constant, check eq. 7, and include PBV in the end-to-end test.

- **Paper:** `Pbv` is *defined* by eq. 7 (relative pulsatility of the band-passed normalised channels of a stationary skin region) and depends on the camera filters, the illuminant and the skin (eq. 8, p.1918). The paper **does not publish a single numeric vector**. It does say the pulse "largely originates from wavelengths between 500 nm and 600 nm", so that "the blue and red channel … clearly show a PPG signal, though *smaller than the green channel*" (p.1918).
- **Ours:** `_PBV_SIGNATURE = [0.5123, 0.6017, 0.6120]`, with the comment "as reported in the paper". This is not true, and in this vector **blue > green**, which contradicts the paper's own statement. (Its first entry also happens to equal CHROM's standard skin-tone component 0.5121, which hints at a mix-up.)
- **Tests are circular:** `tests/synthetic.py` defines the same constant and `test_methods.py` generates the PBV test pulse *along it*, so the tests pass with any vector at all. `test_end_to_end.py` leaves PBV out entirely.
- **Evidence:** with band-passed inputs ([PBV-2](#pbv-2)), the repo vector gives **MAE 40.7 bpm**, versus **6.3 bpm** for the widely used literature value `[0.33, 0.77, 0.53]` (green-dominant, as the paper predicts). That value is the one used by Wang et al., *Algorithmic principles of remote PPG*, TBME 2017; check the exact numbers in that paper before citing.
- A signature measured with eq. 7 on this video came out at `[0.35, 0.57, 0.75]`. That's blue-heavy too, because on compressed 640×480 video the blue channel is dominated by noise, not pulse. This is why the paper measures `Pbv` on clean stationary recordings and why a per-video estimate is not a safe default.
- **Fix:** make the signature a `pbv(..., signature=...)` parameter. Default it to a cited value (the literature vector above) and correct the comment. Optionally add a calibration helper that applies eq. 7 to a clean, still recording from the same camera. Rewrite the PBV tests so the synthetic pulse is generated independently of the vector under test (for example green-dominant, as the physics says).

#### PBV-2
**High · fixed — `Q` is computed from unfiltered channels.**

> **Resolution:** each window's `Cn` is band-limited by zeroing every Fourier coefficient outside the band (`_fft_bandlimit`), the paper's own method, before `Q` is formed. `test_pbv_suppresses_in_band_distortion` checks the consequence: a stronger 100 bpm intensity distortion captures GREEN (and captured the old PBV), while PBV stays on the 72 bpm pulse.

- **Paper (p.1916):** "The best results are obtained if band-passed filtered versions of Rn, Gn and Bn are used … all frequencies outside the pulse-rate band, i.e. 0.5–3.5 Hz, are set to zero", performed on each analysis window.
- **Ours:** `covariance = x @ x.T` on the raw normalised trace. Only the final pulse is band-passed.
- **Why it matters:** without filtering, `Q` is dominated by slow drift, breathing and illumination changes. `W` then cancels those, not the in-band distortions that compete with the pulse. The step can't be dropped: it is what makes the `Q⁻¹` weighting aimed at in-band noise.
- **Fix:** band-pass `x` along time (`bandpass(x, fps, axis=1)`) before forming `Q`, inside each window.

#### PBV-3
**High · fixed — No windowing or overlap-add.**

> **Resolution:** PBV now runs per window with Hann-weighted 50% overlap-add, as in de Haan & Jeanne (2013). The default `window_s = 3.0` follows the paper's "around 64 frames (3 s)", with a floor of N = 33 frames (p.1916: N > 32). Sensitivity on the MCD front video (MAE, bpm): 1.6 s → 7.6, **3 s → 4.1**, 6 s → 6.6, 12.8 s → 5.2, 17 s (≈512 frames) → 4.5. The paper's default is also the best of these, so nothing was tuned. (The 2.2 bpm figure under *Evidence* came from a prototype that also normalised each window's std, which the paper doesn't do.)

- **Paper:** α/W "are all performed on the analysis window with length N" (p.1916). "All methods may use overlapped signal windowing as in de Haan and Jeanne (2013)" (p.1920). The optimum is about 64 frames (≈3 s) with motion; Table 1 also reports 512 (p.1922, p.1924).
- **Ours:** one `W` for the entire recording, so the weights can't follow changes in motion or lighting, and that adaptability is the reason the method exists.
- **Evidence:** literature signature + band-passed inputs, global solve: **6.3 bpm** → same with Hann-windowed overlap-add (≈384-frame window, 50% overlap): **2.2 bpm**.
- **Fix:** reuse the overlap-add loop in [rppg/methods/chrom.py](rppg/methods/chrom.py) (`_chrom_window` + Hann weighting + per-window normalisation). Expose `window_s` and run both a short (≈64 frames) and a long (≈512 frames) setting, mirroring Table 1.

#### PBV-4
**Low · fixed — W is not scaled to unit length.**

> **Resolution:** each window's W is divided by its norm (k in eq. 10). There is no extra per-window std normalisation, because the paper doesn't specify one.

- **Paper (eq. 10):** k is chosen so that ‖W_PBV‖ = 1.
- **Ours:** raw `solve(Q, pbv)`. In a single global solve this is only a scale factor and doesn't change the HR. **Once windowing is added ([PBV-3](#pbv-3)) it starts to matter**, because unequal window gains distort the overlap-add. Normalise W (or each window's output) per window.

#### PBV-5
**Low · accepted — Different HR band.**

- Paper: 0.5–3.5 Hz (30–210 bpm). Ours: project-wide `HR_BAND_HZ = (0.7, 4.0)`. This is fine as a project convention; state it in the report.

#### PBV-6
**Low · accepted — Different filter and evaluation protocol.**

- The paper band-limits the inputs with FFT brick-wall zeroing and pre-filters the evaluation signals with an order-6 Butterworth. **Inputs now use FFT zeroing as in the paper.** The output uses the project's shared order-4 zero-phase Butterworth, as every method does.
- The paper's metrics are PERC (within one bin of a 256-frame FFT) and an SNR whose template covers f₀ and 2f₀ (eq. 14, Fig. 4). Our SNR also covers f₀ and 2f₀ (±0.2 Hz), but we use 10 s Welch windows.
- Our numbers are comparable in spirit, not digit for digit; say so in the report.

#### PBV-7
**Scope · accepted — Guided BSS variants not implemented.**

- The paper proposes five algorithms: PBV, plus ICA and PCA each guided by PBV or CHRO, via component selection (eq. 12) and per-window sign alignment (eq. 13). We implement only PBV. That's fine, but the report should say "PBV (the signature method of [ref]); the guided-BSS variants were not evaluated".

### What already matches
Normalisation and mean-centring (eq. 2), the least-squares form `W ∝ Pbv·Q⁻¹` (eq. 10), and the linear-combination output (eq. 1).

---

## LGI — Pilz et al. (2018)

*"Local Group Invariance for Heart Rate Estimation from Face Videos in the Wild", CVPR Workshops 2018.* Source: [docs/Pilz_Local_Group_Invariance_CVPR_2018_paper.pdf](docs/Pilz_Local_Group_Invariance_CVPR_2018_paper.pdf). Code: [rppg/methods/lgi.py](rppg/methods/lgi.py).

The paper has two parts: a **feature space** (an invariant projection, eq. 1–22) and a **model space** (a stochastic-oscillator state-space model that tracks the HR, eq. 23–31). Our code implements a simplified form of the first part only.

### Procedure checklist

| # | Paper step | Where | Ours | Match |
|---|---|---|---|---|
| 1 | Skin operator by Cb/Cr thresholding inside a face box; spatial expectation → x(t) ∈ ℝ³ | §4 Evaluation; eq. 2 | YCrCb skin mask + mean pooling | ✅ |
| 2 | Use the raw expectations x(t) | eq. 2–3 | Divides by the temporal mean (CHROM/POS style) | ⚠️ [LGI-3](#lgi-3) |
| 3 | Second-moment matrix `C = (1/l) Σ xᵢxᵢᵀ` (not mean-subtracted) and its eigenvectors | eq. 7–8; Fig. 3 caption | Mean-centres first, then SVD | ❌ [LGI-1](#lgi-1) |
| 4 | Projector `P = I − VVᵀ`, corank 1; `x̃ = P·x` | eq. 9–10 | `I − u1u1ᵀ` applied to x | ✅ (form) |
| 5 | SE(3) normalisation: rotate/scale/translate x̃ so that its covariance is diag(1,1,0) → features on the unit circle | eq. 12–15, 18–22; Fig. 4 | Not done | ❌ [LGI-2](#lgi-2) |
| 6 | Choice of short vs long intervals for the covariances ("plays a crucial role") | eq. 12–13, 16–17 | One global SVD over the whole video | ⚠️ [LGI-5](#lgi-5) |
| 7 | Pulse read-out | eq. 18–21 (unit-circle feature) | Leading PC of the residual (our own choice) | ❌ [LGI-2](#lgi-2) |
| 8 | Model space: Markov-switching stochastic oscillator, Gaussian-mixture (IMM) posterior over frequencies | eq. 23–31 | Not implemented; Welch peak instead | — [LGI-4](#lgi-4) |
| 9 | Band 0.5–2.0 Hz (2.5 Hz for ergometer); 256-sample FFT, 90% overlap | §4 Evaluation | 0.7–4.0 Hz; 10 s / 1 s Welch | ⚠️ [LGI-6](#lgi-6) |

### Gaps

#### LGI-1
**High · fixed — Mean-centring before the SVD removes the pulse instead of the nuisance.**

> **Resolution:** `lgi_projection()` builds `C = (1/l)·X·Xᵀ` from the raw, uncentred trace (eq. 7), takes its leading eigenvector (eq. 8) and applies `P = I − VVᵀ` (eq. 9–10). `test_lgi_requires_nuisance_variance`, which encoded the bug, was replaced by `test_lgi_works_on_a_still_clean_trace` (the old code returned 117.8 bpm on it, truth 72) and `test_lgi_projection_removes_brightness_changes`.

- **Paper:** eq. 7 is a second-moment matrix of the observations with no mean subtraction. The Fig. 3 caption says the plotted features were "centered *for visualization purpose*", which means the method itself does not centre. The projector removes the direction the paper describes as carrying "the major load of nuisance factors" (Fig. 3 caption).
- **Ours:** `x = x - x.mean(...)` and then SVD. This changes what `u1` means:
  - **uncentred** `u1` = `[0.575, 0.577, 0.580]`: the overall brightness direction. Removing it cancels intensity, shading and motion changes that scale all channels together. This matches the paper's intent.
  - **centred** (ours) `u1` = `[0.357, 0.530, 0.769]`: **about 2–3° from the band-passed signal direction measured on the same video** (`[0.353, 0.565, 0.746]`). On a still subject our LGI therefore *projects out the pulse* and keeps the noise.
- This is the failure the module docstring already describes ("on a clean synthetic trace … deletes the signal"). `test_lgi_requires_nuisance_variance` writes this deviation into the test suite as if it were the method's defined behaviour. The paper's LGI does not have that weakness to the same degree: its Table 1 *resting* row is r = 0.96 / RMSE 3.3 bpm.
- **Evidence:** repo LGI **MAE 29.1 bpm**. On `still.mp4`, LGI and ICA both locked to about 59–61 bpm while four other methods agreed on about 91.
- **Fix:** compute `u1` from the uncentred data. Then rewrite `test_lgi_requires_nuisance_variance`: a clean, pulse-only trace should **pass** after the fix.

#### LGI-2
**High · fixed (read-out) / scope (SE(3)) — The read-out step is not the paper's.**

> **Resolution:** the pulse is now the green row of `P·x`. That matches pyVHR's `cpu_LGI`, quoted verbatim: `Y = np.matmul(P, X); bvp = Y[:, 1, :]` on uncentred input; it cites this paper. Correction to the text below: the authors' repository (github.com/partofthestars/LGI-PPGI-DB) contains **only the dataset, no algorithm code**, so pyVHR is the reference, not "the authors' released code". The SE(3) step (eq. 12–22) is not implemented. Its only output is the unit-circle input to the model space ([LGI-4](#lgi-4)), and the paper gives no 1-D read-out from it. This is stated in the `lgi.py` docstring.

- **Paper:** after `x̃ = P·x`, the features are rotated, scaled and translated (eq. 12–15) so that their covariance becomes `diag(1,1,0)` (eq. 22). The signal then lies on the unit circle in the null-space plane H (eq. 18–21), and the model space reads the HR from there.
- **Ours:** takes the leading principal component of the residual (`vt_res[0]`). The paper has no such step. Picking the largest remaining variance direction tends to pick motion again.
- **Common practice:** the publicly circulated LGI implementation (pyVHR's `cpu_LGI`, which follows the authors' released code as far as I know; verify before citing) takes the **green row of `P·x`** as the pulse.
- **Evidence (uncentred, as in [LGI-1](#lgi-1)):** leading PC **23.7 bpm**, green row **10.1 bpm** (normalised input) and **3.5 bpm** (raw input, see [LGI-3](#lgi-3)).
- **Fix:** default to the green row of `P·x`. Optionally implement the eq. 12–15 whitening as a `readout="se3"` option and compare.

#### LGI-3
**Medium · fixed — Temporal normalisation is not in the paper.**

> **Resolution:** LGI now works on raw RGB means (eq. 2), with no division by the temporal mean.

- **Paper:** works on the raw spatial expectation x(t) (eq. 2–3).
- **Ours:** divides by the per-channel mean, copied from CHROM/POS. With that normalisation the uncentred `u1` is always ≈ `[1,1,1]/√3`. On raw RGB, `u1` is the mean skin-colour vector, a different nuisance direction (close to POS's "orthogonal to skin" idea).
- **Evidence:** raw-RGB green row **3.5 bpm** vs normalised **10.1 bpm** (one video; confirm on more).
- **Fix:** drop the normalisation, or make it a flag defaulting to the paper's raw input.

#### LGI-4
**Scope · accepted — The model space (half of the paper) is not implemented.**

> **Resolution:** kept out on purpose and documented in `lgi.py`, the README, `map.md` and `docs/report_outline.md`. It is an HR *tracker* with unspecified parameters (frequency grid Ω, transition matrix Π, noise levels), not a pulse extractor. Applying it to LGI alone would also break the project's "same HR estimator for every method" design.

- **Paper:** HR is tracked by a stochastic harmonic oscillator with a time-varying frequency (eq. 25–27), whose frequency is a latent Markov chain (eq. 28–31), solved by a Gaussian-mixture / IMM approximation [Bloom & Bar-Shalom 1988]. The paper credits this for its gym results ("Here the LGI method benefits from its model space", Fig. 6).
- **Ours:** the same Welch-peak estimator as every other method.
- **Consequence:** our numbers **cannot be compared to the paper's Table 1** and should be labelled "LGI (feature transform only)". Using the same HR estimator for every method is a defensible choice for a fair *extraction* comparison, so the honest fix is mainly a note in the report. A state-space tracker could be a later optional extension, applied to *all* methods.

#### LGI-5
**Withdrawn · accepted — Covariance over a global vs. a local interval.**

> **Resolution, correcting this gap:** on re-reading, eq. 9 defines the projector as `lim l→∞ P = I − VVᵀ`, i.e. over the whole observation. **A global `P` is what the paper specifies**, and windowing it would itself be a deviation. The short interval (`lim l→0`) appears only in the SE(3) step A (eq. 12–13), which is out of scope ([LGI-2](#lgi-2)). No code change.

- **Paper:** distinguishes a long-interval covariance (`lim l→∞`) from a short-interval one (`lim l→0`) in eq. 12–13, and states that "the choice of the interval lim l→0 plays a crucial role" (eq. 16–17). The exact window is not fully specified.
- **Ours:** one SVD over the whole recording, so `P` can't adapt when head pose or lighting changes. That is exactly the "in the wild" case the paper targets.
- **Fix:** apply LGI per sliding window with Hann overlap-add (as in `chrom.py`). Try a few window lengths and report the sensitivity. This is an ambiguity in the paper, so record whichever choice is made.

#### LGI-6
**Low · accepted — Band and spectral settings.**

- Paper: 0.5–2.0 Hz (2.5 Hz for the ergometer), 256-sample FFT, 90% overlap. Ours: 0.7–4.0 Hz, 10 s / 1 s Welch.
- Keep ours: MCD-rPPG post-exercise rates reach about 153 bpm (2.55 Hz), above the paper's 2.0 Hz cut-off. State it in the report.

#### LGI-7
**Low · fixed — Arbitrary sign of the SVD output.**

> **Resolution:** gone with the green-row read-out, which has a fixed sign.

- `vt_res[0]` has an arbitrary sign. This doesn't matter for the spectral HR, but it flips the waveform for `hr_from_peaks`, and once windowing is added ([LGI-5](#lgi-5)) it can cancel neighbouring windows in the overlap-add. The fix for [LGI-2](#lgi-2) (green row) removes the problem. Otherwise align the sign to correlate positively with the green channel.

### What already matches
Skin segmentation by chroma thresholding, spatial-mean pooling, and the corank-1 projector form `P = I − VVᵀ` with `x̃ = P·x`.

---

## ICA — Poh, McDuff & Picard (2010)

*"Non-contact, automated cardiac pulse measurements using video imaging and blind source separation", Optics Express 18(10), 10762–10774.* Source: the publisher's open-access full text, [doi:10.1364/OE.18.010762](https://doi.org/10.1364/OE.18.010762), §2.1–2.4. Code: [rppg/methods/ica.py](rppg/methods/ica.py).

> **Update (2026-12-02):** ICA was rewritten to follow §2.3. Every gap below is now `fixed` or `accepted`, with a **Resolution** line.

### Procedure checklist

| # | Paper step | Where | Ours (before) | Match now |
|---|---|---|---|---|
| 1 | OpenCV Haar face box; ROI = "center 60% width and full height of the box"; previous box reused when no face is found | §2.3 | Shared front end: landmark polygon + skin mask; lost frames interpolated | ⚠️ [ICA-7](#ica-7) |
| 2 | R, G, B "spatially averaged over all pixels in the ROI" | §2.3 | Same | ✅ |
| 3 | 30 s moving window, 1 s increment | §2.3 | One ICA over the whole recording | ✅ [ICA-1](#ica-1) |
| 4 | Per-window normalisation x'ᵢ = (xᵢ − μᵢ)/σᵢ only | eq. 3 | Detrend + z-score + band-pass before ICA | ✅ [ICA-4](#ica-4) |
| 5 | JADE (Cardoso), 3 components | §2.2–2.3 | FastICA (log-cosh) | ✅ [ICA-3](#ica-3) |
| 6 | "We always selected the second component" | §2.3 | Most spectrally peaked component | ✅ [ICA-2](#ica-2) |
| 7 | FFT power spectrum; highest peak in [0.75, 4] Hz | §2.3 | Welch peak in 0.7–4 Hz (shared estimator) | ✅ in `poh_heart_rate`; shared estimator for the benchmark ([ICA-6](#ica-6)) |
| 8 | Change > 12 bpm from the estimate 1 s earlier → next highest peak within the limit, else keep the previous estimate | §2.3 | Not implemented | ✅ [ICA-5](#ica-5) |
| 9 | No processing after ICA | §2.3 | Band-pass 0.7–4 Hz | ✅ removed |

### Gaps

#### ICA-1
**High · fixed — One unmixing for the whole recording instead of a 30 s moving window.**

> **Resolution:** ICA now runs per 30 s window with a 1 s step (`WINDOW_S`, `STEP_S`). `ica_poh` sign-aligns each window's selected component with the signal assembled so far and combines windows by Hann-weighted overlap-add, so ICA still returns a continuous pulse for the shared estimator. `poh_heart_rate` estimates HR per window exactly as the paper does. A clip shorter than 30 s is one window.

- **Paper (§2.3):** "a 30 s moving window with 96.7% overlap (1 s increment)"; the normalisation, ICA and spectrum are computed per window.
- **Ours:** a single unmixing matrix for the entire video, which cannot follow changes in lighting or pose. On `still.mp4` ICA was the outlier (≈ 60 bpm vs ≈ 90 for the others); whether this fix changes that is not yet measured.

#### ICA-2
**Medium · fixed — Component selection was not the paper's, and the docstring misdescribed the paper.**

> **Resolution:** default `selection="second"`, as in the paper. The previous rule is kept as `selection="peak"` for comparison. The old docstring said "The paper picks by hand"; the paper automates the choice: "we always selected the second component as the desired source signal".

- "The second component" is only well defined with JADE's output convention (ICA-3).
- **Evidence — the paper's rule is fragile.** Synthetic sweep (30 s videos at 50/72/100/140 bpm, shared 10 s estimator), MAE in bpm, `second` vs `peak`: default 2% pulse 0.17 vs 0.17; motion ±10 px 0.17 vs 0.17; 0.5% pulse with noise σ 10 0.16 vs 0.16; **strong drift (±20 grey levels) 59.8 vs 0.23**; 0.5% pulse, noise σ 2 11.1 vs 13.2. Under strong drift JADE isolates the drift correctly as component 1 (mixing energy ≈ 2.98), but the pulse and noise components then have almost equal energy (≈ 0.012 each), so which one is "second" is close to arbitrary. In the video sweep it failed at 50 and 72 bpm and worked at 100 and 140; in a trace-level check (`make_rgb_trace`, drift 20) the second component was the noise at 50 and 100 bpm and the pulse at 72. This is a property of the published rule, not of the port. Use `selection="peak"` where robustness matters more than replication, and report which rule produced each number.

#### ICA-3
**Medium · fixed — FastICA instead of JADE.**

> **Resolution:** `jade()` is a port of Cardoso's reference `jadeR`: whitening, the m(m+1)/2 fourth-order cumulant matrices, Givens-rotation joint diagonalisation, then the reference output convention (rows sorted by decreasing mixing-column energy, first entry of each row non-negative). `test_jade_separates_independent_sources` (|corr| > 0.99 on three mixed non-Gaussian sources) and `test_jade_follows_the_reference_output_convention` pin both.

#### ICA-4
**Medium · fixed — Detrending and band-pass before ICA.**

> **Resolution:** each window is only z-scored (eq. 3). `test_each_window_is_normalised_as_in_eq3` checks that per-channel gain and offset changes leave the separated sources unchanged.

- Band-passing before ICA changes the statistics the unmixing relies on; detrending is not in this paper (the smoothness-priors detrend is usually credited to the authors' 2011 follow-up).

#### ICA-5
**Medium · fixed — The 12 bpm outlier rule was missing.**

> **Resolution:** `choose_rate()` implements it (`MAX_JUMP_BPM = 12`); `poh_heart_rate()` applies it per 1 s step; `test_12_bpm_rule` covers all three branches.

- Known weakness of the rule as published: after an abrupt change of more than 12 bpm (e.g. a recording that starts mid-exercise and drops fast), it can hold the old rate. Real heart rate rarely changes that fast within 1 s.

#### ICA-6
**Low · accepted — The benchmark uses the shared HR estimator, not the paper's.**

- `run_pipeline.py` and `run_benchmark.py` feed `ica_poh`'s pulse to the same 10 s / 1 s Welch estimator as every other method, so the comparison stays fair. The 12 bpm rule and 30 s FFT windows apply only through `poh_heart_rate()`. Report ICA benchmark numbers as "ICA (Poh 2010 extraction, shared HR estimator)".

#### ICA-7
**Low · accepted — ROI and face handling come from the shared front end.**

- The paper's ROI is the centre 60% width, full height of the Haar box; our Haar fallback `full` region is 60% width × 80% height, and the default is a landmark polygon with a skin mask. A lost face becomes a NaN frame that is interpolated, rather than reusing the previous box. Kept on purpose: every method must see the same trace.

### What already matches
Spatial averaging of R, G, B over the ROI, three-component unmixing of the normalised traces, and HR as the dominant spectral peak in a 45–240 bpm band.

---

## Summary and suggested fix order

| ID | Method | Severity | One-line gap | Status |
|---|---|---|---|---|
| PBV-1 | PBV | High | Hard-coded signature not from paper; blue > green; tests circular | **fixed** |
| PBV-2 | PBV | High | `Q` from unfiltered channels (paper band-passes first) | **fixed** |
| PBV-3 | PBV | High | No windowing / overlap-add | **fixed** |
| PBV-4 | PBV | Low | W not unit-normalised (matters once windowed) | **fixed** |
| PBV-5 | PBV | Low | Band 0.7–4.0 vs 0.5–3.5 Hz | accepted |
| PBV-6 | PBV | Low | Filter / evaluation protocol differs (inputs now FFT-zeroed as in paper) | accepted |
| PBV-7 | PBV | Scope | Guided-BSS variants not implemented | accepted |
| LGI-1 | LGI | High | Mean-centring makes `P` remove the pulse direction | **fixed** |
| LGI-2 | LGI | High | Read-out is our own (leading PC), not the paper's | **fixed** (green row); SE(3) out of scope |
| LGI-3 | LGI | Medium | Temporal normalisation not in paper | **fixed** |
| LGI-4 | LGI | Scope | Model space (stochastic oscillator / IMM) not implemented | accepted (documented) |
| LGI-5 | LGI | — | Global vs local covariance: global *is* eq. 9 | withdrawn |
| LGI-6 | LGI | Low | Band / spectral settings | accepted |
| LGI-7 | LGI | Low | Arbitrary output sign | **fixed** |
| ICA-1 | ICA | High | One global unmixing instead of 30 s / 1 s windows | **fixed** |
| ICA-2 | ICA | Medium | Most-peaked component instead of "always the second" | **fixed** (`selection="peak"` kept as option) |
| ICA-3 | ICA | Medium | FastICA instead of JADE | **fixed** |
| ICA-4 | ICA | Medium | Detrend + band-pass before ICA (paper: eq. 3 only) | **fixed** |
| ICA-5 | ICA | Medium | 12 bpm outlier rule missing | **fixed** (`poh_heart_rate`) |
| ICA-6 | ICA | Low | Benchmark uses the shared HR estimator | accepted |
| ICA-7 | ICA | Low | ROI / lost-face handling from the shared front end | accepted |

Report notes still needed for every `accepted` item: band, filter, guided-BSS variants, LGI model space. The module docstrings in `pbv.py` and `lgi.py` now describe each paper step with its equation number.

---

## After the fixes

This is the full pipeline (`run_pipeline.py`, default forehead ROI) on MCD-rPPG subject 1020 (resting, 180 s). Each cell is windowed MAE in bpm against the synced PPG, old code → new code:

| Camera (view) | PBV | LGI | Best other method |
|---|---|---|---|
| FullHDwebcam (front) | 19.95 → **4.10** | 29.08 → **3.53** | POS 2.58 |
| IriunWebcam (right) | 12.69 → **8.47** | 18.97 → **9.11** | GREEN 5.16 |
| USBVideo (left) | 14.01 → 21.08 | 13.53 → 15.90 | ICA 13.13 |

On the front view, which is the one to use, both methods move from failing to about the same level as POS, GREEN and EVM. On the left view **every** method fails (MAE 13–21 bpm, r ≈ 0). The old and new numbers there are both noise around a failed extraction, so the small changes in either direction don't mean much. They do confirm that view isn't usable for headline results.

`data/still.mp4` (no ground truth): LGI changed from 58.9 / 59.8 bpm (overall / windowed) to **90.6 / 90.1**, and now agrees with GREEN, CHROM, POS and EVM (≈ 89–92). PBV changed from 90.6 / 72.1 (unstable across windows) to 95.0 / 93.2 (stable, about 3 bpm above the others). ICA is still the outlier at ≈ 60.

Caveat as above: one subject. Re-run on several MCD subjects, including post-exercise, before drawing conclusions about the method ranking.

---

## Template for the next paper

```markdown
## <METHOD> — <Authors> (<Year>)

*"<Title>", <Venue>.* Source: [docs/<file>.pdf](docs/<file>.pdf). Code: [rppg/methods/<file>.py](rppg/methods/<file>.py).

### Procedure checklist

| # | Paper step | Where | Ours | Match |
|---|---|---|---|---|
| 1 | | p. / eq. | | ✅ / ⚠️ / ❌ / — |

### Gaps

#### <ID>-1
**<Severity> · <status> — <one-line statement>.**

- **Paper:** what it specifies, with page/equation and a short quote.
- **Ours:** what the code does, with file/line.
- **Evidence:** measured effect, if any (state the data used).
- **Fix:** concrete change.

### What already matches
...
```

Then add the method's rows to the **Summary** table.
