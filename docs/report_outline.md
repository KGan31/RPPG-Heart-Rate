# Final Report — Outline

Structure and section-by-section notes. The ordering is deliberate: the image
processing is presented as the substance of the work, and the temporal
estimation as the (short) step that consumes its output.

---

## 1. Introduction (~1 page)

The measurement problem, and why it is hard: the pulse modulates skin colour by
well under one percent, comparable to camera sensor noise, and smaller than the
perturbation caused by ordinary motion or a passing cloud. State the
contribution — a controlled comparison of six algorithms under a common,
independently ablatable image-processing front end.

## 2. Background and Related Work (~1.5 pages)

Verkruysse 2008 → Poh 2010 → CHROM 2013 → PBV 2014 → POS 2017 → LGI 2018, framed
as a progression from "use the green channel" to "use an explicit optical model
of skin". Note the current directions: motion robustness, deep learning, and
fairness across skin tones — where the physics genuinely is less favourable,
since higher melanin absorbs more of the light the measurement depends on.

## 3. Image Processing Pipeline (~3 pages) — **the core section**

One subsection per stage, each with the reason it exists and a figure:

- **3.1 Face detection and landmark tracking.** Detector jitter of a few pixels
  resamples different skin each frame and appears in the trace as broadband
  noise *inside* the heart-rate band. Show the trace with and without temporal
  smoothing of the box.
- **3.2 ROI definition.** Landmark polygons deform with the face; rectangles do
  not. Figure: both overlaid on a rotating head.
- **3.3 Skin segmentation.** YCrCb vs. HSV, and why chrominance thresholding is
  the more robust rule — it separates colour from brightness, so it survives
  lighting changes. Show the mask before and after morphological cleanup.
- **3.4 Pixel quality masking.** A clipped pixel is pinned at the sensor ceiling
  and physically cannot vary with blood volume, so it only dilutes the mean.
  Figure: the rejected pixels highlighted on a bright-lit forehead.
- **3.5 Illumination handling.** Gray-world and homomorphic normalization; note
  that a global correction cannot fix spatially varying side-lighting, which is
  why that condition is in the dataset.
- **3.6 Spatial pooling.** Why averaging works at all: per-pixel modulation is
  below the noise floor, and the mean suppresses independent noise by ~sqrt(N)
  while the pulse, common to every skin pixel, survives.

## 4. Temporal Signal Extraction (~2 pages)

Detrending, bandpass, and the six algorithms. Give CHROM and POS their full
derivations — they are the replication targets. Explain the alpha tuning in both
as the same idea: scale one projection so the shared specular component cancels
in the subtraction.

## 5. Experimental Setup (~1 page)

Dataset (self-collected conditions + UBFC-rPPG), ground-truth synchronization,
metrics, and the 10s/1s windowing convention. **State the camera settings** —
locked auto-exposure and auto-white-balance, codec, bitrate — since these
determine reproducibility more than any hyperparameter.

## 6. Results (~3 pages)

- **6.1** Headline comparison table: all six methods, all metrics.
- **6.2** Per-condition breakdown. The interesting result is where the ranking
  *changes*: methods that tie at rest usually separate under motion.
- **6.3** Preprocessing ablation heat map. Report whether the stages help
  uniformly or whether some algorithms depend on them far more than others.
- **6.4** ROI study: the per-region SNR map. Does the forehead actually win?
- **6.5** Bland–Altman agreement, and error vs. measured motion magnitude.
- **6.6** Runtime per method.

## 7. Discussion (~1 page)

Where each method fails and why, in terms of its optical assumptions. Be
concrete: PBV degrades when the illuminant differs from the one its signature
was measured under; CHROM and POS depend on the channels responding differently
to the pulse.

### A methodological note worth including

Synthetic validation cannot rank these methods: the ranking would be decided by
the generator's colour and noise model rather than by the algorithms.
Synthetics verify correctness; real video ranks.

A cautionary tale worth telling: an early PBV implementation used a near-flat
signature `[0.51, 0.60, 0.61]` that is not in the paper. With it, CHROM and PBV
appeared to need mutually exclusive synthetic pulse directions, and that was
briefly written up as a property of the algorithms. Checking the code against
the paper (gaps.md) showed it was an implementation error. With the paper's
green-dominant signature `[0.33, 0.77, 0.53]`, both pass on the same realistic
direction. The same audit found that LGI's mean-centring projected out the
pulse on still subjects. Both fixes cut MAE on an MCD-rPPG subject from
20 → 4 bpm (PBV) and 29 → 3.5 bpm (LGI).

State in the method section that LGI is evaluated as the paper's feature
transform only (eq. 2–10); its stochastic-oscillator HR model (eq. 23–31) is
not implemented, so our numbers are not comparable to its Table 1.

## 8. Limitations

Sample size, skin-tone coverage, ground-truth precision (a fingertip oximeter
reports an averaged rate, not beat-to-beat timing), and the fact that recording
conditions were controlled rather than natural.

## 9. Conclusion and Future Work

## References

---

## Figure checklist

| # | Figure | Source |
|---|---|---|
| 1 | Pipeline block diagram | drawn |
| 2 | ROI overlays: rectangle vs. landmark polygon | `run_pipeline.py` frame dump |
| 3 | Skin mask before/after morphology | `rppg/skin.py` |
| 4 | Raw RGB traces vs. filtered pulse | `run_pipeline.py --save-trace` |
| 5 | Spectra with the HR peak marked | `rppg/hr.py` |
| 6 | Method comparison bar chart | `make_figures.py` |
| 7 | Ablation heat map | `make_figures.py` |
| 8 | Per-region SNR map | `roi_study.py` |
| 9 | Bland–Altman plot | `make_figures.py` |
| 10 | Error vs. motion magnitude | `run_benchmark.py` + motion log |
