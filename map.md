# Codebase Map: rPPG Heart Rate from Face Video

## What this project does

The project estimates a person's **heart rate from an ordinary face video**, with nothing touching the skin. This is called *remote photoplethysmography* (rPPG). Each heartbeat changes how much blood is in the facial skin, and that shifts the skin's colour slightly (well under 1%, so you can't see it). If you average thousands of skin pixels per frame, sensor noise cancels out and the pulse is left as a faint periodic wave in the R, G and B values. The heart rate is the dominant frequency of that wave.

It is a **Digital Image Processing course project** (SEM3 / dip). The goal is a **controlled comparison**:

1. **Seven pulse-extraction algorithms** (GREEN, ICA, CHROM, POS, LGI, PBV, EVM), each implemented from its original paper behind a single shared function signature.
2. A **configurable image-processing front end** (face tracking, ROI, skin segmentation, quality masking, illumination correction, pooling). Each stage can be switched on or off.
3. Because the two are independent, the benchmark can separate "algorithm X is better" from "preprocessing Y is better". Published comparisons often mix these up.
4. An **original-research part**: a per-region SNR heat map of the face (`roi_study.py`) that asks where the pulse is strongest.
5. **Eulerian Video Magnification** (Wu et al. 2012), the most recent addition. It amplifies the colour flush so it becomes *visible* in an output video, and it also works as a 7th pulse method.

---

## End-to-end data flow

```
 video file / webcam
        │
        ▼
 rppg/io.py ─────────── decode frames + real per-frame timestamps (handles VFR phones)
        │
        ▼                                   ┌──────── IMAGE DOMAIN (the core of the project) ────────┐
 rppg/preprocess.py ─── optional: gray-world, illumination normalise, CLAHE; optical-flow motion
        │
 rppg/face.py ───────── FaceTracker: MediaPipe Tasks → MediaPipe legacy → Haar cascade fallback
        │                (smoothed landmarks / box)
 rppg/roi.py ────────── ROI mask: landmark polygons (forehead, cheeks, nose…) or bbox rectangles;
        │                optional N×M grid sub-ROIs
 rppg/skin.py ───────── skin mask (YCrCb / HSV) + morphology + reject clipped/dark pixels
        │
 rppg/extract.py ────── spatial mean/median over mask → one RGB sample per frame
        │                NaN for lost-face frames → interpolated, gap fraction recorded
        │                                   └──────────────────────────────────────────────────────────┘
        ▼
   (resampled onto a uniform time grid at the measured average fps)
   (T, 3) RGB trace  +  diagnostics (fps, detection rate, gaps, mask coverage)   ← rppg/pipeline.py
        │
        ▼                                   ┌──────── TEMPORAL DOMAIN ────────┐
 rppg/methods/*.py ──── RGB trace → 1-D pulse signal (GREEN/ICA/CHROM/POS/LGI/PBV/EVM)
 rppg/filters.py ────── detrend (smoothness prior), normalise, Butterworth bandpass 0.7–4 Hz
        │
 rppg/hr.py ─────────── Welch PSD peak → bpm; 10 s / 1 s sliding windows; peak-detection HR; SNR (dB)
        │
 rppg/metrics.py ────── vs. ground truth: MAE, RMSE, MAPE, Pearson r, %within 2.5 bpm, Bland–Altman
                                            └─────────────────────────────────┘
```

Main design idea: decoding the video is by far the slowest step, so `pipeline.extract_traces()` runs **once per configuration**, and every method then reuses the same RGB trace.

The heart-rate band is defined once in `rppg/__init__.py`: `HR_BAND_HZ = (0.7, 4.0)` Hz, which is 42–240 bpm.

---

## Directory map

```
RPPG-Heart-Rate/
├── rppg/                     ← the library
│   ├── __init__.py           HR_BAND_HZ constant, version
│   ├── io.py                 VideoMeta, probe(), read_frames(), effective_fps(), resample_uniform()
│   ├── face.py               FaceTracker (3 backends), FaceResult, MediaPipe API detection
│   ├── roi.py                bbox_roi(), landmark_roi(), build_roi_mask(), grid_subrois()
│   ├── skin.py               skin_mask_ycrcb/hsv(), clean_mask(), quality_mask(), combined_mask()
│   ├── preprocess.py         gray_world(), illumination_normalize(), clahe_luminance(), motion_magnitude()
│   ├── extract.py            spatial_mean/median(), interpolate_gaps(), gap_fraction()
│   ├── pipeline.py           PipelineConfig (one ablation row), TraceResult, extract_traces()
│   ├── filters.py            detrend(), normalize(), bandpass(), standard_preprocess()
│   ├── hr.py                 welch_psd(), hr_from_spectrum(), hr_from_peaks(), signal_to_noise(), windowed_hr()
│   ├── metrics.py            mae, rmse, mape, pearson_r, accuracy_within, bland_altman, summarize()
│   ├── evm.py                full-frame Eulerian Video Magnification (Gaussian pyramid, YIQ, amplify, reconstruct)
│   └── methods/              one algorithm per file, all `method(rgb, fps, **kw) -> pulse`
│       ├── __init__.py       METHODS registry: name → function
│       ├── green.py          GREEN  – Verkruysse 2008: green channel only (baseline)
│       ├── ica.py            ICA    – Poh 2010: per-window JADE, second component, 12 bpm rule
│       ├── chrom.py          CHROM  – de Haan & Jeanne 2013: two chrominance projections, alpha-tuned
│       ├── pos.py            POS    – Wang 2017: projection orthogonal to skin tone
│       ├── lgi.py            LGI    – Pilz 2018: projects out the mean skin-colour (brightness) direction
│       ├── pbv.py            PBV    – de Haan & van Leest 2014: windowed blood-volume signature constraint
│       └── evm.py            EVM    – Wu 2012: YIQ chrominance bandpass on the pooled trace
│
├── scripts/                  ← command-line entry points
│   ├── run_pipeline.py       one video → HR per method (+ metrics if --ground-truth)
│   ├── run_benchmark.py      sweep methods × YAML config grid over data/ → results CSV
│   ├── make_figures.py       results CSV → method comparison, ablation heatmap, Bland–Altman, summary table
│   ├── roi_study.py          per-grid-cell SNR heat map of the face (original research)
│   ├── make_synthetic_video.py  render a fake face video with a known HR (testing without data)
│   ├── magnify_video.py      EVM on a video file → magnified .mp4 + HR + diagnostic plot
│   ├── record_and_magnify.py capture from webcam → raw + magnified video + HR + plots
│   ├── live_demo.py          real-time webcam HR (rolling buffer, re-estimate ~1/s) – presentation demo
│   ├── check_capture.py      pre-flight: is the camera/lighting good enough?
│   └── fetch_models.sh       download MediaPipe face_landmarker.task → models/
│
├── configs/                  ← experiment definitions (consumed by run_benchmark.py)
│   ├── baseline.yaml         6 methods, forehead ROI, YCrCb skin, all masks on – headline table
│   ├── ablation.yaml         GREEN/CHROM/POS × roi × skin method × morphology × quality mask
│   └── roi_study.yaml        CHROM/POS × 5 facial regions (MediaPipe required)
│
├── tests/                    ← pytest suite
│   ├── synthetic.py          synthetic RGB-trace generator with known HR
│   ├── test_methods.py       each algorithm recovers the known rate
│   ├── test_filters.py, test_hr_metrics.py, test_image_stages.py, test_face.py, test_evm.py
│   └── test_end_to_end.py    render video → decode → pipeline → check recovered HR
│
├── docs/
│   ├── proposal.md           course project proposal (problem, background, plan)
│   └── report_outline.md     section-by-section plan for the final report
│
├── data/                     gitignored; README.md documents recording protocol & GT format
├── requirements.txt          numpy, scipy, opencv-python, mediapipe, pandas, matplotlib, sklearn, PyYAML, pytest
└── pytest.ini
```

---

## Entry points: what to run

| Goal | Command |
|---|---|
| HR from one video | `python scripts/run_pipeline.py video.mp4 --methods CHROM POS` |
| …with accuracy metrics | add `--ground-truth data/<stem>_gt.csv` |
| Full benchmark | `python scripts/run_benchmark.py --config configs/ablation.yaml --out results/ablation.csv` |
| Report figures | `python scripts/make_figures.py results/ablation.csv --out figures/` |
| ROI heat map | `python scripts/roi_study.py video.mp4 --ground-truth gt.csv --out figures/` |
| No data yet | `python scripts/make_synthetic_video.py out.mp4 --hr 72 --duration 30` |
| See the pulse (EVM) | `python scripts/magnify_video.py in.mp4 --out amplified.mp4 --alpha 50 --plot figures/evm.png` |
| Live demo | `python scripts/live_demo.py --method POS` |
| Tests | `python -m pytest tests/ -q` |

**Data convention:** `data/subjectNN_<condition>.mp4` is paired automatically with `data/subjectNN_<condition>_gt.csv`, which has the columns `time_seconds,hr_bpm`. The ground truth comes from a contact pulse oximeter, and the benchmark interpolates it onto the window centres.

---

## Two ways EVM is used

| | `rppg/evm.py` | `rppg/methods/evm.py` |
|---|---|---|
| Input | full video frames | pooled (T, 3) RGB trace |
| Steps | Gaussian pyramid → YIQ → temporal bandpass → ×alpha on I/Q → upsample, add back | normalise → YIQ → bandpass I, Q → ΔG = −0.272·ΔI − 0.647·ΔQ, inverted |
| Output | a magnified **video** plus a pulse from the coarse level | 1-D pulse, so it plugs into the benchmark like the other methods |
| Used by | `magnify_video.py`, `record_and_magnify.py` | `METHODS["EVM"]` |

---

## Design decisions worth knowing

- **Measured timing, not header fps** (`io.effective_fps`). Phone video is often variable-frame-rate, and a 5% fps error becomes a 5% heart-rate error.
- **Lost face → NaN, not a guess.** These frames are interpolated later and counted in `gap_fraction`. `TraceResult.report()` warns when the detection rate is below 90% or more than 20% of frames are gaps.
- **Backends degrade gracefully.** MediaPipe Tasks (≥1.0, needs the model file), then the legacy `mp.solutions` (<1.0), then a Haar cascade (box-only ROIs). The backend that ran is recorded with each result.
- **GREEN** detrends, normalises and band-passes the green channel. **ICA** only z-scores each 30 s window (Poh eq. 3), with no filtering before JADE. **CHROM and POS** take the raw trace, because pre-filtering would distort their alpha tuning.
- **SNR is scored against the ground-truth HR**, not the estimated one, so a method that is confidently wrong isn't rewarded.
- **Synthetic data can verify methods but can't rank them.** All tests inject a green-dominant pulse (CHROM cancels a pulse that is equal across channels). Ranking the methods needs real video.
- **Implementations are audited against their papers in [gaps.md](gaps.md).** PBV and LGI were rewritten to follow their papers: PBV is windowed, band-passes `Cn` before solving, and uses the measured signature `[0.33, 0.77, 0.53]`. LGI uses the uncentred raw-RGB projector and reads out the green row. LGI's HR model (eq. 23–31) is not implemented.

---

## Housekeeping notes (found during analysis)

- The README says "**six** algorithms" in several places, but `METHODS` now has **seven** (EVM was added in commit `b1923be`). `baseline.yaml` also still lists only six methods.
- `desktop.ini` (a Windows/OneDrive artifact) was committed by accident in `b1923be`. The empty `python` file from the same commit has been removed.
- **Fixed: variable-frame-rate timing.** `io.effective_fps` used to take the *median* frame interval, which reports a phone's internal sensor rate (for example 31.2 fps) rather than the true average (30 fps), so every HR came out about 4% high. `io.read_frames` also read each timestamp before decoding, which shifted every timestamp by one frame. Both are fixed, and `pipeline.extract_traces` now resamples every trace onto a uniform grid. The regression tests are in `tests/test_io.py`.
- The `alpha` argument in `methods/evm.py` has no effect on the output, because `normalize()` rescales the pulse afterwards. It only matters in the full-frame `rppg/evm.py`.
