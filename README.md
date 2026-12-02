# rPPG: Heart Rate from Face Video

Remote photoplethysmography — recovering a pulse signal from the sub-perceptual
colour changes that blood flow produces in facial skin, using an ordinary camera
and no contact with the subject.

This repository implements six rPPG algorithms from their original papers behind
a common interface, together with a configurable image-processing front end, so
that the algorithms and the preprocessing can be compared independently.

## Why this is an image-processing project

The heart-rate estimate at the end is a one-dimensional signal-processing step,
but almost everything that determines whether it is *correct* happens in the
image domain, before a single temporal sample exists:

| Stage | Module | What it does |
|---|---|---|
| Face detection & landmarks | `rppg/face.py` | MediaPipe landmarks (468/478), Haar fallback |
| ROI definition | `rppg/roi.py` | Landmark polygons vs. rectangles; grid subdivision |
| Skin segmentation | `rppg/skin.py` | YCrCb / HSV thresholding, morphological cleanup |
| Pixel quality masking | `rppg/skin.py` | Rejects clipped and under-exposed pixels |
| Illumination handling | `rppg/preprocess.py` | Gray-world, homomorphic normalization, CLAHE |
| Motion measurement | `rppg/preprocess.py` | Lucas–Kanade optical flow magnitude |
| Spatial pooling | `rppg/extract.py` | Masked mean/median → RGB trace |

Only then does the temporal half run: detrending, bandpass filtering to the
plausible heart-rate band, the chrominance projections, and spectral peak-picking.

## Install

```bash
pip install -r requirements.txt
bash scripts/fetch_models.sh      # MediaPipe face-landmarker weights (3.7MB)
```

MediaPipe provides the face landmarks that polygonal ROIs need. Without it the
pipeline falls back to a Haar cascade with rectangular ROIs, and records which
backend produced each result.

Two MediaPipe generations are supported, because they are incompatible and both
are in use:

- **MediaPipe < 1.0** — the legacy `mp.solutions.face_mesh` API used by nearly
  every rPPG tutorial. Needs no model download.
- **MediaPipe >= 1.0** — the Tasks API. `mp.solutions` was **removed**, so
  tutorial code raises `AttributeError`. Weights are not bundled with the wheel;
  run `scripts/fetch_models.sh`.

> **OpenCV note.** `opencv-python-headless` ships without `CascadeClassifier`
> and without GUI functions, so the Haar fallback and the live demo are both
> unavailable on it. Install `opencv-python` (or `opencv-contrib-python`, which
> MediaPipe pulls in anyway).

## Dataset

Videos: <https://drive.google.com/drive/folders/1EAV6i1Vo2Ly78KANXLMJ2OlAr5GIWqax>

Download them and run all six methods on every video (run the install steps first):

```bash
python scripts/fetch_and_run.py
python scripts/fetch_and_run.py --config configs/ablation.yaml   # preprocessing ablation
python scripts/fetch_and_run.py --config configs/roi_study.yaml  # region study
```

Videos go to `data/drive/` and results to `results/drive/`. Add `--skip-download`
to reuse downloaded files. The Drive folder must be shared as "Anyone with the
link". A full run on 1080p video takes hours.

## Use

```bash
# One video, two methods
python scripts/run_pipeline.py data/subject01_rest.mp4 --methods CHROM POS

# Against a contact reference
python scripts/run_pipeline.py data/subject01_rest.mp4 \
    --ground-truth data/subject01_rest_gt.csv

# Full sweep: every method x every configuration in the ablation grid
python scripts/run_benchmark.py --config configs/ablation.yaml --out results/ablation.csv
python scripts/make_figures.py results/ablation.csv --out figures/
```

No video? Generate one with a known heart rate:

```bash
python scripts/make_synthetic_video.py /tmp/synthetic.mp4 --hr 72 --duration 30
python scripts/run_pipeline.py /tmp/synthetic.mp4 --methods CHROM POS
```

## Methods


| Method | Paper | Idea |
|---|---|---|
| `GREEN` | Verkruysse et al. 2008 | Green channel alone; the baseline |
| `ICA` | Poh et al. 2010 | JADE on z-scored RGB per 30 s window (1 s step), second component; `poh_heart_rate` adds the 12 bpm rule |
| `CHROM` | de Haan & Jeanne 2013 | Two chrominance projections, alpha-tuned |
| `POS` | Wang et al. 2017 | Projection onto the plane orthogonal to skin tone |
| `LGI` | Pilz et al. 2018 | Projects out the mean skin-colour direction (brightness, shading, motion); feature transform only |
| `PBV` | de Haan & van Leest 2014 | Windowed weights `W ∝ Pbv·Q⁻¹` on band-passed channels, signature `[0.33, 0.77, 0.53]` |
| `EVM` | Wu et al. 2012 | Eulerian YIQ chrominance temporal bandpass & magnification |

## Testing

```bash
python -m pytest tests/ -q
```

The suite covers the algorithms on synthetic traces with known heart rates, the
image-processing stages, the metrics, and an end-to-end test that renders a
video, decodes it, and checks the recovered rate.

### One result worth knowing before you read the tests

**The synthetic pulse direction matters.** Every test injects the pulse along
the realistic green-dominant direction, because haemoglobin absorbs green far
more strongly than red or blue. CHROM, for example, subtracts two chrominance
projections, so a pulse that moves R, G and B equally appears in both and
*cancels* (`test_chrom_needs_channels_to_differ`).

An earlier version of PBV used a near-flat signature, `[0.51, 0.60, 0.61]`, that
is not in the paper. That made it look as if CHROM and PBV needed mutually
exclusive test directions. With the paper's measured, green-dominant signature
`[0.33, 0.77, 0.53]`, every method passes on the same direction. See
[gaps.md](gaps.md) for the paper-by-paper audit.

Synthetic data still only verifies correctness. It cannot rank methods, because
the ranking would be decided by the generator's noise and colour model.
Ranking requires real video.

## Layout

```
rppg/           library: io, face, roi, skin, preprocess, extract, filters, hr, metrics
rppg/methods/   the six algorithms, one file each
scripts/        run_pipeline, run_benchmark, make_figures, make_synthetic_video
configs/        YAML experiment definitions (baseline, ablation, roi_study)
tests/          unit + end-to-end tests
data/           gitignored; see data/README.md for the recording protocol
docs/           proposal, report, slides
```
