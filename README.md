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
| Face detection & landmarks | `rppg/face.py` | MediaPipe FaceMesh (468 points), Haar fallback |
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
```

MediaPipe is strongly recommended — it provides the 468-point landmarks that
polygonal ROIs need. Without it the pipeline falls back to a Haar cascade and
rectangular ROIs, and reports which backend produced each result.

> **OpenCV note.** `opencv-python-headless` 5.x ships without `CascadeClassifier`
> and without GUI functions, so the Haar fallback and the live demo are both
> unavailable on that build. Install MediaPipe, or use `opencv-python`.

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
| `ICA` | Poh et al. 2010 | Blind source separation of RGB |
| `CHROM` | de Haan & Jeanne 2013 | Two chrominance projections, alpha-tuned |
| `POS` | Wang et al. 2017 | Projection onto the plane orthogonal to skin tone |
| `LGI` | Pilz et al. 2018 | Removes the dominant (motion/illumination) direction |
| `PBV` | de Haan & van Leest 2014 | Constrains the solution to the blood-volume signature |

## Testing

```bash
python -m pytest tests/ -q
```

The suite covers the algorithms on synthetic traces with known heart rates, the
image-processing stages, the metrics, and an end-to-end test that renders a
video, decodes it, and checks the recovered rate.

### One result worth knowing before you read the tests

**No single synthetic pulse direction can validate every method**, and this is a
property of the algorithms rather than of the generator:

- **CHROM** subtracts two chrominance projections. A pulse that moves R, G and B
  by similar amounts appears in both projections and *cancels*. It needs the
  channels to respond differently — as they do in reality, where haemoglobin
  absorbs green far more strongly than red or blue.
- **PBV** is defined by the blood-volume signature `[0.51, 0.60, 0.61]` and only
  detects pulses aligned with it. That signature is close to flat across
  channels — precisely the case CHROM cannot see.

So the tests inject along the realistic green-dominant direction by default and
switch to the signature for PBV. The methodological consequence is stated in the
report: **synthetic data can verify correctness but cannot rank methods**, since
the ranking would be decided by the generator's colour direction. Ranking
requires real video.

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
