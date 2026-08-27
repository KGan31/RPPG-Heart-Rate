# Project Proposal — Remote Photoplethysmography: Heart Rate from Face Video

**Course:** Digital Image Processing
**Group members:** _(name, roll number)_ · _(name, roll number)_
**Repository:** _(GitHub URL)_

---

## 1. Problem

Photoplethysmography measures the pulse from the small changes in light
absorption that occur as blood volume varies in tissue. A contact pulse
oximeter does this with an LED and a photodiode pressed against a fingertip.
*Remote* photoplethysmography (rPPG) attempts the same measurement from an
ordinary video camera, with no contact, by detecting the corresponding colour
changes in facial skin.

The difficulty is one of scale. The pulse modulates skin colour by well under
one percent — far below the level at which it is visible, and comparable to the
sensor noise of a consumer camera. Any of illumination drift, subject motion, or
video compression can perturb the image more than the signal does. Recovering a
reliable heart rate therefore depends less on the final frequency estimate than
on the image processing that precedes it: isolating skin pixels, tracking them
as the face moves, discarding pixels the sensor has rendered unusable, and
pooling the remainder so that independent noise averages away while the pulse,
common to every skin pixel, survives.

## 2. Background

Verkruysse et al. (2008) first showed that the green channel of a consumer
camera contains a usable pulse signal, green being where haemoglobin absorption
is strongest. Poh et al. (2010) improved robustness by treating the three colour
channels as linear mixtures and separating them with independent component
analysis.

The methods that followed are built on explicit optical models of skin. **CHROM**
(de Haan & Jeanne, 2013) observes that specular reflection is white and therefore
affects all channels together; it constructs two chrominance signals designed to
be orthogonal to that white direction and combines them so the shared distortion
cancels. **PBV** (de Haan & van Leest, 2014) instead constrains the solution to
the empirically measured blood-volume direction in RGB space. **POS** (Wang et
al., 2017) projects onto the plane orthogonal to the skin-tone direction, and is
generally the strongest of the hand-designed methods. **LGI** (Pilz et al., 2018)
seeks a representation invariant to the local transformations motion induces.

The field remains active, with recent work concentrating on motion robustness,
on deep-learning approaches, and on fairness across skin tones — where the
physics is genuinely less favourable, since higher melanin concentration absorbs
more of the light the measurement depends on.

## 3. What we plan to do

The project is primarily a **controlled comparison of existing algorithms**, with
a faithful **replication** of CHROM and POS at its centre, and an original
experimental component.

### 3.1 Replication

CHROM and POS are implemented directly from their papers, including the windowed
overlap-add construction both use. Correctness is established against synthetic
signals with known heart rates, and cross-checked against published reference
implementations.

### 3.2 Comparison

Six algorithms — GREEN, ICA, CHROM, POS, LGI, PBV — are implemented behind one
interface and evaluated on identical inputs. Published rPPG comparisons routinely
confound the algorithm with its preprocessing; because every method here consumes
the same traces from the same configurable front end, the two can be separated.

### 3.3 Image-processing pipeline

This is the substance of the project, and is where the majority of the
implementation effort goes:

- **Face detection and landmark tracking** — MediaPipe FaceMesh, 468 points
  (478 with iris refinement),
  with temporal smoothing of the region. Detector jitter of a few pixels moves
  the sampled region onto different skin each frame, which appears in the trace
  as broadband noise inside the heart-rate band.
- **ROI definition** — landmark-defined polygons that deform with the face,
  compared against fixed rectangles, compared against a grid of sub-regions.
- **Skin segmentation** — YCrCb and HSV thresholding with morphological opening
  and closing, compared against no segmentation at all.
- **Pixel quality masking** — rejecting clipped and under-exposed pixels, which
  cannot vary with blood volume and therefore only dilute the spatial mean.
- **Illumination handling** — gray-world correction and homomorphic
  normalization, each independently ablatable.
- **Motion measurement** — Lucas–Kanade optical flow, used to quantify how much
  the subject actually moved so that error can be plotted against it.

### 3.4 Original component

Two experiments that share the same infrastructure:

1. **Where on the face is the pulse strongest?** Extracting a separate trace per
   cell of a grid over the face yields a per-region signal-to-noise map. This
   tests the standard assumption that the forehead is the best region, and
   asks whether a quality-weighted combination of sub-regions outperforms a
   single spatial mean.
2. **What does each preprocessing stage actually buy?** A full ablation over
   segmentation, morphology, quality masking and illumination correction, run
   across all methods, to determine whether the stages help uniformly or whether
   some algorithms depend on them far more than others.

## 4. Data and validation

**Self-collected.** Two subjects, six conditions each (rest, dim light,
side-lit, talking, head motion, post-exercise), 60 s per condition, with
auto-exposure and auto-white-balance locked — auto-white-balance corrects colour
at a magnitude comparable to the signal itself and will otherwise destroy it.
Ground truth from a contact pulse oximeter, aligned by cross-correlation.

The post-exercise condition is included deliberately: at rest every method
returns something near 70 bpm, and a broken method can score well by accident.

**Public.** UBFC-rPPG for a comparable published benchmark number, and PURE if
time permits for its structured head-motion tasks.

## 5. Evaluation

Standard rPPG metrics over 10-second windows at 1-second stride: MAE, RMSE and
MAPE in bpm; Pearson correlation; accuracy within 2.5 bpm; pulse SNR as defined
by de Haan & Jeanne; and Bland–Altman agreement, which separates constant bias
from spread in a way correlation alone conceals. Runtime is reported per method.

## 6. A methodological result we have already established

Building the test suite produced a finding that shapes the evaluation design.

We initially validated all six methods against a synthetic trace with a pulse
injected along the blood-volume signature. CHROM failed badly, which looked like
an implementation error. It was not. CHROM subtracts two chrominance projections,
and the blood-volume signature is nearly flat across R, G and B — so the pulse
appeared almost identically in both projections and cancelled in the subtraction.
Injecting instead along the realistic green-dominant direction, CHROM recovers
the rate correctly, while PBV — which is *defined* by the signature — then fails.

The two constraints are mutually exclusive, and the consequence is methodological:
**synthetic data can verify that an implementation is correct, but cannot be used
to rank methods**, because the ranking would be determined by whichever colour
direction the generator happened to use. Ranking requires real video. Both
behaviours are recorded as explicit characterization tests in the repository so
they are not later rediscovered as bugs.

## 7. Deliverables and timeline

| Week | Milestone |
|---|---|
| 1 | Proposal, repository, literature review |
| 2 | Video I/O, face detection, landmark ROIs, first traces |
| 3 | Filtering, spectral estimation, GREEN end-to-end |
| 4 | CHROM and POS implemented and validated |
| 5 | Dataset recorded, ground truth synchronized |
| 6 | Segmentation, illumination handling, ablation runner |
| 7 | Remaining methods, full benchmark sweep, metrics |
| 8 | Original experiments: ROI map and preprocessing ablation |
| 9 | Report and figures |
| 10 | Presentation and live webcam demonstration |

Deliverables: the public repository, the final report, and the group
presentation, including a real-time webcam demonstration.

## 8. References

1. Verkruysse, Svaasand & Nelson (2008). Remote plethysmographic imaging using ambient light. *Optics Express* 16(26).
2. Poh, McDuff & Picard (2010). Non-contact, automated cardiac pulse measurements using video imaging and blind source separation. *Optics Express* 18(10).
3. de Haan & Jeanne (2013). Robust pulse rate from chrominance-based rPPG. *IEEE TBME* 60(10).
4. de Haan & van Leest (2014). Improved motion robustness of remote-PPG by using the blood volume pulse signature. *Physiological Measurement* 35(9).
5. Wang, den Brinker, Stuijk & de Haan (2017). Algorithmic principles of remote PPG. *IEEE TBME* 64(7).
6. Pilz, Zaunseder, Krajewski & Blazek (2018). Local group invariance for heart rate estimation from face videos. *CVPR Workshops*.
7. Tarvainen, Ranta-aho & Karjalainen (2002). An advanced detrending method with application to HRV analysis. *IEEE TBME* 49(2).
8. Chai & Ngan (1999). Face segmentation using skin-color map in videophone applications. *IEEE TCSVT* 9(4).
