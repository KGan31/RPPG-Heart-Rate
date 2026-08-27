# Data

Videos and ground-truth recordings are **not committed** — they are large, and
they are recordings of people. Only this file and the collection protocol live
in the repository.

## Layout

```
data/
  subject01_rest.mp4          # video
  subject01_rest_gt.csv       # ground truth, discovered automatically by stem
  subject01_talking.mp4
  subject01_talking_gt.csv
  ...
```

`scripts/run_benchmark.py` pairs each video with `<stem>_gt.csv` automatically.

## Ground-truth format

Two columns, one header row:

```csv
time_seconds,hr_bpm
0.0,72.1
1.0,72.4
```

Timestamps are relative to the **start of the video**. The benchmark interpolates
this series onto its analysis-window centres, so the sampling rate does not need
to match the video's.

## Recording protocol

Per subject, 60 s per condition, both partners recording:

1. `rest` — stationary, ambient indoor light
2. `dim` — stationary, low light
3. `sidelit` — stationary, strong directional light from one side
4. `talking` — speaking normally
5. `motion` — natural head rotation and translation
6. `exercise` — immediately after exertion, elevated heart rate

Condition 6 matters more than it looks: at rest every method lands near 70 bpm,
and a broken method can score well by accident. An elevated rate separates
methods that track the pulse from methods that track the band's centre.

## Camera settings — the part that actually decides whether this works

**Lock auto-exposure and auto-white-balance before recording.** The pulse changes
skin colour by well under one percent; auto-white-balance continuously corrects
colour at a comparable magnitude, which destroys the chrominance signal that
CHROM, POS and PBV depend on. This is the single most common cause of a pipeline
that is correct but produces nothing.

Also worth controlling:

- **Compression.** H.264 at a low bitrate quantizes away the signal. Record at
  the highest bitrate available, and note the codec — `rppg.io.probe()` reports it.
- **Frame rate.** Phone cameras are often variable-rate. The pipeline recovers
  true timing from decoder timestamps rather than trusting the container, but
  a genuinely uniform capture is still better.
- **Lighting.** Mains-powered LED and fluorescent lamps flicker at 100/120 Hz,
  which aliases into the heart-rate band at typical frame rates. Daylight or
  DC-powered lighting avoids this.

## Public datasets

- **UBFC-rPPG** — small, free on request, the most-cited benchmark.
- **PURE** — six structured head-motion tasks; good for the motion analysis.
- **COHFACE** — heavily compressed, useful for showing the compression effect.
