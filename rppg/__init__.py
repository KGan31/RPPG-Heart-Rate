"""Remote photoplethysmography (rPPG) heart-rate estimation from face video."""

__version__ = "0.1.0"

# Plausible human heart-rate band used throughout the project.
# 0.7 Hz = 42 bpm, 4.0 Hz = 240 bpm. Wide enough for post-exercise subjects.
HR_BAND_HZ = (0.7, 4.0)
