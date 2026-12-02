# Subject 01 – Recording Conditions

| # | Scenario | What to do | What it tests | Priority |
|---|---|---|---|---|
| 1 | `subject01_rest` | Sit still, breathe normally, look at the camera | Baseline; every method should work here | Must |
| 2 | `subject01_exercise` | 30 squats or 2 flights of stairs, then start recording **immediately**, 90 s | Raised heart rate that falls during the clip; separates methods that track the pulse from ones that just output a typical resting value | Must |
| 3 | `subject01_talking` | Read a paragraph aloud | Mouth and cheek motion | High |
| 4 | `subject01_motion` | Slowly turn your head left/right and nod, about every 3 s | Head motion; LGI and PBV were designed for this | High |
| 5 | `subject01_dim` | Same as rest, room lights low but face still visible | Low signal, more sensor noise | Medium |
| 6 | `subject01_sidelit` | Same as rest, one strong lamp or window from the side | Uneven lighting | Medium |