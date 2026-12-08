# Checker verdicts confirmed against the camera

All 158 episodes of the three real SO-100 datasets were reviewed one by one on
contact sheets (5 frames per episode, start to end, from the top camera), made
by `verify_with_video.py`, on 8 Dec 2026.

| Dataset | Episodes | Checker: keep / review / reject | What the camera shows |
|---|---|---|---|
| svla_so100_stacking | 56 | 48 / 3 / 5 | All 48 kept end with the blocks stacked. All 5 rejected are broken: 3 clips under 1 s with the arm parked (eps 20, 37, 38); arm parked for 14 s (ep 39); arm never moves while a person's hand moves a block (ep 55). The 3 reviewed (eps 3, 35, 54) are normal successful demos. |
| svla_so100_sorting | 52 | 49 / 1 / 2 | All 49 kept end with red in the left bin and blue in the right. Both rejected are broken: arm parked for 11 s (ep 8), 1.7 s clip with the arm parked (ep 23). The reviewed one (ep 43) is a normal successful demo. |
| svla_so100_pickplace | 50 | 49 / 1 / 0 | All 50 end with the cube in the box. The reviewed one (ep 31, unusually long) is a slower but successful demo. |

**Result:** 7 of 7 rejections confirmed as broken recordings; no broken episode
was kept; all 5 "review" flags were normal demos (harmless, but noise).

Video motion (average change between frames, independent of the joint data)
agrees: rejected episodes 0.00 to 0.54 except ep 55 (1.95, from the person's
hand), kept episodes 1.63 or more.

Caveats: 5 frames per episode can miss brief problems inside an episode; the
review is by eye at thumbnail size.
