# Real-data check

The quality checker run on public LeRobot datasets (tables only, no videos).

| Dataset | Robot | Episodes | fps | Action dims | Success labels | Keep | Review | Reject | Top flags | Need trim |
|---|---|---|---|---|---|---|---|---|---|---|
| lerobot/svla_so100_pickplace | so100 | 50 | 30 | 6 | no | 49 | 1 | 0 | unusually long (1) | 0 |
| lerobot/svla_so100_stacking | so100 | 56 | 30 | 6 | no | 48 | 8 | 0 | idle (5), unusually short (4) | 0 |
| lerobot/svla_so100_sorting | so100 | 52 | 30 | 6 | no | 49 | 3 | 0 | idle (2), unusually short (2) | 0 |
| lerobot/aloha_static_coffee | aloha | 50 | 50 | 14 | no | 50 | 0 | 0 | none | 0 |
| lerobot/pusht | unknown | 206 | 10 | 2 | yes | 0 | 0 | 206 | task failed (206), shaky actions (5) | 0 |
| lerobot/aloha_sim_insertion_human | aloha | 50 | 50 | 14 | no | 50 | 0 | 0 | none | 0 |
| lerobot/aloha_sim_transfer_cube_human | aloha | 50 | 50 | 14 | no | 50 | 0 | 0 | none | 0 |

Per-dataset reports: `<name>.html` (open in a browser), scores: `<name>.csv`, numbers: `<name>.json`.
