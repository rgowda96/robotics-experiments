# Real-data check

The quality checker run on public LeRobot datasets (tables only, no videos).

| Dataset | Robot | Episodes | fps | Action dims | Success labels | Keep | Review | Reject | Top flags | Need trim |
|---|---|---|---|---|---|---|---|---|---|---|
| lerobot/svla_so100_pickplace | so100 | 50 | 30 | 6 | no | 49 | 1 | 0 | unusually long (1) | 0 |
| lerobot/svla_so100_stacking | so100 | 56 | 30 | 6 | no | 48 | 3 | 5 | idle (3), aborted recording (3), mostly idle (2) | 0 |
| lerobot/svla_so100_sorting | so100 | 52 | 30 | 6 | no | 49 | 1 | 2 | mostly idle (1), unusually short (1), aborted recording (1) | 0 |
| lerobot/aloha_static_coffee | aloha | 50 | 50 | 14 | no | 50 | 0 | 0 | none | 0 |
| lerobot/pusht | unknown | 206 | 10 | 2 | no | 201 | 5 | 0 | shaky actions (5) | 0 |
| lerobot/aloha_sim_insertion_human | aloha | 50 | 50 | 14 | no | 47 | 3 | 0 | robot not following commands (3) | 0 |
| lerobot/aloha_sim_transfer_cube_human | aloha | 50 | 50 | 14 | no | 50 | 0 | 0 | none | 0 |

**Dataset warnings**

- lerobot/pusht: success labels are never true in this dataset; outcome check skipped

Per-dataset reports: `<name>.html` (open in a browser), scores: `<name>.csv`, numbers: `<name>.json`.
