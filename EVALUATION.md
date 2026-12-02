# Human Evaluation

## Side-by-Side Preference (A / B / C)

Each of the 23 columns is one rater. A dash marks a missing vote.

| Grid Video                            | R1 | R2 | R3 | R4 | R5 | R6 | R7 | R8 | R9 | R10 | R11 | R12 | R13 | R14 | R15 | R16 | R17 | R18 | R19 | R20 | R21 | R22 | R23 |
|---------------------------------------|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `outputs/bellingham_grid.mp4`         | C | C | C | C | C | C | C | C | C | C | C | A | A | A | A | C | - | C | C | C | A | A | C |
| `outputs/bellingham_vazquez_grid.mp4` | A | A | A | A | A | A | A | A | A | B | A | A | A | A | B | A | B | A | C | B | A | B | B |
| `outputs/lewandowski_grid.mp4`        | B | A | - | A | B | A | C | C | C | B | C | A | A | B | B | A | C | C | - | A | C | C | C |
| `outputs/ronaldo_grid.mp4`            | C | B | B | C | C | C | B | C | C | B | B | C | C | B | C | C | B | C | C | B | C | C | C |
| `outputs/salah_grid.mp4`              | - | - | - | - | - | A | A | A | B | A | A | C | B | A | A | A | B | B | A | B | B | C | A |

- Possible votes: 5 grids x 23 raters = 115
- Valid votes: 115 - 8 missing = 107
- Valid votes without salah: 92 - 3 missing = 89


| Grid Video                            | pkh         | sapiens2     | sam3d         |
|---------------------------------------|-------------|--------------|---------------|
| `outputs/bellingham_grid.mp4`         | B 0         | A 6          | C 16          |
| `outputs/bellingham_vazquez_grid.mp4` | C 1         | B 6          | A 16          |
| `outputs/lewandowski_grid.mp4`        | C 9         | B 5          | A 7           |
| `outputs/ronaldo_grid.mp4`            | A 0         | B 8          | C 15          |
| `outputs/salah_grid.mp4`              | B 6         | A 10         | C 2           |
| SUM                                   | 16 (14.9%)  | 35 (32.7%)   | 56 (52.4%)    |
| SUM without salah                     | 10 (11.2%)  | 25 (28.1%)   | 54 (60.7%)    |