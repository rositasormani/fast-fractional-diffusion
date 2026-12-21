## Speed-ups

| example | Strang vs CG (n = 2048) | Tau vs CG (n = 2048) | Tau vs dense (n = 128) |
| --- | --- | --- | --- |
| Example1 | 35.3 | 131.2 | 102.9 |
| Example2 | 28.8 | 157.4 | 96.9 |
| Example3 | 21.1 | 113.7 | 123.9 |

## Total time (s)

| example | n | CG | CG + Strang | CG + Tau | GMRES + Strang Split | GMRES + Tau Split | Dense (Cholesky) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Example1 | 128 | 1.40 | 0.23 | 0.14 | – | – | 14 |
| Example1 | 512 | 102 | 6.73 | 2.68 | – | – | – |
| Example1 | 2048 | 11,285 | 320 | 86 | – | – | – |
| Example2 | 128 | 1.71 | 0.28 | 0.14 | 0.70 | 0.28 | 13 |
| Example2 | 512 | 128 | 9.33 | 2.51 | 21 | 4.90 | – |
| Example2 | 2048 | 12,592 | 437 | 80 | 981 | 155 | – |
| Example3 | 128 | 1.10 | 0.22 | 0.11 | 0.45 | 0.19 | 14 |
| Example3 | 512 | 70 | 6.66 | 1.81 | 12 | 3.54 | – |
| Example3 | 2048 | 7,239 | 343 | 64 | 612 | 123 | – |
