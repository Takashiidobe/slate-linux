# Kernel harness runs

Outputs are in `test/<binary>-<run>.<native|translated>.<stdout|stderr>`; compared after replacing addresses and `N of N tests passed` counts.

| run | native exit | translated exit | stdout | stderr | result |
| --- | ---: | ---: | --- | --- | --- |
| `main -v` | 0 | 0 | same | same | ok |
| `main -v -m` | 0 | 0 | same | same | ok |
