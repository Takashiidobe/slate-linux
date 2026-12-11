# Kernel harness runs

Outputs are in `test/<binary>-<run>.<native|translated>.<stdout|stderr>`; compared after replacing addresses and `N of N tests passed` counts.

| run | native exit | translated exit | stdout | stderr | result |
| --- | ---: | ---: | --- | --- | --- |
| `main -s 1` | 0 | 0 | same | same | ok |
| `idr-test` | 0 | 0 | same | same | ok |
| `multiorder` | 0 | 0 | same | same | ok |
| `xarray` | 0 | 0 | same | same | ok |
| `maple` | 0 | 0 | same | same | ok |
