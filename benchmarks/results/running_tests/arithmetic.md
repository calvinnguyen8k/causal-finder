# Are the daily limits right?

causal-finder 0.5.0. Produced by `python benchmarks/running_tests/run.py arithmetic`. Design and pass marks: docs/design.md, Section 10.14, fixed before this run.

## Pass mark

| # | question | result |  | where |
|---|---|---|---|---|
| 7 | Is the arithmetic right? | 9 of 10 published limits equal to every printed digit (mark: all) | **miss** | even (Pocock type), look 4 of 4: 2.350030 published, 2.350036 here |

## Against published limits

Equally spaced looks, one-sided 2.5%, as z-values. Sources: [gsDesign technical manual](https://keaven.github.io/gsd-tech-manual/spendfn.html), [PMC4024106](https://pmc.ncbi.nlm.nih.gov/articles/PMC4024106/table/T2). The last column is the same limit from a slow calculation on a fine grid that shares no code with the library.

| source | type | look | published | here | slowly |
|---|---|---|---|---|---|
| gsDesign technical manual, Section 8.5.4 | careful (O'Brien-Fleming type) | 1 of 4 | 4.333 | 4.333 | 4.333 |
| gsDesign technical manual, Section 8.5.4 | careful (O'Brien-Fleming type) | 2 of 4 | 2.963 | 2.963 | 2.963 |
| gsDesign technical manual, Section 8.5.4 | careful (O'Brien-Fleming type) | 3 of 4 | 2.359 | 2.359 | 2.359 |
| gsDesign technical manual, Section 8.5.4 | careful (O'Brien-Fleming type) | 4 of 4 | 2.014 | 2.014 | 2.014 |
| gsDesign technical manual, Section 8.1 | even (Pocock type) | 1 of 4 | 2.368328 | 2.368328 | 2.368328 |
| gsDesign technical manual, Section 8.1 | even (Pocock type) | 2 of 4 | 2.367524 | 2.367524 | 2.367524 |
| gsDesign technical manual, Section 8.1 | even (Pocock type) | 3 of 4 | 2.358168 | 2.358168 | 2.358168 |
| gsDesign technical manual, Section 8.1 | even (Pocock type) | 4 of 4 | 2.350030 | 2.350036 | 2.350036 |
| PMC4024106, Table 2 | careful (O'Brien-Fleming type) | 5 of 5 | 2.03 | 2.03 | 2.03 |
| PMC4024106, Table 2 | even (Pocock type) | 5 of 5 | 2.39 | 2.39 | 2.39 |

The library and the slow calculation differ by at most 7e-06 over 4 and 28 looks.

No Python library is compared: `gsdesign` calls itself experimental and was not tried.
