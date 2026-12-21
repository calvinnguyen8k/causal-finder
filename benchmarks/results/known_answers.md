# causalsim's known-answer discovery benchmark on causal-finder

causal-finder 0.2.0, Python 3.13.18. causalsim 0.7.0 numbers are from its recorded results. A regression is any number worse than causalsim's.

## Named graphs (Gaussian, n = 3,000)

| Graph | Method | Learned graph | Exact |
|---|---|---|---|
| chain a->b->c | PC | a -- b, b -- c | yes |
| chain a->b->c | GES | a -- b, b -- c | yes |
| chain a->b->c | HYBRID | a -- b, b -- c | yes |
| fork b<-a->c | PC | a -- b, a -- c | yes |
| fork b<-a->c | GES | a -- b, a -- c | yes |
| fork b<-a->c | HYBRID | a -- b, a -- c | yes |
| collider a->c<-b | PC | a -> c, b -> c | yes |
| collider a->c<-b | GES | a -> c, b -> c | yes |
| collider a->c<-b | HYBRID | a -> c, b -> c | yes |
| diamond | PC | a -- b, a -- c, b -> d, c -> d | yes |
| diamond | GES | a -- b, a -- c, b -> d, c -> d | yes |
| diamond | HYBRID | a -- b, a -- c, b -> d, c -> d | yes |

## 12 random 5-node graphs

| Method | Measure | causalsim 0.7.0 | causal-finder | |
|---|---|---|---|---|
| PC | exact | 10 | 10 | same |
| PC | wrong arrows | 3 | 2 | better |
| PC | unsupported arrows | 0 | 1 | regression |
| PC | missing edges | 1 | 1 | same |
| PC | extra edges | 1 | 1 | same |
| GES | exact | 11 | 11 | same |
| GES | wrong arrows | 0 | 0 | same |
| GES | unsupported arrows | 0 | 0 | same |
| GES | missing edges | 1 | 1 | same |
| GES | extra edges | 1 | 1 | same |
| HYBRID | exact | 11 | 11 | same |
| HYBRID | wrong arrows | 0 | 0 | same |
| HYBRID | unsupported arrows | 0 | 0 | same |
| HYBRID | missing edges | 1 | 1 | same |
| HYBRID | extra edges | 0 | 0 | same |
| LINGAM | exact | 12 | 12 | same |
| LINGAM | wrong arrows | 0 | 0 | same |
| LINGAM | missing edges | 0 | 0 | same |
| LINGAM | extra edges | 0 | 0 | same |
| LINGAM | self loops | 0 | 0 | same |
| NOTEARS | exact | 11 | 11 | same |
| NOTEARS | wrong arrows | 1 | 1 | same |
| NOTEARS | missing edges | 1 | 1 | same |
| NOTEARS | extra edges | 0 | 0 | same |
| NOTEARS | self loops | 0 | 0 | same |

DirectLiNGAM with causal-finder's default adaptive-lasso pruning (causalsim used t-tests): exact 12, wrong arrows 0, missing edges 0, extra edges 0, self loops 0 (of 12).

**Regressions: 1.**

PC's unsupported arrow comes from its collider rule, `"majority"` by default after 0.2.0 (causalsim and causal-finder up to 0.2.0 used "standard"). On the random graph with seed 1011 both rules miss the edge v1 - v3, which leaves v3 - v4 open to orientation. The standard rule points it the wrong way (v4 -> v3, a wrong arrow); the majority rule points it the true way (v3 -> v4), but the true class leaves it undirected, so it counts as unsupported. Wrong arrows fall from 3 to 2. Across a larger grid the majority rule is closer to the truth: see pc_collider_rules.md.
