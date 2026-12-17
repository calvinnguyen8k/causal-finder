# Policy learning in the NBA world

20 training seeds, 20,000 training and 20,000 evaluation rows each, outcome `margin`. Budget 6.0 per unit (offer costs 15, 25, 5); share: personal loans to at most 10%. Regret is the true optimum minus the learned policy's true value (both from exact conditional means on 300,000 fresh units); 'coverage' is how often the doubly robust 90% interval on the evaluation rows covered the true value. Runtime 484 s.

| hidden confounding | method | constraints | optimum | mean regret [95% CI] | 5-95% range of regret | true cost per unit | coverage (90%) | fit s |
|---|---|---|---|---|---|---|---|---|
| 0 | DRPolicyLearner (DR, boosted final) | free | 18.68 | 0.91 [0.83, 1.00] | [0.62, 1.18] | 21.94 | 0.90 | 3.0 |
| 0 | DRPolicyLearner (DR, boosted final) | budget | 9.75 | 1.17 [1.08, 1.27] | [0.91, 1.39] | 5.91 | 0.90 | 3.0 |
| 0 | DRPolicyLearner (DR, boosted final) | budget+share | 9.74 | 1.16 [1.04, 1.28] | [0.80, 1.59] | 5.88 | 0.90 | 3.0 |
| 0 | DRPolicyLearner (DR, linear final) | free | 18.68 | 1.34 [1.26, 1.42] | [1.00, 1.54] | 21.86 | 0.95 | 4.5 |
| 0 | DRPolicyLearner (DR, linear final) | budget | 9.75 | 0.55 [0.50, 0.59] | [0.40, 0.72] | 5.97 | 0.90 | 4.5 |
| 0 | DRPolicyLearner (DR, linear final) | budget+share | 9.74 | 0.52 [0.48, 0.56] | [0.39, 0.67] | 5.98 | 0.90 | 4.5 |
| 0 | DRPolicyLearner (T-learner) | free | 18.68 | 0.79 [0.72, 0.86] | [0.56, 1.01] | 21.80 | 0.85 | 2.6 |
| 0 | DRPolicyLearner (T-learner) | budget | 9.75 | 0.86 [0.78, 0.93] | [0.63, 1.11] | 5.97 | 0.90 | 2.6 |
| 0 | DRPolicyLearner (T-learner) | budget+share | 9.74 | 0.83 [0.76, 0.91] | [0.62, 1.02] | 5.95 | 0.85 | 2.6 |
| 0 | DRPolicyLearner (X-learner) | free | 18.68 | 0.60 [0.54, 0.67] | [0.43, 0.86] | 21.96 | 0.85 | 7.4 |
| 0 | DRPolicyLearner (X-learner) | budget | 9.75 | 0.57 [0.51, 0.63] | [0.37, 0.78] | 5.98 | 0.85 | 7.4 |
| 0 | DRPolicyLearner (X-learner) | budget+share | 9.74 | 0.55 [0.49, 0.60] | [0.36, 0.72] | 5.99 | 0.80 | 7.4 |
| 0 | PolicyTree (depth 2) | free | 18.68 | 1.22 [1.04, 1.41] | [0.76, 1.95] | 21.76 | 1.00 | 1.0 |
| 0 | PolicyTree (depth 2) | budget | 9.75 | 2.39 [1.91, 2.88] | [1.13, 3.74] | 4.87 | 1.00 | 1.0 |
| 1 | DRPolicyLearner (DR, boosted final) | free | 26.64 | 0.85 [0.77, 0.93] | [0.60, 1.16] | 24.31 | 0.00 | 3.6 |
| 1 | DRPolicyLearner (DR, boosted final) | budget | 11.53 | 1.89 [1.58, 2.21] | [1.19, 3.05] | 5.76 | 0.05 | 3.6 |
| 1 | DRPolicyLearner (DR, boosted final) | budget+share | 11.47 | 1.48 [1.33, 1.63] | [1.07, 2.02] | 5.84 | 0.05 | 3.6 |
