# Glossary

| Term | Meaning |
|---|---|
| **A/B test** | customers are put at random into a control group and one or more variants, which are then compared |
| **Adjustment set** | the columns that have to be held equal for a fair comparison |
| **AIPW** | the default estimator for past data. It combines a model of the outcome with a model of who got the action, and needs only one of the two to be right in large samples |
| **ATE, ATT, ATC, ATO** | average effect on everyone; on those who got the action; on those who did not; on those who could have gone either way |
| **Backdoor path** | a detour in the graph from the action to the outcome that creates a false connection |
| **Bounds** | a range that is certain to hold the answer under the assumptions, however much data you have. Not the same as an interval |
| **CACE** | the effect of being contacted, among customers who were contacted only because the plan said so |
| **Calibration** | whether predicted effects are the right size, not only in the right order |
| **CATE** | the effect for customers with given traits |
| **Censoring** | the customer was not observed long enough to know when, or whether, they left |
| **Churn** | a customer leaving |
| **Collider** | something caused by two others. Adjusting for it creates a false connection between them |
| **Confounder** | something that affects both the action and the outcome |
| **Contamination** | holdout customers who were contacted anyway |
| **Counterfactual** | what would have happened to the same customer under another action |
| **Covariate** | something known about the customer before the action |
| **Coverage** | how often an interval contains the truth. A 95% interval should do so in 95% of repeated studies |
| **CPDAG** | a graph in which some lines have no arrow, because the data cannot tell the direction |
| **Cross-fitting** | each customer is predicted by models that were trained without them |
| **CUPED** | using behaviour from before the test to get narrower intervals |
| **DAG** | a causal graph: arrows, and no loops |
| **Double machine learning (DML)** | estimating an effect with machine-learning models while protecting it from their errors |
| **Estimand, query** | the exact quantity you want to know |
| **Guardrail** | a metric that a variant must not harm by more than a stated margin |
| **Holdout** | customers picked for a campaign, but left out on purpose, at random |
| **Identification** | whether an effect can be worked out from the data at all, given the graph |
| **Instrument** | something that changes the action but affects the outcome in no other way, such as random assignment |
| **ITE** | the effect for one single customer |
| **ITT** | the effect of being *assigned* to the campaign, whether or not the customer was reached |
| **Next best action (NBA), next best offer (NBO)** | for each customer, the action or offer that does the most good, or none |
| **Nuisance model** | a helper model, such as the one predicting who gets an offer. Needed for the answer, but not itself the answer |
| **Overlap, positivity** | similar customers exist with and without the action |
| **PNS, PN, PS** | the chance that the action makes the difference for a customer; that it was needed for what happened; that it would have been enough |
| **Policy** | a rule that says who gets what |
| **Propensity** | the chance that a customer gets the action, given their traits |
| **Qini, AUUC** | scores of how well an uplift model ranks customers |
| **Randomisation** | chance decides who gets the action, so that the groups are alike in everything else |
| **Refutation test** | changing the data in a way that should remove, or not change, the effect, and checking that it does |
| **Rollout effect** | the campaign compared with contacting nobody |
| **Robustness value** | how strong a hidden confounder would have to be to explain the result away |
| **SCM** | structural causal model: a graph plus the equation behind each variable |
| **SHD** | the number of edges in which two graphs differ |
| **Spillover, interference** | one customer's action changes another customer's outcome |
| **Treatment** | the action whose effect you want to know |
| **Uplift** | how much an action changes a customer's outcome |
