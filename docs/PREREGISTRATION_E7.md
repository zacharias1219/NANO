# E7 pre-registration: does the absolute first-layer gradient norm predict trainability on new data?

Status: **FROZEN**, committed and pushed before any study run. Later changes go in
`docs/DEVIATIONS.md`. E7 is an extension beyond the PRD (D-09).

Disclosure: before freezing, the code was smoke-tested on a reduced grid (depths 3 and 12, width 32,
60 steps, seed 10) and its output was seen. Seed 10 had been a planned study seed, so the study seeds
were moved to 20 and 21. The design, threshold and decision rule were written before that test and
were not changed after it.

## Why this study exists

In E2 the registered predictor `|r|` (a first/last gradient-norm ratio) did poorly, and an
exploratory one, X1, separated training from failing runs with AUC 0.96. X1 was chosen after
looking at a pilot and scored on one dataset and one width. That makes it a hypothesis. E7 tests it
on conditions that share nothing with E2 except the training recipe.

## Design

| Element | E2 (where X1 was found) | E7 (this test) |
|---|---|---|
| Data | MNIST, 5,000 images | **Fashion-MNIST**, 5,000 images |
| Width | 128 | **32 and 96** |
| Hidden layers | 2, 4, 8, 16, 32, 64 | **3, 6, 12, 24, 48** |
| Seeds | 0 to 4 | **20, 21** |
| Activations, inits | sigmoid, tanh, ReLU; small, Xavier, He | same |
| Recipe | SGD momentum 0.9, batch 128, 1,500 steps, LR in {0.003, 0.01, 0.03} | same |

90 cells x 2 seeds x 3 learning rates = 540 runs. Two seeds, not five: E2 showed that seeds of one
cell almost always agree (50 of 54 cells were unanimous), so information comes from cells.

## Definitions (fixed now)

* **X1** = `-log10 ||dL/dW_1||_F` at step 0, from the mean norm over 4 fixed batches of 128.
* **Trains**: final training loss `<= 0.5 ln 10` at any of the three learning rates (same as E2).
* **Baseline**: depth alone. It costs nothing to compute. A predictor that needs a backward pass has
  to beat it to be worth having. In E2 depth scored AUC 0.79, above `|r|`.
* **Transferred rule**: predict failure iff `X1 > 3.2956`. This threshold was fitted on the published
  E2 runs (maximum balanced accuracy) and is applied to E7 unchanged.

## Analysis (fixed now)

The unit of replication is the **cell** (activation, init, depth, width). Every interval is a 95%
percentile bootstrap that resamples whole cells, 10,000 resamples.

1. AUC of X1 for predicting failure.
2. AUC of X1 minus AUC of depth, paired within resamples.
3. Balanced accuracy of the transferred rule.
4. Reported for context, not part of the decision: AUC of `|r|` and of depth; X1 AUC within each
   activation and within each width.

## Decision rule (fixed now)

* **Confirmed**: (1) has a lower bound of at least 0.75, **and** (2) has a lower bound above 0,
  **and** (3) has a point estimate of at least 0.80.
* **Partially confirmed**: (1) has a lower bound of at least 0.75, but (2) or (3) misses.
* **Not confirmed**: (1) has a lower bound below 0.75, or every run has the same outcome.

## What I expect

X1 should do well on small init and on sigmoid. It should miss deep ReLU/He networks, whose gradients
look healthy at step 0 but which failed in E2 at depth 64 for optimisation reasons. Whatever comes
out is reported with the same prominence.
