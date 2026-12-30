# Perceptron report coverage

The lab scope uses the 40 feature rows on pages 5–6 of the MLP Visualization Lab report. The original single-layer mapping covered 31 capabilities. The dedicated guided quiz has been replaced by a chapter-based Perceptron guide. Graphs, matrices and metrics inside those capabilities are components of the corresponding workflows.

| Report rows | Perceptron implementation |
|---|---|
| 01–05 | Dataset gallery, deterministic generation, classification mapping, stratified splits, training-only scaling and imputation |
| 08–09 | Variant, initialization, learning rate, sample order and epoch cap; sample/epoch replay and reset to initialized weights |
| 11–16 | Prediction trace, linked 1D/2D views, train/validation curves, validation score panel, confusion-cell drill-down, best and last checkpoints |
| 17–20 | CSV schema, feature, class and ID validation; preparation preview; editable sandbox copy; 3D score surface and three-feature cloud |
| 22–23, 25 | Before/after parameter table, single-layer matrices, update magnitude and update ratio |
| 27–30 | Validation patience and minimum improvement, planned/actual rate schedules, raw-score threshold, per-class metrics and ranking curves |
| 32–35 | Two pinned runs, budgeted random search, sortable trial history, repeated training seeds and spread |
| 37, 39–40 | One-feature sensitivity, guide walkthroughs with links to the lab, deterministic share/replay, JSON experiment save/restore and text reports |

Rows 06, 07, 10, 21, 24, 26, 31, 36 and 38 describe editable hidden layers, network-edge tracing, backpropagation, hidden activations, dropout, regression, hidden projections and MLP architecture variants. They belong to the multilayer scope. The single-layer lab covers hard decisions, editable model settings and class-wise weights. Calibration, log loss and Brier score require probability estimates.

## Repeatable checks

1. Start at step 0. Advance to the first mistake and inspect the score, update direction, learning rate and resulting weights.
2. Select the same sample in the 2D map, 1D slice and 3D explorer. Change the raw-score threshold and check the prediction and confusion counts.
3. Generate a validation split. Compare the best validation checkpoint with the last epoch and use a confusion cell to inspect an error.
4. Run random search and seed repeats. Pin two results and check their validation metric, split details and run budgets.
5. Save an experiment at a nonzero step and reload it. Confirm the dataset, replay state, selected row and run history.

## Multilayer lab

Open **3D MLP architecture** and use **MLP visualization** to switch between views. Each selection displays one chart or inspector. Settings in **Train a network** take effect when you choose **Train and replay**.

| Report rows | Multilayer implementation |
|---|---|
| 03, 06–08 | Classification and regression, editable widths and per-layer activations, activation and derivative charts, SGD, momentum and Adam, mini-batches and epoch limit |
| 09–11, 13–14, 16 | Exact batch and epoch replay, best and last checkpoints, pinned weights and weighted input trace, validation metrics and learning curves |
| 12, 17, 20, 37 | Studio classification CSV or direct regression CSV, single-feature response, rotatable prediction surface for two or more inputs |
| 21–26 | Single-example backpropagation, actual batch updates after optimizer and clipping, selectable layer matrices, fixed-probe activation monitor, gradient norms, training dropout and L1/L2 penalties |
| 27–28, 31 | Validation early stopping, planned and used learning rates, predicted-versus-actual and residual charts with largest-error drill-down |
| 36, 38 | Shared PCA basis for two checkpoints, editable bottlenecks, same-width hidden skip paths and hidden preactivation normalization |

Threshold diagnostics, automatic random search, pinned trial comparisons, seed repeats, the point sandbox, and file export/restore are available in the single-layer workspace. The MLP workspace has interactive manual tuning and its own training diagnostics.
