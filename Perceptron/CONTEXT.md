# Project context

The lab teaches how an online update changes a linear decision boundary. Prediction and geometry use the same shared checkpoint, selected row, feature axes and focus-class threshold.

## Source map

- `src/data.js`: synthetic data, CSV validation, stratified split and fitted preprocessing.
- `src/model.js`: deterministic training, Classic/Averaged/Pocket predictors, epoch checkpoints, step reconstruction, metrics and score ranking.
- `src/graphs.jsx`: linked SVG chart components, exact multiclass decision regions, projected 3D surface and input cloud.
- `src/panels.jsx` and `src/experiments.jsx`: individual learning, diagnostic and tuning screens.
- `src/session.js`: versioned experiment format and compatibility with previous demo replay links.
- `src/main.jsx`: shared state, navigation, replay controls and file actions.

One chart is mounted per chart screen. Training is performed in the browser and cached by dataset and configuration. Sample replay reconstructs at most one epoch from its retained starting weights. The active page renders test counts and the frozen test summary independently of ongoing validation tuning.

The report checklist lives in `PERCEPTRON_FEATURE_INVENTORY.md`.
