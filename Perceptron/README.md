# Perceptron Learning Studio

An interactive, browser-based lab for binary and multiclass Perceptrons. Step through an online update, follow the decision boundary, and compare how settings affect held-out validation data.

## Run locally

```sh
npm ci
npm run dev
```

Use the URL Vite prints. Prepare a static deployment with `npm run build`. The build output goes to `dist/`.

A fresh session opens in light mode on the trained Seed quality demo. It uses 150 synthetic records with length, mass, and moisture. **Load starter demo** restores the bundled checkpoint. **Upload CSV** opens column mapping, and **Train on this CSV** fits a new model locally and opens its decision map at the best validation checkpoint (or the final step when validation is unavailable).

## Explore the lab

- **Explore:** 2D decision regions or raw scatter, a 1D score slice, and four rotatable 3D views. Inspect a score surface, slice through a three-feature input cloud, trace class-score contributions, or follow scores across training. Each page shows one chart at a time.
- **Learn:** Classic, Averaged, and Pocket variants, true step-zero replay, train and validation curves, learning-rate schedules, eight parameter chart modes, and the numerical prediction and update inspector.
- **Experiment:** deterministic synthetic datasets, CSV import, stratified splits, training-only preprocessing, a sandbox copy, clickable confusion cells, per-class metrics, ranking and threshold charts, budgeted random search, and repeated seeds.
- **Save:** share a replay containing its data and state, or download experiment JSON with the configuration, fitted transforms, split IDs, checkpoints, and run history. Use experiment files for large data or to move a run between devices.

## Bring a CSV

Use named headers, 4–1,500 rows, and 2–12 distinct numeric features. Select a label column with 2–8 classes. Supply a unique ID column or let the app generate row IDs. Blank values and common missing-value markers are allowed for features. Every row needs a class label.

```csv
id,feature_1,feature_2,label
a,-1.3,-0.8,Coral
b,-0.9,-1.1,Coral
c,1.1,0.7,Indigo
d,0.9,1.2,Indigo
```

Imputation and optional standardization are fitted on training rows. Evaluation and geometry share the same transformations. The test result is computed only when a checkpoint and threshold are frozen in the evaluation screen.

The Perceptron produces uncalibrated scores. The raw score gap is the focus class score minus the strongest alternative. Decision thresholds operate in score units.

**3D MLP architecture** trains a separate classifier or regressor in a browser worker. Start with XOR or noisy sine, choose the current studio classification data, or import a numeric regression target. Editable layers, optimizers, and regularization apply when you choose **Train and replay**. The last completed MLP run and imported regression data stay available while you move between studio pages in the same tab. Use **Final test** to capture aggregate metrics from a frozen epoch.

Open **Perceptron guide** for worked examples, explanations of every visualization, and instructions for tuning and uploading data.

## Deploy on Render

Create a static site for this repository with `Perceptron` as the root directory, `npm ci && npm run build` as the build command, and `dist` as the publish directory.
