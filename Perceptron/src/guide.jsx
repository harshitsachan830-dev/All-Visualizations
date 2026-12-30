import React, { useRef, useState } from 'react';
import { ArrowRight } from 'lucide-react';

const chapters = [
  ['start', 'Start here'],
  ['model', 'How a Perceptron learns'],
  ['flat', '1D response and 2D decision map'],
  ['depth', 'The four 3D explorer views'],
  ['mlp', 'Multilayer Perceptron'],
  ['diagnostics', 'Read the training and evaluation charts'],
  ['data', 'Datasets, CSVs, and splits'],
  ['tune', 'Tune and compare models'],
];

function Open({ onClick, children }) {
  return <button className="guide-open" onClick={onClick}>{children}<ArrowRight size={16} aria-hidden="true"/></button>;
}

function Terms({ entries }) {
  return <dl className="guide-terms">{entries.map(([term, definition]) =>
    <div key={term}><dt>{term}</dt><dd>{definition}</dd></div>)}</dl>;
}

export function Guide({ navigate, openDepth, openDataset }) {
  const [chapter, setChapter] = useState(chapters[0][0]);
  const heading = useRef(null);
  const pick = key => {
    setChapter(key);
    requestAnimationFrame(() => {
      heading.current?.focus({ preventScroll: true });
      heading.current?.scrollIntoView({ block: 'nearest' });
    });
  };
  const open = (page, label) => <Open onClick={() => navigate(page)}>{label}</Open>;
  const depth = (key, label) => <Open onClick={() => openDepth(key)}>{label}</Open>;
  const example = (kind, label) => <Open onClick={() => openDataset(kind)}>{label}</Open>;
  const index = chapters.findIndex(([key]) => key === chapter);
  return <div className="guide-layout">
    <nav className="guide-contents" aria-label="Guide chapters">
      {chapters.map(([key, title]) => <button key={key} aria-current={key === chapter ? 'true' : undefined}
        onClick={() => pick(key)}>{title}</button>)}
    </nav>
    <article className="card guide-chapter" aria-labelledby="guide-heading">
      <h2 id="guide-heading" tabIndex={-1} ref={heading}>{chapters[index][1]}</h2>
      {chapter === 'start' && <>
        <p>A Perceptron learns weights that turn measurements into a class prediction. In the studio, you can see the prediction, the score behind it, and the training update that moved the decision boundary.</p>
        <ol>
          <li>Open the <strong>2D decision map</strong> and click a data point. Read its measured values, actual class, predicted class, and raw score gap.</li>
          <li>Move the replay to step zero, then advance one step at a time. In <strong>Prediction inspector</strong>, compare the weights before and after a mistake.</li>
          <li>Follow the same example into <strong>1D response</strong> or <strong>3D explorer</strong>. Ask which feature changed and which features stayed fixed.</li>
          <li>Open the MLP’s XOR teaching demo. Inspect hidden units and compare its curved prediction surface with the straight boundaries of the single-layer model.</li>
        </ol>
        <h3>Choose the workspace that fits the question</h3>
        <Terms entries={[
          ['Single-layer Perceptron', 'Use it to understand linear boundaries, mistake-driven updates, raw scores, and the effect of a decision threshold.'],
          ['Multilayer Perceptron (MLP)', 'Use it to study nonlinear classification and numeric regression, hidden activations, mini-batches, gradients, and optimizers.'],
        ]}/>
        <div className="actions">{open('boundary', 'Open the 2D decision map')}{open('inspector', 'Open the prediction inspector')}{open('mlp', 'Open the MLP')}</div>
      </>}
      {chapter === 'model' && <>
        <p>Each class has a weight for every prepared feature and one bias. A positive weight raises that class score as its input increases. A negative one lowers it. The bias shifts the class score by a constant.</p>
        <div className="guide-equation"><code>score(class) = w₁x₁ + w₂x₂ + … + b</code></div>
        <p>The studio picks the largest score. The focus-class gap is its score minus the strongest competing score. Raising the threshold means the focus class needs a larger lead to win. Scores and their gaps are measured in score units.</p>
        <h3>Work through one mistake</h3>
        <p>Suppose a prepared example is <code>x = (2, −1)</code>, its actual class is A, and the model predicts B. With learning rate <code>η = 0.1</code>, add <code>(0.2, −0.1)</code> to A’s weights and subtract it from B’s weights. Add <code>0.1</code> to A’s bias and subtract <code>0.1</code> from B’s. On the same example, A’s score rises by 0.6 and B’s falls by 0.6. A correct prediction leaves the online weights as they were.</p>
        <h3>Variants in the studio</h3>
        <Terms entries={[
          ['Classic', 'Uses the current online weights. Step through mistakes to see how individual rows change the boundary.'],
          ['Averaged', 'Predicts using the running mean of the weights visited during training. The underlying online updates still follow the Classic rule.'],
          ['Pocket', 'Keeps the epoch weights with the best training accuracy seen so far. Validation can still select a separate checkpoint.'],
        ]}/>
        <h3>When a straight boundary works</h3>
        <p>Two class scores tie along a line in two dimensions or a hyperplane in higher dimensions. Multiple classes create several straight boundaries. With linearly separable training data, the classic rule can reach an epoch with no mistakes. XOR puts the same class in opposite corners, so the original two features need a nonlinear model or a new feature representation.</p>
        <div className="actions">{example('separable', 'Load separable bands')}{example('xor', 'Load XOR')}{open('training', 'Open training settings')}</div>
        <p className="guide-note">Loading a demo replaces the current single-layer dataset and trial history. Save the experiment first if you want to return to that run.</p>
      </>}
      {chapter === 'flat' && <>
        <Terms entries={[
          ['2D decision map', 'The axes are two measured features. Region color shows the predicted class for a point on this slice. The other features are fixed to the current probe values. Select a measured row to read its full-feature prediction. A row may disagree with the slice beneath it when its other features differ.'],
          ['Raw scatter', 'Switch the map to its data view to read the distribution of measured rows without the shaded decision regions. Use the split and error filters to choose which rows to inspect.'],
          ['1D response', 'The horizontal axis varies one feature. The vertical axis measures the focus-class score gap with the remaining features fixed. Where the score crosses the threshold, the focus class gains or loses the decision. In multiclass data, the strongest competing class can change as you move along the axis.'],
        ]}/>
        <h3>Trace a boundary crossing</h3>
        <ol>
          <li>Pick a point near a boundary on the 2D map. Note the displayed fixed feature values.</li>
          <li>Open the 1D response and vary one of the map axes. Compare the current probe marker with the threshold line.</li>
          <li>Raise the decision threshold. The predicted region and confusion counts can change while the saved weights stay fixed.</li>
          <li>Keep the threshold fixed and replay an epoch. Changes now come from the model weights at the new checkpoint.</li>
        </ol>
        <div className="actions">{open('boundary', 'Open decision map')}{open('slice', 'Open 1D response')}</div>
      </>}
      {chapter === 'depth' && <>
        <p>Drag a scene to orbit it. The camera buttons rotate, tilt, or zoom, and <strong>Auto-rotate</strong> keeps the current scene moving until you pause it or take manual control. Changing the camera changes only your viewpoint.</p>
        <Terms entries={[
          ['Score surface', 'Two axes vary measured inputs and height is the raw focus-class score gap. The threshold cuts across the surface where the focus-class decision changes. Remaining features stay fixed.'],
          ['Input cloud', 'All three axes are measured features. Shape tracks the actual class, and fill tracks the prediction. A height slice lets you inspect rows in a narrow band of the third feature. This view needs at least three numeric features.'],
          ['Signal paths', 'Follow prepared inputs and bias into class scores. Link color represents weight sign, link width represents weight magnitude, and the selected feature lets you inspect its contribution to a particular class.'],
          ['Training surface', 'One axis is an input feature, another is training progress, and height is the score gap. Saved checkpoints form the surface. The bold slice follows the current replay step. Select an epoch line to inspect that checkpoint.'],
        ]}/>
        <div className="guide-link-grid">
          {depth('score', 'Open score surface')}{depth('cloud', 'Open input cloud')}{depth('network', 'Open signal paths')}{depth('history', 'Open training surface')}
        </div>
      </>}
      {chapter === 'mlp' && <>
        <p>An MLP adds one or more hidden layers. Each layer combines its inputs with weights and biases, then a nonlinear activation such as Tanh, ReLU, Sigmoid, or Leaky ReLU transforms the hidden signals. Stacking these transformations lets the model represent curved decision regions. Classification uses a softmax output whose class probabilities sum to one. Regression uses a numeric output in the target’s units.</p>
        <h3>Follow an example through the network</h3>
        <ol>
          <li>Choose an <strong>Example</strong>, then orbit the diagram or use <strong>Flat view</strong>. Inputs show prepared measurements, hidden nodes show activations, and outputs show the predicted values or probabilities.</li>
          <li>Select a node to inspect its weighted input terms. Solid links show positive weights, dashed links show negative weights, and line width reflects magnitude. Set <strong>Hide weak links below</strong> to reduce clutter. Click a link or a matrix cell to pin its weight.</li>
          <li>Use the epoch slider to compare initialization, best, and last checkpoints. <strong>Next batch</strong> and <strong>Previous batch</strong> replay the weights after a particular update.</li>
        </ol>
        <h3>Read each MLP view</h3>
        <Terms entries={[
          ['Learning curves and rate schedule', 'Compare training and validation loss, accuracy, or regression errors by epoch. The rate chart shows which part of the planned schedule was actually used.'],
          ['Activation and derivative', 'The activation chart shows how a unit transforms its input. The derivative shows where that change is steep or nearly flat. The activation monitor reports inactive ReLUs or near-flat units across a fixed set of probes.'],
          ['Backpropagation and gradient norms', 'Backpropagation traces how the selected example’s loss depends on weights. A gradient indicates the local direction and size of change. The norms view summarizes layer gradient magnitudes before and after clipping.'],
          ['Batch update and weight matrix', 'Compare the old weight, data gradient, clipped gradient, optimizer step, and new weight for one batch. The matrix lists incoming weights and bias by receiving unit.'],
          ['Hidden projection', 'Two shared PCA axes compress hidden activations so you can compare an initial or best checkpoint with the current one. Faded points mark the reference. Each dot is an example.'],
          ['Feature sensitivity and prediction surface', 'Vary one feature for a 1D response or two for a rotatable 3D surface. Other inputs stay at the selected example’s values. Height is a class probability or a numeric prediction. With one feature the surface view shows a line.'],
          ['Predicted vs actual and residuals', 'A good regression prediction lies near the diagonal in the fit chart. In the residual chart, positive residuals mean predictions were too low. Look for systematic patterns and inspect the largest errors on training or validation rows.'],
        ]}/>
        <div className="actions">{open('mlp', 'Open 3D MLP architecture')}</div>
      </>}
      {chapter === 'diagnostics' && <>
        <Terms entries={[
          ['Learning curves', 'Compare training and validation at matching epochs. A widening gap can indicate overfitting. Accuracy counts correct rows. Balanced accuracy averages class recalls, and macro F1 weights classes equally. Margin loss tracks how far scores fall short of the desired class lead.'],
          ['Parameter charts', 'Follow weights and bias, planned and used rates, update magnitude and relative size, mistakes per epoch, weight and score distributions, and the threshold’s decision step. Compare settings at the same replay point.'],
          ['Prediction inspector', 'Choose a row and examine the prepared inputs, signed contributions, scores, prediction, and the before-and-after update for the replay step.'],
          ['Confusion matrix', 'Rows are actual classes and columns are predicted classes. The diagonal is correct. Open an off-diagonal cell to see the individual mistakes. Use percentages by actual class to compare classes with different sample counts.'],
          ['Class diagnostics', 'Precision asks what fraction of predictions for a class were correct. Recall asks what fraction of its actual examples were found. F1 is their harmonic mean. ROC compares recall with false positive rate. Precision–recall is especially informative when the focus class is rare. The threshold sweep shows which trade-offs your settings produce.'],
        ]}/>
        <div className="guide-link-grid">{open('curves', 'Open learning curves')}{open('parameters', 'Open parameter charts')}
          {open('inspector', 'Open prediction inspector')}{open('evaluation', 'Open confusion matrix')}{open('diagnostics', 'Open class diagnostics')}</div>
      </>}
      {chapter === 'data' && <>
        <p>The starter uses 150 synthetic seed records. Use the dataset generator to explore separating bands, overlap, XOR, moons, rings, blobs, or spatial clusters. A fixed seed makes a generated experiment repeatable.</p>
        <h3>Bring a CSV</h3>
        <Terms entries={[
          ['Classification', 'Use the top-level Upload CSV button. Map 2–12 numeric inputs and one target with 2–8 classes. Choose a unique ID column or generate IDs. Train on this CSV opens the single-layer map. In the MLP, select Current studio dataset and train again to fit a separate network.'],
          ['Regression', 'In the MLP training rail, open Import a regression CSV. Select a numeric target and 1–12 numeric inputs. Use the mapped file and then select Train and replay.'],
          ['Missing values and scaling', 'Blank numeric inputs can be imputed. Targets must be present. Feature imputation and optional scaling are fitted on training rows, then reused for validation, testing, and new probes. Compare raw and prepared columns in Dataset and splits.'],
        ]}/>
        <h3>Keep the splits separate</h3>
        <p>The training split fits preprocessing and weights. Validation compares settings and picks a checkpoint. Once you finish tuning, use <strong>Final test</strong> to freeze and evaluate a checkpoint on held-out rows. The test result measures that checkpoint on the held-out sample. Use a fresh test split if you continue tuning based on the result.</p>
        <p>Use <strong>Distributions</strong> to compare class counts or a feature histogram across training and validation. Try adding or moving points in <strong>Point sandbox</strong> to see how data changes can move a decision boundary.</p>
        <div className="guide-link-grid">{open('data', 'Open datasets and splits')}{open('distribution', 'Open distributions')}{open('sandbox', 'Open point sandbox')}</div>
      </>}
      {chapter === 'tune' && <>
        <p>Change one setting at a time and keep the data, split, and evaluation metric fixed. Use the validation curve to decide whether a change helped. A lower training loss alone only tells you that the model fits the training rows better.</p>
        <Terms entries={[
          ['Learning rate and schedule', 'The rate scales each update. Large steps can move quickly or oscillate. Small steps can need more epochs. Constant rate keeps the scale fixed, inverse decay gradually reduces it, and cosine decay follows a smooth curve over the epoch budget.'],
          ['Seed, initialization, and row order', 'Seeds control random choices. Initialization and the order of rows can change results. Change seeds to see how much a result varies across repetitions.'],
          ['Batch size and optimizer', 'In the MLP, batch size controls how many rows contribute to each update. SGD uses the current gradient, Momentum combines it with past updates, and Adam adapts the step using running gradient estimates.'],
          ['Layers and regularization', 'More hidden units add capacity. A bottleneck forces information through fewer units. Same-width skip connections can carry signals forward. Dropout masks hidden activations during training, L1 encourages smaller or sparse weights, and L2 penalizes large weights.'],
          ['Gradient clipping and early stopping', 'Clipping limits the size of a large gradient. Early stopping uses a validation metric, patience, and minimum improvement to decide when progress has stalled. Compare the best checkpoint with the last one.'],
        ]}/>
        <h3>Make a repeatable comparison</h3>
        <p>Use <strong>Tuning trials</strong> in the single-layer workspace for random search, pinned comparisons, and repeated seeds. In the MLP, change settings manually, train, then inspect the learning curves and batch updates. Ready-to-apply settings belong to the next run. The charts continue to show the last completed run while the next one trains.</p>
        <p>For single-layer sharing, <strong>Experiment files</strong> saves or restores a run and <strong>Share replay</strong> encodes the data and replay state into the link. Only share it with people who should see those rows.</p>
        <div className="guide-link-grid">{open('trials', 'Open tuning trials')}{open('mlp', 'Open MLP training')}</div>
      </>}
      <div className="guide-pagination">
        {index > 0 && <button onClick={() => pick(chapters[index - 1][0])}>Previous chapter</button>}
        {index < chapters.length - 1 && <button onClick={() => pick(chapters[index + 1][0])}>Next chapter <ArrowRight size={16} aria-hidden="true"/></button>}
      </div>
    </article>
  </div>;
}
