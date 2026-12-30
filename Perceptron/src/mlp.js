import { number, partition, prepare, random, shuffle, transform } from './data.js';
import { rateAt } from './model.js';

export const activations = { tanh: 'Tanh', relu: 'ReLU', sigmoid: 'Sigmoid', leaky: 'Leaky ReLU' };
export const mlpDefaults = {
  optimizer: 'sgd', batchSize: 1, momentum: .9, initialization: 'glorot', shuffle: true,
  schedule: 'constant', decay: .12, dropout: 0, l1: 0, l2: 0, clip: 0,
  patience: 0, minDelta: .001, monitor: 'loss', residual: false, normalize: false,
};
const sum = values => values.reduce((a, b) => a + b, 0);
const mean = values => sum(values) / values.length;
const clone = layers => layers.map(layer => layer.map(weights => [...weights]));
const mapWeights = (layers, fn) => layers.map((layer, j) => layer.map((row, k) => row.map((w, i) => fn(w, j, k, i))));
const norm = layer => Math.sqrt(sum(layer.map(row => sum(row.map(v => v * v)))));

export function activate(x, kind) {
  if (kind === 'relu') return Math.max(0, x);
  if (kind === 'leaky') return Math.max(.01 * x, x);
  if (kind === 'sigmoid') return 1 / (1 + Math.exp(-x));
  return Math.tanh(x);
}

export function slope(x, kind, y = activate(x, kind)) {
  if (kind === 'relu') return Number(x > 0);
  if (kind === 'leaky') return x > 0 ? 1 : .01;
  if (kind === 'sigmoid') return y * (1 - y);
  return 1 - y * y;
}

export function layerActivation(config, layer) {
  return config.layerActivations?.[layer] || config.activation;
}

export function forwardMLP(layers, inputs, config, rng) {
  if (typeof config === 'string') config = { activation: config };
  const values = [inputs], signals = [], stages = [];
  layers.forEach((layer, index) => {
    const previous = values[index];
    const z = layer.map(weights => previous.reduce((value, input, i) => value + input * weights[i], weights.at(-1)));
    signals.push(z);
    if (index === layers.length - 1) {
      if (config.regression) { values.push(z); return; }
      const peak = Math.max(...z);
      const exps = z.map(value => Math.exp(value - peak));
      const denominator = sum(exps);
      values.push(exps.map(value => value / denominator));
      return;
    }
    const normalize = config.normalize && z.length > 1;
    const center = normalize ? mean(z) : 0;
    const scale = normalize ? Math.sqrt(mean(z.map(v => (v - center) ** 2)) + 1e-5) : 1;
    const normalized = z.map(v => (v - center) / scale);
    const kind = layerActivation(config, index);
    const activation = normalized.map(v => activate(v, kind));
    const mask = activation.map(() => rng && config.dropout ? Number(rng() >= config.dropout) / (1 - config.dropout) : 1);
    const skip = config.residual && index > 0 && previous.length === layer.length;
    stages.push({ normalize, normalized, scale, activation, kind, mask, skip });
    values.push(activation.map((v, i) => v * mask[i] + (skip ? previous[i] : 0)));
  });
  return { values, signals, stages };
}

export function traceMLP(layers, row, config, rng) {
  const forward = forwardMLP(layers, row.input, config, rng);
  const { values, stages } = forward;
  const output = values.at(-1);
  const deltas = Array(layers.length), incoming = Array(layers.length), derivatives = Array(layers.length);
  deltas[layers.length - 1] = output.map((v, i) => config.regression ? v - row.target : v - Number(i === row.label));
  let carried = null;
  for (let layer = layers.length - 2; layer >= 0; layer--) {
    const stage = stages[layer];
    const upstream = stage.activation.map((_, i) =>
      sum(layers[layer + 1].map((next, j) => next[i] * deltas[layer + 1][j])) + (carried?.[i] ?? 0));
    const local = stage.normalized.map((v, i) => slope(v, stage.kind, stage.activation[i]) * stage.mask[i]);
    const g = upstream.map((v, i) => v * local[i]);
    const average = stage.normalize ? mean(g) : 0;
    const projected = stage.normalize ? mean(g.map((v, i) => v * stage.normalized[i])) : 0;
    deltas[layer] = g.map((v, i) => (v - average - projected * stage.normalized[i]) / stage.scale);
    incoming[layer] = upstream;
    derivatives[layer] = local;
    carried = stage.skip ? upstream : null;
  }
  const gradients = mapWeights(layers, (_, j, k, i) => deltas[j][k] * (values[j][i] ?? 1));
  return { ...forward, gradients, deltas, incoming, derivatives };
}

export const predictValue = (value, target) => value * target.scale + target.center;

export function regressionDemo() {
  const rng = random(27);
  const rows = Array.from({ length: 144 }, (_, i) => {
    const x = -Math.PI + i * Math.PI * 2 / 143, noise = (rng() - .5) * .25;
    return { id: String(i + 1), values: [x], target: Math.sin(x) + noise, label: 0 };
  });
  return { name: 'Noisy sine', features: ['x'], classes: ['y'], rows, regression: true };
}

export function importRegression(csv, name, target, features) {
  const yi = csv.headers.indexOf(target);
  const xi = features.map(key => csv.headers.indexOf(key));
  if (!csv.numericColumns.includes(target) || !xi.length || xi.length > 12 ||
      features.some(key => key === target || !csv.numericColumns.includes(key))) {
    throw new Error('Choose a numeric target and 1–12 other numeric input columns.');
  }
  const rows = csv.rows.map((row, i) => ({
    id: String(i + 1), values: xi.map(index => number(row[index])), target: number(row[yi]), label: 0,
  }));
  if (rows.some(row => row.target === null)) throw new Error('Fill in or remove rows with missing target values.');
  return { name, features, classes: [target], rows, regression: true };
}

function evaluate(layers, rows, config, target) {
  if (!rows.length) return { loss: null, accuracy: null, rmse: null, mae: null };
  let correct = 0, loss = 0, absolute = 0;
  for (const row of rows) {
    const forward = forwardMLP(layers, row.input, config);
    const prediction = forward.values.at(-1);
    if (config.regression) {
      const error = (prediction[0] - row.target) * target.scale;
      loss += error ** 2;
      absolute += Math.abs(error);
    } else {
      const signals = forward.signals.at(-1);
      const peak = Math.max(...signals);
      loss += peak - signals[row.label] + Math.log(sum(signals.map(v => Math.exp(v - peak))));
      correct += Number(prediction.indexOf(Math.max(...prediction)) === row.label);
    }
  }
  return { loss: loss / rows.length, accuracy: config.regression ? null : correct / rows.length,
    rmse: config.regression ? Math.sqrt(loss / rows.length) : null, mae: config.regression ? absolute / rows.length : null };
}

function batchStep(state, batch, config, rate, rng, inspect) {
  const { weights, first, second } = state;
  const before = inspect ? clone(weights) : null;
  const gradients = mapWeights(weights, () => 0);
  for (const row of batch) {
    const { gradients: single } = traceMLP(weights, row, config, rng);
    single.forEach((layer, j) => layer.forEach((unit, k) => unit.forEach((v, i) => { gradients[j][k][i] += v / batch.length; })));
  }
  const raw = mapWeights(weights, (w, j, k, i) => gradients[j][k][i] +
    (i === weights[j][k].length - 1 ? 0 : config.l1 * Math.sign(w) + config.l2 * w));
  const beforeClip = raw.map(norm);
  const totalNorm = Math.hypot(...beforeClip);
  if (!Number.isFinite(totalNorm)) throw new Error('Training became unstable. Try a lower learning rate or enable gradient clipping.');
  const factor = config.clip ? Math.min(1, config.clip / (totalNorm || 1)) : 1;
  const step = ++state.step;
  weights.forEach((layer, j) => layer.forEach((unit, k) => unit.forEach((w, i) => {
    const g = raw[j][k][i] * factor;
    let direction = g;
    if (config.optimizer === 'momentum') {
      direction = first[j][k][i] = config.momentum * first[j][k][i] + g;
    } else if (config.optimizer === 'adam') {
      const m = first[j][k][i] = .9 * first[j][k][i] + .1 * g;
      const v = second[j][k][i] = .999 * second[j][k][i] + .001 * g * g;
      direction = (m / (1 - .9 ** step)) / (Math.sqrt(v / (1 - .999 ** step)) + 1e-8);
    }
    unit[i] = w - rate * direction;
  })));
  return { beforeClip, afterClip: beforeClip.map(v => v * factor),
    ...(inspect ? { before, after: clone(weights), gradients, raw, factor, rate, rows: batch.map(row => row.id) } : {}) };
}

function walkEpoch(state, rows, config, epoch, inspectAt) {
  const rng = random(config.seed + epoch * 7919);
  const order = config.shuffle ? shuffle(rows, rng) : rows;
  const rate = rateAt(config, epoch);
  const before = state.weights.map(() => 0), after = [...before];
  let count = 0;
  for (let i = 0; i < order.length; i += config.batchSize) {
    count++;
    const update = batchStep(state, order.slice(i, i + config.batchSize), config, rate, rng, count === inspectAt);
    if (count === inspectAt) return update;
    update.beforeClip.forEach((value, j) => { before[j] += value; after[j] += update.afterClip[j]; });
  }
  return { before: before.map(v => v / count), after: after.map(v => v / count), rate };
}

export function inspectBatch(model, epoch, batch) {
  const previous = model.history[epoch - 1];
  if (!previous || batch < 1 || batch > model.batches) return null;
  const { weights, first, second, step } = previous;
  return walkEpoch({ weights: clone(weights), first: clone(first), second: clone(second), step },
    model.trainRows, model.config, epoch, batch);
}

export function evaluateMlpTest(model, frame) {
  return evaluate(frame.weights, model.test, model.config, model.target);
}

export function fitMLP(dataset, splitConfig, settings, progress) {
  const regression = Boolean(dataset.regression);
  const config = { ...mlpDefaults, ...settings, regression };
  const rng = random(config.seed);
  const sizes = [dataset.features.length, ...config.hidden, dataset.classes.length];
  const partitions = partition(dataset, splitConfig);
  const prep = prepare(partitions.train, sizes[0], splitConfig);
  const targetMean = regression ? mean(partitions.train.map(row => row.target)) : 0;
  const target = { center: targetMean, scale: regression ?
    Math.sqrt(mean(partitions.train.map(row => (row.target - targetMean) ** 2))) || 1 : 1 };
  const makeInputs = (rows, split) => rows.map(row => ({ ...row, split, input: transform(row.values, prep),
    ...(regression ? { actual: row.target, target: (row.target - target.center) / target.scale } : {}) }));
  const trainRows = makeInputs(partitions.train, 'train'), validation = makeInputs(partitions.validation, 'validation');
  const test = makeInputs(partitions.test, 'test');
  const weights = sizes.slice(1).map((width, i) => {
    const limit = config.initialization === 'he' ? Math.sqrt(6 / sizes[i]) :
      config.initialization === 'small' ? .05 : Math.sqrt(6 / (sizes[i] + width));
    return Array.from({ length: width }, () => [...Array.from({ length: sizes[i] }, () => (rng() * 2 - 1) * limit), 0]);
  });
  const state = { weights, first: mapWeights(weights, () => 0), second: mapWeights(weights, () => 0), step: 0 };
  const history = [];
  const checkpoint = (epoch, gradients = null) => {
    const train = evaluate(weights, trainRows, config, target);
    const val = evaluate(weights, validation, config, target);
    if (!Number.isFinite(train.loss)) throw new Error('Training became unstable. Try enabling input scaling or lowering the learning rate.');
    const frame = { epoch, weights: clone(weights), first: clone(state.first), second: clone(state.second), step: state.step,
      train, val, training: train.accuracy, validation: val.accuracy, gradients };
    history.push(frame);
    return frame;
  };
  let best = checkpoint(0), stale = 0, reason = 'Epoch limit reached';
  const metric = regression || config.monitor === 'loss' ? 'loss' : 'accuracy';
  const score = frame => (metric === 'accuracy' ? 1 : -1) * (frame.val[metric] ?? frame.train[metric]);
  let stoppingScore = score(best);
  for (let epoch = 1; epoch <= config.epochs; epoch++) {
    const frame = checkpoint(epoch, walkEpoch(state, trainRows, config, epoch));
    if (progress && (epoch === 1 || epoch % 5 === 0)) progress(epoch);
    if (score(frame) > score(best)) best = frame;
    if (score(frame) > stoppingScore + config.minDelta) { stoppingScore = score(frame); stale = 0; }
    else if (validation.length && config.patience && ++stale >= config.patience) {
      reason = 'Stopped by validation patience';
      break;
    }
  }
  return { history, best, sizes, prep, target, config, reason, trainRows, batches: Math.ceil(trainRows.length / config.batchSize),
    rows: [...validation, ...trainRows], test, validationCount: validation.length, trainingCount: trainRows.length };
}
