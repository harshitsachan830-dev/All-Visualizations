import { partition, prepare, random, shuffle, transform } from './data.js';

export const variants = { classic: 'Classic', averaged: 'Averaged', pocket: 'Pocket' };
export const objectives = { accuracy: 'Accuracy', balanced: 'Balanced accuracy', f1: 'Macro F1', loss: 'Margin loss' };
export const defaults = {
  variant: 'classic', rate: .15, epochs: 20, seed: 17, initialization: 'zero',
  shuffle: true, split: 'stratified', splitSeed: 7, validation: 15, test: 15,
  scaling: true, impute: 'mean', schedule: 'constant', decay: .12,
  objective: 'accuracy', patience: 0, minDelta: .001, direction: 'max',
};

const copy = weights => weights.map(row => [...row]);
const zero = (classes, width) => Array.from({ length: classes }, () => Array(width).fill(0));
const dot = (weights, values) => values.reduce((total, x, i) => total + x * weights[i], weights.at(-1));
export const scores = (weights, values) => weights.map(w => dot(w, values));
export const winner = values => values.reduce((best, value, i) => value > values[best] ? i : best, 0);
export const decide = (values, positive = 1, threshold = 0) =>
  winner(values.map((v, i) => i === positive ? v - threshold : v));
export const gap = (values, positive) => values[positive] - Math.max(...values.filter((_, i) => i !== positive));
export const rawScores = (weights, values, prep) => scores(weights, transform(values, prep));
export const unit = (x, y) => y ? x / y : null;

export function evaluate(weights, rows, positive = 1, threshold = 0) {
  const count = weights.length;
  const matrix = zero(count, count);
  const details = [];
  let loss = 0;
  for (const row of rows) {
    const s = scores(weights, row.x);
    const predicted = decide(s, positive, threshold);
    matrix[row.label][predicted]++;
    loss += Math.max(0, 1 - gap(s, row.label));
    details.push({ ...row, predicted, score: gap(s, positive) });
  }
  const byClass = matrix.map((row, c) => {
    const support = row.reduce((sum, v) => sum + v, 0), tp = row[c];
    const called = matrix.reduce((sum, r) => sum + r[c], 0);
    const fp = called - tp, fn = support - tp, tn = rows.length - tp - fp - fn;
    return { support, tp, fp, fn, tn, precision: unit(tp, called), recall: unit(tp, support),
      specificity: unit(tn, tn + fp), f1: unit(2 * tp, 2 * tp + fp + fn) };
  });
  const meanMetric = metric => {
    const values = byClass.filter(x => x.support > 0).map(x => x[metric]);
    return unit(values.reduce((a, b) => a + (b ?? 0), 0), values.length);
  };
  return { n: rows.length, matrix, details, byClass, loss: unit(loss, rows.length),
    accuracy: unit(byClass.reduce((sum, row) => sum + row.tp, 0), rows.length),
    balanced: meanMetric('recall'), f1: meanMetric('f1') };
}

export function rateAt(config, epoch) {
  if (config.schedule === 'inverse') return config.rate / (1 + config.decay * (epoch - 1));
  if (config.schedule === 'cosine') {
    const phase = (epoch - 1) / Math.max(1, config.epochs - 1);
    return config.rate * (.1 + .9 * (1 + Math.cos(Math.PI * phase)) / 2);
  }
  return config.rate;
}

const orderFor = (rows, cfg, epoch) => cfg.shuffle ? shuffle(rows, random(cfg.seed + epoch * 7919)) : rows;
const average = (sum, n, fallback) => n ? sum.map(row => row.map(v => v / n)) : fallback;

function walk(start, order, rate, count = order.length, trace = false, collectAverage = false) {
  const weights = copy(start.raw), totals = collectAverage ? copy(start.totals) : start.totals;
  let mistakes = 0, normTotal = 0, ratioTotal = 0, event;
  for (let j = 0; j < count; j++) {
    const row = order[j], beforeScores = scores(weights, row.x);
    const predicted = winner(beforeScores);
    const inspected = trace && j === count - 1;
    const before = inspected ? copy(weights) : null;
    let updateNorm = 0, ratio = 0;
    if (predicted !== row.label) {
      const sample = [...row.x, 1];
      const norm = Math.sqrt(weights.reduce((sum, w) => sum + w.reduce((a, v) => a + v * v, 0), 0));
      sample.forEach((value, i) => {
        weights[row.label][i] += rate * value;
        weights[predicted][i] -= rate * value;
      });
      updateNorm = rate * Math.sqrt(2) * Math.hypot(...sample);
      ratio = updateNorm / (norm + 1e-9);
      normTotal += updateNorm;
      ratioTotal += ratio;
      mistakes++;
    }
    if (collectAverage) weights.forEach((w, c) => w.forEach((value, i) => { totals[c][i] += value; }));
    if (inspected) event = { row, predicted, before, beforeScores, updateNorm, ratio,
      missed: predicted !== row.label, after: copy(weights), rate };
  }
  return { raw: weights, totals, seen: start.seen + count, mistakes, normTotal, ratioTotal, event };
}

export function train(dataset, cfg) {
  const partitions = partition(dataset, cfg);
  const width = dataset.features.length, classes = dataset.classes.length;
  const prep = prepare(partitions.train, width, cfg);
  const splitRows = Object.fromEntries(Object.entries(partitions).map(([key, rows]) => [key, rows.map(row =>
    ({ ...row, x: transform(row.values, prep), split: key }))]));
  const { train: trainRows, validation } = splitRows;
  const baselineClass = winner(Array.from({ length: classes }, (_, c) => trainRows.filter(row => row.label === c).length));
  const rng = random(cfg.seed);
  const raw = zero(classes, width + 1).map(w =>
    w.map(() => cfg.initialization === 'seeded' ? (rng() - .5) * .2 : 0));
  const collectAverage = cfg.variant === 'averaged';
  let pocket = raw, pocketAccuracy = evaluate(raw, trainRows).accuracy;
  const checkpoint = { epoch: 0, step: 0, raw, totals: zero(classes, width + 1), seen: 0, weights: raw,
    train: evaluate(raw, trainRows), validation: evaluate(raw, validation), rate: null,
    mistakes: 0, norm: 0, ratio: 0 };
  const history = [checkpoint];
  let best = null, bestMonitor = null, stale = 0, reason = 'Epoch limit reached';
  const improving = (value, reference, delta = 0) => reference === null ||
    (cfg.direction === 'min' ? value < reference - delta : value > reference + delta);
  for (let epoch = 1; epoch <= cfg.epochs; epoch++) {
    const rate = rateAt(cfg, epoch);
    const run = walk(history.at(-1), orderFor(trainRows, cfg, epoch), rate, trainRows.length, false, collectAverage);
    if (cfg.variant === 'pocket') {
      const currentAccuracy = evaluate(run.raw, trainRows).accuracy;
      if (currentAccuracy > pocketAccuracy) { pocket = run.raw; pocketAccuracy = currentAccuracy; }
    }
    const weights = cfg.variant === 'pocket' ? pocket
      : collectAverage ? average(run.totals, run.seen, raw) : run.raw;
    const checkpoint = { epoch, step: run.seen, raw: run.raw, totals: run.totals, seen: run.seen, weights,
      train: evaluate(weights, trainRows), validation: evaluate(weights, validation), rate,
      mistakes: run.mistakes, norm: run.normTotal / trainRows.length, ratio: run.ratioTotal / trainRows.length };
    // Only the active inspector needs row-level predictions. Epoch history keeps scalar metrics.
    for (const split of ['train', 'validation']) delete checkpoint[split].details;
    history.push(checkpoint);
    const value = checkpoint.validation[cfg.objective];
    if (value !== null) {
      if (!best || improving(value, best.validation[cfg.objective])) best = checkpoint;
      if (improving(value, bestMonitor, cfg.minDelta)) { bestMonitor = value; stale = 0; }
      else stale++;
    }
    if (!run.mistakes) { reason = 'Zero online mistakes this epoch'; break; }
    if (validation.length && cfg.patience > 0 && stale >= cfg.patience) {
      reason = 'Stopped by validation patience';
      break;
    }
  }
  const last = history.at(-1);
  return { cfg, prep, splitRows, history, last, best, reason, baselineClass };
}

export function frameAt(model, index) {
  const { cfg, history, last } = model;
  const step = Math.max(0, Math.min(last.step, Math.trunc(index) || 0));
  if (!step) return { ...history[0], event: null, previous: null };
  const rows = model.splitRows.train, epoch = Math.ceil(step / rows.length);
  const start = history[epoch - 1], end = history[epoch];
  const count = step - start.step, rate = end.rate, order = orderFor(rows, cfg, epoch);
  const averaged = cfg.variant === 'averaged';
  const run = walk(start, order, rate, count, true, averaged);
  const previous = averaged ? (count === 1 ? start.weights : averageToPrevious(run))
    : cfg.variant === 'pocket' ? start.weights : run.event.before;
  const weights = count === rows.length ? end.weights : cfg.variant === 'pocket' ? start.weights
    : averaged ? average(run.totals, run.seen, run.raw) : run.raw;
  return { step, epoch, weights, raw: run.raw, event: run.event, previous, mistakes: run.mistakes };
}

function averageToPrevious(run) {
  const totals = run.totals.map((row, c) => row.map((value, i) => value - run.raw[c][i]));
  return average(totals, run.seen - 1, run.event.before);
}

export function decisionWeights(weights, prep, positive, threshold) {
  return weights.map((row, c) => {
    const coefficients = prep.map(({ scale }, i) => row[i] / scale);
    const bias = row.at(-1) - coefficients.reduce((sum, value, i) => sum + value * prep[i].center, 0);
    return [...coefficients, bias - (c === positive ? threshold : 0)];
  });
}

export function ranking(details, positive, threshold = 0) {
  const sorted = [...details].sort((a, b) => b.score - a.score);
  const positives = sorted.filter(r => r.label === positive).length, negatives = sorted.length - positives;
  if (!positives || !negatives) return null;
  const curve = [{ threshold: sorted[0].score, recall: 0, precision: 1, fpr: 0, f1: 0 }];
  let tp = 0, fp = 0, auc = 0, ap = 0;
  for (let i = 0; i < sorted.length;) {
    const score = sorted[i].score;
    do {
      if (sorted[i].label === positive) tp++;
      else fp++;
      i++;
    } while (i < sorted.length && sorted[i].score === score);
    const recall = tp / positives, precision = tp / (tp + fp), fpr = fp / negatives;
    const prev = curve.at(-1);
    auc += (fpr - prev.fpr) * (recall + prev.recall) / 2;
    ap += (recall - prev.recall) * precision;
    curve.push({ threshold: score, recall, precision, fpr, f1: 2 * tp / (positives + tp + fp) });
  }
  const operating = [...curve].reverse().find(p => p.threshold > threshold) ?? curve[0];
  return { curve, auc, ap, prevalence: positives / sorted.length, operating };
}

export function summarize(model, id, duration = 0, kind = 'Manual') {
  const best = model.best;
  const val = best?.validation[model.cfg.objective] ?? null;
  return { id, kind, cfg: { ...model.cfg }, duration, score: val, bestEpoch: best?.epoch ?? null,
    epochs: model.last.epoch, reason: model.reason, trainN: model.splitRows.train.length,
    valN: model.splitRows.validation.length };
}
