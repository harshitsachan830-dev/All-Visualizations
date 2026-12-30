import { generate } from './data.js';
import { defaults, objectives, variants } from './model.js';
import { starter } from './demo.js';

export const storageKey = 'perceptron-studio:v2';
const version = 2;
const oneOf = (x, values, fallback) => values.includes(x) ? x : fallback;
const finite = (x, min, max, fallback) => Number.isFinite(Number(x)) && x !== null
  ? Math.min(max, Math.max(min, Number(x))) : fallback;
const integer = (x, min, max, fallback) => Math.trunc(finite(x, min, max, fallback));

export function configOf(input = {}) {
  const choice = (key, values) => oneOf(input[key], values, defaults[key]);
  const num = (key, min, max) => finite(input[key], min, max, defaults[key]);
  const int = (key, min, max) => integer(input[key], min, max, defaults[key]);
  return {
    variant: choice('variant', Object.keys(variants)), rate: num('rate', .001, 2),
    epochs: int('epochs', 1, 100), seed: int('seed', 0, 999999), splitSeed: int('splitSeed', 0, 999999),
    initialization: choice('initialization', ['zero', 'seeded']), shuffle: input.shuffle !== false,
    split: choice('split', ['all', 'stratified']), validation: int('validation', 5, 30), test: int('test', 0, 30),
    scaling: input.scaling !== false, impute: choice('impute', ['mean', 'median', 'mode']),
    schedule: choice('schedule', ['constant', 'inverse', 'cosine']), decay: num('decay', .01, 2),
    objective: choice('objective', Object.keys(objectives)), direction: choice('direction', ['min', 'max']),
    patience: int('patience', 0, 30), minDelta: num('minDelta', 0, .5),
  };
}

export const pages = ['boundary','slice','surface','mlp','training','curves','parameters','inspector',
  'data','distribution','sandbox','evaluation','diagnostics','trials','guide'];

const initial = () => ({ dataset: starter.dataset, cfg: { ...defaults }, step: starter.checkpoint.step, threshold: 0, axes: [0, 1, 2],
  positive: 1, probe: null, selected: '', view: 'boundary', depth: 'score', history: [], pins: [], test: null });

function validDataset(dataset) {
  if (!dataset || typeof dataset.name !== 'string' || !Array.isArray(dataset.rows) ||
      !Array.isArray(dataset.classes) || !Array.isArray(dataset.features)) return false;
  const { rows, classes, features } = dataset;
  const names = values => values.every(v => typeof v === 'string' && v.length > 0 && v.length <= 200) &&
    new Set(values).size === values.length;
  return rows.length >= 4 && rows.length <= 1500 && classes.length >= 2 && classes.length <= 8 &&
    features.length >= 2 && features.length <= 12 && names(features) && names(classes) &&
    rows.every(row => row && typeof row.id === 'string' && row.id && row.id.length <= 200 &&
      Number.isInteger(row.label) && row.label >= 0 && row.label < classes.length &&
      Array.isArray(row.values) && row.values.length === features.length &&
      row.values.every(v => v === null || (Number.isFinite(v) && Math.abs(v) <= 1e9))) &&
    new Set(rows.map(r => r.id)).size === rows.length && new Set(rows.map(r => r.label)).size === classes.length;
}

export function encode(state) {
  return JSON.stringify({ version, ...state });
}

export function decode(text) {
  if (text.length > 6_000_000) throw Error('This experiment file is too large.');
  const v = JSON.parse(text);
  if (!v || v.version !== version || !validDataset(v.dataset) || !v.cfg || typeof v.cfg !== 'object')
    throw Error('Choose a valid Perceptron Studio experiment JSON file.');
  const dims = v.dataset.features.length;
  const axes = Array.isArray(v.axes) ? [...new Set(v.axes.filter(i => Number.isInteger(i) && i >= 0 && i < dims))] : [];
  for (let i = 0; i < dims && axes.length < 3; i++) if (!axes.includes(i)) axes.push(i);
  const history = Array.isArray(v.history) ? v.history.filter(row => row && typeof row.id === 'string' && row.cfg &&
    typeof row.kind === 'string' && ['number','object'].includes(typeof row.score)).slice(-150).map(row =>
    ({ ...row, cfg: configOf(row.cfg), score: Number.isFinite(row.score) ? row.score : null })) : [];
  const held = v.test;
  const test = held && Number.isInteger(held.step) && Number.isFinite(held.threshold) &&
    Number.isInteger(held.positive) && held.positive >= 0 && held.positive < v.dataset.classes.length
    ? { step: Math.max(0, held.step), threshold: held.threshold, positive: held.positive, cfg: configOf(held.cfg ?? v.cfg) } : null;
  return {
    ...initial(), dataset: v.dataset, cfg: configOf(v.cfg), axes: axes.slice(0, 3),
    step: integer(v.step, 0, 150000, 0), threshold: finite(v.threshold, -1e20, 1e20, 0),
    positive: integer(v.positive, 0, v.dataset.classes.length - 1, 1),
    probe: Array.isArray(v.probe) && v.probe.length === dims &&
      v.probe.every(value => Number.isFinite(value) && Math.abs(value) <= 1e9) ? v.probe : null,
    selected: typeof v.selected === 'string' ? v.selected : '',
    view: oneOf(v.view === 'lessons' ? 'guide' : v.view, pages, 'boundary'), depth: oneOf(v.depth, ['score','cloud','network','history'], 'score'), history, test,
    pins: Array.isArray(v.pins) ? v.pins.filter(id => history.some(item => item.id === id)).slice(0, 2) : [],
  };
}

const legacyData = [[-2.8,-1.6,0],[-2.2,-.8,0],[-1.4,-1.9,0],[-.8,-.9,0],[-1.7,.1,0],[-.5,-.2,0],
  [.3,.5,1],[.9,1.1,1],[1.6,.6,1],[1.8,1.7,1],[2.5,1.2,1],[2.1,2.6,1]];

export function loadSession() {
  try {
    const query = new URLSearchParams(location.hash.slice(1));
    if (query.has('lab')) return decode(query.get('lab'));
    if (query.has('s')) {
      const base = initial();
      return { ...base, dataset: { ...generate(), name: 'Original separable demo',
        rows: legacyData.map(([x, y, label], i) => ({ id: String(i + 1), values: [x, y], label })) },
        step: integer(query.get('s'), 0, 150000, 0) + 1, cfg: configOf({ ...defaults,
          epochs: query.get('e'), rate: query.get('r'), split: 'all', scaling: false, shuffle: false }) };
    }
    const saved = sessionStorage.getItem(storageKey);
    return saved ? decode(saved) : initial();
  } catch {
    return initial();
  }
}

export function download(text, name, mime = 'text/plain') {
  const a = document.createElement('a');
  const url = URL.createObjectURL(new Blob([text], { type: mime }));
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
