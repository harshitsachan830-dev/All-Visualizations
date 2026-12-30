export const shapes = {
  separable: 'Separable bands', xor: 'XOR', moons: 'Two moons',
  circles: 'Concentric circles', blobs: 'Three blobs', overlap: 'Overlapping classes',
  spatial: 'Three-feature clusters',
};

export function random(seed) {
  let state = Number(seed) >>> 0;
  return () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

export function shuffle(items, rng) {
  const result = [...items];
  for (let i = result.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [result[i], result[j]] = [result[j], result[i]];
  }
  return result;
}

export function generate(kind = 'separable', count = 72, noise = .12, seed = 7) {
  const rng = random(seed);
  const normal = () => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
  const spatial = kind === 'spatial';
  const classes = kind === 'blobs' || spatial ? ['Coral', 'Indigo', 'Teal'] : ['Coral', 'Indigo'];
  const features = spatial ? ['Feature 1', 'Feature 2', 'Feature 3'] : ['Feature 1', 'Feature 2'];
  const rows = Array.from({ length: count }, (_, id) => {
    const label = id % classes.length;
    const a = rng(), b = rng();
    let x, y;
    switch (kind) {
      case 'xor': {
        const sign = id % 4 < 2 ? -1 : 1;
        x = sign * (.55 + 1.7 * a);
        y = (label ? -sign : sign) * (.55 + 1.7 * b);
        break;
      }
      case 'moons':
        x = Math.cos(Math.PI * a);
        y = Math.sin(Math.PI * a);
        if (label) { x = 1 - x; y = .5 - y; }
        break;
      case 'circles':
        x = Math.cos(2 * Math.PI * a) * (label ? 2.1 : .95);
        y = Math.sin(2 * Math.PI * a) * (label ? 2.1 : .95);
        break;
      case 'blobs':
      case 'spatial': {
        const center = 2 * Math.PI * label / 3;
        x = 1.7 * Math.cos(center) + .45 * normal();
        y = 1.7 * Math.sin(center) + .45 * normal();
        break;
      }
      default:
        x = 4 * a - 2;
        y = .4 * x + (label ? 1 : -1) * (kind === 'overlap' ? .35 : 1.1) +
          (kind === 'overlap' ? .8 : .25) * (2 * b - 1);
    }
    const features = spatial ? [x, y, [-.85, .95, 0][label] + .5 * normal()] : [x, y];
    const values = features.map(value => Number((value + noise * normal()).toFixed(4)));
    return { id: String(id + 1), values, label };
  });
  return { name: shapes[kind], features, classes, rows,
    source: { kind, count, noise, seed } };
}

const missing = /^(?:\s*|na|n\/a|null|nan|unknown)$/i;
const numeric = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?(?:\s*[a-z%]+)?$/i;
export function number(value) {
  const clean = value.trim().replace(/,/g, '');
  if (missing.test(clean) || !numeric.test(clean)) return null;
  const parsed = parseFloat(clean);
  return Number.isFinite(parsed) && Math.abs(parsed) <= 1e9 ? parsed : null;
}

export function parseCsv(text, minimumColumns = 3) {
  const rows = [];
  let row = [], field = '', inQuote = false;
  const endRow = () => {
    row.push(field.trim());
    if (row.some(Boolean)) rows.push(row);
    row = [];
    field = '';
  };
  text = text.replace(/^\uFEFF/, '');
  for (let i = 0; i < text.length; i++) {
    const char = text[i];
    if (char === '"') {
      if (inQuote && text[i + 1] === '"') { field += '"'; i++; }
      else inQuote = !inQuote;
    } else if (char === ',' && !inQuote) {
      row.push(field.trim());
      field = '';
    } else if ((char === '\n' || char === '\r') && !inQuote) {
      if (char === '\r' && text[i + 1] === '\n') i++;
      endRow();
    } else field += char;
  }
  if (inQuote) throw Error('A quoted field is missing its closing quote.');
  endRow();
  const headers = rows.shift() ?? [];
  if (headers.length < minimumColumns || headers.some(x => !x) || new Set(headers).size !== headers.length)
    throw Error('Use at least ' + minimumColumns + ' unique, non-empty column headers.');
  if (rows.length < 4 || rows.length > 1500 || headers.length > 128)
    throw Error('Use 4–1,500 data rows and up to 128 columns.');
  if (rows.some(row => row.length !== headers.length)) throw Error('Every row must match the header width.');
  const numericColumns = headers.filter((_, i) => rows.some(row => number(row[i]) !== null) &&
    rows.every(row => missing.test(row[i]) || number(row[i]) !== null));
  const target = headers.find(h => /label|target|class|outcome/i.test(h)) ?? headers.at(-1);
  const id = headers.find(h => /^id$|_id$/i.test(h)) ?? '';
  return { headers, rows, numericColumns, target, id };
}

export function importCsv(csv, name, target, features, id, task) {
  const yi = csv.headers.indexOf(target);
  const xi = features.map(feature => csv.headers.indexOf(feature));
  const ii = csv.headers.indexOf(id);
  if (yi < 0 || xi.length < 2 || xi.length > 12 || features.includes(target) ||
      features.includes(id) || features.some(feature => !csv.numericColumns.includes(feature)))
    throw Error('Choose a label and 2–12 distinct numeric features.');
  const rawLabels = csv.rows.map(row => row[yi]);
  if (rawLabels.some(value => missing.test(value))) throw Error('Fill in or remove rows with missing labels.');
  const classes = [...new Set(rawLabels)].sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
  if (classes.length < 2 || classes.length > 8 || (task === 'binary' && classes.length !== 2) ||
      (task === 'multiclass' && classes.length < 3))
    throw Error('The selected task needs exactly 2 classes for binary or 3–8 classes for multiclass.');
  const rows = csv.rows.map((row, i) => ({
    id: ii >= 0 ? row[ii] : String(i + 1), label: classes.indexOf(row[yi]),
    values: xi.map(index => number(row[index])),
  }));
  if (rows.some(row => !row.id) || new Set(rows.map(row => row.id)).size !== rows.length)
    throw Error('The ID column has missing or duplicate IDs. Select a unique column or generate IDs.');
  if ([...features, ...classes, ...rows.map(row => row.id)].some(value => value.length > 200))
    throw Error('Feature names, class labels and row IDs can be up to 200 characters.');
  return { name, rows, features, classes };
}

export function partition(dataset, cfg) {
  if (cfg.split === 'all') return { train: dataset.rows, validation: [], test: [] };
  const splits = { train: [], validation: [], test: [] };
  const rng = random(cfg.splitSeed);
  for (let y = 0; y < dataset.classes.length; y++) {
    const group = shuffle(dataset.rows.filter(row => row.label === y), rng);
    const n = group.length;
    const val = n >= 2 && cfg.validation > 0 ? Math.max(1, Math.floor(n * cfg.validation / 100)) : 0;
    const test = n - val >= 2 && cfg.test > 0 ? Math.max(1, Math.floor(n * cfg.test / 100)) : 0;
    splits.validation.push(...group.slice(0, val));
    splits.test.push(...group.slice(val, val + test));
    splits.train.push(...group.slice(val + test));
  }
  splits.train = shuffle(splits.train, rng);
  return splits;
}

export function prepare(train, dimensions, cfg) {
  return Array.from({ length: dimensions }, (_, column) => {
    const values = train.map(row => row.values[column]).filter(Number.isFinite).sort((a, b) => a - b);
    const mean = values.reduce((sum, value) => sum + value, 0) / (values.length || 1);
    let fill = mean;
    if (cfg.impute === 'median' && values.length) {
      fill = (values[Math.floor((values.length - 1) / 2)] + values[Math.floor(values.length / 2)]) / 2;
    }
    if (cfg.impute === 'mode' && values.length) {
      const counts = new Map();
      for (const value of values) counts.set(value, (counts.get(value) ?? 0) + 1);
      fill = [...counts].reduce((best, item) => item[1] > best[1] ? item : best)[0];
    }
    const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (train.length || 1);
    const center = (mean * values.length + fill * (train.length - values.length)) / (train.length || 1);
    const correction = (values.length * (mean - center) ** 2 +
      (train.length - values.length) * (fill - center) ** 2) / (train.length || 1);
    return { fill, center: cfg.scaling ? center : 0,
      scale: cfg.scaling ? Math.sqrt(variance + correction) || 1 : 1, observed: values.length };
  });
}

export const transform = (values, prep) => prep.map(({ fill, center, scale }, i) =>
  ((values[i] ?? fill) - center) / scale);

export function cleanCsv(dataset, prep, rows) {
  const quote = v => '"' + String(v).replace(/"/g, '""') + '"';
  const unique = (name, other) => {
    let key = name, count = 1;
    while (dataset.features.includes(key) || other === key) key = name + '_' + count++;
    return key;
  };
  const id = unique('id');
  return [[id, ...dataset.features, unique('label', id)], ...rows.map(row =>
    [row.id, ...row.values.map((v, i) => v ?? prep[i].fill), dataset.classes[row.label]])]
    .map(row => row.map(quote).join(',')).join('\n');
}
