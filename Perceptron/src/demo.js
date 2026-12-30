import csv from './seed-quality.csv?raw';
import checkpoint from './demo-checkpoint.json';
import { importCsv, parseCsv } from './data.js';
import { defaults } from './model.js';

const parsed = parseCsv(csv);

export const starter = {
  dataset: {
    ...importCsv(parsed, 'Seed quality demo', 'label', parsed.headers.slice(1, 4), 'id', 'binary'),
    teachingDemo: true,
  },
  config: defaults,
  checkpoint,
};
