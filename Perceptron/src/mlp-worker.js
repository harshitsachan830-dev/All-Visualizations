import { fitMLP } from './mlp.js';

self.onmessage = ({ data: { dataset, split, settings } }) => {
  try {
    const model = fitMLP(dataset, split, settings, epoch => self.postMessage({ type: 'progress', epoch }));
    self.postMessage({ type: 'complete', model });
  } catch (error) {
    self.postMessage({ type: 'error', message: error.message });
  }
};
