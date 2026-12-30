import { useCallback, useEffect, useRef, useState } from 'react';

export function useMlpTraining(initial) {
  const job = useRef(null);
  const [result, setResult] = useState(null);
  const [progress, setProgress] = useState(null);
  const [error, setError] = useState('');
  const cancel = useCallback(() => {
    job.current?.terminate();
    job.current = null;
    setProgress(null);
  }, []);
  const train = useCallback(request => {
    cancel();
    setError('');
    let worker;
    try {
      worker = new Worker(new URL('./mlp-worker.js', import.meta.url), { type: 'module' });
      job.current = worker;
      setProgress({ epoch: 0, total: request.settings.epochs });
      worker.onmessage = ({ data }) => {
        if (job.current !== worker) return;
        if (data.type === 'progress') {
          setProgress({ epoch: data.epoch, total: request.settings.epochs });
          return;
        }
        cancel();
        if (data.type === 'complete') setResult({ ...request, model: data.model });
        else setError(data.message);
      };
      worker.onerror = event => {
        if (job.current !== worker) return;
        event.preventDefault();
        cancel();
        setError('The training worker could not finish. Try training again.');
      };
      worker.postMessage(request);
    } catch (err) {
      cancel();
      setError(err.message);
    }
  }, [cancel]);
  useEffect(() => {
    train(initial.current);
    return () => { job.current?.terminate(); job.current = null; };
  }, [initial, train]);
  return { result, progress, error, train, cancel };
}
