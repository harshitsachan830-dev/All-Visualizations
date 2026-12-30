import React, { useMemo, useRef, useState, useEffect } from 'react';
import { Card, Empty, Field, Select, signal } from './panels.jsx';
import { fmt, pct, SeriesPlot, colors } from './graphs.jsx';
import { random } from './data.js';
import { objectives, summarize, train, variants } from './model.js';

const comparable = (a, b) => ['split','splitSeed','validation','test','scaling','impute','objective','direction','epochs']
  .every(key => a[key] === b[key]);
const kickoff = () => new Promise(resolve => setTimeout(resolve, 0));

export function Experiments({ dataset, cfg, model, history, append, pins, pin, apply }) {
  const [trials, setTrials] = useState(8), [budget, setBudget] = useState(8), [repeats, setRepeats] = useState(3);
  const [seed, setSeed] = useState(19);
  const [busy, setBusy] = useState(''), [progress, setProgress] = useState(''), [sort, setSort] = useState('newest');
  const [active, setActive] = useState('');
  const request = useRef(0);
  useEffect(() => () => { request.current++; }, []);
  const focus = history.find(row => row.id === active);
  const pinned = pins.map(id => history.find(row => row.id === id)).filter(Boolean);
  const results = history.filter(row => comparable(row.cfg, cfg) && Number.isFinite(row.score));
  const rank = (a,b) => cfg.direction === 'min' ? a.score - b.score : b.score - a.score;
  const best = [...results].sort(rank)[0];
  const repeated = history.filter(row => row.batch && row.kind === 'Seed repeat');
  const latestBatch = repeated.at(-1)?.batch;
  const group = repeated.filter(row => row.batch === latestBatch && Number.isFinite(row.score));
  const mean = group.length ? group.reduce((sum,row) => sum + row.score,0)/group.length : null;
  const spread = group.length > 1 ? Math.sqrt(group.reduce((sum,row) => sum + (row.score-mean)**2,0)/(group.length-1)) : null;
  const sorted = [...history].reverse();
  if (sort === 'score') sorted.sort((a,b) => a.score === null ? 1 : b.score === null ? -1
    : (a.cfg.objective === b.cfg.objective && a.cfg.direction === b.cfg.direction
      ? (a.cfg.direction === 'min' ? a.score - b.score : b.score - a.score)
      : (a.cfg.objective + a.cfg.direction).localeCompare(b.cfg.objective + b.cfg.direction)));
  if (sort === 'time') sorted.sort((a,b) => a.duration-b.duration);
  const evaluateRuns = async kind => {
    const id = ++request.current, start = performance.now(), rng = random(seed);
    const limit = kind === 'Random search' ? trials : repeats;
    const ids = crypto.randomUUID();
    const reference = focus && comparable(cfg, focus.cfg) ? focus.cfg : cfg;
    setBusy(kind); setProgress('Starting ' + kind.toLowerCase() + '…');
    await kickoff();
    let done = 0;
    for (let i = 0; i < limit; i++) {
      if (id !== request.current) return;
      if (performance.now() - start >= budget * 1000) break;
      const variant = Object.keys(variants);
      const next = kind === 'Random search' ? {
        ...cfg, rate: 10 ** (-3 + rng() * 3), variant: variant[Math.floor(rng() * variant.length)],
        schedule: ['constant','inverse','cosine'][Math.floor(rng() * 3)],
        initialization: rng() > .5 ? 'seeded' : 'zero',
      } : { ...reference, seed: (Math.trunc(seed) + i) % 1000000 };
      const begin = performance.now();
      const trialId = ids + '/' + (i+1);
      let result;
      try {
        result = summarize(train(dataset, next), trialId, performance.now()-begin, kind);
        if (result.score === null) result = { ...result, reason: 'No validation score available' };
      } catch (e) {
        result = { id: trialId, kind, cfg: next, score: null, duration: performance.now()-begin, reason: e.message };
      }
      if (id !== request.current) return;
      append({ ...result, batch: ids, index: i+1 });
      done++;
      setProgress(done + ' of ' + limit + ' runs');
      await kickoff();
    }
    if (id !== request.current) return;
    setBusy('');
    setProgress(done + ' of ' + limit + ' runs completed' +
      (done < limit ? ' · time budget reached' : '') + '.');
  };
  const chart = useMemo(() => [{
    label: objectives[cfg.objective], color: colors[1], dots: true,
    data: results.map((row, i) => [i+1, row.score]),
  }], [results, cfg.objective]);
  return <>
    <Card title="Tuning experiments" note="Search uses validation scores and a shared split, preprocessing, selection metric and epoch cap.">
      <div className="form-grid">
        <Field label="Random trial limit"><input type="number" min="2" max="30" value={trials}
          onChange={e => setTrials(Math.max(2, Math.min(30, Math.trunc(+e.target.value))))}/></Field>
        <Field label="Budget in seconds"><input type="number" min="1" max="30" value={budget}
          onChange={e => setBudget(Math.max(1, Math.min(30, Math.trunc(+e.target.value))))}/></Field>
        <Field label="Experiment seed"><input type="number" min="0" max="999999" value={seed}
          onChange={e => setSeed(Math.max(0, Math.min(999999, Math.trunc(+e.target.value))))}/></Field>
        <Field label="Seed repeats"><input type="number" min="2" max="10" value={repeats}
          onChange={e => setRepeats(Math.max(2, Math.min(10, Math.trunc(+e.target.value))))}/></Field>
      </div>
      <div className="actions">
        <button className="primary" disabled={!!busy || !model.best} onClick={() => evaluateRuns('Random search')}>Run random search</button>
        <button disabled={!!busy || !model.best} onClick={() => evaluateRuns('Seed repeat')}>{focus && comparable(cfg, focus.cfg) ? 'Repeat selected configuration' : 'Repeat current configuration'}</button>
        <button disabled={!!busy || !model.best} onClick={() => append(summarize(model, crypto.randomUUID()))}>Save current run</button>
        {busy && <button onClick={() => { request.current++; setBusy(''); setProgress('Stopped. Completed runs are saved.'); }}>Stop after current run</button>}
      </div>
      <p className="help" role="status">{progress || (model.best ? 'Random search samples rate, variant, initialization and schedule. Time is checked between runs.' : 'Create a validation split to run tuning experiments.')}</p>
    </Card>
    {!!results.length && <Card title="Comparable validation runs" note="Click a chart point or a row in history to inspect its exact configuration.">
      <SeriesPlot series={chart} xLabel="Run order" yLabel={objectives[cfg.objective]} yTick={signal(cfg.objective)}
        domainY={cfg.objective === 'loss' ? undefined : [0,1]} markerX={results.findIndex(row => row.id === active) + 1 || undefined}
        onPick={index => setActive(results[index-1].id)}/>
      {best && <p className="help">Best observed {objectives[cfg.objective].toLowerCase()} {signal(cfg.objective)(best.score)} at epoch {best.bestEpoch}. Scores are measured on this validation split.</p>}
    </Card>}
    <Card title="Pinned runs" note={pinned.length === 2 && !comparable(pinned[0].cfg, pinned[1].cfg)
      ? 'These runs use different evaluation settings or budgets. Use matched settings for a direct comparison.'
      : 'Pin up to two runs from history to compare the exact configuration and validation outcome.'}>
      {pinned.length ? <div className="table-wrap"><table><thead><tr><th>Run</th><th>Variant</th><th>Rate and schedule</th><th>Training / validation</th><th>Epoch budget</th><th>Validation result</th></tr></thead>
        <tbody>{pinned.map(row => <tr key={row.id}><td>{row.kind}</td><td>{variants[row.cfg.variant]}</td>
          <td>{fmt(row.cfg.rate)} · {row.cfg.schedule}</td><td>{row.trainN} / {row.valN}<br/>seed {row.cfg.splitSeed} · scaling {row.cfg.scaling ? 'on' : 'off'}</td>
          <td>{row.epochs} / {row.cfg.epochs}</td><td>{objectives[row.cfg.objective]} {signal(row.cfg.objective)(row.score)}</td></tr>)}</tbody></table></div>
        : <Empty>No pinned runs.</Empty>}
    </Card>
    {!!group.length && <Card title="Latest seed repeats" note="Training seeds vary. The split, settings and selection rule stay fixed.">
      <div className="pill-row"><span>Mean <strong>{signal(group[0].cfg.objective)(mean)}</strong></span>
        <span>Sample standard deviation <strong>{signal(group[0].cfg.objective)(spread)}</strong></span><span>Completed <strong>{group.length}</strong></span></div>
      <p className="help">{group.map(row => 'Seed ' + row.cfg.seed + ' · ' + signal(row.cfg.objective)(row.score)).join(' / ')}</p>
    </Card>}
    <Card title="Run history" actions={<Field label="Sort"><Select options={[['newest','Newest'],['score','Objective and score'],['time','Runtime']]} value={sort} set={setSort}/></Field>}>
      {sorted.length ? <div className="table-wrap history-table"><table><thead><tr><th>Run</th><th>Configuration</th><th>Validation</th><th>Runtime</th><th>Status</th><th>Compare</th></tr></thead>
        <tbody>{sorted.map((row,i) => <tr key={row.id} className={active === row.id ? 'selected-row' : ''}>
          <td><button className="link-button" onClick={() => setActive(row.id)}>{row.kind} {row.index ?? sorted.length-i}</button></td>
          <td>{variants[row.cfg.variant]} · η {fmt(row.cfg.rate)}</td>
          <td>{signal(row.cfg.objective)(row.score)} · {objectives[row.cfg.objective]}</td><td>{fmt(row.duration)} ms</td>
          <td>{row.reason}</td><td><button aria-pressed={pins.includes(row.id)} onClick={() => pin(row.id)}>{pins.includes(row.id) ? 'Unpin' : 'Pin'}</button></td>
        </tr>)}</tbody></table></div> : <Empty>Run a search or save the current configuration to start the history.</Empty>}
      {focus && <div className="run-detail">
        <p><strong>{variants[focus.cfg.variant]}</strong> · {focus.cfg.schedule} rate · {focus.cfg.initialization} initialization · training seed {focus.cfg.seed}
          {' · '}{focus.cfg.scaling ? 'standardized' : 'raw scale'} · best epoch {focus.bestEpoch ?? '—'}</p>
        <button disabled={!!busy} onClick={() => apply(focus)}>Replay this run</button>
      </div>}
    </Card>
  </>;
}
