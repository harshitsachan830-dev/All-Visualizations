import { useState } from 'react'
import { LabPlot, blue, orange, teal } from './LabPlot'
import { Select, axis, seq } from './labControls'

const categories = ['A', 'B', 'A', 'A', 'B', 'A', 'C', 'B']
const targets = [1, 0, 0, 1, 1, 0, 1, 0]

export function LabAlgorithm() {
  const [lesson, setLesson] = useState('Ordered statistics')
  const [seed, setSeed] = useState(0)
  const [position, setPosition] = useState(4)
  const [prior, setPrior] = useState(.5)
  const [strength, setStrength] = useState(1)
  const [score, setScore] = useState(0)
  const [truth, setTruth] = useState('1')
  const [stage, setStage] = useState(0)
  const order = seq(categories.length)
  if (seed) {
    let state = seed
    for (let i = order.length - 1; i > 0; i--) {
      state = (Math.imul(1664525, state) + 1013904223) >>> 0
      const j = state % (i + 1)
      ;[order[i], order[j]] = [order[j], order[i]]
    }
  }
  const current = order[position - 1]
  const previous = order.slice(0, position - 1).filter((i) => categories[i] === categories[current])
  const positive = previous.reduce((n, i) => n + targets[i], 0)
  const statistic = (positive + prior * strength) / (previous.length + strength)
  const sigmoid = (v: number) => 1 / (1 + Math.exp(-v))
  const scoreGrid = seq(121).map((i) => (i - 60) / 10)
  const loss = (v: number) => Math.log1p(Math.exp(v)) - Number(truth) * v
  const pipeline = ['Dataset', 'Quantization and categories', 'Trees', 'Raw score', 'Prediction']
  const explanations = ['Select a label and reserve validation rows before fitting.', 'Numeric borders form bins. Categorical inputs may use one-hot splits or ordered target statistics.', 'Each tree contributes a correction to the current prediction.', 'Add the bias and fitted tree outputs. Exported leaf outputs already account for learning rate.', 'Regression uses the predicted value. Classification converts raw scores into probabilities with sigmoid or softmax.']
  return <div className="lab-stack">
    <div className="lab-controls"><Select label="Lesson" value={lesson} options={['Ordered statistics', 'Loss and gradient', 'Inference pipeline', 'Boosting walkthrough', 'Numeric bins and one-hot']} set={setLesson} />
      {lesson === 'Ordered statistics' && <><button className="button-secondary" onClick={() => setSeed(seed + 1)}>Shuffle order</button>
        <label className="lab-field">Current position · {position}<input type="range" min="1" max={order.length} value={position} onChange={(e) => setPosition(+e.target.value)} /></label>
        <label className="lab-field">Prior mean · {prior.toFixed(2)}<input type="range" min="0" max="1" step=".05" value={prior} onChange={(e) => setPrior(+e.target.value)} /></label>
        <label className="lab-field">Prior weight · {strength}<input type="range" min=".5" max="10" step=".5" value={strength} onChange={(e) => setStrength(+e.target.value)} /></label></>}
      {lesson === 'Loss and gradient' && <><Select label="True binary label" value={truth} options={['0', '1']} set={setTruth} /><label className="lab-field">Raw score · {score.toFixed(1)}<input type="range" min="-6" max="6" step=".1" value={score} onChange={(e) => setScore(+e.target.value)} /></label></>}
    </div>
    {lesson === 'Ordered statistics' && <>
      <section className="lab-notice"><h3>How does CatBoost avoid seeing a row’s own label?</h3><p>Conceptual example. Select a position to see which earlier rows contribute to the smoothed rate.</p>
        <div className="lab-permutation">{order.map((i, offset) => <button key={i} className={i === current ? 'selected' : previous.includes(i) ? 'included' : ''} onClick={() => setPosition(offset + 1)}>
          <span>Position {offset + 1}</span><b>Category {categories[i]}</b><span>{offset >= position - 1 ? 'Label hidden' : `Label ${targets[i]}`}</span></button>)}</div>
        <p><strong>Selected rate {statistic.toFixed(3)}</strong> · ({positive} earlier positives + {prior} × {strength}) ÷ ({previous.length} earlier matches + {strength})</p>
      </section>
      <LabPlot title="Ordered vs. naive target rates" note="The naive line includes the current row and future rows. The ordered line only uses previously seen labels and the prior." traces={[
        { x: seq(order.length, 1), y: order.map((i, offset) => { const matches = order.slice(0, offset).filter((j) => categories[j] === categories[i]); return (matches.reduce((n, j) => n + targets[j], 0) + prior * strength) / (matches.length + strength) }), mode: 'lines+markers', name: 'Ordered rate' },
        { x: seq(order.length, 1), y: order.map((i) => { const same = order.filter((j) => categories[j] === categories[i]); return same.reduce((n, j) => n + targets[j], 0) / same.length }), mode: 'lines+markers', name: 'Naive rate', line: { dash: 'dash', color: orange } },
      ]} layout={{ xaxis: axis('Permutation position'), yaxis: { ...axis('Estimated positive rate'), range: [0, 1] } }} />
    </>}
    {lesson === 'Loss and gradient' && <LabPlot title="Binary log loss and its gradient" note={`Teaching example. The selected score gives probability ${sigmoid(score).toFixed(3)}, loss ${loss(score).toFixed(3)} and gradient ${(sigmoid(score) - Number(truth)).toFixed(3)}.`}
      traces={[{ x: scoreGrid, y: scoreGrid.map(loss), name: 'Log loss', line: { width: 3, color: blue } }, { x: scoreGrid, y: scoreGrid.map((v) => sigmoid(v) - Number(truth)), name: 'Gradient', line: { color: teal, dash: 'dash' } }, { x: [score], y: [loss(score)], name: 'Selected score', mode: 'markers', marker: { color: orange, size: 13 } }]}
      layout={{ xaxis: axis('Raw score'), yaxis: axis('Loss or gradient') }} />}
    {lesson === 'Inference pipeline' && <section className="lab-notice"><div className="lab-permutation">{pipeline.map((name, i) => <button key={name} className={Math.min(stage, 4) === i ? 'selected' : ''} onClick={() => setStage(i)}>{name}</button>)}</div><p>{explanations[Math.min(stage, 4)]}</p></section>}
    {lesson === 'Boosting walkthrough' && <Boosting />}
    {lesson === 'Numeric bins and one-hot' && <EncodingLesson />}
  </div>
}

function Boosting() {
  const [step, setStep] = useState(0)
  const [rate, setRate] = useState(.4)
  const x = seq(12, 1)
  const y = [2, 4, 3, 3, 5, 5, 8, 9, 8, 10, 9, 11]
  const baseline = 77 / 12
  const residual = y.map((v) => v - baseline)
  const corrections = [residual.slice(0, 6), residual.slice(6)].map((v) => v.reduce((a, b) => a + b, 0) / v.length)
  const yhat = x.map((i) => baseline + rate * corrections[Number(i > 6)])
  const names = ['Constant baseline', 'Find residuals', 'Fit a split', 'Apply correction', 'Recheck residuals']
  return <><div className="lab-controls"><Select label="Teaching frame" value={names[step]} options={names} set={(v) => setStep(names.indexOf(v))} />
    <label className="lab-field">Learning rate · {rate.toFixed(2)}<input type="range" min="0" max="1" step=".05" value={rate} onChange={(e) => setRate(+e.target.value)} /></label></div>
    <LabPlot title={names[step]} note="Conceptual squared-error example with a single illustrative split. The fitted model replay is available under Training."
      traces={step === 1 || step === 4 ? [{ type: 'bar', x, y: step === 1 ? residual : y.map((v, i) => v - yhat[i]), marker: { color: x.map((i) => i < 7 ? orange : teal) } }]
        : [{ x, y, mode: 'markers', name: 'Observed target', marker: { size: 10 } }, { x, y: x.map(() => baseline), name: 'Baseline', line: { dash: 'dash' } }, ...(step >= 2 ? [{ x, y: step === 3 ? yhat : x.map((i) => baseline + corrections[Number(i > 6)]), name: step === 3 ? 'Shrunk update' : 'Unshrunk leaf means', line: { shape: 'hv', width: 3 } }] : [])]}
      layout={{ xaxis: axis('Teaching feature'), yaxis: axis(step === 1 || step === 4 ? 'Residual' : 'Target') }} /></>
}

function EncodingLesson() {
  const [border, setBorder] = useState(15)
  const values = [3, 6, 9, 11, 11, 13, 14, 16, 16, 18, 20, 22, 24, 25]
  return <>
    <div className="lab-controls"><label className="lab-field">Teaching border · {border}<input type="range" min="3" max="25" value={border} onChange={(e) => setBorder(+e.target.value)} /></label></div>
    <LabPlot title="A border turns values into bins" note={`Conceptual example. The border puts ${values.filter((v) => v <= border).length} values at or below ${border} and ${values.filter((v) => v > border).length} above it. Fitted borders are available in Trees.`}
      traces={[{ type: 'histogram', x: values, name: 'Numeric values', xbins: { size: 2, start: 2, end: 26 } }]}
      layout={{ xaxis: axis('Teaching feature value'), yaxis: axis('Rows'), shapes: [{ type: 'line', x0: border, x1: border, yref: 'paper', y0: 0, y1: 1, line: { color: orange, width: 3, dash: 'dash' } }] }} />
    <div className="lab-notice lab-table"><h3>One-hot splits check category equality</h3><p>Each column represents a yes/no test. Small category sets can use one-hot splits.</p>
      <table><thead><tr><th>Category</th><th>Is A</th><th>Is B</th><th>Is C</th></tr></thead><tbody>{['A', 'B', 'C'].map((name) => <tr key={name}><th>{name}</th>{['A', 'B', 'C'].map((test) => <td key={test}>{Number(name === test)}</td>)}</tr>)}</tbody></table></div>
  </>
}
