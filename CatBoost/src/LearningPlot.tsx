import { LabPlot, teal } from './LabPlot'
import { axis } from './labControls'
import type { TrainingResult } from './visualizationTypes'

export default function LearningPlot({ result, iteration, setIteration }: {
  result: TrainingResult; iteration: number; setIteration: (value: number) => void
}) {
  const x = result.train_history.map((point) => point.iteration)
  const selected = Math.min(iteration, result.iterations)
  return <div className="lab-stack">
    <LabPlot title="Training and validation loss" tip="Look for the point where validation loss levels off or rises even as training loss falls." note={`${result.history_metric} measures prediction error. Lower is better. The dashed line marks how many trees you selected.`} traces={[
      { x, y: result.train_history.map((point) => point.train), name: 'Training', line: { color: '#4328d6', width: 3 } },
      { x, y: result.train_history.map((point) => point.validation), name: 'Validation', line: { color: teal, width: 3 } },
    ]} layout={{ xaxis: axis('Boosting round'), yaxis: axis(result.history_metric), shapes: [{ type: 'line', x0: selected, x1: selected, y0: 0, y1: 1, yref: 'paper', line: { color: '#555071', dash: 'dot' } }] }} />
    <div className="lab-controls"><label className="lab-field workspace-round">Trees selected · {selected} / {result.iterations}<input type="range" min={1} max={result.iterations} value={selected} onChange={(e) => setIteration(Number(e.target.value))} /></label></div>
  </div>
}
