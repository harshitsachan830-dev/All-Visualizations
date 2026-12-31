import { ArrowLeft, ArrowRight, X } from 'lucide-react'

export const tourSteps = [
  { page: '3D Explorer', title: 'See what changes a prediction' },
  { page: 'Explain AI', title: 'Explain one prediction' },
  { page: 'Evaluation', title: 'Check how well the model works' },
] as const

export function GuidedTour({ step, sample, regression, go, close }: {
  step: number; sample: number; regression: boolean; go: (step: number) => void; close: () => void
}) {
  const instructions = [
    regression
      ? 'Change an axis or rotate the chart. Higher points show higher predictions when the other inputs are fixed.'
      : 'Compare the shaded predictions with the dots, which show the observed labels on validation rows. Click a dot to carry that row into the next step.',
    'In the waterfall, go from the baseline to the final score. Compare the biggest upward and downward bars to see which inputs influenced this prediction most.',
    regression
      ? 'Compare points with the diagonal. Points farther away have larger errors. Change the diagnostic to Residual scatter to look for a pattern.'
      : 'Change the decision threshold. Watch how catching more positives can also change the number of false alarms.',
  ]
  return <section className="guided-tour" aria-label="Guided tour">
    <div role="status">
      <span className="guided-step">Step {step + 1} of {tourSteps.length}</span>
      <h2>{tourSteps[step].title}</h2>
      <p>{instructions[step]}</p>
      {step < 2 && <p className="guided-row">Selected CSV row {sample}</p>}
    </div>
    <div className="guided-actions">
      {step > 0 && <button className="button-secondary" onClick={() => go(step - 1)}><ArrowLeft size={16} /> Back</button>}
      <button className="button-primary" onClick={() => step + 1 < tourSteps.length ? go(step + 1) : close()}>
        {step + 1 < tourSteps.length ? <>Next <ArrowRight size={16} /></> : 'Finish tour'}
      </button>
      <button className="workspace-icon" onClick={close} aria-label="Exit tour" title="Exit tour"><X size={18} /></button>
    </div>
  </section>
}
