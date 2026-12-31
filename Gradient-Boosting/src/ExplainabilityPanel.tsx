import { useState } from 'react'
import { BarChart3, GitGraph, Layers, ScatterChart, Sparkles } from 'lucide-react'
import type { Data } from 'plotly.js-dist-min'
import PlotlyChart from './PlotlyChart'
import type { TrainingResult } from './types'

interface ExplainabilityPanelProps {
  result: TrainingResult
  selectedSample: string
  onSelectSample: (sampleId: string) => void
}

type ExpTab = 'importance' | 'beeswarm' | 'waterfall' | 'dependence' | 'pdp'

export default function ExplainabilityPanel({
  result,
  selectedSample,
  onSelectSample,
}: ExplainabilityPanelProps) {
  const [tab, setTab] = useState<ExpTab>('importance')
  const [depFeature, setDepFeature] = useState(result.global_attributions[0]?.feature ?? '')
  const [impMode, setImpMode] = useState<'gain' | 'permutation' | 'split'>('gain')

  const sample = result.samples.find((s) => s.sample_id === selectedSample) ?? result.samples[0]
  const activeDep = result.global_attributions.find((g) => g.feature === depFeature) ?? result.global_attributions[0]

  const impData: Data[] = impMode === 'gain'
    ? [{
        type: 'bar',
        orientation: 'h',
        x: [...result.feature_importance].reverse().map((d) => d.importance),
        y: [...result.feature_importance].reverse().map((d) => d.feature),
        marker: { color: '#ffad42' },
        name: 'Impurity/gain importance',
      }]
    : impMode === 'permutation'
      ? [{
          type: 'bar',
          orientation: 'h',
          x: [...result.permutation_importance].reverse().map((d) => d.importance),
          y: [...result.permutation_importance].reverse().map((d) => d.feature),
          error_x: { type: 'data', array: [...result.permutation_importance].reverse().map((d) => d.std), color: '#d9e3e0' },
          marker: { color: '#65e781' },
          name: 'Permutation importance (valid split)',
        }]
      : [{
          type: 'bar',
          orientation: 'h',
          x: [...result.split_importance].reverse().map((d) => d.count),
          y: [...result.split_importance].reverse().map((d) => d.feature),
          marker: { color: '#51d1d0' },
          name: 'Split count across ensemble',
        }]

  const topAttrs = result.global_attributions.slice(0, 12)
  const beeswarmData: Data[] = [...topAttrs].reverse().map((attr, rowIdx) => {
    const numVals = attr.points.map((p) => (typeof p.value === 'number' ? p.value : 0))
    const minV = Math.min(...numVals)
    const maxV = Math.max(...numVals)
    const span = maxV - minV || 1
    return {
      type: 'scatter',
      mode: 'markers',
      name: attr.feature,
      showlegend: false,
      x: attr.points.map((p) => p.shap),
      y: attr.points.map((_, i) => rowIdx + (((i * 37) % 100) / 100 - 0.5) * 0.42),
      customdata: attr.points.map((p) => p.sample_id),
      text: attr.points.map((p) => `${attr.feature}: ${p.value}<br>Contribution: ${p.shap >= 0 ? '+' : ''}${p.shap.toFixed(4)}<br>Row ${p.sample_id}`),
      hoverinfo: 'text',
      marker: {
        size: 8,
        opacity: 0.88,
        color: numVals.map((v) => (v - minV) / span),
        colorscale: [[0, '#51d1d0'], [0.5, '#ffad42'], [1, '#fa4e91']],
        line: { color: '#0a1011', width: 0.5 },
      },
    }
  })

  const effects = sample?.local_effects.slice(0, 10) ?? []
  const waterfallData: Data[] = sample
    ? [{
        type: 'waterfall',
        orientation: 'h',
        y: ['Base F₀', ...effects.map((e) => e.feature), 'Final score'],
        x: [
          sample.base_value ?? result.base_value,
          ...effects.map((e) => e.effect),
          0,
        ],
        measure: ['absolute', ...effects.map(() => 'relative'), 'total'],
        increasing: { marker: { color: '#fa4e91' } },
        decreasing: { marker: { color: '#51d1d0' } },
        totals: { marker: { color: '#65e781' } },
        connector: { line: { color: '#394c4c', width: 1.2 } },
        text: [
          `${(sample.base_value ?? result.base_value).toFixed(3)}`,
          ...effects.map((e) => `${e.effect >= 0 ? '+' : ''}${e.effect.toFixed(3)}`),
          `Σ ${((sample.base_value ?? result.base_value) + effects.reduce((a, e) => a + e.effect, 0)).toFixed(3)}`,
        ],
        textposition: 'outside',
        cliponaxis: false,
        textfont: { color: '#eaf0ee', size: 10 },
      } as unknown as Data]
    : []

  const depData: Data[] = activeDep
    ? [{
        type: 'scatter',
        mode: 'markers',
        x: activeDep.points.map((p) => p.value),
        y: activeDep.points.map((p) => p.shap),
        customdata: activeDep.points.map((p) => p.sample_id),
        marker: {
          size: 9.5,
          color: activeDep.points.map((p) => p.shap),
          colorscale: [[0, '#51d1d0'], [0.5, '#ffad42'], [1, '#fa4e91']],
          line: { color: '#080d0f', width: 0.7 },
        },
        name: activeDep.feature,
      }]
    : []

  return (
    <div className="module-stack">
      <div className="subtab-bar panel">
        <span className="subtab-title">Explainability</span>
        <div className="subtab-pills" role="tablist">
          <button className={tab === 'importance' ? 'active' : ''} onClick={() => setTab('importance')}><BarChart3 size={13} /> Feature Importance</button>
          <button className={tab === 'beeswarm' ? 'active' : ''} onClick={() => setTab('beeswarm')}><Sparkles size={13} /> Global Beeswarm</button>
          <button className={tab === 'waterfall' ? 'active' : ''} onClick={() => setTab('waterfall')}><Layers size={13} /> Local Waterfall</button>
          <button className={tab === 'dependence' ? 'active' : ''} onClick={() => setTab('dependence')}><ScatterChart size={13} /> Dependence</button>
          <button className={tab === 'pdp' ? 'active' : ''} onClick={() => setTab('pdp')}><GitGraph size={13} /> PDP & ICE</button>
        </div>
      </div>

      {tab === 'importance' && (
        <section className="panel explorer-card separated-card">
          <div className="panel-title-row">
            <div>
              <h3>Feature importance comparison</h3>
              <p>
                {impMode === 'gain'
                  ? 'Impurity/gain reduction (can favor high-cardinality features; not causal)'
                  : impMode === 'permutation'
                    ? 'Validation score drop after shuffling each feature (mean ± std)'
                    : 'Total number of splits using each feature across all boosting trees'}
              </p>
            </div>
            <div className="segmented-pills">
              <button className={impMode === 'gain' ? 'active' : ''} onClick={() => setImpMode('gain')}>Gain</button>
              <button className={impMode === 'permutation' ? 'active' : ''} onClick={() => setImpMode('permutation')}>Permutation</button>
              <button className={impMode === 'split' ? 'active' : ''} onClick={() => setImpMode('split')}>Splits</button>
            </div>
          </div>
          <PlotlyChart
            data={impData}
            height={480}
            layout={{
              margin: { t: 24, r: 34, b: 44, l: 145 },
              xaxis: { title: { text: impMode === 'split' ? 'Split count' : 'Importance score' } },
              yaxis: { automargin: true },
            }}
          />
        </section>
      )}

      {tab === 'beeswarm' && (
        <section className="panel explorer-card separated-card">
          <div className="panel-title-row">
            <div>
              <h3>Global tree-path attribution summary</h3>
              <p>
                Exact additive decomposition (raw {result.summary.task === 'classification' ? 'log-odds margin' : 'target'} scale, n={activeDep?.points.length ?? 0} validation rows). Cyan = low feature value · Rose = high feature value.
              </p>
            </div>
          </div>
          <PlotlyChart
            data={beeswarmData}
            height={480}
            layout={{
              margin: { t: 24, r: 30, b: 46, l: 145 },
              xaxis: { title: { text: 'Contribution to raw score' }, zeroline: true, zerolinecolor: '#63716f' },
              yaxis: {
                tickmode: 'array',
                tickvals: topAttrs.map((_, i) => i),
                ticktext: [...topAttrs].reverse().map((a) => a.feature),
                automargin: true,
              },
            }}
            onPointClick={onSelectSample}
          />
        </section>
      )}

      {tab === 'waterfall' && (
        <section className="panel explorer-card separated-card">
          <div className="panel-title-row">
            <div>
              <h3>Local additive waterfall · Row {sample?.sample_id}</h3>
              <p>
                Actual: <b>{String(sample?.actual)}</b> · Pred: <b>{String(sample?.prediction)}</b>
                {sample?.confidence != null ? ` (${(sample.confidence * 100).toFixed(1)}%)` : ''}
                {' · '}Exact non-causal additive path breakdown
              </p>
            </div>
            <select className="inline-select" value={selectedSample} onChange={(e) => onSelectSample(e.target.value)}>
              {result.samples.slice(0, 50).map((s) => (
                <option key={s.sample_id} value={s.sample_id}>Row {s.sample_id} ({String(s.prediction)})</option>
              ))}
            </select>
          </div>
          <PlotlyChart
            data={waterfallData}
            height={480}
            layout={{
              margin: { t: 24, r: 100, b: 46, l: 145 },
              xaxis: {
                title: { text: result.summary.task === 'classification' ? 'Raw margin / log-odds' : 'Predicted target' },
                automargin: true,
              },
              yaxis: { automargin: true },
            }}
          />
        </section>
      )}

      {tab === 'dependence' && (
        <section className="panel explorer-card separated-card">
          <div className="panel-title-row">
            <div>
              <h3>Feature attribution dependence</h3>
              <p>Feature value vs. additive contribution across validation samples (click a dot to link row)</p>
            </div>
            <select className="inline-select" value={depFeature} onChange={(e) => setDepFeature(e.target.value)}>
              {result.global_attributions.map((g) => (
                <option key={g.feature} value={g.feature}>{g.feature}</option>
              ))}
            </select>
          </div>
          <PlotlyChart
            data={depData}
            height={480}
            layout={{
              margin: { t: 24, r: 30, b: 48, l: 64 },
              xaxis: { title: { text: activeDep?.feature } },
              yaxis: { title: { text: 'Additive contribution' }, zeroline: true, zerolinecolor: '#63716f' },
            }}
            onPointClick={onSelectSample}
          />
        </section>
      )}

      {tab === 'pdp' && (
        <section className="panel explorer-card separated-card">
          {result.pdp_ice ? (
            <>
              <div className="panel-title-row">
                <div>
                  <h3>Partial dependence (PDP) & ICE — {result.pdp_ice.feature}</h3>
                  <p>Average model response (amber) overlaid on individual conditional expectations (thin cyan lines)</p>
                </div>
              </div>
              <PlotlyChart
                data={[
                  ...result.pdp_ice.ice.map((curve) => ({
                    x: result.pdp_ice!.grid,
                    y: curve,
                    type: 'scatter' as const,
                    mode: 'lines' as const,
                    line: { color: 'rgba(81,209,208,0.28)', width: 1.2 },
                    showlegend: false,
                    hoverinfo: 'skip' as const,
                  })),
                  {
                    x: result.pdp_ice.grid,
                    y: result.pdp_ice.pdp,
                    type: 'scatter',
                    mode: 'lines',
                    name: 'PDP average',
                    line: { color: '#ffad42', width: 3.4 },
                  },
                ]}
                height={460}
                layout={{
                  xaxis: { title: { text: result.pdp_ice.feature } },
                  yaxis: { title: { text: result.summary.task === 'classification' ? 'Class 0 probability' : result.summary.target } },
                }}
              />
            </>
          ) : (
            <div className="empty-chart">No numeric features available for PDP/ICE curves.</div>
          )}
        </section>
      )}
    </div>
  )
}
