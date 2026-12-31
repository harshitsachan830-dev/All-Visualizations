import { useEffect, useMemo, useState } from 'react'
import { AlertTriangle, Box, FileSpreadsheet, Grid2x2, Layers3, LineChart, Pause, Play, RefreshCw, SlidersHorizontal } from 'lucide-react'
import type { Data } from 'plotly.js-dist-min'
import PlotlyChart from './PlotlyChart'
import type { ExploreResult, Task, TrainingResult } from './types'

const apiBaseUrl = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '')

interface Explorer3DProps {
  result: TrainingResult
  round: number
  onRoundChange: (round: number) => void
  playing: boolean
  onTogglePlay: () => void
  selectedSample: string
  onSelectSample: (sampleId: string) => void
  datasetId: string
  datasets: { id: string; label: string; task: Task }[]
  onDatasetChange: (datasetId: string) => void
  task: Task
  busy?: boolean
  onTaskChange: (nextTask: Task) => void
}

type Mode = '1d' | '2d' | '3d'
type Chart1D = 'curve' | 'residuals' | 'pdp'
type Chart2D = 'heatmap' | 'contour' | 'regions' | 'scatter'
type Chart3D = 'surface' | 'scatter' | 'residuals'
type ReferenceRule = 'median' | 'mean' | 'mode' | 'row'

const CLASS_COLORS = ['#65e781', '#ffad42', '#fa4e91', '#51d1d0', '#a78bfa', '#fb923c']

export default function Explorer3D({
  result,
  round,
  onRoundChange,
  playing,
  onTogglePlay,
  selectedSample,
  onSelectSample,
  datasetId,
  datasets,
  onDatasetChange,
  task,
  busy = false,
  onTaskChange,
}: Explorer3DProps) {
  const numericFeatures = useMemo(
    () => result.summary.numeric_features ?? result.summary.feature_names,
    [result.summary.numeric_features, result.summary.feature_names]
  )

  // Pick top most important numeric features by default so 2D/3D surfaces show real structure!
  const rankedNumeric = useMemo(() => {
    const impOrder = result.feature_importance
      .map((f) => f.feature)
      .filter((f) => numericFeatures.includes(f))
    const rest = numericFeatures.filter((f) => !impOrder.includes(f))
    return [...impOrder, ...rest]
  }, [result.feature_importance, numericFeatures])

  const [mode, setMode] = useState<Mode>(numericFeatures.length >= 3 ? '3d' : numericFeatures.length >= 2 ? '2d' : '1d')
  const [xFeature, setXFeature] = useState(rankedNumeric[0] ?? '')
  const [yFeature, setYFeature] = useState(rankedNumeric[1] ?? rankedNumeric[0] ?? '')
  const [zFeature, setZFeature] = useState(rankedNumeric[2] ?? rankedNumeric[1] ?? rankedNumeric[0] ?? '')
  const [reference, setReference] = useState<ReferenceRule>('median')
  const [classIndex, setClassIndex] = useState(0)
  const [gridSize, setGridSize] = useState(26)
  const [chart1D, setChart1D] = useState<Chart1D>('curve')
  const [chart2D, setChart2D] = useState<Chart2D>(result.summary.task === 'classification' ? 'contour' : 'heatmap')
  const [chart3D, setChart3D] = useState<Chart3D>('surface')
  const [data, setData] = useState<ExploreResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    setXFeature(rankedNumeric[0] ?? '')
    setYFeature(rankedNumeric[1] ?? rankedNumeric[0] ?? '')
    setZFeature(rankedNumeric[2] ?? rankedNumeric[1] ?? rankedNumeric[0] ?? '')
    setClassIndex(0)
  }, [result.model_id, rankedNumeric])

  useEffect(() => {
    if (!result.model_id || !xFeature) return
    const controller = new AbortController()
    const fetchSlice = async () => {
      setLoading(true)
      setError('')
      try {
        const resp = await fetch(`${apiBaseUrl}/api/explore`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            model_id: result.model_id,
            mode,
            x_feature: xFeature,
            y_feature: yFeature,
            z_feature: zFeature,
            reference,
            reference_row_id: reference === 'row' ? selectedSample : null,
            grid_size: gridSize,
            class_index: classIndex,
            round,
          }),
          signal: controller.signal,
        })
        if (!resp.ok) throw new Error((await resp.json()).detail ?? 'Could not compute slice.')
        setData(await resp.json() as ExploreResult)
      } catch (err) {
        if (!controller.signal.aborted) {
          setError(err instanceof Error ? err.message : 'Slice computation failed.')
        }
      } finally {
        if (!controller.signal.aborted) setLoading(false)
      }
    }
    void fetchSlice()
    return () => controller.abort()
  }, [result.model_id, mode, xFeature, yFeature, zFeature, reference, selectedSample, gridSize, classIndex, round])

  const activeClassLabel = result.summary.task === 'classification'
    ? String(result.summary.classes[classIndex] ?? classIndex)
    : 'Predicted value'

  const render1D = () => {
    if (!data) return null
    const curveTraces: Data[] = [
      {
        x: data.x_grid,
        y: data.prediction_curve,
        type: 'scatter',
        mode: 'lines',
        name: `Final ensemble (${activeClassLabel})`,
        line: { color: '#65e781', width: 2.6, shape: 'hv' },
      },
      {
        x: data.x_grid,
        y: data.stage_curve,
        type: 'scatter',
        mode: 'lines',
        name: `Round ${round} step`,
        line: { color: '#fa4e91', width: 1.9, dash: 'dot', shape: 'hv' },
      },
      {
        x: data.points.x,
        y: data.task === 'classification'
          ? (data.points.prob ?? data.points.actual.map(() => 0))
          : data.points.actual.map(Number),
        customdata: data.points.sample_id,
        type: 'scatter',
        mode: 'markers',
        name: data.task === 'classification' ? 'Validation probability' : 'Actual target',
        marker: {
          color: data.points.residual.map((r) => (r >= 0 ? '#ffad42' : '#51d1d0')),
          size: 8,
          line: { color: '#0d1315', width: 1 },
        },
      },
    ]

    const stemTraces: Data[] = [
      {
        x: data.points.x,
        y: data.points.residual,
        customdata: data.points.sample_id,
        type: 'bar',
        name: data.task === 'classification' ? 'Pseudo-residual (1 − p_true)' : 'Residual (y − F(x))',
        marker: { color: data.points.residual.map((r) => (r >= 0 ? '#fa4e91' : '#51d1d0')) },
        opacity: 0.88,
      },
    ]

    const pdpTraces: Data[] = data.pdp_ice
      ? [
          ...data.pdp_ice.ice.map((curve, idx) => ({
            x: data.pdp_ice!.grid,
            y: curve,
            type: 'scatter' as const,
            mode: 'lines' as const,
            name: `Row ${data.pdp_ice!.sample_ids[idx]}`,
            line: { color: 'rgba(81,209,208,0.25)', width: 1.1 },
            showlegend: false,
            hoverinfo: 'skip' as const,
          })),
          {
            x: data.pdp_ice.grid,
            y: data.pdp_ice.pdp,
            type: 'scatter',
            mode: 'lines',
            name: 'PDP (average response)',
            line: { color: '#ffad42', width: 3.4 },
          },
        ]
      : []

    return (
      <section className="panel explorer-card separated-card">
        <div className="panel-title-row">
          <div>
            <h3>
              {chart1D === 'curve'
                ? '1D prediction & step function'
                : chart1D === 'residuals'
                  ? 'Residual / gradient stem plot'
                  : 'Partial dependence (PDP) & ICE curves'}
            </h3>
            <p>
              {chart1D === 'curve'
                ? `X: ${data.x_feature} · other features fixed at ${data.reference_rule}`
                : chart1D === 'residuals'
                  ? (data.task === 'classification' ? 'Signed error against true class probability' : 'Exact residual rᵢ = yᵢ − F(xᵢ)')
                  : 'Thin cyan lines: individual rows · thick amber line: marginalized average'}
            </p>
          </div>
          <div className="segmented-pills">
            <button className={chart1D === 'curve' ? 'active' : ''} onClick={() => setChart1D('curve')}>Step Curve</button>
            <button className={chart1D === 'residuals' ? 'active' : ''} onClick={() => setChart1D('residuals')}>Residual Stem</button>
            <button className={chart1D === 'pdp' ? 'active' : ''} onClick={() => setChart1D('pdp')}>PDP & ICE</button>
          </div>
        </div>
        {chart1D === 'curve' && (
          <PlotlyChart
            data={curveTraces}
            height={480}
            layout={{
              xaxis: { title: { text: data.x_feature } },
              yaxis: { title: { text: data.task === 'classification' ? `P(${activeClassLabel})` : result.summary.target } },
            }}
            onPointClick={onSelectSample}
          />
        )}
        {chart1D === 'residuals' && (
          <PlotlyChart
            data={stemTraces}
            height={480}
            layout={{
              xaxis: { title: { text: data.x_feature } },
              yaxis: { title: { text: data.task === 'classification' ? '1 − p_true' : 'Residual' } },
              bargap: 0.65,
            }}
            onPointClick={onSelectSample}
          />
        )}
        {chart1D === 'pdp' && (
          <PlotlyChart
            data={pdpTraces}
            height={480}
            layout={{
              xaxis: { title: { text: data.x_feature } },
              yaxis: { title: { text: data.task === 'classification' ? `Avg P(${activeClassLabel})` : 'Avg prediction' } },
            }}
          />
        )}
      </section>
    )
  }

  const render2D = () => {
    if (!data || !data.y_grid || !data.z_surface) return null
    const traces: Data[] = []
    if (chart2D === 'heatmap') {
      traces.push({
        x: data.x_grid,
        y: data.y_grid,
        z: data.z_surface,
        type: 'heatmap',
        colorscale: [
          [0, '#0f2537'],
          [0.32, '#167a7e'],
          [0.62, '#65e781'],
          [0.82, '#ffad42'],
          [1, '#fa4e91'],
        ],
        colorbar: { title: { text: activeClassLabel, font: { size: 9 } }, thickness: 12, len: 0.85 },
      })
    } else if (chart2D === 'contour' || chart2D === 'regions') {
      traces.push({
        x: data.x_grid,
        y: data.y_grid,
        z: chart2D === 'regions' && data.region_grid ? data.region_grid : data.z_surface,
        type: 'contour',
        contours: { coloring: 'heatmap', showlabels: chart2D === 'contour', labelfont: { size: 9, color: '#fff' } },
        colorscale: chart2D === 'regions'
          ? [[0, '#1e4631'], [0.5, '#6d2a49'], [1, '#6b4720']]
          : [[0, '#0f2537'], [0.35, '#198b78'], [0.68, '#ffad42'], [1, '#fa4e91']],
        colorbar: { title: { text: chart2D === 'regions' ? 'Class' : activeClassLabel, font: { size: 9 } }, thickness: 12, len: 0.85 },
      })
    }
    traces.push({
      x: data.points.x,
      y: data.points.y,
      customdata: data.points.sample_id,
      type: 'scatter',
      mode: 'markers',
      name: 'Validation samples',
      text: data.points.sample_id.map((id, i) => `Row ${id}<br>Actual: ${data.points.actual[i]}<br>Pred: ${data.points.predicted[i]}<br>Res: ${data.points.residual[i]}`),
      hoverinfo: 'text',
      marker: {
        size: data.points.sample_id.map((id) => (id === selectedSample ? 13 : 8)),
        color: data.points.residual,
        colorscale: [[0, '#51d1d0'], [0.5, '#f0f4f1'], [1, '#fa4e91']],
        line: {
          color: data.points.sample_id.map((id) => (id === selectedSample ? '#ffad42' : '#0b1214')),
          width: data.points.sample_id.map((id) => (id === selectedSample ? 2.8 : 1.1)),
        },
      },
    })

    return (
      <section className="panel explorer-card separated-card">
        <div className="panel-title-row">
          <div>
            <h3>2D {chart2D === 'contour' ? 'contour plot' : chart2D === 'regions' ? 'decision regions' : chart2D === 'scatter' ? 'feature scatter' : 'response heatmap'}</h3>
            <p>X: <b>{data.x_feature}</b> · Y: <b>{data.y_feature}</b> · remaining features fixed at <b>{data.reference_rule}</b></p>
          </div>
          <div className="segmented-pills">
            {(['heatmap', 'contour', ...(data.task === 'classification' ? ['regions'] : []), 'scatter'] as Chart2D[]).map((c) => (
              <button key={c} className={chart2D === c ? 'active' : ''} onClick={() => setChart2D(c)}>{c}</button>
            ))}
          </div>
        </div>
        <PlotlyChart
          data={traces}
          height={490}
          layout={{
            xaxis: { title: { text: data.x_feature } },
            yaxis: { title: { text: data.y_feature } },
          }}
          onPointClick={onSelectSample}
        />
      </section>
    )
  }

  const render3D = () => {
    if (!data || !data.y_grid || !data.z_surface) return null
    const traces: Data[] = []
    const isCls = data.task === 'classification'

    // Compute clean glass chamber axis style
    const sceneAxisStyle = (titleText: string, extra?: Record<string, unknown>) => ({
      title: { text: titleText, font: { size: 11, color: '#cfe0dc' } },
      gridcolor: '#2d3f42',
      zerolinecolor: '#3f575a',
      backgroundcolor: 'rgba(13, 21, 24, 0.72)',
      showbackground: true,
      tickfont: { size: 9, color: '#8ea39f' },
      ...(extra ?? {}),
    })

    if (chart3D === 'surface') {
      // Flat surface values for contour projection
      const zFlat = data.z_surface.flat()
      const zMin = isCls ? 0 : Math.min(...zFlat)
      const zMax = isCls ? 1 : Math.max(...zFlat)

      traces.push({
        x: data.x_grid,
        y: data.y_grid,
        z: data.z_surface,
        type: 'surface',
        name: isCls ? `P(class ${activeClassLabel})` : 'Predicted surface',
        colorscale: [
          [0, '#0f2537'],
          [0.25, '#197982'],
          [0.5, '#65e781'],
          [0.75, '#ffad42'],
          [1, '#fa4e91'],
        ],
        cmin: zMin,
        cmax: zMax,
        opacity: 0.92,
        lighting: { ambient: 0.62, diffuse: 0.78, specular: 0.4, roughness: 0.42, fresnel: 0.25 },
        contours: {
          z: {
            show: true,
            usecolormap: true,
            highlightcolor: '#ffffff',
            project: { z: true },
          },
          x: { show: true, color: 'rgba(255,255,255,0.12)', width: 1 },
          y: { show: true, color: 'rgba(255,255,255,0.12)', width: 1 },
        } as unknown as Record<string, unknown>,
        hovertemplate: `${data.x_feature}: %{x:.2f}<br>${data.y_feature}: %{y:.2f}<br>${activeClassLabel}: %{z:.3f}<extra></extra>`,
        colorbar: {
          title: { text: isCls ? `P(${activeClassLabel})` : 'ŷ', font: { size: 10, color: '#cfe0dc' } },
          thickness: 14,
          len: 0.75,
          tickfont: { size: 9, color: '#9eb0ad' },
        },
      } as unknown as Data)

      // Semi-transparent 0.5 decision threshold plane for classification
      if (isCls && data.x_grid.length >= 2 && data.y_grid.length >= 2) {
        traces.push({
          x: [data.x_grid[0], data.x_grid[data.x_grid.length - 1]],
          y: [data.y_grid[0], data.y_grid[data.y_grid.length - 1]],
          z: [[0.5, 0.5], [0.5, 0.5]],
          type: 'surface',
          name: 'Decision threshold (0.5)',
          showscale: false,
          opacity: 0.2,
          colorscale: [[0, '#ffffff'], [1, '#ffffff']],
          hoverinfo: 'skip',
        })
      }

      // Overlay validation samples colored by class (or residual for regression) with stems to the floor
      const ptsY = data.points.y ?? []
      const ptsZ = isCls
        ? (data.points.prob ?? data.points.actual.map(() => 0.5))
        : data.points.actual.map(Number)

      traces.push({
        x: data.points.x,
        y: ptsY,
        z: ptsZ,
        customdata: data.points.sample_id,
        type: 'scatter3d',
        mode: 'markers',
        name: 'Validation rows',
        text: data.points.sample_id.map((id, i) => `Row ${id}<br>Actual: ${data.points.actual[i]}<br>Pred: ${data.points.predicted[i]}<br>${isCls ? `P(${activeClassLabel}): ${ptsZ[i].toFixed(3)}` : `Res: ${data.points.residual[i]}`}`),
        hoverinfo: 'text',
        marker: {
          size: data.points.sample_id.map((id) => (id === selectedSample ? 9 : 5.5)),
          color: isCls
            ? data.points.actual.map((a) => {
                const idx = data.classes.findIndex((c) => String(c) === String(a))
                return CLASS_COLORS[Math.max(0, idx) % CLASS_COLORS.length]
              })
            : ptsZ,
          line: { color: '#0a0f11', width: 1.2 },
          opacity: 0.96,
        },
      })
    } else if (chart3D === 'scatter') {
      const ptsY = data.points.y ?? []
      const ptsZ = data.points.z ?? []

      if (isCls && data.classes.length > 0) {
        data.classes.forEach((cls, cIdx) => {
          const idxs: number[] = []
          data.points.actual.forEach((a, i) => {
            if (String(a) === String(cls)) idxs.push(i)
          })
          if (!idxs.length) return
          const col = CLASS_COLORS[cIdx % CLASS_COLORS.length]
          traces.push({
            x: idxs.map((i) => data.points.x[i]),
            y: idxs.map((i) => ptsY[i]),
            z: idxs.map((i) => ptsZ[i]),
            customdata: idxs.map((i) => data.points.sample_id[i]),
            type: 'scatter3d',
            mode: 'markers',
            name: `Class ${String(cls)}`,
            text: idxs.map((i) => `Row ${data.points.sample_id[i]}<br>Actual: ${String(cls)}<br>Pred: ${data.points.predicted[i]}<br>Error: ${data.points.residual[i]}`),
            hoverinfo: 'text',
            marker: {
              size: idxs.map((i) => (data.points.sample_id[i] === selectedSample ? 11 : 7)),
              color: col,
              opacity: 0.92,
              line: {
                color: idxs.map((i) => (data.points.sample_id[i] === selectedSample ? '#ffffff' : '#080d0f')),
                width: 1.2,
              },
            },
          })
        })
      } else {
        traces.push({
          x: data.points.x,
          y: ptsY,
          z: ptsZ,
          customdata: data.points.sample_id,
          type: 'scatter3d',
          mode: 'markers',
          name: 'Observations',
          text: data.points.sample_id.map((id, i) => `Row ${id}<br>Actual: ${data.points.actual[i]}<br>Pred: ${data.points.predicted[i]}`),
          hoverinfo: 'text',
          marker: {
            size: data.points.sample_id.map((id) => (id === selectedSample ? 11 : 7)),
            color: data.points.actual.map(Number),
            colorscale: [[0, '#51d1d0'], [0.5, '#ffad42'], [1, '#fa4e91']],
            colorbar: { title: { text: 'Target', font: { size: 9 } }, thickness: 12, len: 0.72 },
            line: { color: '#080d0f', width: 0.8 },
          },
        })
      }
    } else {
      // 3D Residual Landscape: floor reference plane + vertical error stems + glowing peaks!
      const ptsY = data.points.y ?? []
      const absErr = data.points.abs_error ?? data.points.residual.map(Math.abs)
      const maxErr = Math.max(0.05, ...absErr)

      // 1. Dark base floor plane at z = 0
      const xMin = Math.min(...data.points.x)
      const xMax = Math.max(...data.points.x)
      const yMin = Math.min(...ptsY)
      const yMax = Math.max(...ptsY)
      traces.push({
        x: [xMin, xMax],
        y: [yMin, yMax],
        z: [[0, 0], [0, 0]],
        type: 'surface',
        showscale: false,
        opacity: 0.25,
        colorscale: [[0, '#1e3538'], [1, '#1e3538']],
        hoverinfo: 'skip',
        name: 'Zero error floor',
      })

      // 2. Vertical glowing error stems (from z=0 up to |residual|)
      const stemX: (number | null)[] = []
      const stemY: (number | null)[] = []
      const stemZ: (number | null)[] = []
      data.points.x.forEach((xv, i) => {
        stemX.push(xv, xv, null)
        stemY.push(ptsY[i], ptsY[i], null)
        stemZ.push(0, absErr[i], null)
      })
      traces.push({
        x: stemX,
        y: stemY,
        z: stemZ,
        type: 'scatter3d',
        mode: 'lines',
        name: 'Error height stems',
        showlegend: false,
        hoverinfo: 'skip',
        line: { color: 'rgba(255,173,66,0.52)', width: 3 },
      })

      // 3. Peak markers sized and colored by error magnitude
      traces.push({
        x: data.points.x,
        y: ptsY,
        z: absErr,
        customdata: data.points.sample_id,
        type: 'scatter3d',
        mode: 'markers',
        name: 'Validation |residual|',
        text: data.points.sample_id.map((id, i) => `Row ${id}<br>Actual: ${data.points.actual[i]}<br>Pred: ${data.points.predicted[i]}<br>|Error|: ${absErr[i].toFixed(4)}`),
        hoverinfo: 'text',
        marker: {
          size: absErr.map((e) => Math.max(5.5, Math.min(13, 5.5 + (e / maxErr) * 7.5))),
          color: absErr,
          colorscale: [[0, '#65e781'], [0.45, '#ffad42'], [1, '#fa4e91']],
          cmin: 0,
          cmax: maxErr,
          line: { color: '#0a1011', width: 1 },
          colorbar: {
            title: { text: '|Error|', font: { size: 10, color: '#cfe0dc' } },
            thickness: 14,
            len: 0.75,
            tickfont: { size: 9, color: '#9eb0ad' },
          },
        },
      })
    }

    const zTitle = chart3D === 'scatter'
      ? (data.z_feature ?? 'Z')
      : chart3D === 'residuals'
        ? '|Residual|'
        : (isCls ? `P(${activeClassLabel})` : activeClassLabel)

    const camera = chart3D === 'scatter'
      ? { eye: { x: 1.75, y: 1.55, z: 1.1 }, center: { x: 0, y: 0, z: -0.05 } }
      : { eye: { x: 1.68, y: -1.68, z: 1.02 }, center: { x: 0, y: 0, z: -0.08 } }

    return (
      <section className="panel explorer-card separated-card">
        <div className="panel-title-row">
          <div>
            <h3>
              3D {chart3D === 'surface'
                ? (isCls ? `probability surface · Class ${activeClassLabel}` : 'response surface')
                : chart3D === 'residuals'
                  ? 'residual landscape (error stems)'
                  : 'feature scatter'}
            </h3>
            <p>
              Drag to orbit · Scroll to zoom · Defaults to top important features (non-axis features fixed at <b>{data.reference_rule}</b>)
            </p>
          </div>
          <div className="segmented-pills">
            {(['surface', 'scatter', 'residuals'] as Chart3D[]).map((c) => (
              <button key={c} className={chart3D === c ? 'active' : ''} onClick={() => setChart3D(c)}>
                {c === 'surface' ? 'Surface' : c === 'scatter' ? '3D Scatter' : 'Residuals'}
              </button>
            ))}
          </div>
        </div>
        <PlotlyChart
          data={traces}
          height={540}
          layout={{
            margin: { t: 10, r: 10, b: 10, l: 10 },
            legend: { x: 0.02, y: 0.98, bgcolor: 'rgba(10,16,18,0.72)', bordercolor: '#263436', borderwidth: 1 },
            scene: {
              bgcolor: 'rgba(8,13,15,0.2)',
              aspectmode: chart3D === 'scatter' ? 'cube' : 'manual',
              aspectratio: chart3D === 'scatter' ? undefined : { x: 1.25, y: 1.15, z: 0.78 },
              camera,
              xaxis: sceneAxisStyle(data.x_feature),
              yaxis: sceneAxisStyle(data.y_feature ?? ''),
              zaxis: sceneAxisStyle(
                zTitle,
                chart3D === 'surface' && isCls ? { range: [0, 1.05] } : chart3D === 'residuals' ? { rangemode: 'tozero' } : undefined
              ),
            },
          }}
          onPointClick={onSelectSample}
        />
        <div className="explorer-safeguard">
          <AlertTriangle size={13} />
          <span>
            This 3D plot visualizes a slice over <b>{chart3D === 'scatter' ? `${data.x_feature}, ${data.y_feature}, ${data.z_feature}` : `${data.x_feature}, ${data.y_feature}`}</b>; it is not the entire high-dimensional feature space ({result.summary.feature_names.length} total features). Grid: {gridSize}×{gridSize}.
          </span>
        </div>
      </section>
    )
  }

  return (
    <div className="module-stack">
      <div className="explorer-toolbar panel">
        <div className="mode-switch" role="tablist" aria-label="Visualization dimension">
          <button className={mode === '1d' ? 'active' : ''} onClick={() => setMode('1d')}><LineChart size={14} /> 1D</button>
          <button className={mode === '2d' ? 'active' : ''} onClick={() => setMode('2d')}><Grid2x2 size={14} /> 2D</button>
          <button className={mode === '3d' ? 'active' : ''} onClick={() => setMode('3d')}><Box size={14} /> 3D</button>
        </div>

        <label className="toolbar-select">
          <span><FileSpreadsheet size={11} /> Dataset</span>
          <select value={datasetId} disabled={busy} onChange={(e) => onDatasetChange(e.target.value)}>
            {datasets.map((d) => <option key={d.id} value={d.id}>{d.label}</option>)}
            {datasetId === 'custom' && <option value="custom">Custom CSV</option>}
          </select>
        </label>

        <label className="toolbar-select">
          <span><Layers3 size={11} /> Model type</span>
          <select value={task} disabled={busy} onChange={(e) => onTaskChange(e.target.value as Task)}>
            <option value="classification">Classifier</option>
            <option value="regression">Regressor</option>
          </select>
        </label>

        <label className="toolbar-select toolbar-round">
          <span>
            <button type="button" className="mini-play-btn" onClick={onTogglePlay} title={playing ? 'Pause round animation' : 'Play boosting rounds'}>
              {playing ? <Pause size={10} /> : <Play size={10} />}
            </button>
            Round {round} / {result.rounds.length}
          </span>
          <input
            type="range"
            min={1}
            max={Math.max(1, result.rounds.length)}
            value={round}
            onChange={(e) => onRoundChange(Number(e.target.value))}
          />
        </label>

        <label className="toolbar-select">
          <span>X axis</span>
          <select value={xFeature} onChange={(e) => setXFeature(e.target.value)}>
            {numericFeatures.map((f) => <option key={f} value={f}>{f}</option>)}
          </select>
        </label>

        {mode !== '1d' && (
          <label className="toolbar-select">
            <span>Y axis</span>
            <select value={yFeature} onChange={(e) => setYFeature(e.target.value)}>
              {numericFeatures.map((f) => <option key={f} value={f}>{f}</option>)}
            </select>
          </label>
        )}

        {mode === '3d' && chart3D === 'scatter' && (
          <label className="toolbar-select">
            <span>Z axis</span>
            <select value={zFeature} onChange={(e) => setZFeature(e.target.value)}>
              {numericFeatures.map((f) => <option key={f} value={f}>{f}</option>)}
            </select>
          </label>
        )}

        <label className="toolbar-select">
          <span><SlidersHorizontal size={11} /> Fixed features</span>
          <select value={reference} onChange={(e) => setReference(e.target.value as ReferenceRule)}>
            <option value="median">Median</option>
            <option value="mean">Mean</option>
            <option value="mode">Mode</option>
            <option value="row">Selected row ({selectedSample || '—'})</option>
          </select>
        </label>

        {result.summary.task === 'classification' && (
          <label className="toolbar-select">
            <span>Class</span>
            <select value={classIndex} onChange={(e) => setClassIndex(Number(e.target.value))}>
              {result.summary.classes.map((c, idx) => <option key={String(c)} value={idx}>Class {String(c)}</option>)}
            </select>
          </label>
        )}

        {mode !== '1d' && (
          <label className="toolbar-select">
            <span>Grid {gridSize}×{gridSize}</span>
            <input type="range" min={14} max={34} step={2} value={gridSize} onChange={(e) => setGridSize(Number(e.target.value))} />
          </label>
        )}

        {(loading || busy) && <span className="toolbar-status"><RefreshCw size={13} className="spin" /> {busy ? 'Training…' : 'Updating slice…'}</span>}
      </div>

      {error && <div className="error-banner">{error}</div>}
      {mode === '1d' && render1D()}
      {mode === '2d' && render2D()}
      {mode === '3d' && render3D()}
    </div>
  )
}
