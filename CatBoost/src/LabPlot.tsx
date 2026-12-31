import { useEffect, useRef, useState } from 'react'
import Plotly from 'plotly.js-dist-min'

export type Trace = Record<string, unknown>
export const blue = '#235dad'
export const teal = '#087f83'
export const orange = '#ae4d17'
export const scale = [[0, '#eef5ff'], [.45, '#5484c9'], [1, '#152b65']]

export function LabPlot({ title, note, tip, traces, layout = {}, onPoint }: {
  title: string; note: string; tip?: string; traces: Trace[]; layout?: Trace; onPoint?: (row: number) => void
}) {
  const chart = useRef<HTMLDivElement>(null)
  const [error, setError] = useState('')
  const onPointRef = useRef(onPoint)
  onPointRef.current = onPoint
  useEffect(() => {
    const node = chart.current
    if (!node) return
    function select(event: { points: { customdata?: unknown }[] }) {
      const row = event.points[0]?.customdata
      if (typeof row === 'number') onPointRef.current?.(row)
    }
    const observer = new ResizeObserver(() => { if (node.isConnected && node.dataset.ready) void Promise.resolve(Plotly.Plots.resize(node)).catch(() => {}) })
    observer.observe(node)
    node.addEventListener('keydown', keyboard)
    function keyboard(event: KeyboardEvent) {
      if (event.key === 'Escape' && document.fullscreenElement) void document.exitFullscreen()
    }
    node.dataset.ready = ''
    const register = () => node.on?.('plotly_click', select)
    node.addEventListener('plot-ready', register, { once: true })
    return () => {
      observer.disconnect()
      node.removeEventListener('plot-ready', register)
      node.removeEventListener('keydown', keyboard)
      Plotly.purge(node)
    }
  }, [])
  useEffect(() => {
    const node = chart.current
    if (!node) return
    let active = true
    Plotly.react(node, traces, {
      autosize: true, paper_bgcolor: '#fff', plot_bgcolor: '#fff',
      font: { family: 'system-ui, sans-serif', size: 14, color: '#12243a' },
      colorway: [blue, orange, teal, '#743a95'],
      modebar: { color: '#46536a', activecolor: '#4328d1', bgcolor: '#fff' },
      margin: { l: 76, r: 44, t: 32, b: 78 },
      legend: { orientation: 'h', y: 1.13 },
      hoverlabel: { bgcolor: '#12243a', font: { color: '#fff', size: 14 } },
      uirevision: title, ...layout,
    }, { responsive: true, displaylogo: false, toImageButtonOptions: { format: 'png', scale: 2 } })
      .then(() => {
        if (!active) return
        setError('')
        if (!node.dataset.ready) { node.dataset.ready = 'true'; node.dispatchEvent(new Event('plot-ready')) }
      })
      .catch(() => { if (active) setError('This plot could not render. Try its 2D companion or download the chart data.') })
    return () => { active = false }
  }, [title, traces, layout])
  const tableTrace = traces.find((trace) => Array.isArray(trace.x) && Array.isArray(trace.y) &&
    (trace.x as unknown[]).length === (trace.y as unknown[]).length && trace.type !== 'heatmap' && trace.type !== 'surface')
  const tableX = tableTrace?.x as unknown[] | undefined
  const tableY = tableTrace?.y as unknown[] | undefined
  const tableZ = Array.isArray(tableTrace?.z) ? tableTrace.z as unknown[] : undefined
  function download(format: 'json' | 'csv') {
    function csvCell(value: unknown) {
      let str = value == null ? '' : String(value)
      if (typeof value === 'string' && /^[=+@\-\t\r]/.test(str)) str = "'" + str
      return '"' + str.replaceAll('"', '""') + '"'
    }
    const rows: unknown[][] = [['series', 'x', 'y', 'z']]
    if (format === 'csv') for (const trace of traces) {
      const xs = Array.isArray(trace.x) ? trace.x : []
      const ys = Array.isArray(trace.y) ? trace.y : []
      const zs = Array.isArray(trace.z) ? trace.z : []
      if (Array.isArray(zs[0])) {
        zs.forEach((row, j) => row.forEach((value: unknown, i: number) => rows.push([trace.name ?? title, xs[i], ys[j], value])))
      } else {
        for (let i = 0; i < Math.max(xs.length, ys.length, zs.length); i++) {
          rows.push([trace.name ?? title, xs[i], ys[i], zs[i]])
        }
      }
    }
    const body = format === 'json' ? JSON.stringify({ title, note, traces, layout }, null, 2)
      : rows.map((row) => row.map(csvCell).join(',')).join('\r\n')
    const url = URL.createObjectURL(new Blob([body], { type: format === 'json' ? 'application/json' : 'text/csv;charset=utf-8' }))
    const link = document.createElement('a')
    link.href = url
    link.download = title.toLowerCase().replace(/[^a-z0-9]+/g, '-') + '.' + format
    link.click()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }
  return <section className="lab-card">
    <div className="lab-card-header"><div><h2>{title}</h2><p><strong>What this shows</strong> · {note}</p>{tip && <p className="lab-chart-tip"><strong>Try this</strong> · {tip}</p>}</div>
      <div className="lab-actions"><button className="button-secondary" onClick={() => download('json')}>JSON</button>
        {traces.some((trace) => Array.isArray(trace.x) || Array.isArray(trace.y)) &&
          <button className="button-secondary" onClick={() => download('csv')}>CSV</button>}
        <button className="button-secondary" onClick={(event) => { if (document.fullscreenElement) void document.exitFullscreen(); else void event.currentTarget.closest('section')?.requestFullscreen?.() }}>Fullscreen</button></div>
    </div>
    {error && <p role="alert" className="lab-error">{error}</p>}
    <div className="lab-canvas" ref={chart} role="group" aria-label={title} />
    {tableX && tableY && <details className="lab-plot-data">
      <summary>Read plotted values</summary>
      <p>First series, up to 30 points. The JSON download includes full values and axis labels.</p>
      <table><thead><tr><th scope="col">X</th><th scope="col">Y</th>{tableZ && <th scope="col">Z</th>}</tr></thead>
        <tbody>{tableX.slice(0, 30).map((value, i) => <tr key={i}><td>{String(value ?? '—')}</td><td>{String(tableY[i] ?? '—')}</td>{tableZ && <td>{String(tableZ[i] ?? '—')}</td>}</tr>)}</tbody>
      </table>
    </details>}
  </section>
}

declare global {
  interface HTMLDivElement {
    on?: (name: string, listener: (event: { points: { customdata?: unknown }[] }) => void) => void
  }
}
