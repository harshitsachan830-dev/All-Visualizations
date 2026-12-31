import { useEffect, useRef } from 'react'
import Plotly from 'plotly.js-dist-min'
import type { Config, Data, Layout } from 'plotly.js-dist-min'

interface PlotlyChartProps {
  data: Data[]
  layout?: Partial<Layout>
  config?: Partial<Config>
  className?: string
  height?: number | string
  onPointClick?: (sampleId: string) => void
}

const baseLayout: Partial<Layout> = {
  paper_bgcolor: 'rgba(0,0,0,0)',
  plot_bgcolor: 'rgba(11,18,20,0.65)',
  font: { family: 'DM Mono, ui-monospace, monospace', size: 10, color: '#9eb0ad' },
  margin: { t: 28, r: 18, b: 44, l: 50 },
  colorway: ['#65e781', '#fa4e91', '#ffad42', '#51d1d0', '#a78bfa', '#f97316'],
  hoverlabel: {
    bgcolor: '#0c1214',
    bordercolor: '#fa4e91',
    font: { family: 'DM Mono, ui-monospace, monospace', size: 10, color: '#eaf0ee' },
  },
  legend: {
    bgcolor: 'rgba(0,0,0,0)',
    font: { size: 9, color: '#a9b4b1' },
    orientation: 'h',
    y: 1.12,
    x: 0,
  },
  xaxis: {
    gridcolor: '#1d292b',
    zerolinecolor: '#2c3a3c',
    linecolor: '#2c3a3c',
    tickfont: { size: 9, color: '#82908e' },
    title: { font: { size: 10, color: '#b4c2bf' } },
  },
  yaxis: {
    gridcolor: '#1d292b',
    zerolinecolor: '#2c3a3c',
    linecolor: '#2c3a3c',
    tickfont: { size: 9, color: '#82908e' },
    title: { font: { size: 10, color: '#b4c2bf' } },
  },
}

const defaultConfig: Partial<Config> = {
  displayModeBar: true,
  displaylogo: false,
  responsive: true,
  modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
  toImageButtonOptions: {
    format: 'png',
    filename: 'gradient-boosting-chart',
    scale: 2,
  },
}

export default function PlotlyChart({
  data,
  layout,
  config,
  className = '',
  height = 320,
  onPointClick,
}: PlotlyChartProps) {
  const hostRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    const el = hostRef.current
    if (!el) return

    const mergedLayout: Partial<Layout> = {
      ...baseLayout,
      ...layout,
      xaxis: { ...baseLayout.xaxis, ...(layout?.xaxis ?? {}) },
      yaxis: { ...baseLayout.yaxis, ...(layout?.yaxis ?? {}) },
      legend: { ...baseLayout.legend, ...(layout?.legend ?? {}) },
      margin: { ...baseLayout.margin, ...(layout?.margin ?? {}) },
      autosize: true,
    }
    const mergedConfig: Partial<Config> = { ...defaultConfig, ...config }

    void Plotly.react(el, data, mergedLayout, mergedConfig)

    const plotlyEl = el as HTMLDivElement & {
      on?: (event: string, cb: (payload: { points?: { customdata?: unknown }[] }) => void) => void
      removeAllListeners?: (event: string) => void
    }
    if (onPointClick && typeof plotlyEl.on === 'function') {
      plotlyEl.on('plotly_click', (payload) => {
        const raw = payload.points?.[0]?.customdata
        if (raw !== undefined && raw !== null) onPointClick(String(raw))
      })
    }

    const observer = new ResizeObserver(() => {
      if (hostRef.current) {
        Plotly.Plots.resize(hostRef.current)
      }
    })
    observer.observe(el)

    return () => {
      observer.disconnect()
      if (typeof plotlyEl.removeAllListeners === 'function') {
        plotlyEl.removeAllListeners('plotly_click')
      }
    }
  }, [data, layout, config, onPointClick])

  useEffect(() => {
    return () => {
      if (hostRef.current) {
        Plotly.purge(hostRef.current)
      }
    }
  }, [])

  return (
    <div
      ref={hostRef}
      className={`plotly-host ${className}`}
      style={{ width: '100%', height: typeof height === 'number' ? `${height}px` : height }}
    />
  )
}
