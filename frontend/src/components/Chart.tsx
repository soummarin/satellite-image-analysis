import type { Data, Layout } from 'plotly.js-basic-dist-min'
import { useEffect, useRef } from 'react'



/** Plotly, loaded only on pages that draw a chart. */
export function Chart({ data, layout, label, height = 320 }: { data: Data[]; layout?: Partial<Layout>; label: string; height?: number }) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const node = ref.current
    let live = true
    let purge = () => {}
    void import('plotly.js-basic-dist-min').then(({ default: Plotly }) => {
      if (!live || !node) return
      const axis = { gridcolor: '#dbe3e0', zeroline: false, linecolor: '#16302b', ticks: 'outside' as const, tickcolor: '#16302b', automargin: true }
      void Plotly.newPlot(node, data, {
        height,
        margin: { l: 8, r: 16, t: 34, b: 48 },
        paper_bgcolor: 'transparent',
        plot_bgcolor: 'transparent',
        font: { family: 'Archivo Variable, sans-serif', size: 13, color: '#16302b' },
        legend: { orientation: 'h', x: 0, y: 1.02, yanchor: 'bottom' },
        hoverlabel: { bgcolor: '#16302b', font: { color: '#f8faf9' } },
        ...layout,
        xaxis: { ...axis, ...layout?.xaxis },
        yaxis: { ...axis, ...layout?.yaxis },
      }, { displayModeBar: false, responsive: true })
      purge = () => Plotly.purge(node)
    })
    return () => {
      live = false
      purge()
    }
  }, [data, layout, height])
  return (
    <div className="bg-sheet p-3">
      <div ref={ref} role="img" aria-label={label} style={{ height }} />
    </div>
  )
}
