import { useMemo, useState } from 'react'
import { Page, Ready, Scroll, Section } from '../components/Bits'
import { Chart } from '../components/Chart'
import { api, type Experiments, type StudyModel, type Summaries } from '../lib/api'
import { arch, bandSet, mean, percent, words } from '../lib/text'
import { SERIES } from '../lib/series'
import { useLoad } from '../lib/useLoad'

type Classification = NonNullable<Summaries['classification']>
const plus = (v: number) => `${v >= 0 ? '+' : '−'}${Math.abs(v * 100).toFixed(1)}`
const initName = (key: string) => (key === 'scratch' ? 'from scratch' : 'pretrained')

function Models({ study }: { study: Classification }) {
  const chart = useMemo(() => {
    const names = [...new Set(study.models.map((m) => arch(m.arch)))]
    return {
      data: ['rgb', 'ms'].map((bands, i) => {
        const rows = study.models.filter((m) => m.bands === bands && m.init === 'scratch')
        return {
          type: 'scatter' as const, mode: 'markers' as const, name: bandSet(bands),
          x: rows.flatMap((m) => m.macro_f1.values),
          y: rows.flatMap((m) => m.macro_f1.values.map(() => names.indexOf(arch(m.arch)) + (i ? 0.13 : -0.13))),
          marker: { color: SERIES[i], size: 11, symbol: i ? ('circle' as const) : ('diamond' as const), line: { color: '#f8faf9', width: 1.5 } },
          hovertemplate: `${bandSet(bands)}, macro F1 %{x:.3f}<extra></extra>`,
        }
      }),
      layout: {
        yaxis: { tickvals: names.map((_, i) => i), ticktext: names, range: [names.length - 0.5, -0.5], showgrid: false },
        xaxis: { title: { text: 'Macro F1 on the test set, one mark per seed' } },
      },
    }
  }, [study])
  return (
    <>
      <Chart {...chart} height={300} label="Macro F1 by architecture and input bands" />
      <Scroll>
        <table className="mt-4 min-w-[640px]">
          <thead>
            <tr>
              <th>Model</th>
              <th>Input</th>
              <th>Macro F1</th>
              <th>Accuracy</th>
              <th>Seeds</th>
              <th>Parameters</th>
            </tr>
          </thead>
          <tbody>
            {[...study.models].sort((a, b) => b.macro_f1.mean - a.macro_f1.mean).map((m) => (
              <tr key={m.arch + m.bands + m.init}>
                <td>
                  {arch(m.arch)}, {initName(m.init)}
                </td>
                <td>{bandSet(m.bands)}</td>
                <td>
                  {m.macro_f1.mean.toFixed(3)} {m.macro_f1.std !== null && `± ${m.macro_f1.std.toFixed(3)}`}
                </td>
                <td>{percent(m.accuracy.mean)}</td>
                <td>{m.seeds}</td>
                <td>{(m.parameters / 1e6).toFixed(1)} M</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Scroll>
    </>
  )
}

function Comparisons({ study }: { study: Classification }) {
  const label = (key: string) => {
    const [a, b, init] = key.split('/')
    return `${arch(a)}, ${bandSet(b)}${init === 'scratch' ? '' : ', pretrained'}`
  }
  return (
    <Scroll>
      <table className="min-w-[640px]">
        <thead>
          <tr>
            <th>From</th>
            <th>To</th>
            <th>Change in macro F1, points</th>
            <th>95% interval</th>
            <th>Reading</th>
          </tr>
        </thead>
        <tbody>
          {study.comparisons.map((c) => (
            <tr key={c.from + c.to}>
              <td>{label(c.from)}</td>
              <td>{label(c.to)}</td>
              <td className="font-semibold">{plus(c.difference)}</td>
              <td>
                {plus(c.low)} to {plus(c.high)}
              </td>
              <td>{c.conclusive ? (c.difference > 0 ? 'Better' : 'Worse') : 'Inconclusive'}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Scroll>
  )
}

function Confusion({ study }: { study: Classification }) {
  const [index, setIndex] = useState(0)
  const model: StudyModel = study.models[index]
  const classes = Object.keys(model.per_class_f1)
  return (
    <>
      <label>
        Model{' '}
        <select className="field max-w-sm" value={index} onChange={(e) => setIndex(Number(e.target.value))}>
          {study.models.map((m, i) => (
            <option key={i} value={i}>
              {arch(m.arch)}, {bandSet(m.bands)}, {initName(m.init)}
            </option>
          ))}
        </select>
      </label>
      <Scroll>
        <table className="mt-4 min-w-[860px] table-fixed text-sm">
          <thead>
            <tr>
              <th className="w-40">True class</th>
              {classes.map((c) => (
                <th key={c} className="hyphens-auto pr-1! text-center">
                  {words(c)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {model.confusion.map((row, i) => {
              const total = row.reduce((a, b) => a + b, 0)
              return (
                <tr key={classes[i]}>
                  <th scope="row" className="border-rule!">
                    {words(classes[i])}
                  </th>
                  {row.map((n, j) => {
                    const share = n / total
                    return (
                      <td key={j} className="border-sheet! border-2! p-1! text-center"
                        title={`${percent(share)} of ${words(classes[i]).toLowerCase()} called ${words(classes[j]).toLowerCase()}`}
                        style={{ background: `color-mix(in oklab, #2f6f9f ${Math.round(share * 100)}%, #edf2f0)`, color: share > 0.45 ? '#f8faf9' : undefined }}>
                        {share >= 0.005 ? Math.round(share * 100) : ''}
                      </td>
                    )
                  })}
                </tr>
              )
            })}
          </tbody>
        </table>
      </Scroll>
    </>
  )
}

const METHODS: Record<string, string> = {
  single: 'Single model',
  temperature_scaled: 'Single, temperature scaled',
  mc_dropout: 'Monte Carlo dropout',
  ensemble: 'Deep ensemble',
}

function Uncertainty({ study }: { study: NonNullable<Summaries['uncertainty']> }) {
  const { reliability, risk } = useMemo(() => {
    const picks = ['single', 'ensemble', 'temperature_scaled'].map((k) => [k, study.methods[k]] as const)
    return {
      reliability: {
        data: [
          { type: 'scatter' as const, mode: 'lines' as const, x: [0, 1], y: [0, 1], name: 'Perfectly calibrated', line: { color: '#52655f', dash: 'dot' as const, width: 1.5 }, hoverinfo: 'skip' as const },
          ...picks.map(([k, m], i) => {
            const r = (m.reliability ?? m.example?.reliability)!
            const keep = r.count.map((n, j) => (n >= 20 ? j : -1)).filter((j) => j >= 0)
            return { type: 'scatter' as const, mode: 'lines+markers' as const, name: METHODS[k], x: keep.map((j) => r.confidence[j]), y: keep.map((j) => r.accuracy[j]), line: { color: SERIES[i], width: 2 }, marker: { size: 8 }, hovertemplate: 'said %{x:.0%}, right %{y:.0%}<extra></extra>' }
          }),
        ],
        layout: { xaxis: { title: { text: 'Model probability' }, tickformat: '.0%' }, yaxis: { title: { text: 'Share actually right' }, tickformat: '.0%' } },
      },
      risk: {
        data: picks.slice(0, 2).map(([k, m], i) => {
          const r = (m.risk_coverage ?? m.example?.risk_coverage)!
          return { type: 'scatter' as const, mode: 'lines' as const, name: METHODS[k], x: r.coverage, y: r.risk, line: { color: SERIES[i], width: 2 }, hovertemplate: 'keep %{x:.0%}, %{y:.1%} wrong<extra></extra>' }
        }),
        layout: { xaxis: { title: { text: 'Share of predictions kept, most certain first' }, tickformat: '.0%' }, yaxis: { title: { text: 'Error rate' }, tickformat: '.0%', rangemode: 'tozero' as const } },
      },
    }
  }, [study])
  return (
    <>
      <div className="grid gap-6 lg:grid-cols-2">
        <Chart {...reliability} label="Reliability diagram" height={360} />
        <Chart {...risk} label="Error rate against share of predictions kept" height={360} />
      </div>
      <Scroll>
        <table className="mt-4 min-w-[640px]">
          <thead>
            <tr>
              <th>Method</th>
              <th>Accuracy</th>
              <th>Calibration error</th>
              <th>Negative log likelihood</th>
              <th>Chance that an error looks less certain than a hit</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(study.methods).map(([k, m]) => (
              <tr key={k}>
                <td>{METHODS[k]}</td>
                <td>{percent(mean(m.accuracy))}</td>
                <td>{percent(m.ece ? m.ece.mean : m.reliability!.ece)}</td>
                <td>{mean(m.nll).toFixed(3)}</td>
                <td>{percent(mean(m.error_auroc))}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Scroll>
    </>
  )
}

function Clouds({ study }: { study: NonNullable<Summaries['clouds']> }) {
  const chart = useMemo(() => ({
    data: ['rgb', 'ms'].map((b, i) => {
      const rows = study.bands[b].results
      return { type: 'scatter' as const, mode: 'lines+markers' as const, name: bandSet(b), x: rows.map((r) => r.cover), y: rows.map((r) => r.macro_f1.mean), error_y: { type: 'data' as const, array: rows.map((r) => r.macro_f1.std ?? 0), thickness: 1.5, width: 4 }, line: { color: SERIES[i], width: 2 }, marker: { size: 9, symbol: i ? 'circle' : 'diamond' }, hovertemplate: '%{x:.0%} cloud, macro F1 %{y:.3f}<extra></extra>' }
    }),
    layout: { xaxis: { title: { text: 'Simulated cloud cover' }, tickformat: '.0%' }, yaxis: { title: { text: 'Macro F1' }, rangemode: 'tozero' as const } },
  }), [study])
  return <Chart {...chart} label="Macro F1 against simulated cloud cover" height={340} />
}

function Filtering({ study }: { study: NonNullable<Summaries['pseudo_labels']> }) {
  const chart = useMemo(() => {
    const line = (name: string, y: number[], i: number) => ({ type: 'scatter' as const, mode: 'lines+markers' as const, name, x: study.filtering.map((f) => f.threshold), y, line: { color: SERIES[i], width: 2 }, marker: { size: 8 }, hovertemplate: `${name} %{y:.1%}<extra></extra>` })
    return {
      data: [
        line('Agreement with experts', study.filtering.map((f) => f.agreement), 0),
        line('All pixels kept', study.filtering.map((f) => f.kept), 1),
        line('Shrub and scrub pixels kept', study.filtering.map((f) => f.kept_by_class.ShrubScrub), 2),
      ],
      layout: { xaxis: { title: { text: 'Lowest probability accepted' } }, yaxis: { tickformat: '.0%', range: [0, 1.03] } },
    }
  }, [study])
  return <Chart {...chart} label="Agreement and pixels kept against confidence threshold" height={360} />
}

function Runs({ runs }: { runs: Experiments['runs'] }) {
  return (
    <details>
      <summary className="text-water">Show all {runs.length} runs</summary>
      <Scroll>
        <table className="mt-3 min-w-[760px] text-sm">
          <thead>
            <tr>
              <th>Run</th>
              <th>Split</th>
              <th>Validation macro F1</th>
              <th>Test macro F1</th>
              <th>Training</th>
              <th>Device</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((r) => (
              <tr key={r.run_id}>
                <td className="break-all">{r.run_id}</td>
                <td>{r.split}</td>
                <td>{Number(r.val_macro_f1).toFixed(3)}</td>
                <td>{r.test_macro_f1 == null ? 'Not opened' : Number(r.test_macro_f1).toFixed(3)}</td>
                <td>{(r.train_seconds / 60).toFixed(1)} min</td>
                <td>{r.device}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Scroll>
    </details>
  )
}

export default function Laboratory() {
  const experiments = useLoad(api.experiments)
  return (
    <Page title="Laboratory" lead="Completed experiments, read from the stored runs. Segmentation and change detection have none yet. Intervals resample 50 km map blocks, so they reflect places and not single patches.">
      <Ready from={experiments} label="Reading experiment results…">
        {({ runs, summaries: { classification: c, uncertainty: u, clouds, pseudo_labels: p, leakage_shared_patches: shared } }) => (
          <>
            {!runs.length && !p && <p className="bg-sheet p-6">No experiments are stored yet. Run <code>python scripts/run_matrix.py</code>, then <code>python scripts/analyse.py</code>.</p>}
            {c && (
              <>
                {c.scope === 'reduced' && (
                  <p className="border-ochre prose-line border-l-4 pl-4">
                    Reduced-budget study: {c.train_samples.toLocaleString('en')} training patches for {c.epochs} epochs on a CPU. All models had the same budget. Longer training may change both the scores and the ranking.
                  </p>
                )}
                <Section title="Classification models" note={`Scored on ${c.test_samples.toLocaleString('en')} patches in ${c.test_blocks} map blocks. Patch centres lie about 5 km or more from training data.`}>
                  <Models study={c} />
                </Section>
                <Section title="Which differences hold up" note="A difference counts only when its interval excludes zero.">
                  <Comparisons study={c} />
                </Section>
                {c.leakage && (
                  <Section title="How optimistic is a random split?">
                    <p className="prose-line">
                      ResNet18 scores {c.leakage.random.macro_f1.mean.toFixed(3)} with a random split and {c.leakage.spatial.macro_f1.mean.toFixed(3)} with the spatial split, on different test sets.
                      {shared && ` On the ${shared.patches.toLocaleString('en')} test patches both splits share, the gap is ${plus(shared.random_minus_spatial.difference)} points (95% interval ${plus(shared.random_minus_spatial.low)} to ${plus(shared.random_minus_spatial.high)}). Neighbouring patches in training explain part of it.`}
                    </p>
                  </Section>
                )}
                <Section title="Which classes get confused" note="Percent of each true class, over all seeds.">
                  <Confusion study={c} />
                </Section>
              </>
            )}
            {u && (
              <Section title="Does uncertainty find the errors?" note={`Clear images only. ${arch(u.arch)}, ${bandSet(u.bands)}, ${u.members} seeds.`}>
                <Uncertainty study={u} />
              </Section>
            )}
            {clouds && (
              <Section title="Simulated cloud" note={`${clouds.note} Mean of three single ResNet18 networks. The ensemble and real cloud were not tested.`}>
                <Clouds study={clouds} />
              </Section>
            )}
            {p && (
              <Section title="Can Dynamic World predictions replace human labels?"
                note={`On ${p.tiles} expert tiles they agree on ${percent(p.agreement.value)} of pixels (95% interval ${percent(p.agreement.low)} to ${percent(p.agreement.high)}). Keeping only confident pixels raises agreement but removes the hard classes.`}>
                <Filtering study={p} />
              </Section>
            )}
            {runs.length > 0 && (
              <Section title="Run log">
                <Runs runs={runs} />
              </Section>
            )}
          </>
        )}
      </Ready>
    </Page>
  )
}
