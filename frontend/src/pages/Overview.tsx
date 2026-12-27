import { Link } from 'react-router-dom'
import { Page, Ready, Scroll, Section } from '../components/Bits'
import { MapSheet } from '../components/MapSheet'
import { api, fileUrl } from '../lib/api'
import { TASKS, metric, modelName, percent, when, words } from '../lib/text'
import { useLoad } from '../lib/useLoad'

const PATHS = { classification: '/classification', segmentation: '/segmentation', change_detection: '/change' }
const PURPOSE = {
  classification: 'Names the land cover of a 640 m patch, or of every patch in a larger scene.',
  segmentation: 'Draws a land-cover map with one class per pixel.',
  change_detection: 'Finds what differs between two dates and measures its area.',
}

/** An ensemble reuses networks already counted, so the two are named apart. */
const modelCount = (models: { members?: number }[]) => {
  const ensembles = models.filter((m) => (m.members ?? 1) > 1).length
  return `${models.length - ensembles} networks` + (ensembles ? `, ${ensembles} ensembles` : '')
}

export function Overview() {
  const models = useLoad(api.models)
  const datasets = useLoad(api.datasets)
  const analyses = useLoad(api.analyses)
  const experiments = useLoad(api.experiments)
  const latest = analyses.data?.[0]
  return (
    <Page title="Read land cover from Sentinel‑2, with the uncertainty in view"
      lead="TerraScope classifies multispectral satellite images with trained models. Uncertainty estimates were tested on clear European images and fail under simulated cloud. Every score below comes from a stored experiment.">
      <div className="grid gap-10 lg:grid-cols-[1fr_minmax(300px,420px)]">
        <div>
          <Ready from={models} label="Checking which models are trained…">
            {(tasks) => (
              <table>
                <thead>
                  <tr>
                    <th>Analysis</th>
                    <th>Status</th>
                    <th className="max-sm:hidden">Leading model on validation data</th>
                  </tr>
                </thead>
                <tbody>
                  {tasks.map((t) => {
                    const best = t.models[0]
                    return (
                      <tr key={t.task}>
                        <td className="py-3!">
                          <Link to={PATHS[t.task]} className="text-water font-semibold underline underline-offset-2">
                            {TASKS[t.task]}
                          </Link>
                          <p className="text-quiet max-w-[38ch] text-sm">{PURPOSE[t.task]}</p>
                        </td>
                        <td className="py-3! whitespace-nowrap">{t.status === 'ready' ? modelCount(t.models) : 'Not trained'}</td>
                        <td className="py-3! max-sm:hidden">
                          {best?.test ? (
                            <>
                              {modelName(best)}
                              <p className="text-quiet text-sm">
                                Test set: {Object.entries(best.test).map(([k, v]) => `${metric(k)} ${v.toFixed(3)}`).join(', ')}
                                {best.members > 1 && ' (mean of its members)'}
                              </p>
                            </>
                          ) : (
                            <span className="text-quiet">No result until a model is trained</span>
                          )}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            )}
          </Ready>
          <Section title="Experiments on record">
            <Ready from={experiments} label="Reading experiment results…">
              {({ runs, summaries }) => {
                const c = summaries.classification
                const p = summaries.pseudo_labels
                if (!runs.length && !p) return <p>No experiments are stored yet. Results appear here after the first training run.</p>
                return (
                  <div className="prose-line space-y-3">
                    <p>
                      {runs.length} completed training runs, {Math.round(runs.reduce((s, r) => s + r.train_seconds, 0) / 60)} minutes of training in total.
                      {c?.scope === 'reduced' &&
                        ` They use a reduced budget: ${c.train_samples.toLocaleString('en')} training patches for ${c.epochs} epochs, scored on all ${c.test_samples.toLocaleString('en')} test patches.`}
                    </p>
                    {p && (
                      <p>
                        On {p.tiles} expert-labelled tiles, published Dynamic World predictions match the experts on {percent(p.agreement.value)} of pixels.
                      </p>
                    )}
                    <Link to="/laboratory" className="text-water underline underline-offset-2">
                      Compare the experiments
                    </Link>
                  </div>
                )
              }}
            </Ready>
          </Section>
        </div>
        <aside>
          <h2 className="mb-3">Latest analysis</h2>
          <Ready from={analyses} label="Looking for recent analyses…">
            {(list) =>
              !latest ? (
                <div className="bg-sheet p-6">
                  <p>Nothing analysed yet.</p>
                  <Link to="/classification" className="action mt-4 inline-block">
                    Classify an image
                  </Link>
                </div>
              ) : (
                <>
                  <MapSheet image={latest.images.at(-1)!}
                    layers={latest.files.includes('overlay.png') ? [{ name: 'Prediction', src: fileUrl(latest.id, 'overlay.png') }] : []} />
                  <ul className="mt-3">
                    {list.slice(0, 5).map((a) => (
                      <li key={a.id} className="border-rule flex justify-between gap-4 border-b py-1.5 text-sm">
                        <span>
                          {TASKS[a.task]}, {a.images[0].name}
                          {a.result.label && `: ${words(a.result.label).toLowerCase()}`}
                        </span>
                        <span className="text-quiet whitespace-nowrap">{when(a.created)}</span>
                      </li>
                    ))}
                  </ul>
                </>
              )
            }
          </Ready>
        </aside>
      </div>
      <Section title="Datasets" note="Each dataset is used only for the task its labels support.">
        <Ready from={datasets} label="Loading datasets…">
          {(rows) => (
            <Scroll>
              <table className="min-w-[760px] text-sm">
                <thead>
                  <tr>
                    <th>Dataset</th>
                    <th>Used for</th>
                    <th>Who made the labels</th>
                    <th>Limits</th>
                    <th>Licence</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((d) => (
                    <tr key={d.key}>
                      <td>
                        <a href={d.source}>{d.title}</a>
                      </td>
                      <td>{d.task}</td>
                      <td>{d.label_origin}</td>
                      <td>{d.limits}</td>
                      <td>{d.licence}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Scroll>
          )}
        </Ready>
      </Section>
    </Page>
  )
}
