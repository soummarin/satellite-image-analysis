import { useState } from 'react'
import { Link } from 'react-router-dom'
import { Origin, Page, Problem, Ready } from '../components/Bits'
import { Downloads } from '../components/Results'
import { api, previewUrl } from '../lib/api'
import { TASKS, modelName, percent, when, words } from '../lib/text'
import { useLoad } from '../lib/useLoad'

export function Reports() {
  const analyses = useLoad(api.analyses)
  const [error, setError] = useState<string | null>(null)
  async function remove(id: string) {
    if (!window.confirm('Delete this analysis and its files? This cannot be undone.')) return
    try {
      await api.remove(id)
      setError(null)
      analyses.reload()
    } catch (err) {
      setError((err as Error).message)
    }
  }
  return (
    <Page title="Reports" lead="Download any past analysis as a report, a map layer or a table.">
      {error && <Problem message={error} />}
      <Ready from={analyses} label="Loading analyses…">
        {(list) =>
          list.length === 0 ? (
            <div className="bg-sheet p-6">
              <p>There is nothing to export yet.</p>
              <Link to="/classification" className="action mt-4 inline-block">
                Classify an image
              </Link>
            </div>
          ) : (
            <ul>
              {list.map((a) => (
                <li key={a.id} className="border-rule grid gap-x-6 gap-y-3 border-t py-5 sm:grid-cols-[112px_1fr]">
                  <img src={previewUrl(a.images[0].id)} alt="" className="border-ink w-28 border" style={{ imageRendering: 'pixelated' }} />
                  <div>
                    <h2>
                      {TASKS[a.task]}
                      {a.result.label && `: ${words(a.result.label).toLowerCase()}, ${percent(a.result.confidence!)}`}
                      {a.result.changed_share !== undefined && `: ${percent(a.result.changed_share, 2)} changed`}
                    </h2>
                    <p className="text-quiet mb-3 text-sm">
                      <Origin origin={a.origin} />, {a.images.map((i) => i.name).join(' and ')}. {modelName(a.model)}. {when(a.created)}
                    </p>
                    <Downloads analysis={a} />
                    <button className="text-overprint mt-3 text-sm underline underline-offset-2" onClick={() => void remove(a.id)}>
                      Delete
                    </button>
                  </div>
                </li>
              ))}
            </ul>
          )
        }
      </Ready>
    </Page>
  )
}
