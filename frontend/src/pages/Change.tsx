import { useEffect, useState } from 'react'
import { Busy, Page, Problem, Ready } from '../components/Bits'
import { ImagePicker } from '../components/ImagePicker'
import { MapSheet } from '../components/MapSheet'
import { ModelPicker } from '../components/ModelPicker'
import { Provenance } from '../components/Results'
import { api, fileUrl, type ImageInfo, type TaskStatus } from '../lib/api'
import { percent } from '../lib/text'
import { useAnalysis } from '../lib/useAnalysis'
import { useLoad } from '../lib/useLoad'

function Workbench({ status }: { status: TaskStatus }) {
  const [before, setBefore] = useState<ImageInfo | null>(null)
  const [after, setAfter] = useState<ImageInfo | null>(null)
  const [problems, setProblems] = useState<string[] | null>(null)
  const [model, setModel] = useState(status.models[0]?.id ?? '')
  const [threshold, setThreshold] = useState(0.5)
  const { result, busy, error, run, clear } = useAnalysis()

  useEffect(() => {
    if (!before || !after) return
    let live = true
    api.compatibility(before.id, after.id).then(
      (c) => live && setProblems(c.problems),
      (e: Error) => live && setProblems([e.message]),
    )
    return () => {
      live = false
    }
  }, [before, after])

  const pick = (set: (i: ImageInfo | null) => void) => (i: ImageInfo | null) => {
    set(i)
    setProblems(null)
    clear()
  }
  const changed = result?.result.shares?.find((s) => s.label === 'Change')
  return (
    <div className="grid gap-8 lg:grid-cols-[320px_1fr]">
      <form className="space-y-6"
        onSubmit={(e) => (e.preventDefault(), void run(() => api.change(before!.id, after!.id, model, threshold)))}>
        <ImagePicker label="Before" image={before} onImage={pick(setBefore)} />
        <ImagePicker label="After" image={after} onImage={pick(setAfter)} />
        {problems && (
          <p role="status" className={`border-l-4 pl-4 ${problems.length ? 'border-overprint' : 'border-water'}`}>
            {problems.length ? `These images cannot be compared: ${problems.join('; ')}.` : 'The images share the same grid and bands.'}
          </p>
        )}
        <ModelPicker status={status} value={model} onChange={(m) => (setModel(m), clear())} />
        <label className="block">
          Mark as change from probability {threshold.toFixed(2)}
          <input type="range" className="accent-overprint mt-1 w-full" min={0.1} max={0.9} step={0.05} value={threshold}
            onChange={(e) => setThreshold(Number(e.target.value))} />
        </label>
        <button className="action w-full" disabled={!model || busy || !problems || problems.length > 0}>
          Find changes
        </button>
      </form>
      <div>
        {busy && <Busy>Comparing the two dates…</Busy>}
        {error && <Problem message={error} />}
        {!before && !after && <p className="bg-sheet prose-line p-6">Open two images of the same place. They must share one pixel grid, which is checked before anything runs.</p>}
        {(before || after) && !busy && (
          <div className="grid gap-6 md:grid-cols-2">
            {before && <MapSheet image={before} title="Before" />}
            {after && (
              <MapSheet image={after} title="After"
                layers={result ? [
                  { name: 'Changes', src: fileUrl(result.id, 'overlay.png') },
                  { name: 'Probability', src: fileUrl(result.id, 'probability.png') },
                  { name: 'Uncertainty', src: fileUrl(result.id, 'uncertainty.png') },
                ] : []} />
            )}
          </div>
        )}
        {result && (
          <>
            <p className="prose-line mt-6 text-lg">
              {percent(result.result.changed_share!, 2)} of pixels are flagged as changed
              {changed?.area_km2 !== undefined && `, ${changed.area_km2.toFixed(3)} km² in ${result.result.regions} regions`}.
            </p>
            <Provenance analysis={result} />
          </>
        )}
      </div>
    </div>
  )
}

export function Change() {
  const models = useLoad(api.models)
  return (
    <Page title="Change detection" lead="Compare two dates of the same place. The result marks candidates for change, because seasons, haze and light also alter an image.">
      <Ready from={models} label="Checking which models are trained…">
        {(tasks) => <Workbench status={tasks.find((t) => t.task === 'change_detection')!} />}
      </Ready>
    </Page>
  )
}
