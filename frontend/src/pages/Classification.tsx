import { useState } from 'react'
import { Busy, Page, Problem, Ready } from '../components/Bits'
import { ImagePicker } from '../components/ImagePicker'
import { MapSheet } from '../components/MapSheet'
import { ModelPicker } from '../components/ModelPicker'
import { Provenance, Shares } from '../components/Results'
import { api, fileUrl, type Analysis, type Example, type ImageInfo, type TaskStatus } from '../lib/api'
import { percent, words } from '../lib/text'
import { useAnalysis } from '../lib/useAnalysis'
import { useLoad } from '../lib/useLoad'

export function Verdict({ analysis }: { analysis: Analysis }) {
  const r = analysis.result
  const unsure = (r.entropy ?? 0) > 0.4
  return (
    <div>
      <p className="text-3xl font-semibold" style={{ fontStretch: '115%' }}>
        {words(r.label!)}
      </p>
      <p className="prose-line mt-2">
        {unsure
          ? `The model is unsure. Its first choice gets only ${percent(r.confidence!)}, so check the alternatives below.`
          : `Model probability ${percent(r.confidence!)}. This is the model's own estimate, not a guarantee.`}
      </p>
      <table className="mt-5">
        <thead>
          <tr>
            <th>Class</th>
            <th className="w-1/2">Probability</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {r.probabilities!.map((p) => (
            <tr key={p.label}>
              <td>{words(p.label)}</td>
              <td className="align-middle!">
                <span className="bg-water block h-2.5" style={{ width: `${Math.max(p.value * 100, 0.4)}%` }} />
              </td>
              <td className="text-right">{percent(p.value)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="text-quiet mt-3 text-sm">
        Entropy {r.entropy!.toFixed(2)} and disagreement {r.disagreement!.toFixed(2)}, both from 0 (certain) to 1 (no idea).
      </p>
    </div>
  )
}

function Workbench({ status, examples }: { status: TaskStatus; examples: Example[] }) {
  const [image, setImage] = useState<ImageInfo | null>(null)
  const [model, setModel] = useState(status.models[0]?.id ?? '')
  const { result, busy, error, run, clear } = useAnalysis()
  const single = result?.result.kind === 'patch'
  const file = (name: string) => fileUrl(result!.id, name)
  return (
    <div className="grid gap-8 lg:grid-cols-[320px_1fr]">
      <form className="space-y-6" onSubmit={(e) => (e.preventDefault(), void run(() => api.classify(image!.id, model)))}>
        <ImagePicker label="Sentinel-2 image" image={image} examples={examples} onImage={(i) => (setImage(i), clear())} />
        <ModelPicker status={status} value={model} onChange={(m) => (setModel(m), clear())} />
        <button className="action w-full" disabled={!image || !model || busy}>
          Classify
        </button>
      </form>
      <div>
        {busy && <Busy>Classifying…</Busy>}
        {error && <Problem message={error} />}
        {!image && !busy && <p className="bg-sheet prose-line p-6">Open an image to begin. The example patches are real Sentinel-2 data from the EuroSAT test split (MIT, © 2023 Patrick Helber).</p>}
        {image && !result && !busy && <div className="max-w-xl"><MapSheet image={image} /></div>}
        {result && (
          <>
            <div className="grid gap-8 xl:grid-cols-2">
              <MapSheet image={result.images[0]}
                layers={single ? [{ name: 'Grad-CAM', src: file('gradcam.png') }] : [{ name: 'Patch classes', src: file('overlay.png') }]} />
              {single ? <Verdict analysis={result} /> : <Shares rows={result.result.shares!} palette={result.result.palette} />}
            </div>
            {single && (
              <p className="prose-line text-quiet mt-3 text-sm">
                Grad-CAM shades the areas that raised the score for {words(result.result.explained!).toLowerCase()}. It shows where the model looked, not whether it was right.
              </p>
            )}
            <Provenance analysis={result} />
          </>
        )}
      </div>
    </div>
  )
}

export function Classification() {
  const models = useLoad(api.models)
  const examples = useLoad(api.examples)
  return (
    <Page title="Classification" lead="Name the land cover of a 64 × 64 pixel patch. Larger images are cut into patches and each one gets a label.">
      <Ready from={models} label="Checking which models are trained…">
        {(tasks) => <Workbench status={tasks.find((t) => t.task === 'classification')!} examples={examples.data ?? []} />}
      </Ready>
    </Page>
  )
}
