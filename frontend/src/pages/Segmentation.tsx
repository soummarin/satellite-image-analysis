import { useState } from 'react'
import { Busy, Page, Problem, Ready } from '../components/Bits'
import { ImagePicker } from '../components/ImagePicker'
import { MapSheet } from '../components/MapSheet'
import { ModelPicker } from '../components/ModelPicker'
import { Provenance, Shares } from '../components/Results'
import { api, fileUrl, type ImageInfo, type TaskStatus } from '../lib/api'
import { useAnalysis } from '../lib/useAnalysis'
import { useLoad } from '../lib/useLoad'

function Workbench({ status }: { status: TaskStatus }) {
  const [image, setImage] = useState<ImageInfo | null>(null)
  const [model, setModel] = useState(status.models[0]?.id ?? '')
  const { result, busy, error, run, clear } = useAnalysis()
  return (
    <div className="grid gap-8 lg:grid-cols-[320px_1fr]">
      <form className="space-y-6" onSubmit={(e) => (e.preventDefault(), void run(() => api.segment(image!.id, model)))}>
        <ImagePicker label="Sentinel-2 image" image={image} onImage={(i) => (setImage(i), clear())} />
        <ModelPicker status={status} value={model} onChange={(m) => (setModel(m), clear())} />
        <button className="action w-full" disabled={!image || !model || busy}>
          Map land cover
        </button>
      </form>
      <div>
        {busy && <Busy>Mapping land cover…</Busy>}
        {error && <Problem message={error} />}
        {!image && !busy && <p className="bg-sheet prose-line p-6">Open a Sentinel-2 GeoTIFF at 10 m to begin.</p>}
        {image && !result && !busy && <div className="max-w-xl"><MapSheet image={image} /></div>}
        {result && (
          <>
            <div className="grid gap-8 xl:grid-cols-[3fr_2fr]">
              <MapSheet image={result.images[0]}
                layers={[
                  { name: 'Land cover', src: fileUrl(result.id, 'overlay.png') },
                  { name: 'Uncertainty', src: fileUrl(result.id, 'uncertainty.png') },
                ]} />
              <Shares rows={result.result.shares!} palette={result.result.palette} />
            </div>
            <Provenance analysis={result} />
          </>
        )}
      </div>
    </div>
  )
}

export function Segmentation() {
  const models = useLoad(api.models)
  return (
    <Page title="Segmentation" lead="Draw a land-cover map with one class per pixel, and see where the model hesitates.">
      <Ready from={models} label="Checking which models are trained…">
        {(tasks) => <Workbench status={tasks.find((t) => t.task === 'segmentation')!} />}
      </Ready>
    </Page>
  )
}
