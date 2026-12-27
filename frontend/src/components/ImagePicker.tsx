import { useId, useState } from 'react'
import { api, type Example, type ImageInfo } from '../lib/api'
import { words } from '../lib/text'
import { Busy, Origin, Problem, Warnings } from './Bits'

const TYPES = ['.tif', '.tiff', '.png', '.jpg', '.jpeg']
const MAX_MB = 200

interface Props {
  label: string
  image: ImageInfo | null
  onImage: (image: ImageInfo | null) => void
  examples?: Example[]
}

/** Upload or open an image, check it, and list what the file contains. */
export function ImagePicker({ label, image, onImage, examples = [] }: Props) {
  const id = useId()
  const [order, setOrder] = useState('auto')
  const [baseline, setBaseline] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function open(load: () => Promise<ImageInfo>) {
    setBusy(true)
    setError(null)
    onImage(null)
    try {
      onImage(await load())
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  function choose(file: File | undefined) {
    if (!file) return
    if (!TYPES.some((t) => file.name.toLowerCase().endsWith(t))) return setError('Use a GeoTIFF, PNG or JPEG file.')
    if (file.size > MAX_MB * 1e6) return setError(`The file is larger than ${MAX_MB} MB.`)
    void open(() => api.upload(file, order, baseline))
  }

  return (
    <div className="space-y-3">
      <div>
        <label htmlFor={`${id}-file`} className="mb-1 block font-semibold">
          {label}
        </label>
        <input id={`${id}-file`} type="file" accept={TYPES.join(',')} disabled={busy}
          className="field file:bg-ink file:text-sheet file:mr-3 file:border-0 file:px-3 file:py-1"
          onChange={(e) => {
            choose(e.target.files?.[0])
            e.target.value = ''
          }} />
      </div>
      <details className="text-sm">
        <summary className="text-water">Bands are unnamed or the file is raw Sentinel-2</summary>
        <div className="mt-2 grid gap-2">
          <label>
            Band order
            <select className="field mt-1" value={order} onChange={(e) => setOrder(e.target.value)}>
              <option value="auto">Read from the file</option>
              <option value="sentinel2">13 bands, B01 to B12 with B8A after B08</option>
              <option value="eurosat">13 bands, EuroSAT order with B8A last</option>
              <option value="surface10">10 surface bands, B02 to B12</option>
              <option value="rgb">Red, green, blue</option>
            </select>
          </label>
          <label>
            Processing baseline, for example 5.10
            <input className="field mt-1" inputMode="decimal" value={baseline} onChange={(e) => setBaseline(e.target.value)} />
          </label>
          <p className="text-quiet">From baseline 4.00 a fixed offset is removed. Leave it empty for harmonised files.</p>
        </div>
      </details>
      {examples.length > 0 && (
        <label className="block">
          Or open an example
          <select className="field mt-1" value="" disabled={busy}
            onChange={(e) => e.target.value && void open(() => api.openExample(e.target.value))}>
            <option value="">Choose a real EuroSAT test patch</option>
            {examples.map((e) => (
              <option key={e.name} value={e.name}>
                {words(e.reference_label)}
              </option>
            ))}
          </select>
        </label>
      )}
      {busy && <Busy>Reading the image…</Busy>}
      {error && <Problem message={error} />}
      {image && (
        <div className="text-sm">
          <p>
            <Origin origin={image.origin} />, {image.name}
          </p>
          <table className="mt-2">
            <tbody>
              {[
                ['Size', `${image.width} × ${image.height} pixels`],
                ['Resolution', image.resolution_m ? `${image.resolution_m} m` : 'Unknown'],
                ['Coordinates', image.crs ?? 'None'],
                ['Bands', image.bands.join(' ')],
                ['Values', image.reflectance ? `Reflectance (${image.dtype})` : 'Display brightness, 8-bit'],
              ].map(([k, v]) => (
                <tr key={k}>
                  <th scope="row" className="border-rule!">
                    {k}
                  </th>
                  <td>{v}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <Warnings items={image.warnings} />
        </div>
      )}
    </div>
  )
}
