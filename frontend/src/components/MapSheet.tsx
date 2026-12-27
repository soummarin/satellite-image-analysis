import { useState } from 'react'
import type { ImageInfo } from '../lib/api'
import { previewUrl } from '../lib/api'
import { degrees } from '../lib/text'

export interface Layer {
  name: string
  src: string
}

/** The image drawn as a survey sheet: neatline, graticule ticks and corner coordinates. */
export function MapSheet({ image, layers = [], title }: { image: ImageInfo; layers?: Layer[]; title?: string }) {
  const [active, setActive] = useState(0)
  const [opacity, setOpacity] = useState(0.7)
  const layer = layers[active]
  const box = image.bounds
  const ticks = [25, 50, 75]
  const pixelated = image.width < 400 ? ('pixelated' as const) : ('auto' as const)
  return (
    <figure className="bg-sheet self-start p-4 sm:p-6">
      {title && <figcaption className="mb-3 font-semibold">{title}</figcaption>}
      <div className="text-quiet flex justify-between text-xs">
        <span>{box ? degrees(box[3], 'lat') : 'No coordinates'}</span>
        <span>{box ? degrees(box[2], 'lon') : `${image.width} × ${image.height} px`}</span>
      </div>
      <div className="border-ink relative my-1.5 border p-1.5">
        {box &&
          ticks.map((t) => (
            <span key={t} aria-hidden>
              <i className="bg-ink absolute top-0 h-1.5 w-px" style={{ left: `${t}%` }} />
              <i className="bg-ink absolute bottom-0 h-1.5 w-px" style={{ left: `${t}%` }} />
              <i className="bg-ink absolute left-0 h-px w-1.5" style={{ top: `${t}%` }} />
              <i className="bg-ink absolute right-0 h-px w-1.5" style={{ top: `${t}%` }} />
            </span>
          ))}
        <div className="border-ink relative border">
          <img src={previewUrl(image.id)} alt={`True-colour view of ${image.name}`} className="block w-full"
            style={{ imageRendering: pixelated, aspectRatio: `${image.width} / ${image.height}` }} />
          {layer && (
            <img src={layer.src} alt={layer.name} className="absolute inset-0 size-full" style={{ opacity, imageRendering: pixelated }} />
          )}
        </div>
      </div>
      <div className="text-quiet flex justify-between text-xs">
        <span>{box ? degrees(box[1], 'lat') : ''}</span>
        <span>{box ? degrees(box[0], 'lon') : ''}</span>
      </div>
      {layers.length > 0 && (
        <div className="mt-4 flex flex-wrap items-center gap-x-6 gap-y-2">
          {layers.length > 1 && (
            <div role="group" aria-label="Layer" className="border-ink flex border">
              {layers.map((l, i) => (
                <button key={l.name} aria-pressed={i === active} onClick={() => setActive(i)}
                  className={`px-3 py-1 ${i === active ? 'bg-ink text-sheet' : 'hover:bg-margin'}`}>
                  {l.name}
                </button>
              ))}
            </div>
          )}
          <label className="flex items-center gap-2">
            {layers.length > 1 ? 'Opacity' : `${layer.name} opacity`}
            <input type="range" min={0} max={1} step={0.05} value={opacity} className="accent-overprint"
              onChange={(e) => setOpacity(Number(e.target.value))} />
          </label>
        </div>
      )}
    </figure>
  )
}
