import { Map as LibreMap, NavigationControl, Popup, ScaleControl, setWorkerUrl, type StyleSpecification } from 'maplibre-gl'
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url'
import 'maplibre-gl/dist/maplibre-gl.css'
import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { Origin, Page, Ready } from '../components/Bits'
import { Shares } from '../components/Results'
import { absolute, api, fileUrl, previewUrl, type Analysis } from '../lib/api'
import { TASKS, words } from '../lib/text'
import { useLoad } from '../lib/useLoad'

setWorkerUrl(workerUrl) // vector layers are parsed in this worker

const TILES = import.meta.env.VITE_BASEMAP_TILES ?? 'https://tile.openstreetmap.org/{z}/{x}/{y}.png'
const STYLE: StyleSpecification = {
  version: 8,
  sources: {
    base: {
      type: 'raster',
      tiles: [TILES],
      tileSize: 256,
      attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    },
  },
  layers: [
    { id: 'paper', type: 'background', paint: { 'background-color': '#dfe8e4' } },
    { id: 'base', type: 'raster', source: 'base', paint: { 'raster-saturation': -0.6 } },
  ],
}
const VECTORS = ['change_regions.geojson', 'land_cover.geojson', 'patches.geojson']
type Corners = [[number, number], [number, number], [number, number], [number, number]]

function MapView({ analysis }: { analysis: Analysis }) {
  const node = useRef<HTMLDivElement>(null)
  const [failed, setFailed] = useState(false)
  const [show, setShow] = useState({ image: true, overlay: true, regions: true })
  const map = useRef<LibreMap | null>(null)
  const image = analysis.images.at(-1)!
  const vector = VECTORS.find((v) => analysis.files.includes(v))

  useEffect(() => {
    let view: LibreMap
    try {
      view = new LibreMap({ container: node.current!, style: STYLE, bounds: image.bounds!, fitBoundsOptions: { padding: 60, maxZoom: 16 } })
    } catch {
      setFailed(true) // no WebGL
      return
    }
    map.current = view
    view.addControl(new NavigationControl({ showCompass: false }))
    view.addControl(new ScaleControl())
    view.on('load', () => {
      const coordinates = image.corners as Corners
      view.addSource('image', { type: 'image', url: absolute(previewUrl(image.id)), coordinates })
      view.addLayer({ id: 'image', type: 'raster', source: 'image', paint: { 'raster-resampling': 'nearest' } })
      if (analysis.files.includes('overlay.png')) {
        view.addSource('overlay', { type: 'image', url: absolute(fileUrl(analysis.id, 'overlay.png')), coordinates })
        view.addLayer({ id: 'overlay', type: 'raster', source: 'overlay', paint: { 'raster-opacity': 0.65, 'raster-resampling': 'nearest' } })
      }
      if (vector) {
        view.addSource('regions', { type: 'geojson', data: absolute(fileUrl(analysis.id, vector)) })
        view.addLayer({ id: 'regions', type: 'line', source: 'regions', paint: { 'line-color': '#a82367', 'line-width': 2 } })
        view.addLayer({ id: 'regions-hit', type: 'fill', source: 'regions', paint: { 'fill-opacity': 0 } })
        view.on('click', 'regions-hit', (e) => {
          const p = e.features?.[0]?.properties
          if (!p) return
          const text = [p.label ? words(p.label) : 'Changed region', `${(p.area_m2 / 1e6).toFixed(4)} km²`,
            p.confidence && `probability ${p.confidence}`, p.mean_score && `mean probability ${p.mean_score}`]
          new Popup().setLngLat(e.lngLat).setText(text.filter(Boolean).join(', ')).addTo(view)
        })
      }
    })
    return () => {
      map.current = null
      view.remove()
    }
  }, [analysis, image, vector])

  useEffect(() => {
    const view = map.current
    if (!view) return
    for (const [id, on] of Object.entries(show)) {
      for (const layer of id === 'regions' ? ['regions', 'regions-hit'] : [id]) {
        if (view.getLayer(layer)) view.setLayoutProperty(layer, 'visibility', on ? 'visible' : 'none')
      }
    }
  }, [show])

  if (failed) return <p className="bg-sheet p-6">This browser cannot draw the map because WebGL is off. The exported files still work in QGIS.</p>
  const switches = [['image', 'Satellite image', true], ['overlay', 'Prediction', analysis.files.includes('overlay.png')], ['regions', 'Outlines', !!vector]] as const
  return (
    <div>
      <div ref={node} className="border-ink h-[62vh] min-h-96 border" data-testid="map" />
      <div className="mt-3 flex flex-wrap gap-5">
        {switches.map(([key, name, available]) => available && (
          <label key={key} className="flex items-center gap-2">
            <input type="checkbox" className="accent-overprint" checked={show[key]} onChange={(e) => setShow({ ...show, [key]: e.target.checked })} />
            {name}
          </label>
        ))}
      </div>
    </div>
  )
}

export default function Explorer() {
  const analyses = useLoad(api.analyses)
  const [chosen, setChosen] = useState<string | null>(null)
  return (
    <Page title="Map" lead="See analyses where they belong on the ground. Click an outline for its class and area.">
      <Ready from={analyses} label="Loading analyses…">
        {(all) => {
          const list = all.filter((a) => a.images.at(-1)?.corners)
          const current = list.find((a) => a.id === chosen) ?? list[0]
          if (!current) {
            return (
              <div className="bg-sheet p-6">
                <p>No analysis has coordinates yet. Run one on a GeoTIFF and it appears here.</p>
                <Link to="/classification" className="action mt-4 inline-block">
                  Classify an image
                </Link>
              </div>
            )
          }
          const r = current.result
          return (
            <div className="grid gap-8 lg:grid-cols-[1fr_320px]">
              <MapView key={current.id} analysis={current} />
              <div>
                <label className="font-semibold">
                  Analysis
                  <select className="field mt-1 font-normal" value={current.id} onChange={(e) => setChosen(e.target.value)}>
                    {list.map((a) => (
                      <option key={a.id} value={a.id}>
                        {TASKS[a.task]}, {a.images[0].name}
                      </option>
                    ))}
                  </select>
                </label>
                <p className="my-4 text-sm">
                  <Origin origin={current.origin} />
                  {r.label && `. ${words(r.label)}`}
                  {r.area_km2 !== undefined && `. ${r.area_km2} km² on the ground`}
                </p>
                {r.shares && <Shares rows={r.shares} palette={r.palette} />}
              </div>
            </div>
          )
        }}
      </Ready>
    </Page>
  )
}
