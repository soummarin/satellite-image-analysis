import { fileUrl, type Analysis, type Share } from '../lib/api'
import { modelName, percent, words } from '../lib/text'
import { Origin, Scroll, Swatch, Warnings } from './Bits'

export function Shares({ rows, palette }: { rows: Share[]; palette: string[] }) {
  const shown = rows.map((r, i) => ({ ...r, colour: palette[i] })).filter((r) => r.share > 0)
  shown.sort((a, b) => b.share - a.share)
  const area = shown.some((r) => r.area_km2 !== undefined)
  return (
    <Scroll>
      <table>
        <thead>
          <tr>
            <th>Class</th>
            <th>Share</th>
            <th>{area ? 'Area' : 'Count'}</th>
          </tr>
        </thead>
        <tbody>
          {shown.map((r) => (
            <tr key={r.label}>
              <td>
                <Swatch colour={r.colour} />
                {words(r.label)}
              </td>
              <td>{percent(r.share)}</td>
              <td>{r.area_km2 !== undefined ? `${r.area_km2.toFixed(3)} km²` : `${r.pixels ?? r.cells} ${r.pixels ? 'px' : 'patches'}`}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Scroll>
  )
}

const FILES: Record<string, string> = {
  'report.html': 'Report',
  'patches.geojson': 'Patches (GeoJSON)',
  'land_cover.tif': 'Land cover (GeoTIFF)',
  'land_cover.geojson': 'Land cover (GeoJSON)',
  'uncertainty.tif': 'Uncertainty (GeoTIFF)',
  'change_mask.tif': 'Change mask (GeoTIFF)',
  'change_probability.tif': 'Change probability (GeoTIFF)',
  'change_regions.geojson': 'Change regions (GeoJSON)',
  'probabilities.csv': 'Probabilities (CSV)',
  'shares.csv': 'Class shares (CSV)',
  'analysis.json': 'All details (JSON)',
}

export function Downloads({ analysis }: { analysis: Analysis }) {
  return (
    <ul className="flex flex-wrap gap-2">
      {Object.keys(FILES)
        .filter((f) => analysis.files.includes(f))
        .map((f) => (
          <li key={f}>
            <a className="minor inline-block" href={fileUrl(analysis.id, f)} download={f}>
              {FILES[f]}
            </a>
          </li>
        ))}
    </ul>
  )
}

export function Provenance({ analysis }: { analysis: Analysis }) {
  return (
    <>
      <p className="text-quiet mt-6 text-sm">
        <Origin origin={analysis.origin} />. Predicted by {modelName(analysis.model)}. Uncertainty from {analysis.uncertainty_method}.
      </p>
      <Warnings items={analysis.warnings} />
      <h2 className="mt-8 mb-3">Export</h2>
      <Downloads analysis={analysis} />
    </>
  )
}
