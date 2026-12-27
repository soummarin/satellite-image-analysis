// These tests replace the server with fixed replies. Real inference is tested in backend/tests.
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, expect, test, vi } from 'vitest'
import App from '../App'
import type { Analysis, ImageInfo, ModelInfo, TaskStatus } from '../lib/api'
import { degrees, modelName, words } from '../lib/text'

vi.mock('maplibre-gl', () => ({ setWorkerUrl: () => {}, Map: class { constructor() { throw new Error('no WebGL') } } }))

const image: ImageInfo = {
  id: 'a'.repeat(32), name: 'forest.tif', origin: 'upload', width: 64, height: 64, bands: ['B04', 'B03', 'B02'],
  dtype: 'uint16', reflectance: true, crs: 'EPSG:32630', resolution_m: 10, bounds: [-1.4, 34.8, -1.3, 34.9],
  corners: [[-1.4, 34.9], [-1.3, 34.9], [-1.3, 34.8], [-1.4, 34.8]], warnings: ['Band B10 is absent.'],
}
const model: ModelInfo = {
  id: 'cla-eurosat-resnet18-rgb-scratch-s2-abc', task: 'classification', arch: 'resnet18', bands: image.bands, classes: ['Forest', 'River'],
  members: 1, gsd_m: 10, level: 'L1C', dataset: 'eurosat_ms', test: { macro_f1: 0.8 }, run_ids: ['r'],
}
const tasks: TaskStatus[] = [
  { task: 'classification', status: 'ready', message: '', models: [model] },
  { task: 'segmentation', status: 'not_trained', message: '', models: [] },
  { task: 'change_detection', status: 'ready', message: '', models: [{ ...model, id: 'chg', task: 'change_detection' }] },
]
const analysis: Analysis = {
  id: 'b'.repeat(32), task: 'classification', created: '2026-12-24T20:00:00+00:00', origin: 'upload', images: [image], model,
  uncertainty_method: 'Monte Carlo dropout, 12 passes', warnings: [], files: ['report.html', 'gradcam.png', 'patches.geojson'],
  result: { kind: 'patch', classes: model.classes, palette: ['#000', '#111'], label: 'Forest', explained: 'Forest', confidence: 0.91, entropy: 0.2, disagreement: 0.01, probabilities: [{ label: 'Forest', value: 0.91 }, { label: 'River', value: 0.09 }] },
}

type Reply = unknown | (() => Response)
let replies: Record<string, Reply>
const calls: { path: string; body: unknown }[] = []

beforeEach(() => {
  calls.length = 0
  replies = {
    '/api/models': tasks, '/api/examples': [], '/api/datasets': [], '/api/analyses': [], '/api/experiments': { runs: [], summaries: {} },
    '/api/images': image, '/api/analyses/classification': analysis,
  }
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    calls.push({ path: url, body: init?.body })
    const reply = replies[url]
    if (typeof reply === 'function') return reply()
    return new Response(JSON.stringify(reply), { status: 200 })
  })
})

const fail = (status: number, code: string, message: string) => () => new Response(JSON.stringify({ error: { code, message } }), { status })
const open = (path: string) => render(<MemoryRouter initialEntries={[path]}><App /></MemoryRouter>)
const tif = (name = 'forest.tif') => new File(['x'], name, { type: 'image/tiff' })

test('classification runs from upload to exported result', async () => {
  const user = userEvent.setup()
  open('/classification')
  const button = await screen.findByRole('button', { name: 'Classify' })
  expect(button).toBeDisabled()
  await user.upload(screen.getByLabelText('Sentinel-2 image'), tif())
  expect(await screen.findByText('EPSG:32630')).toBeInTheDocument()
  expect(screen.getByText('Band B10 is absent.')).toBeInTheDocument()
  await user.click(button)
  expect(await screen.findByText(/Model probability 91.0%/)).toBeInTheDocument()
  expect(JSON.parse(calls.at(-1)!.body as string)).toEqual({ image_id: image.id, model_id: model.id })
  expect(screen.getByRole('link', { name: 'Patches (GeoJSON)' })).toHaveAttribute('href', `/api/analyses/${analysis.id}/files/patches.geojson`)
  expect(screen.getAllByText('Your upload').length).toBeGreaterThan(0)
})

test('an unsure prediction says so', async () => {
  replies['/api/analyses/classification'] = { ...analysis, result: { ...analysis.result, confidence: 0.4, entropy: 0.8 } }
  const user = userEvent.setup()
  open('/classification')
  await user.upload(await screen.findByLabelText('Sentinel-2 image'), tif())
  await user.click(await screen.findByRole('button', { name: 'Classify' }))
  expect(await screen.findByText(/The model is unsure/)).toBeInTheDocument()
})

test('unsupported files never reach the server', async () => {
  open('/classification')
  await userEvent.setup({ applyAccept: false }).upload(await screen.findByLabelText('Sentinel-2 image'), tif('notes.txt'))
  expect(screen.getByRole('alert')).toHaveTextContent('Use a GeoTIFF, PNG or JPEG file.')
  expect(calls.some((c) => c.path === '/api/images')).toBe(false)
})

test('server refusals are shown in full', async () => {
  replies['/api/images'] = fail(422, 'band_order_unknown', 'The file has 13 unnamed bands.')
  open('/classification')
  await userEvent.setup().upload(await screen.findByLabelText('Sentinel-2 image'), tif())
  expect(await screen.findByRole('alert')).toHaveTextContent('13 unnamed bands')
})

test('an untrained task cannot be run', async () => {
  open('/segmentation')
  expect(await screen.findByText('No trained model yet')).toBeInTheDocument()
  expect(screen.getByRole('button', { name: 'Map land cover' })).toBeDisabled()
})

test('change detection stays locked for misaligned images', async () => {
  replies['/api/compatibility'] = { compatible: false, problems: ['different origin or pixel size'] }
  const user = userEvent.setup()
  open('/change')
  await user.upload(await screen.findByLabelText('Before'), tif('a.tif'))
  await user.upload(screen.getByLabelText('After'), tif('b.tif'))
  expect(await screen.findByText(/cannot be compared: different origin/)).toBeInTheDocument()
  expect(screen.getByRole('button', { name: 'Find changes' })).toBeDisabled()
})

test('an offline server can be retried', async () => {
  replies['/api/analyses'] = () => { throw new TypeError('network') }
  open('/reports')
  expect(await screen.findByText(/server is not answering/)).toBeInTheDocument()
  replies['/api/analyses'] = [analysis]
  await userEvent.setup().click(screen.getByRole('button', { name: 'Try again' }))
  expect(await screen.findByRole('heading', { name: /Classification: forest, 91.0%/ })).toBeInTheDocument()
})

test('empty pages point to the next step', async () => {
  open('/reports')
  expect(await screen.findByText('There is nothing to export yet.')).toBeInTheDocument()
  expect(screen.getByRole('link', { name: 'Classify an image' })).toHaveAttribute('href', '/classification')
})

test('the map explains itself without WebGL', async () => {
  replies['/api/analyses'] = [analysis]
  open('/map')
  expect(await screen.findByText(/WebGL is off/)).toBeInTheDocument()
})

test('the laboratory shows no invented numbers when nothing ran', async () => {
  open('/laboratory')
  expect(await screen.findByText(/No experiments are stored yet/)).toBeInTheDocument()
  await waitFor(() => expect(screen.queryByRole('table')).not.toBeInTheDocument())
})

test('text helpers', () => {
  expect(degrees(34.88, 'lat')).toBe('34°52′48″N')
  expect(degrees(-1.3, 'lon')).toBe('1°18′00″W')
  expect(words('HerbaceousVegetation')).toBe('Herbaceous vegetation')
  expect(modelName(model)).toBe('ResNet18, RGB, seed 2')
})
