export type Task = 'classification' | 'segmentation' | 'change_detection'

export interface ImageInfo {
  id: string
  name: string
  origin: 'upload' | 'example'
  width: number
  height: number
  bands: string[]
  dtype: string
  reflectance: boolean
  crs: string | null
  resolution_m: number | null
  bounds: [number, number, number, number] | null
  corners: [number, number][] | null
  warnings: string[]
}
export interface ModelInfo {
  id: string
  task: Task
  arch: string
  bands: string[]
  classes: string[]
  members: number
  gsd_m: number
  level: string
  dataset: string
  test: Record<string, number> | null
  run_ids: string[]
}
export interface TaskStatus {
  task: Task
  status: 'ready' | 'not_trained'
  message: string
  models: ModelInfo[]
}
export interface Share {
  label: string
  share: number
  pixels?: number
  cells?: number
  area_km2?: number
}
export interface Result {
  kind?: 'patch' | 'grid'
  classes: string[]
  palette: string[]
  label?: string
  explained?: string
  confidence?: number
  entropy?: number
  disagreement?: number
  mean_entropy?: number
  probabilities?: { label: string; value: number }[]
  shares?: Share[]
  area_km2?: number
  changed_share?: number
  regions?: number
  threshold?: number
}
export interface Analysis {
  id: string
  task: Task
  created: string
  origin: 'upload' | 'example'
  images: ImageInfo[]
  model: ModelInfo
  uncertainty_method: string
  result: Result
  warnings: string[]
  files: string[]
}
export interface Dataset {
  key: string
  title: string
  task: string
  source: string
  licence: string
  label_origin: string
  limits: string
}
export interface Example {
  name: string
  reference_label: string
  note: string
}
export interface Spread {
  mean: number
  std: number | null
  values: number[]
}
export interface Interval {
  value: number
  low: number
  high: number
  groups: number
}
export interface Comparison {
  question: string
  from: string
  to: string
  difference: number
  low: number
  high: number
  conclusive: boolean
}
export interface StudyModel {
  arch: string
  bands: string
  init: string
  seeds: number
  parameters: number
  macro_f1: Spread
  accuracy: Spread
  per_class_f1: Record<string, number>
  confusion: number[][]
}
interface Method {
  accuracy: Spread | number
  nll: Spread | number
  ece?: Spread
  error_auroc: Spread | number
  aurc?: Spread
  reliability?: Reliability
  risk_coverage?: Risk
  example?: { reliability: Reliability; risk_coverage: Risk }
}
export interface Reliability {
  ece: number
  confidence: number[]
  accuracy: number[]
  count: number[]
}
export interface Risk {
  coverage: number[]
  risk: number[]
  aurc: number
}
export interface Summaries {
  classification?: {
    scope: 'full' | 'reduced'
    train_samples: number
    epochs: number
    test_samples: number
    test_blocks: number
    models: StudyModel[]
    comparisons: Comparison[]
    leakage?: Record<'spatial' | 'random', { accuracy: Spread; macro_f1: Spread }>
  }
  leakage_shared_patches?: { patches: number; random_minus_spatial: Comparison }
  uncertainty?: { arch: string; bands: string; members: number; methods: Record<string, Method> }
  clouds?: {
    note: string
    bands: Record<string, { results: { cover: number; macro_f1: Spread; entropy: Spread }[] }>
  }
  pseudo_labels?: {
    tiles: number
    pixels: number
    agreement: Interval
    miou: Interval
    ece: number
    mean_confidence: number
    border_agreement: number
    interior_agreement: number
    filtering: { threshold: number; kept: number; agreement: number; kept_by_class: Record<string, number> }[]
  }
}
export interface Run {
  run_id: string
  tag: string | null
  task: Task
  arch: string
  bands: string
  split: string
  seed: number
  train_seconds: number
  device: string
  [key: string]: string | number | null
}
export interface Experiments {
  runs: Run[]
  summaries: Summaries
}

const BASE = import.meta.env.VITE_API_URL ?? ''

export class ApiError extends Error {
  code: string
  constructor(code: string, message: string) {
    super(message)
    this.code = code
  }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let reply: Response
  try {
    reply = await fetch(`${BASE}/api${path}`, init)
  } catch {
    throw new ApiError('offline', 'The TerraScope server is not answering. Start it, then try again.')
  }
  if (reply.status === 204) return undefined as T
  const body = await reply.json().catch(() => null)
  if (!reply.ok) {
    throw new ApiError(
      body?.error?.code ?? 'offline',
      body?.error?.message ?? 'The TerraScope server is not answering. Start it, then try again.',
    )
  }
  return body as T
}

const post = <T>(path: string, body: unknown) =>
  call<T>(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

export const api = {
  models: () => call<TaskStatus[]>('/models'),
  datasets: () => call<Dataset[]>('/datasets'),
  examples: () => call<Example[]>('/examples'),
  experiments: () => call<Experiments>('/experiments'),
  analyses: () => call<Analysis[]>('/analyses'),
  remove: (id: string) => call<void>(`/analyses/${id}`, { method: 'DELETE' }),
  openExample: (name: string) => call<ImageInfo>(`/examples/${name}`, { method: 'POST' }),
  upload(file: File, order: string, baseline: string) {
    const form = new FormData()
    form.append('file', file)
    form.append('band_order', order)
    if (baseline) form.append('processing_baseline', baseline)
    return call<ImageInfo>('/images', { method: 'POST', body: form })
  },
  classify: (image_id: string, model_id: string) => post<Analysis>('/analyses/classification', { image_id, model_id }),
  segment: (image_id: string, model_id: string) => post<Analysis>('/analyses/segmentation', { image_id, model_id }),
  compatibility: (before_id: string, after_id: string) =>
    post<{ compatible: boolean; problems: string[] }>('/compatibility', { before_id, after_id }),
  change: (before_id: string, after_id: string, model_id: string, threshold: number) =>
    post<Analysis>('/analyses/change', { before_id, after_id, model_id, threshold }),
}

export const previewUrl = (id: string) => `${BASE}/api/images/${id}/preview.png`
export const fileUrl = (id: string, name: string) => `${BASE}/api/analyses/${id}/files/${name}`
/** MapLibre loads from a worker, which cannot resolve relative addresses. */
export const absolute = (url: string) => new URL(url, window.location.href).href
