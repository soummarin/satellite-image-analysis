import type { ModelInfo, Spread, Task } from './api'

export const TASKS: Record<Task, string> = {
  classification: 'Classification',
  segmentation: 'Segmentation',
  change_detection: 'Change detection',
}
const ARCHS: Record<string, string> = {
  small_cnn: 'Small CNN',
  resnet18: 'ResNet18',
  efficientnet_b0: 'EfficientNet-B0',
  unet: 'U-Net',
  deeplabv3plus: 'DeepLabV3+',
  segformer_b0: 'SegFormer-B0',
  siamese_unet: 'Siamese U-Net',
  compact_changeformer: 'Compact ChangeFormer',
}
export const arch = (key: string) => ARCHS[key] ?? key
export const bandSet = (key: string) => ({ rgb: 'RGB', ms: '10 bands', all: '13 bands' })[key] ?? key
/** AnnualCrop to "Annual crop". */
export const words = (key: string) => {
  if (key === 'SeaLake') return 'Sea or lake'
  const spaced = key.replace(/([a-z])([A-Z])/g, '$1 $2').toLowerCase()
  return spaced[0].toUpperCase() + spaced.slice(1)
}
/** macro_f1 to macro F1, miou to mean IoU. */
export const metric = (key: string) => key.replaceAll('_', ' ').replace('miou', 'mean IoU').replace('f1', 'F1').replace(/\biou/, 'IoU')
export const percent = (value: number, digits = 1) => `${(value * 100).toFixed(digits)}%`
export const mean = (value: Spread | number) => (typeof value === 'number' ? value : value.mean)
export const when = (iso: string) =>
  new Date(iso).toLocaleString('en-GB', { dateStyle: 'medium', timeStyle: 'short' })

export function modelName(model: ModelInfo) {
  const input = model.bands.length === 3 ? 'RGB' : `${model.bands.length} bands`
  const kind = model.members > 1 ? `, ensemble of ${model.members}` : ''
  const seed = model.members > 1 ? '' : `, seed ${model.id.match(/-s(\d+)-/)?.[1] ?? '?'}`
  return `${arch(model.arch)}, ${input}${kind}${seed}`
}

/** 34.88 to 34°52′48″N. */
export function degrees(value: number, axis: 'lat' | 'lon') {
  const seconds = Math.round(Math.abs(value) * 3600)
  const side = axis === 'lat' ? (value < 0 ? 'S' : 'N') : value < 0 ? 'W' : 'E'
  const pad = (n: number) => String(n).padStart(2, '0')
  return `${Math.floor(seconds / 3600)}°${pad(Math.floor((seconds % 3600) / 60))}′${pad(seconds % 60)}″${side}`
}
