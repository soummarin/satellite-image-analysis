import type { TaskStatus } from '../lib/api'
import { metric, modelName } from '../lib/text'

export function ModelPicker({ status, value, onChange }: { status: TaskStatus; value: string; onChange: (id: string) => void }) {
  if (status.status === 'not_trained') {
    return (
      <div className="border-ochre border-l-4 pl-4">
        <p className="font-semibold">No trained model yet</p>
        <p className="text-quiet mt-1">
          This page starts working once a checkpoint exists. Train one with <code>python scripts/run_matrix.py configs/experiments.yaml</code>, then
          reload.
        </p>
      </div>
    )
  }
  const chosen = status.models.find((m) => m.id === value)
  return (
    <div>
      <label className="font-semibold">
        Model
        <select className="field mt-1 font-normal" value={value} onChange={(e) => onChange(e.target.value)}>
          {status.models.map((m) => (
            <option key={m.id} value={m.id}>
              {modelName(m)}
            </option>
          ))}
        </select>
      </label>
      {chosen?.test && (
        <p className="text-quiet mt-1 text-sm">
          Test set: {Object.entries(chosen.test).map(([k, v]) => `${metric(k)} ${v.toFixed(3)}`).join(', ')}
          {chosen.members > 1 && ' (mean of its members)'}
        </p>
      )}
    </div>
  )
}
