import { useState } from 'react'
import type { Analysis } from './api'

/** State of one "run" button: idle, working, failed or finished. */
export function useAnalysis() {
  const [result, setResult] = useState<Analysis | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  async function run(start: () => Promise<Analysis>) {
    setBusy(true)
    setError(null)
    setResult(null)
    try {
      setResult(await start())
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }
  return { result, busy, error, run, clear: () => (setResult(null), setError(null)) }
}
