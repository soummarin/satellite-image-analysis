import { useCallback, useEffect, useState } from 'react'

export interface Loaded<T> {
  data: T | null
  error: string | null
  reload: () => void
}

/** Load once on mount, with an error message and a way to retry. */
export function useLoad<T>(load: () => Promise<T>): Loaded<T> {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    let live = true
    load().then(
      (value) => live && (setData(value), setError(null)),
      (err: Error) => live && setError(err.message),
    )
    return () => {
      live = false
    }
  }, [load, attempt])
  return { data, error, reload: useCallback(() => setAttempt((n) => n + 1), []) }
}
