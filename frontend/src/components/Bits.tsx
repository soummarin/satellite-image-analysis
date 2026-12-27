import type { ReactNode } from 'react'
import type { Loaded } from '../lib/useLoad'

export function Problem({ message, retry }: { message: string; retry?: () => void }) {
  return (
    <div role="alert" className="border-overprint bg-sheet prose-line border-l-4 px-4 py-3">
      <p>{message}</p>
      {retry && (
        <button className="minor mt-2" onClick={retry}>
          Try again
        </button>
      )}
    </div>
  )
}

export const Busy = ({ children }: { children: ReactNode }) => (
  <p role="status" className="text-quiet animate-pulse py-3">
    {children}
  </p>
)

/** Shows loading and error states, then the content. */
export function Ready<T>({ from, label, children }: { from: Loaded<T>; label: string; children: (data: T) => ReactNode }) {
  if (from.error) return <Problem message={from.error} retry={from.reload} />
  if (from.data === null) return <Busy>{label}</Busy>
  return <>{children(from.data)}</>
}

export function Page({ title, lead, children }: { title: string; lead: ReactNode; children: ReactNode }) {
  return (
    <main id="main" className="mx-auto max-w-[1320px] px-5 pt-9 pb-20 sm:px-8">
      <h1>{title}</h1>
      <p className="prose-line text-quiet mt-3 mb-8 text-[1.0625rem]">{lead}</p>
      {children}
    </main>
  )
}

export function Section({ title, note, children }: { title: string; note?: ReactNode; children: ReactNode }) {
  return (
    <section className="mt-10">
      <h2>{title}</h2>
      {note && <p className="prose-line text-quiet mt-1">{note}</p>}
      <div className="mt-3">{children}</div>
    </section>
  )
}

/** Wide tables scroll inside themselves, never the page. */
export const Scroll = ({ children }: { children: ReactNode }) => <div className="overflow-x-auto">{children}</div>

export const Swatch = ({ colour }: { colour: string }) => (
  <span aria-hidden className="border-ink/30 mr-2 inline-block size-3 border align-[-1px]" style={{ background: colour }} />
)

export const Origin = ({ origin }: { origin: 'upload' | 'example' }) => (
  <span className={origin === 'example' ? 'text-ochre font-semibold' : 'text-water font-semibold'}>
    {origin === 'example' ? 'Example image' : 'Your upload'}
  </span>
)

export function Warnings({ items }: { items: string[] }) {
  if (!items.length) return null
  return (
    <ul className="border-ochre prose-line mt-4 list-none space-y-1 border-l-4 pl-4 text-sm">
      {items.map((w) => (
        <li key={w}>{w}</li>
      ))}
    </ul>
  )
}
