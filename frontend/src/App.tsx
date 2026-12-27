import { lazy, Suspense } from 'react'
import { Link, NavLink, Route, Routes } from 'react-router-dom'
import { Busy, Page } from './components/Bits'
import { Change } from './pages/Change'
import { Classification } from './pages/Classification'
import { Overview } from './pages/Overview'
import { Reports } from './pages/Reports'
import { Segmentation } from './pages/Segmentation'

const Explorer = lazy(() => import('./pages/Explorer'))
const Laboratory = lazy(() => import('./pages/Laboratory'))

const LINKS = [
  ['/', 'Overview'],
  ['/classification', 'Classification'],
  ['/segmentation', 'Segmentation'],
  ['/change', 'Change detection'],
  ['/map', 'Map'],
  ['/laboratory', 'Laboratory'],
  ['/reports', 'Reports'],
]

export default function App() {
  return (
    <>
      <a href="#main" className="bg-ink text-sheet sr-only z-10 p-2 focus:not-sr-only focus:absolute">
        Skip to content
      </a>
      <header className="bg-ink text-sheet">
        <div className="mx-auto flex max-w-[1320px] flex-wrap items-baseline gap-x-8 px-5 sm:px-8">
          <Link to="/" className="py-3 text-lg font-semibold" style={{ fontStretch: '120%' }}>
            TerraScope
          </Link>
          <nav aria-label="Main" className="-mx-2 flex overflow-x-auto">
            {LINKS.map(([to, name]) => (
              <NavLink key={to} to={to} end={to === '/'}
                className={({ isActive }) =>
                  `border-b-4 px-2.5 py-3 whitespace-nowrap ${isActive ? 'border-sheet' : 'text-margin/80 hover:text-sheet border-transparent'}`
                }>
                {name}
              </NavLink>
            ))}
          </nav>
        </div>
      </header>
      <Suspense fallback={<div className="p-8"><Busy>Loading…</Busy></div>}>
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/classification" element={<Classification />} />
          <Route path="/segmentation" element={<Segmentation />} />
          <Route path="/change" element={<Change />} />
          <Route path="/map" element={<Explorer />} />
          <Route path="/laboratory" element={<Laboratory />} />
          <Route path="/reports" element={<Reports />} />
          <Route path="*" element={<Page title="This page does not exist" lead={<Link to="/" className="text-water underline">Go to the overview</Link>}>{null}</Page>} />
        </Routes>
      </Suspense>
    </>
  )
}
