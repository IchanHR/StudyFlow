import '@fontsource-variable/inter'
import { lazy, Suspense } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { Home, LibraryPage, NewSession } from './library'
import { About, Methodology, Settings } from './settings'
import { AppShell } from './shell'
import { FlowProvider } from './state'
import { Loading } from './ui'
import './theme.css'

const ResearchPage = lazy(() => import('./research').then((module) => ({ default: module.ResearchPage })))
const WorkspaceRoute = lazy(() => import('./workspace').then((module) => ({ default: module.WorkspaceRoute })))
const ChooseMaterial = lazy(() => import('./workspace').then((module) => ({ default: module.ChooseMaterial })))

const screen = (element: React.ReactNode) => <Suspense fallback={<div className="page"><Loading label="Opening workspace…" /></div>}>{element}</Suspense>

function UploadRoute() {
  const location = useLocation()
  return <NewSession key={location.key} />
}

function App() {
  return <BrowserRouter><FlowProvider><Routes>
    <Route element={<AppShell />}>
      <Route index element={<Home />} />
      <Route path="/library" element={<LibraryPage />} />
      <Route path="/new" element={<UploadRoute />} />
      <Route path="/tools/:tab" element={screen(<ChooseMaterial />)} />
      <Route path="/study/:id/:tab?" element={screen(<WorkspaceRoute />)} />
      <Route path="/research/comparison" element={screen(<ResearchPage key="comparison" comparison />)} />
      <Route path="/research/evaluation" element={screen(<ResearchPage key="evaluation" />)} />
      <Route path="/research/methodology" element={<Methodology />} />
      <Route path="/settings" element={<Settings />} />
      <Route path="/about" element={<About />} />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Route>
  </Routes></FlowProvider></BrowserRouter>
}

createRoot(document.getElementById('root')!).render(<App />)
