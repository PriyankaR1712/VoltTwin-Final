import { lazy, Suspense } from 'react'
import { Navigate, Route, Routes } from 'react-router-dom'
import AppShell from './components/AppShell'
import LandingPage from './pages/LandingPage'
import './App.css'

const OverviewPage = lazy(() => import('./pages/WorkspacePages').then(m => ({ default: m.OverviewPage })))
const LiveMonitorPage = lazy(() => import('./pages/WorkspacePages').then(m => ({ default: m.LiveMonitorPage })))
const AssessmentPage = lazy(() => import('./pages/WorkspacePages').then(m => ({ default: m.AssessmentPage })))
const AnalysisPage = lazy(() => import('./pages/WorkspacePages').then(m => ({ default: m.AnalysisPage })))
const DecisionsPage = lazy(() => import('./pages/WorkspacePages').then(m => ({ default: m.DecisionsPage })))
const AdaptivePage = lazy(() => import('./pages/WorkspacePages').then(m => ({ default: m.AdaptivePage })))

export default function App() {
  return <Suspense fallback={<div className="route-loading">Opening workspace…</div>}><Routes>
    <Route path="/" element={<LandingPage />} />
    <Route element={<AppShell />}>
      <Route path="/overview" element={<OverviewPage />} />
      <Route path="/live-monitor" element={<LiveMonitorPage />} />
      <Route path="/ai-assessment" element={<AssessmentPage />} />
      <Route path="/analysis" element={<AnalysisPage />} />
      <Route path="/decisions" element={<DecisionsPage />} />
      <Route path="/adaptive-monitor" element={<AdaptivePage />} />
      <Route path="/" element={<Navigate to="/overview" replace />} />
    </Route>
    <Route path="*" element={<Navigate to="/overview" replace />} />
  </Routes></Suspense>
}
