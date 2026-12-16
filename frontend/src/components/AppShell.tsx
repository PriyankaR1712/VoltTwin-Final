import { NavLink, Outlet, useLocation } from 'react-router-dom'
import { useEffect, useState } from 'react'
import { API_BASE } from '../services/api'

const nav = [
  { to: '/overview', label: 'Overview', glyph: '◈' },
  { to: '/live-monitor', label: 'Live Monitor', glyph: '⌁' },
  { to: '/ai-assessment', label: 'AI Assessment', glyph: '✳' },
  { to: '/analysis', label: 'Analysis', glyph: '⌗' },
  { to: '/decisions', label: 'Decisions', glyph: '⟡' },
  { to: '/adaptive-monitor', label: 'Adaptive Monitor', glyph: '⌬' },
]
export default function AppShell() {
  const location = useLocation()
  const [health, setHealth] = useState<'checking'|'online'|'offline'>('checking')
  const [drawer, setDrawer] = useState(false)
  useEffect(() => { const ctrl = new AbortController(); fetch(`${API_BASE}/health`, { signal: ctrl.signal }).then(r => r.ok ? r.json() : Promise.reject()).then(d => setHealth(d.status === 'healthy' ? 'online' : 'offline')).catch(() => { if (!ctrl.signal.aborted) setHealth('offline') }); return () => ctrl.abort() }, [])
  const active = nav.find(n => n.to === location.pathname)?.label ?? 'VoltTwin'
  return <div className="app-shell">
    <button className="mobile-menu" onClick={() => setDrawer(v => !v)} aria-label="Toggle navigation" aria-expanded={drawer}>☰</button>
    {drawer && <button className="drawer-scrim" aria-label="Close navigation" onClick={() => setDrawer(false)} />}
    <aside className={`sidebar${drawer ? ' sidebar-open' : ''}`}>
      <a className="brand" href="/overview"><span className="brand-mark">V</span><span>VOLT<span className="brand-light">TWIN</span><small>BATTERY INTELLIGENCE</small></span></a>
      <div className="nav-label">WORKSPACE</div>
      <nav>{nav.map(item => <NavLink key={item.to} to={item.to} onClick={() => setDrawer(false)} className={({isActive}) => `nav-item${isActive ? ' active' : ''}`}><span className="nav-glyph">{item.glyph}</span>{item.label}<span className="nav-indicator"/></NavLink>)}</nav>
      <div className="sidebar-bottom"><span className={`health-dot ${health}`}/><span>{health === 'online' ? 'API connected' : health === 'offline' ? 'API unavailable' : 'Checking API'}</span><small>VOLT TWIN / SYSTEM</small></div>
    </aside>
    <main className="main-area"><header className="topbar"><div><span className="top-context">VOLT TWIN <i>/</i> PLATFORM</span><h1>{active}</h1></div><div className="top-status"><span className={`health-dot ${health}`}/>{health === 'online' ? 'System online' : health === 'offline' ? 'Connection issue' : 'Connecting'}</div></header>
      <div key={location.pathname} className="page-transition"><Outlet /></div>
    </main>
  </div>
}
