import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { request } from '../services/api'

type RecordData = Record<string, unknown>
export default function ActivityOverview({ batteryId, stateAvailable }: { batteryId: string; stateAvailable: boolean }) {
  const [decision, setDecision] = useState<RecordData | null>(null)
  const [decisionError, setDecisionError] = useState<string | null>(null)
  const [adaptive, setAdaptive] = useState<RecordData | null>(() => {
    try { return JSON.parse(localStorage.getItem('volttwin-adaptive-result') ?? 'null') }
    catch { return null }
  })
  useEffect(() => {
    let active = true
    const timer = window.setTimeout(() => {
      request<{ items?: RecordData[] }>(`/api/agent/batteries/${encodeURIComponent(batteryId)}/decisions?limit=1`)
        .then(result => { if (active) { setDecision(result.items?.[0] ?? null); setDecisionError(null) } })
        .catch(error => { if (active) { setDecision(null); setDecisionError(error instanceof Error ? error.message : 'Decision history request failed.') } })
      setAdaptive(() => {
        try { return JSON.parse(localStorage.getItem('volttwin-adaptive-result') ?? 'null') }
        catch { return null }
      })
    }, 0)
    return () => { active = false; window.clearTimeout(timer) }
  }, [batteryId])
  return <div className="activity-stack">
    <div><span className="activity-symbol">Twin</span><div><b>Digital Twin</b><small>{stateAvailable ? `Registered Twin ${batteryId}` : 'No Twin state loaded'} · </small></div><i className={stateAvailable ? 'status-good' : ''}>{stateAvailable ? 'READY' : 'UNAVAILABLE'}</i></div>
    <div><span className="activity-symbol">AI</span><div><b>Latest Agentic decision</b><small>{decisionError ? `Unavailable: ${decisionError}` : decision ? `${String(decision.decision_status ?? 'Recorded')} · ${String(decision.goal_id ?? 'Decision')}` : 'No saved decision for this battery'}</small></div><Link to="/decisions">OPEN</Link></div>
    <div><span className="activity-symbol">Live</span><div><b>Streaming</b><small>Connection status is shown in Live Monitor and is not persisted here.</small></div><Link to="/live-monitor">OPEN</Link></div>
    <div><span className="activity-symbol">Adaptive</span><div><b>Latest adaptive evaluation</b><small>{adaptive ? String(adaptive.evaluation_status ?? 'Response recorded') : 'No evaluation recorded'}</small></div><Link to="/adaptive-monitor">OPEN</Link></div>
  </div>
}
