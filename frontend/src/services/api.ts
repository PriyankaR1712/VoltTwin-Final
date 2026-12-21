export const API_BASE = import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000'

export { mapTwinState, buildAdaptiveWatermark } from './workflowContracts'
export type { AdaptiveWatermark, TwinOperationalState, TwinState } from './workflowContracts'
import { mapTwinState } from './workflowContracts'
import type { AgentDecisionResult, DecisionDetailResponse, InterventionAssessmentResponse, InterventionEvidencePayload } from './interventionContracts'
export type Prediction = { observation_index: number | null; predicted_soh: number; predicted_soh_percent: number }
export type TwinHistory = { prediction_history: Prediction[]; observation_history?: unknown[]; observation_count: number; state_source: string }
export type TwinSnapshotMetadata = {
  battery_id: string
  version: number
  state_source: string
  prediction_count: number
  last_observation_index: number | null
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try { response = await fetch(`${API_BASE}${path}`, init) }
  catch { throw new Error('Cannot reach the VoltTwin API. Check the backend connection and API base URL.') }
  const body = await response.json().catch(() => ({}))
  if (!response.ok) {
    const message = typeof body.detail === 'string' && body.detail.trim()
      ? body.detail
      : typeof body.error === 'string' && body.error.trim()
        ? body.error
        : `Request failed (${response.status}).`
    throw new Error(message)
  }
  return body as T
}
export const json = (body: unknown): RequestInit => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
export const getTwinState = (id: string) => request<unknown>(`/twin/${encodeURIComponent(id)}/state`).then(mapTwinState)
export const getTwinHistory = (id: string) => request<TwinHistory>(`/twin/${encodeURIComponent(id)}/history`)
export const getTwinSnapshotMetadata = (id: string) => request<TwinSnapshotMetadata>(`/twin/${encodeURIComponent(id)}/snapshot`)
export const assessRegisteredInterventions = (payload: { battery_id: string; additional_cycles: number; intervention_evidence?: InterventionEvidencePayload }) =>
  request<InterventionAssessmentResponse>('/api/interventions/assess', json(payload))
export const submitAgentDecision = (payload: {
  battery_id: string
  goal: {
    goal_id: string
    horizon_cycles: number
    target_soh: number | null
    assessment_scope: string
    diagnostic_evidence: Record<string, unknown> | null
  }
  intervention_evidence?: InterventionEvidencePayload
}) => request<AgentDecisionResult>('/api/agent/decide', json(payload))
export const getDecisionDetail = (decisionId: string) =>
  request<DecisionDetailResponse>(`/api/agent/decisions/${encodeURIComponent(decisionId)}`)
export const wsUrl = () => API_BASE.replace(/^http/, 'ws') + '/ws/stream'
