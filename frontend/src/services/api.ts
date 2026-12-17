export const API_BASE = import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000'

export { mapTwinState, buildAdaptiveWatermark } from './workflowContracts'
export type { AdaptiveWatermark, TwinOperationalState, TwinState } from './workflowContracts'
import { mapTwinState } from './workflowContracts'
export type Prediction = { observation_index: number | null; predicted_soh: number; predicted_soh_percent: number }
export type TwinHistory = { prediction_history: Prediction[]; observation_history?: unknown[]; observation_count: number; state_source: string }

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
export const wsUrl = () => API_BASE.replace(/^http/, 'ws') + '/ws/stream'
