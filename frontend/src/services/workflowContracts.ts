export type TwinOperationalState = { battery_id: string; soh: number; soh_percent: number; cycle_count: number }
export type TwinState = {
  battery_id: string; twin_state: TwinOperationalState
  prediction_count: number; last_observation_index: number | null
  state_source: string; degradation: unknown; rul: unknown
  rul_unit: string; is_physically_validated: boolean
}

export function mapTwinState(raw: unknown): TwinState {
  if (!raw || typeof raw !== 'object') throw new Error('Twin state response is invalid.')
  const value = raw as Partial<TwinState>
  const twin = value.twin_state
  if (!twin || typeof twin.soh_percent !== 'number' || typeof twin.cycle_count !== 'number' || typeof value.prediction_count !== 'number') throw new Error('Twin state response is missing required operational fields.')
  return value as TwinState
}

export type AdaptiveWatermark = { prediction_count: number; version: number; observation_index: number | null }
export const buildAdaptiveWatermark = (state: Pick<TwinState, 'prediction_count'|'last_observation_index'>): AdaptiveWatermark => ({ prediction_count: state.prediction_count, version: state.prediction_count, observation_index: state.last_observation_index })
