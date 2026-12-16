import { test } from 'node:test'
import assert from 'node:assert/strict'
import { buildAdaptiveWatermark, mapTwinState } from './workflowContracts.ts'

test('maps nested Twin operational state without reading nonexistent top-level fields', () => {
  const state = mapTwinState({ battery_id: 'test', twin_state: { battery_id: 'test', soh: 0.91, soh_percent: 91, cycle_count: 12 }, prediction_count: 4, last_observation_index: 3, state_source: 'cnn_prediction', degradation: null, rul: null, rul_unit: 'observations', is_physically_validated: false })
  assert.equal(state.twin_state.soh_percent, 91)
  assert.equal(state.twin_state.cycle_count, 12)
  assert.equal('version' in state, false)
})

test('builds Stage 5 watermark version from the backend prediction count', () => {
  assert.deepEqual(buildAdaptiveWatermark({ prediction_count: 7, last_observation_index: 6 }), { prediction_count: 7, version: 7, observation_index: 6 })
  assert.deepEqual(buildAdaptiveWatermark({ prediction_count: 0, last_observation_index: null }), { prediction_count: 0, version: 0, observation_index: null })
})
