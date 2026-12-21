import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  assessmentViewState,
  displayValue,
  eligibilityLabel,
  extractModelAssessments,
  labelEvidenceSource,
} from './interventionContracts.ts'

const model = (id, status = 'unknown') => ({
  intervention_id: id,
  eligibility_status: status,
})

test('renders loading, error, success, and empty assessment states distinctly', () => {
  assert.equal(assessmentViewState(true, '', []), 'loading')
  assert.equal(assessmentViewState(false, 'offline', []), 'error')
  assert.equal(assessmentViewState(false, '', [model('btms_inspection_optimization')]), 'success')
  assert.equal(assessmentViewState(false, '', []), 'empty')
})

test('missing or non-finite evidence stays unavailable and is never rendered as zero', () => {
  assert.equal(displayValue(null, 'K'), 'Unavailable')
  assert.equal(displayValue(Number.NaN, 'W'), 'Unavailable')
  assert.equal(displayValue(0, 'W'), '0 W')
})

test('shows explicit eligibility and source provenance labels', () => {
  assert.equal(eligibilityLabel('feasible'), 'Feasible')
  assert.equal(eligibilityLabel('infeasible'), 'Infeasible')
  assert.equal(eligibilityLabel('unknown'), 'Unknown')
  assert.equal(labelEvidenceSource('manually_supplied'), 'Manually supplied')
  assert.equal(labelEvidenceSource('synthetic_demo'), 'Synthetic demo')
  assert.equal(labelEvidenceSource(null), 'Source unavailable')
})

test('extracts independent Maintenance A and B assessments in stable display order', () => {
  const assessments = extractModelAssessments({
    candidate_evaluations: [
      { scenario: 'Maintenance B', model_assessment: model('adaptive_charging_profile_optimization') },
      { scenario: 'Maintenance A', model_assessment: model('btms_inspection_optimization') },
    ],
  })
  assert.deepEqual(assessments.map(item => item.intervention_id), [
    'btms_inspection_optimization',
    'adaptive_charging_profile_optimization',
  ])
})

test('extracts saved intervention assessments and safely handles missing evidence output', () => {
  const assessments = extractModelAssessments({
    intervention_assessments: {
      interventions: {
        adaptive_charging_profile_optimization: model('adaptive_charging_profile_optimization'),
        btms_inspection_optimization: model('btms_inspection_optimization'),
      },
    },
  })
  assert.equal(assessments.length, 2)
  assert.deepEqual(extractModelAssessments(null), [])
})

test('preserves unknown eligibility and missing evidence without inventing a metric', () => {
  const [assessment] = extractModelAssessments({
    candidate_evaluations: [{
      scenario: 'Maintenance A: Battery Thermal Management Optimization',
      projected_soh: null,
      degradation_impact: null,
      model_assessment: {
        ...model('btms_inspection_optimization', 'unknown'),
        missing_inputs: ['thermal_capacity', 'heat_generation'],
        calibration_status: 'uncalibrated',
        baseline_outcome: null,
        intervention_outcome: null,
        degradation_impact: null,
      },
    }],
  })
  assert.equal(assessment.eligibility_status, 'unknown')
  assert.deepEqual(assessment.missing_inputs, ['thermal_capacity', 'heat_generation'])
  assert.equal(assessment.baseline_outcome, null)
  assert.equal(assessment.intervention_outcome, null)
  assert.equal(assessment.degradation_impact, null)
})
