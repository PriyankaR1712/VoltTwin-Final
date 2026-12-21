export type EvidenceSourceClass =
  | 'dataset_measured'
  | 'external_measured'
  | 'cnn_prediction'
  | 'manually_supplied'
  | 'synthetic_demo'
  | 'experimental_assumption'
  | 'manufacturer_documentation'
  | 'bms_record'

export type VerificationStatus = 'verified' | 'unverified' | 'not_applicable'
export type EligibilityStatus = 'feasible' | 'infeasible' | 'unknown'

export type EvidenceProvenance = {
  source_class: EvidenceSourceClass
  source_id: string
  verification_status: VerificationStatus
  battery_id: string
  timestamp?: string | null
}

export type EvidenceValue = {
  value: number
  unit: string
  provenance: EvidenceProvenance
}

export type ThermalEvidence = {
  initial_temperature: EvidenceValue | null
  thermal_capacity: EvidenceValue | null
  heat_generation: EvidenceValue | null
  baseline_heat_removed: EvidenceValue | null
  intervention_heat_removed: EvidenceValue | null
  duration: EvidenceValue | null
}

export type ChargingSample = {
  elapsed_s: number
  current_a: number
  voltage_v: number
  soc_fraction: number
  temperature_k: number
  provenance: EvidenceProvenance
  current_unit?: 'A'
  voltage_unit?: 'V'
  soc_unit?: 'fraction'
  temperature_unit?: 'K' | 'degC'
  elapsed_unit?: 's'
}

export type ChargingProfileInput = {
  profile_id: string
  samples: ChargingSample[]
}

export type ChargingConstraintInput = EvidenceValue

export type ChargingEvidence = {
  chemistry?: string | null
  manufacturer?: string | null
  model?: string | null
  rated_capacity?: ChargingConstraintInput | null
  maximum_current?: ChargingConstraintInput | null
  maximum_voltage?: ChargingConstraintInput | null
  minimum_temperature?: ChargingConstraintInput | null
  maximum_temperature?: ChargingConstraintInput | null
  maximum_soc?: ChargingConstraintInput | null
  constraints_complete?: boolean
  constraint_set_provenance?: EvidenceProvenance | null
  specification_provenance?: EvidenceProvenance | null
  baseline_profile: ChargingProfileInput
  intervention_profile: ChargingProfileInput
}

export type InterventionEvidencePayload = {
  battery_id: string
  snapshot_version: number
  thermal?: ThermalEvidence | null
  charging?: ChargingEvidence | null
}

export type ModelAssessment = {
  intervention_id: string
  name: string
  purpose: string
  model_version: string
  battery_id: string
  snapshot_version: number | null
  eligibility_status: EligibilityStatus
  baseline_outcome: Record<string, unknown> | null
  intervention_outcome: Record<string, unknown> | null
  degradation_impact: Record<string, unknown> | null
  calibration_status: string
  uncertainty_status: string
  uncertainty: Record<string, unknown> | null
  data_classification: string
  inputs: Record<string, unknown>
  missing_inputs: string[]
  explanations: string[]
  assumptions: string[]
  limitations: string[]
  research_references: string[]
  constraint_violations: string[]
}

export type InterventionAssessmentResponse = {
  battery_id: string
  snapshot_version: number
  snapshot_soh: number
  state_source: string
  latest_observation_index: number | null
  prediction_count: number
  baseline: {
    scenario: 'No maintenance'
    initial_soh: number
    projected_soh: number
    projected_soh_percent: number
    additional_cycles: number
    snapshot_version: number
    projection_status: 'experimental_baseline'
    is_physically_validated: false
  }
  interventions: {
    btms_inspection_optimization: ModelAssessment
    adaptive_charging_profile_optimization: ModelAssessment
  }
  is_simulation: boolean
  degradation_impact_available: false
  notice: string
}

export type CandidateEvaluation = {
  scenario: string
  intervention_id?: string
  projected_soh: number | null
  degradation_impact?: unknown
  feasibility_status?: EligibilityStatus | 'not_applicable_baseline_comparator'
  eligibility?: string
  feasibility?: Record<string, unknown>
  model_assessment?: ModelAssessment
}

export type AgentDecisionResult = {
  decision_id: string
  battery_id: string
  assessment_path: string
  termination_status: string
  goal_status: string | null
  selected_action: string | null
  available_evidence: Array<Record<string, unknown>>
  candidate_evaluations: CandidateEvaluation[]
  utility_ranking: Record<string, unknown> | null
  intervention_feasibility: Record<string, Record<string, unknown>>
  final_recommendation: Record<string, unknown>
  policy_comparison: Record<string, unknown>
  explanation: string[]
  snapshot_metadata: Record<string, unknown>
  tool_outcomes: Array<Record<string, unknown>>
}

export type DecisionDetailResponse = {
  decision_id: string
  battery_id: string
  created_at_utc: string
  result: AgentDecisionResult
  intervention_assessments?: InterventionAssessmentResponse | null
  explanation: string[]
  tool_outcomes: Array<Record<string, unknown>>
  [key: string]: unknown
}

export function labelEvidenceSource(value: unknown): string {
  if (typeof value !== 'string' || !value.trim()) return 'Source unavailable'
  const labels: Record<string, string> = {
    dataset_measured: 'Dataset measured',
    external_measured: 'Externally measured',
    cnn_prediction: 'CNN prediction',
    manually_supplied: 'Manually supplied',
    synthetic_demo: 'Synthetic demo',
    experimental_assumption: 'Experimental assumption',
    manufacturer_documentation: 'Manufacturer documentation',
    bms_record: 'BMS record',
  }
  return labels[value] ?? value.replaceAll('_', ' ')
}

export function displayValue(value: unknown, unit?: unknown): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return 'Unavailable'
  const rendered = Number(value.toPrecision(6)).toString()
  return typeof unit === 'string' && unit ? `${rendered} ${unit}` : rendered
}

export function eligibilityLabel(value: unknown): string {
  if (value === 'feasible') return 'Feasible'
  if (value === 'infeasible') return 'Infeasible'
  if (value === 'unknown') return 'Unknown'
  return 'Unavailable'
}

export type AssessmentViewState = 'loading' | 'error' | 'success' | 'empty'

export function assessmentViewState(
  loading: boolean,
  error: string,
  assessments: readonly unknown[],
): AssessmentViewState {
  if (loading) return 'loading'
  if (error.trim()) return 'error'
  return assessments.length ? 'success' : 'empty'
}

export function extractModelAssessments(value: unknown): ModelAssessment[] {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return []
  const result = value as Record<string, unknown>
  const candidates = Array.isArray(result.candidate_evaluations) ? result.candidate_evaluations : []
  const fromCandidates = candidates
    .filter((candidate): candidate is Record<string, unknown> => Boolean(candidate) && typeof candidate === 'object')
    .map(candidate => candidate.model_assessment)
    .filter((assessment): assessment is ModelAssessment => Boolean(assessment) && typeof assessment === 'object')
  const orderModels = (items: ModelAssessment[]) => [...items].sort((left, right) => {
    const order = ['btms_inspection_optimization', 'adaptive_charging_profile_optimization']
    return order.indexOf(left.intervention_id) - order.indexOf(right.intervention_id)
  })
  if (fromCandidates.length) return orderModels(fromCandidates)
  const envelope = result.intervention_assessments
  if (envelope && typeof envelope === 'object') {
    const interventions = (envelope as Record<string, unknown>).interventions
    if (interventions && typeof interventions === 'object') {
      return orderModels(Object.values(interventions).filter((item): item is ModelAssessment => Boolean(item) && typeof item === 'object'))
    }
  }
  const outcomes = Array.isArray(result.tool_outcomes) ? result.tool_outcomes : []
  for (const outcome of outcomes) {
    if (!outcome || typeof outcome !== 'object') continue
    const row = outcome as Record<string, unknown>
    if (row.tool_name !== 'intervention_assessment' || row.status !== 'success' || !row.result || typeof row.result !== 'object') continue
    const interventions = (row.result as Record<string, unknown>).interventions
    if (interventions && typeof interventions === 'object') {
      return orderModels(Object.values(interventions).filter((item): item is ModelAssessment => Boolean(item) && typeof item === 'object'))
    }
  }
  return []
}
