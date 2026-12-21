import type { ReactNode } from 'react'
import {
  assessmentViewState,
  displayValue,
  eligibilityLabel,
  labelEvidenceSource,
  type AgentDecisionResult,
  type ModelAssessment,
} from '../services/interventionContracts'

function object(value: unknown): Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {}
}

function modelName(assessment: ModelAssessment): string {
  if (assessment.intervention_id === 'btms_inspection_optimization') {
    return 'Maintenance A — Battery Thermal Management System (BTMS) Inspection and Optimization'
  }
  if (assessment.intervention_id === 'adaptive_charging_profile_optimization') {
    return 'Maintenance B — Battery-Aware Adaptive Charging Profile Optimization'
  }
  return assessment.name || 'Intervention assessment'
}

type EvidenceRow = { path: string; value: unknown; unit: unknown; provenance: Record<string, unknown> }

function collectEvidence(value: unknown, path = ''): EvidenceRow[] {
  if (Array.isArray(value)) return value.flatMap((item, index) => collectEvidence(item, `${path}[${index + 1}]`))
  if (!value || typeof value !== 'object') return []
  const item = value as Record<string, unknown>
  if ('value' in item && 'unit' in item && item.provenance && typeof item.provenance === 'object') {
    return [{ path, value: item.value, unit: item.unit, provenance: object(item.provenance) }]
  }
  return Object.entries(item).flatMap(([key, nested]) => collectEvidence(nested, path ? `${path}.${key}` : key))
}

function metric(label: string, value: unknown, unit?: string): ReactNode {
  return <div className="intervention-metric" key={label}><span>{label}</span><strong>{displayValue(value, unit)}</strong></div>
}

function thermalComparison(assessment: ModelAssessment) {
  const base = object(assessment.baseline_outcome)
  const intervention = object(assessment.intervention_outcome)
  if (!Object.keys(base).length && !Object.keys(intervention).length) {
    return <p className="intervention-unavailable">Thermal comparison is unavailable until all required temperature, thermal capacity, heat-flow, and duration inputs are supplied.</p>
  }
  return <div className="intervention-metrics-grid">
    {metric('Baseline final temperature', base.final_temperature_k, 'K')}
    {metric('Intervention final temperature', intervention.final_temperature_k, 'K')}
    {metric('Baseline temperature change', base.temperature_change_k, 'K')}
    {metric('Intervention temperature change', intervention.temperature_change_k, 'K')}
  </div>
}

function chargingComparison(assessment: ModelAssessment) {
  const base = object(assessment.baseline_outcome)
  const intervention = object(assessment.intervention_outcome)
  if (!Object.keys(base).length && !Object.keys(intervention).length) {
    return <p className="intervention-unavailable">Charging comparison is unavailable until complete, time-aligned baseline and intervention session traces are supplied.</p>
  }
  const output = (label: string, value: Record<string, unknown>) => <div className="charging-profile-output" key={label}>
    <h6>{label}</h6>
    <div className="intervention-metrics-grid">
      {metric('Charge throughput', value.charge_throughput_ah, 'Ah')}
      {metric('Charging energy', value.energy_wh, 'Wh')}
      {metric('Maximum C-rate', value.maximum_c_rate_per_hour, 'h⁻¹')}
      {metric('Duration', value.duration_s, 's')}
      {metric('Maximum current', value.maximum_current_a, 'A')}
    </div>
    <p className="intervention-muted">Profile {typeof value.profile_id === 'string' ? value.profile_id : 'unavailable'} · {typeof value.interpretation === 'string' ? value.interpretation : 'Descriptive trace metrics only.'}</p>
  </div>
  return <div className="charging-output-pair">{output('Baseline charging profile', base)}{output('Intervention charging profile', intervention)}</div>
}

function AssessmentCard({ assessment, suggested }: { assessment: ModelAssessment; suggested: boolean }) {
  const inputs = object(assessment.inputs)
  const evidence = collectEvidence(inputs)
  const missing = assessment.missing_inputs ?? []
  const explanations = assessment.explanations ?? []
  const assumptions = assessment.assumptions ?? []
  const limitations = assessment.limitations ?? []
  const charging = assessment.intervention_id === 'adaptive_charging_profile_optimization'
  const description = charging
    ? 'Adaptive charging reviews charging settings and complete session profiles against evidence for this battery. Its purpose is to inform an engineering review of the charging profile, not to claim lower degradation.'
    : 'The BTMS manages battery temperature through cooling and related controls. Inspection may review pumps, fans, coolant flow, sensors, and thermal interfaces to identify service needs and assess a supplied optimization scenario.'
  const why = charging
    ? 'It may be useful when complete charging traces or documented battery limits indicate a profile deserves review.'
    : 'It may be useful when battery-specific thermal evidence indicates the cooling system or temperature trajectory deserves review.'
  const steps = charging
    ? ['Gather complete time-aligned current, voltage, temperature, and state-of-charge traces.', 'Compare profile settings with the exact battery manufacturer or BMS limits.']
    : ['Have a qualified technician inspect the cooling circuit, fans or pumps, sensors, and service records.', 'Review measured baseline and proposed thermal conditions before any change.']
  return <article className="intervention-assessment-card">
    <header className="intervention-card-heading">
      <div><span className="decision-report-kicker">{assessment.model_version || 'Model version unavailable'}</span><h4>{modelName(assessment)}</h4></div>
      <span className={`feasibility-badge feasibility-${assessment.eligibility_status}`}>{eligibilityLabel(assessment.eligibility_status)}</span>
    </header>
    <p className="intervention-purpose">{assessment.purpose || 'Intervention purpose unavailable.'}</p>
    <section className="maintenance-explanation">
      <span>{suggested ? 'ADVISORY SUGGESTION' : 'MAINTENANCE OVERVIEW'}</span>
      <p>{description}</p>
      <p><b>Why it may be suggested:</b> {why}</p>
      <p><b>Practical next steps:</b></p>
      <ul>{steps.map(step => <li key={step}>{step}</li>)}</ul>
      {suggested && <small>This is an unverified suggestion, not an eligibility finding or guaranteed health benefit.</small>}
    </section>
    <div className="intervention-meta-grid">
      <span>Calibration <b>{assessment.calibration_status || 'Unavailable'}</b></span>
      <span>Uncertainty <b>{assessment.uncertainty_status || 'Unavailable'}</b></span>
      <span>Evidence class <b>{labelEvidenceSource(assessment.data_classification)}</b></span>
      <span>Snapshot <b>{assessment.snapshot_version ?? 'Unavailable'}</b></span>
    </div>
    <section className="intervention-subsection">
      <h5>{charging ? 'Charging profile comparison' : 'Thermal simulation outputs'}</h5>
      {charging ? chargingComparison(assessment) : thermalComparison(assessment)}
    </section>
    <section className="intervention-subsection">
      <h5>Available evidence and provenance</h5>
      {evidence.length ? <div className="evidence-table">{evidence.map((row, index) => <article key={`${row.path}-${index}`}>
        <b>{row.path.replaceAll('_', ' ')}</b><span>{displayValue(row.value, row.unit)}</span>
        <small>{labelEvidenceSource(row.provenance.source_class)} · {String(row.provenance.verification_status ?? 'Verification unavailable')} · {String(row.provenance.source_id ?? 'Source ID unavailable')}</small>
        <small>Battery {String(row.provenance.battery_id ?? 'identity unavailable')}{row.provenance.timestamp ? ` · ${String(row.provenance.timestamp)}` : ''}</small>
      </article>)}</div> : <p className="intervention-unavailable">No model input evidence was supplied.</p>}
      {charging && <ChargingTraceInfo inputs={inputs} />}
    </section>
    <section className="intervention-subsection">
      <h5>Eligibility</h5>
      <p className="intervention-eligibility-reason">{explanations.length ? explanations.join(' ') : 'No eligibility explanation was returned.'}</p>
      {Array.isArray(assessment.constraint_violations) && assessment.constraint_violations.length > 0 && <ul>{assessment.constraint_violations.map((item, index) => <li key={index}>{item}</li>)}</ul>}
      {missing.length > 0 && <><h6>Missing evidence</h6><ul>{missing.map(item => <li key={item}>{item.replaceAll('_', ' ')}</li>)}</ul></>}
    </section>
    {(assumptions.length > 0 || limitations.length > 0) && <details className="intervention-notes"><summary>Assumptions and limitations</summary>{assumptions.length > 0 && <><h6>Assumptions</h6><ul>{assumptions.map(item => <li key={item}>{item}</li>)}</ul></>}{limitations.length > 0 && <><h6>Limitations</h6><ul>{limitations.map(item => <li key={item}>{item}</li>)}</ul></>}</details>}
  </article>
}

function ChargingTraceInfo({ inputs }: { inputs: Record<string, unknown> }) {
  const spec = object(inputs.battery_specification)
  const baselineId = inputs.baseline_profile_id
  const interventionId = inputs.intervention_profile_id
  const constraints = object(inputs.constraint_set_provenance)
  const constraintSet = object(inputs.charging_constraints)
  const baselineTrace = Array.isArray(inputs.baseline_trace_provenance) ? inputs.baseline_trace_provenance : []
  const interventionTrace = Array.isArray(inputs.intervention_trace_provenance) ? inputs.intervention_trace_provenance : []
  return <div className="charging-trace-info">
    <p>Profiles: {typeof baselineId === 'string' ? baselineId : 'baseline unavailable'} → {typeof interventionId === 'string' ? interventionId : 'intervention unavailable'}</p>
    <p>Battery: {[spec.chemistry, spec.manufacturer, spec.model].filter(value => typeof value === 'string').join(' · ') || 'Specification unavailable'}</p>
    <p>Rated capacity: {object(spec.rated_capacity).value == null ? 'Unavailable' : displayValue(object(spec.rated_capacity).value, object(spec.rated_capacity).unit)}</p>
    <p>Complete battery-specific envelope: {constraintSet.constraints_complete === true ? 'Declared complete' : 'Incomplete or unavailable'}.</p>
    <p>Constraint source: {labelEvidenceSource(constraints.source_class)} · {String(constraints.verification_status ?? 'Verification unavailable')}</p>
    <p>Time-aligned samples: baseline {baselineTrace.length || 'Unavailable'} · intervention {interventionTrace.length || 'Unavailable'}</p>
    {[['Baseline trace provenance', baselineTrace], ['Intervention trace provenance', interventionTrace]].map(([label, rows]) => <div key={label as string} className="trace-provenance-list"><b>{label as string}</b>{(rows as Record<string, unknown>[]).slice(0, 6).map((row, index) => <small key={index}>{labelEvidenceSource(row.source_class)} · {String(row.verification_status ?? 'Verification unavailable')} · {String(row.source_id ?? 'Source ID unavailable')} · {displayValue(row.elapsed_s, 's')}</small>)}</div>)}
    <p>Limits are assessed only when exact-battery manufacturer or BMS documentation is verified. No universal limits are assumed.</p>
  </div>
}

export function InterventionResults({
  assessments,
  suggestedInterventionIds = [],
  loading = false,
  error = '',
  emptyMessage = 'No intervention model assessment was returned for this decision scope.',
}: {
  assessments: readonly ModelAssessment[]
  suggestedInterventionIds?: readonly string[]
  loading?: boolean
  error?: string
  emptyMessage?: string
}) {
  const state = assessmentViewState(loading, error, assessments)
  if (state === 'loading') return <div className="intervention-state" role="status">Loading intervention assessments…</div>
  if (state === 'error') return <div className="intervention-state intervention-error" role="alert">{error}</div>
  if (state === 'empty') return <div className="intervention-state">{emptyMessage}</div>
  const byId = new Map(assessments.map(item => [item.intervention_id, item]))
  const ordered = [byId.get('btms_inspection_optimization'), byId.get('adaptive_charging_profile_optimization')].filter((item): item is ModelAssessment => Boolean(item))
  return <div className="intervention-assessment-grid">{ordered.map(item => <AssessmentCard key={item.intervention_id} assessment={item} suggested={suggestedInterventionIds.includes(item.intervention_id)}/>)}</div>
}

export function AgenticRecommendation({ recommendation }: { recommendation: Record<string, unknown> }) {
  const advisory = object(recommendation.advisory)
  const steps = Array.isArray(advisory.practical_next_steps) ? advisory.practical_next_steps : []
  const candidate = typeof recommendation.candidate === 'string' ? recommendation.candidate : null
  const suggestion = typeof advisory.suggestion === 'string' ? advisory.suggestion : null
  return <div className="agentic-final-recommendation">
    <span>{candidate ? 'DECISION STATUS' : 'ADVISORY SUGGESTION — NOT VERIFIED'}</span>
    <h4>{candidate ?? suggestion ?? 'No recommendation or next-step suggestion is available.'}</h4>
    {typeof advisory.reason === 'string' && <p><b>Why:</b> {advisory.reason}</p>}
    {typeof recommendation.reason === 'string' && <p>{recommendation.reason}</p>}
    {steps.length > 0 && <><b>Practical next steps</b><ul>{steps.map((step, index) => <li key={index}>{String(step)}</li>)}</ul></>}
    <p className="decision-model-caveat">{typeof advisory.limitations === 'string' ? advisory.limitations : 'Thermal and charging assessments do not establish SOH improvement or maintenance effectiveness.'}</p>
  </div>
}

export function DecisionEvidenceSummary({ result }: { result: AgentDecisionResult }) {
  const evidence = Array.isArray(result.available_evidence) ? result.available_evidence : []
  return <section className="intervention-evidence-summary">
    <h5>Evidence used by the decision process</h5>
    {evidence.length ? <ul>{evidence.map((row, index) => <li key={index}>{Object.entries(row).map(([key, value]) => `${key.replaceAll('_', ' ')}: ${value == null ? 'Unavailable' : typeof value === 'object' ? JSON.stringify(value) : String(value)}`).join(' · ')}</li>)}</ul> : <p>No additional diagnostic evidence was supplied. The registered CNN snapshot still supplies the baseline state.</p>}
  </section>
}
