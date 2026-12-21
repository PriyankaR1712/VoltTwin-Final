import { useCallback, useEffect, useState } from 'react'
import type {
  EvidenceSourceClass,
  InterventionEvidencePayload,
  ThermalEvidence,
  VerificationStatus,
} from '../services/interventionContracts'

const thermalFields = [
  ['initial_temperature', 'Initial temperature', 'degC'],
  ['thermal_capacity', 'Effective thermal capacity', 'J/K'],
  ['heat_generation', 'Heat generation', 'W'],
  ['baseline_heat_removed', 'Baseline heat removed', 'W'],
  ['intervention_heat_removed', 'Intervention heat removed', 'W'],
  ['duration', 'Assessment duration', 's'],
] as const

type FieldName = typeof thermalFields[number][0]
type ThermalEntry = { value: string; unit: string }
type EvidenceBuilder = (snapshotVersion: number) => InterventionEvidencePayload | undefined
type Props = { batteryId: string; onRegisterBuilder: (builder: EvidenceBuilder) => void; onError: (message: string) => void }

export default function InterventionEvidenceForm({ batteryId, onRegisterBuilder, onError }: Props) {
  const [sourceClass, setSourceClass] = useState<EvidenceSourceClass>('manually_supplied')
  const [sourceId, setSourceId] = useState('')
  const [verification, setVerification] = useState<VerificationStatus>('unverified')
  const [timestamp, setTimestamp] = useState('')
  const [thermal, setThermal] = useState<Record<FieldName, ThermalEntry>>(() => Object.fromEntries(
    thermalFields.map(([name, , unit]) => [name, { value: '', unit }]),
  ) as Record<FieldName, ThermalEntry>)
  const [chargingJson, setChargingJson] = useState('')

  const build = useCallback((snapshotVersion: number): InterventionEvidencePayload | undefined => {
    const thermalPresent = Object.values(thermal).some(item => item.value.trim() !== '')
    const chargingPresent = chargingJson.trim() !== ''
    if (!thermalPresent && !chargingPresent) return undefined
    if (!batteryId.trim()) throw new Error('Enter a registered battery ID before supplying intervention evidence.')
    if (thermalPresent && !sourceId.trim()) throw new Error('Enter a source ID for the thermal evidence.')
    const provenance = {
      source_class: sourceClass,
      source_id: sourceId.trim(),
      verification_status: verification,
      battery_id: batteryId.trim(),
      timestamp: timestamp.trim() || null,
    }
    let thermalPayload: ThermalEvidence | undefined
    if (thermalPresent) {
      thermalPayload = Object.fromEntries(thermalFields.map(([name]) => {
        const item = thermal[name]
        if (!item.value.trim()) return [name, null]
        const value = Number(item.value)
        if (!Number.isFinite(value)) throw new Error(`${name.replaceAll('_', ' ')} must be a finite number.`)
        return [name, { value, unit: item.unit, provenance }]
      })) as ThermalEvidence
    }
    let charging: InterventionEvidencePayload['charging']
    if (chargingPresent) {
      try {
        charging = JSON.parse(chargingJson) as InterventionEvidencePayload['charging']
      } catch {
        throw new Error('Charging evidence must be valid JSON matching the displayed Stage 3 charging schema.')
      }
      if (!charging || typeof charging !== 'object' || Array.isArray(charging)) {
        throw new Error('Charging evidence must be a JSON object.')
      }
    }
    return {
      battery_id: batteryId.trim(),
      snapshot_version: snapshotVersion,
      ...(thermalPayload ? { thermal: thermalPayload } : {}),
      ...(charging ? { charging } : {}),
    }
  }, [batteryId, chargingJson, sourceClass, sourceId, thermal, timestamp, verification])

  useEffect(() => { onRegisterBuilder(build) }, [build, onRegisterBuilder])

  return <details className="evidence-entry-panel">
    <summary>Optional physical evidence for Maintenance A and B</summary>
    <p>Only enter sourced values. The form never fills missing measurements. Evidence is bound to the registered Twin version read immediately before the decision request; if the Twin changes before the decision snapshot, the backend rejects the mismatch.</p>
    <div className="control-fields evidence-provenance-fields">
      <label>THERMAL SOURCE TYPE<select value={sourceClass} onChange={event => setSourceClass(event.target.value as EvidenceSourceClass)}><option value="manually_supplied">Manually supplied</option><option value="dataset_measured">Dataset measured</option><option value="external_measured">Externally measured</option><option value="bms_record">BMS record</option><option value="manufacturer_documentation">Manufacturer documentation</option></select></label>
      <label>SOURCE ID<input value={sourceId} onChange={event => setSourceId(event.target.value)} placeholder="Document, sensor, or record ID"/></label>
      <label>VERIFICATION<select value={verification} onChange={event => setVerification(event.target.value as VerificationStatus)}><option value="unverified">Unverified</option><option value="verified">Verified</option><option value="not_applicable">Not applicable</option></select></label>
      <label>SOURCE TIMESTAMP<input value={timestamp} onChange={event => setTimestamp(event.target.value)} placeholder="Optional ISO timestamp"/></label>
    </div>
    <h5>Maintenance A · thermal evidence</h5>
    <div className="control-fields thermal-input-fields">{thermalFields.map(([name, label, defaultUnit]) => <label key={name}>{label}<div className="unit-input"><input type="number" step="any" value={thermal[name].value} onChange={event => setThermal(current => ({ ...current, [name]: { ...current[name], value: event.target.value } }))} placeholder="Not supplied"/><select aria-label={`${label} unit`} value={thermal[name].unit} onChange={event => setThermal(current => ({ ...current, [name]: { ...current[name], unit: event.target.value } }))}><option value={defaultUnit}>{defaultUnit}</option>{name === 'initial_temperature' && <option value="K">K</option>}</select></div></label>)}</div>
    <h5>Maintenance B · complete charging evidence</h5>
    <p>Paste only a complete Stage 3 <code>charging</code> object with battery specification, sourced constraints, and both time-aligned profile sample arrays. Each sample and constraint carries its own provenance. Aggregate feature summaries cannot be expanded into session traces.</p>
    <textarea className="charging-evidence-json" aria-label="Charging evidence JSON" value={chargingJson} onChange={event => setChargingJson(event.target.value)} placeholder="Paste the charging object described above; leave blank when unavailable." spellCheck={false}/>
    <details><summary>Charging evidence fields</summary><p>Required keys: <code>baseline_profile</code> and <code>intervention_profile</code>, each containing <code>profile_id</code> and <code>samples</code>. Each sample requires elapsed seconds, current amperes, voltage volts, SOC fraction, temperature, and provenance. Optional exact-battery specification keys include chemistry, manufacturer, model, rated capacity, current/voltage/temperature/SOC limits, and verified constraint provenance. Missing capacity leaves C-rate unavailable.</p></details>
    <button type="button" className="secondary-button" onClick={() => { try { build(0); onError('Evidence fields are structurally valid. The decision request will bind them to the current snapshot version.') } catch (error) { onError(error instanceof Error ? error.message : 'Evidence is invalid.') } }}>Check evidence fields</button>
  </details>
}
