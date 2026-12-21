import { useState } from 'react'
import { Link } from 'react-router-dom'
import { request } from '../services/api'

type PredictionResponse = {
  predicted_soh: number
  predicted_soh_percent: number
  model: string
  input_feature_count: number
  is_prediction: true
}

// Sample endpoint also returns historical values unrelated to the submitted prediction.
type SampleResponse = { battery_id: string; row_number: number; features: number[] }

export default function FeaturePredictionPanel(){
  const [batteryId,setBatteryId]=useState('XJTU-Battery-1')
  const [number,setNumber]=useState('1')
  const [features,setFeatures]=useState('')
  const [data,setData]=useState<PredictionResponse|null>(null)
  const [error,setError]=useState('')
  const [busy,setBusy]=useState(false)
  const load=async()=>{
    setError('');setData(null)
    const sampleNumber=Number(number)
    if(!Number.isInteger(sampleNumber)||sampleNumber<1||sampleNumber>8){setError('Select a sample battery from 1 through 8.');return}
    setBusy(true)
    try{const sample=await request<SampleResponse>(`/sample-battery/${sampleNumber}`);if(!Array.isArray(sample.features)||sample.features.length!==67)throw new Error('The selected battery must contain exactly 67 features.');setFeatures(JSON.stringify(sample.features));setBatteryId(sample.battery_id)}
    catch(cause){setError(cause instanceof Error?cause.message:'Sample features unavailable.')}
    finally{setBusy(false)}
  }
  const run=async()=>{
    setError('');setData(null)
    let values:unknown
    try{values=JSON.parse(features)}catch{setError('Features must be a valid JSON array containing 67 numbers.');return}
    if(!Array.isArray(values)||values.length!==67||!values.every(value=>typeof value==='number'&&Number.isFinite(value))){setError('Enter exactly 67 finite numeric feature values.');return}
    setBusy(true)
    try{setData(await request<PredictionResponse>('/predict-soh',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({features:values})}))}
    catch(cause){setError(cause instanceof Error?cause.message:'CNN feature prediction failed.')}
    finally{setBusy(false)}
  }
  return <div className="feature-assessment">
    <section className="panel"><div className="panel-heading"><h3>CNN feature input</h3><span>67 HANDCRAFTED FEATURES</span></div>
      <div className="control-fields"><label>SAMPLE BATTERY · 1–8<input type="number" min="1" max="8" value={number} onChange={event=>setNumber(event.target.value)}/></label><button className="secondary-button" onClick={()=>void load()} disabled={busy}>Load sample features</button><label>BATTERY ID<input value={batteryId} onChange={event=>setBatteryId(event.target.value)}/></label></div>
      <label>FEATURE VECTOR · JSON<textarea value={features} onChange={event=>setFeatures(event.target.value)} placeholder="Load a sample or paste 67 numeric features"/></label>
      <div className="button-row"><button className="primary-button" onClick={()=>void run()} disabled={busy}>{busy?'Predicting…':'Run SOH prediction'}</button><Link className="secondary-button" to="/analysis">Inspect feature definitions</Link><Link className="secondary-button" to="/ai-assessment">Assess interventions with a registered Twin</Link></div>
      {error&&<p className="error-message" role="alert">{error}</p>}
    </section>
    {data&&<div className="result-stack"><div className="metric-row"><div className="metric"><span>CNN-PREDICTED SOH</span><strong>{data.predicted_soh_percent.toFixed(2)}<small>%</small></strong></div><div className="metric"><span>MODEL</span><strong>{data.model}</strong></div><div className="metric"><span>INPUT FEATURE COUNT</span><strong>{data.input_feature_count}</strong></div></div><section className="panel"><h3>Prediction only</h3><p>This endpoint returns a CNN SOH prediction. It does not run a maintenance intervention model, project intervention outcomes, or recommend maintenance.</p><p className="caveat">XJTU handcrafted aggregate features do not contain complete thermal trajectories or time-aligned charging-session traces.</p><Link className="secondary-button" to="/ai-assessment">Open Agentic AI assessment</Link></section></div>}
  </div>
}