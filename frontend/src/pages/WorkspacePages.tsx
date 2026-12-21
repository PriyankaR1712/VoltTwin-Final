import { useCallback, useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { Area, AreaChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import FeatureExplorer from '../components/FeatureExplorer'
import VehicleArt from '../components/VehicleArt'
import FeaturePredictionPanel from './FeaturePredictionPanel'
import ActivityOverview from '../components/ActivityOverview'
import InterventionEvidenceForm from '../components/InterventionEvidenceForm'
import { AgenticRecommendation, DecisionEvidenceSummary, InterventionResults } from '../components/InterventionResults'
import { assessRegisteredInterventions, buildAdaptiveWatermark, getDecisionDetail, getTwinHistory, getTwinSnapshotMetadata, getTwinState, json, request, submitAgentDecision, wsUrl, type TwinHistory, type TwinState } from '../services/api'
import { extractModelAssessments, type AgentDecisionResult, type InterventionAssessmentResponse, type InterventionEvidencePayload } from '../services/interventionContracts'
import './DecisionDetail.css'

// Endpoint payloads have distinct runtime schemas; narrow them where displayed.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type AnyData = Record<string, any>
const initialBattery = () => localStorage.getItem('volttwin-battery-id') || 'XJTU-B1-Sheet1'
function useBatteryId(workflow: string) {
  const storageKey = `volttwin-battery-${workflow}`
  const [id, setId] = useState(() => localStorage.getItem(storageKey) || initialBattery())
  const update = (value: string) => { setId(value); localStorage.setItem(storageKey, value) }
  return [id, update] as const
}
function PageIntro({kicker,title,copy,children}:{kicker:string;title:string;copy:string;children?:React.ReactNode}) { return <div className="page-intro"><div><p className="eyebrow">{kicker}</p><h2>{title}</h2><p>{copy}</p></div>{children}</div> }
function Panel({title,meta,children,className=''}:{title:string;meta?:string;children:React.ReactNode;className?:string}) { return <section className={`panel ${className}`}><div className="panel-heading"><h3>{title}</h3>{meta&&<span>{meta}</span>}</div>{children}</section> }
function ErrorMessage({children}:{children:string}) { return children ? <div className="error-message" role="alert">{children}</div> : null }
function Empty({children}:{children:string}) { return <div className="empty-state"><span>Live</span><p>{children}</p></div> }
function Metric({label,value,unit}:{label:string;value:React.ReactNode;unit?:string}) { return <div className="metric"><span>{label}</span><strong>{value}{unit&&<small>{unit}</small>}</strong></div> }
function ChartTip({active,payload,label}:{active?:boolean;payload?:AnyData[];label?:string|number}) { if (!active||!payload?.length) return null; return <div className="chart-tip"><b>Observation {label}</b>{payload.map((p,i)=><span key={i} style={{color:p.color}}>{p.name}: {typeof p.value==='number'?p.value.toFixed(4):String(p.value)}</span>)}</div> }

export function OverviewPage() {
  const [batteryId,setBatteryId]=useBatteryId('overview'); const [state,setState]=useState<TwinState|null>(null); const [history,setHistory]=useState<TwinHistory|null>(null); const [error,setError]=useState(''); const [busy,setBusy]=useState(false)
  const refresh=useCallback(async()=>{setBusy(true);setError('');try{const [s,h]=await Promise.all([getTwinState(batteryId),getTwinHistory(batteryId)]);setState(s);setHistory(h)}catch(e){setState(null);setHistory(null);setError(e instanceof Error?e.message:'Unable to load twin state.')}finally{setBusy(false)}},[batteryId])
  useEffect(()=>{const timer=window.setTimeout(()=>void refresh(),0);return()=>window.clearTimeout(timer)},[refresh])
  const chart=(history?.prediction_history??[]).map((p,i)=>({index:p.observation_index??i,soh:p.predicted_soh_percent}))
  return <><PageIntro kicker="SYSTEM OVERVIEW / OPERATIONAL STATE" title="The battery, in context." copy="A live view of registered digital twin state and recorded CNN predictions."><div className="battery-select"><label>REGISTERED TWIN<input value={batteryId} onChange={e=>setBatteryId(e.target.value)} onBlur={()=>void refresh()}/></label><button className="icon-button" onClick={()=>void refresh()} disabled={busy}>{busy?'...':'Refresh'}</button></div></PageIntro>
    <div className="metric-row"><Metric label="CURRENT PREDICTED SOH" value={state?.twin_state.soh_percent.toFixed(2)??'-'} unit="%"/><Metric label="TWIN CYCLE COUNT" value={state?.twin_state.cycle_count??'-'}/><Metric label="OBSERVATIONS" value={state?.last_observation_index==null?'-':state.last_observation_index+1}/><Metric label="CNN PREDICTIONS" value={state?.prediction_count??'-'}/></div>
    <ErrorMessage>{error}</ErrorMessage><div className="overview-grid"><Panel title="Prediction history" meta={history?.state_source??'CNN prediction history'} className="chart-panel">{chart.length?<ResponsiveContainer width="100%" height={280}><AreaChart data={chart}><defs><linearGradient id="overviewFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#ff42bf" stopOpacity={.3}/><stop offset="100%" stopColor="#8c49ff" stopOpacity={0}/></linearGradient></defs><CartesianGrid stroke="#39263e" strokeDasharray="3 5"/><XAxis dataKey="index" stroke="#887895"/><YAxis domain={[0,100]} stroke="#887895"/><Tooltip content={<ChartTip/>}/><Area type="monotone" dataKey="soh" name="Predicted SOH %" stroke="#ff52c4" fill="url(#overviewFill)" isAnimationActive animationDuration={650}/></AreaChart></ResponsiveContainer>:<Empty>{error?'Twin data unavailable.':'No prediction history has been recorded for this twin yet.'}</Empty>}</Panel>
      <Panel title="System activity" meta="LATEST BACKEND RECORDS"><ActivityOverview batteryId={batteryId} stateAvailable={Boolean(state)}/><p className="caveat">Live telemetry is not available from this simulation workspace.</p></Panel></div>
    <div className="quick-links"><Link to="/live-monitor">Start an observation stream <span>Open</span></Link><Link to="/ai-assessment">Run an AI assessment <span>Open</span></Link><Link to="/analysis">Explore analysis tools <span>Open</span></Link></div>
  </>
}

type StreamEvent={event:string;data?:AnyData;status?:AnyData;message?:string;action?:string}
export function LiveMonitorPage(){
  const [batteryId,setBatteryId]=useBatteryId('stream');const [batch,setBatch]=useState('1');const [sheet,setSheet]=useState('Sheet1');const [interval,setInterval]=useState('1');const [connected,setConnected]=useState(false);const [connectionState,setConnectionState]=useState<'disconnected'|'connecting'|'connected'|'disconnecting'>('disconnected');const [processedObservation,setProcessedObservation]=useState(false);const [status,setStatus]=useState('stopped');const [error,setError]=useState('');const [notice,setNotice]=useState('');const [state,setState]=useState<TwinState|null>(null);const [history,setHistory]=useState<TwinHistory|null>(null);const [last,setLast]=useState<AnyData|null>(null);const [working,setWorking]=useState(false);const socket=useRef<WebSocket|null>(null)
  const updateTwin=useCallback(async()=>{try{const [s,h]=await Promise.all([getTwinState(batteryId),getTwinHistory(batteryId)]);setState(s);setHistory(h)}catch(e){setError(e instanceof Error?e.message:'Unable to load twin.')}},[batteryId])
  useEffect(()=>{const timer=window.setTimeout(()=>void updateTwin(),0);return()=>window.clearTimeout(timer)},[updateTwin])
  useEffect(()=>()=>{const activeSocket=socket.current;if(activeSocket){activeSocket.onopen=null;activeSocket.onmessage=null;activeSocket.onerror=null;activeSocket.onclose=null;activeSocket.close(1000,'Leaving Live Monitor')}},[])
  const openStream=async()=>{if(connectionState==='connecting'||connectionState==='connected'||connectionState==='disconnecting')return;if(processedObservation){setError('This Twin has already processed stream observations. Choose a fresh battery ID before replaying.');return}setConnectionState('connecting');setWorking(true);setError('');setNotice('');try{
    try{await request(`/twin/${encodeURIComponent(batteryId)}/state`)}catch(e){if(!(e instanceof Error)||!e.message.toLowerCase().includes('no digital twin'))throw e;await request(`/twin/${encodeURIComponent(batteryId)}/initialize`,json({initial_soh:1}))}
    const s=await getTwinState(batteryId);if(s.last_observation_index!==null){throw new Error('This Twin already processed observations. Use a fresh battery ID before starting a replay; resetting the stream cursor does not reset Twin state.')}setState(s);setHistory(await getTwinHistory(batteryId))
    const url=new URL(wsUrl());url.searchParams.set('batch_number',batch);url.searchParams.set('sheet_name',sheet);url.searchParams.set('battery_id',batteryId)
    const ws=new WebSocket(url);socket.current=ws
    ws.onopen=()=>{setConnectionState('connected');setConnected(true);ws.send(JSON.stringify({action:'start'}));setNotice('Streaming connected.')}
    ws.onmessage=event=>{try{const msg=JSON.parse(event.data) as StreamEvent;if(msg.event==='connected'){setStatus(msg.status?.status??'stopped')}else if(msg.event==='observation'&&msg.data){setProcessedObservation(true);setLast(msg.data);setStatus(msg.data.stream_status?.status??'running');void updateTwin()}else if(msg.event==='completed'){setStatus('completed');setNotice('Dataset replay completed.')}else if(msg.event==='error'){setError(msg.message??'Stream reported an error.');if(msg.status?.status)setStatus(msg.status.status)}else if(msg.event==='command_response'&&msg.data){setStatus(msg.data.status??status);if(msg.data.status==='error')setError(msg.data.message??'Command failed.');else if(msg.data.message)setNotice(msg.data.message)}}catch{setError('Received an unreadable streaming event.')}}
    ws.onerror=()=>{setError('WebSocket connection failed. Check backend availability and dataset access.');setConnectionState('disconnected');ws.close()}
    ws.onclose=()=>{setConnected(false);setConnectionState('disconnected');setStatus(v=>v==='running'?'disconnected':v)}
  }catch(e){setConnectionState('disconnected');setError(e instanceof Error?e.message:'Could not initialize streaming.')}finally{setWorking(false)}}
  const send=(action:string,extra:AnyData={})=>{if(socket.current?.readyState!==WebSocket.OPEN){setError('There is no active WebSocket connection.');return}socket.current.send(JSON.stringify({action,...extra}))}
  const points=(history?.prediction_history??[]).map((p,i)=>({index:p.observation_index??i,soh:p.predicted_soh_percent}))
  return <><PageIntro kicker="LIVE MONITOR / DIGITAL TWIN" title="Observe every prediction." copy="Replay dataset observations through the registered CNN and Digital Twin. The vehicle is a visualization, not a physical connection."/>
    <div className="live-topline"><span className={`live-chip ${connected?'connected':''}`}><i/>{connected?`STREAM ${status.toUpperCase()}`:'STREAM DISCONNECTED'}</span><span className="live-note">DATASET REPLAY  |  NOT PHYSICAL TELEMETRY</span></div>
    <div className="live-hero panel"><div className="vehicle-wrap"><VehicleArt compact/><span className="battery-caption">ILLUSTRATIVE DIGITAL TWIN <i/> HIGH VOLTAGE PACK</span></div><div className="live-metrics"><Metric label="CNN-PREDICTED SOH" value={last?Number(last.predicted_soh_percent).toFixed(2):state?.twin_state.soh_percent.toFixed(2)??'-'} unit="%"/><Metric label="TWIN CYCLE COUNT" value={state?.twin_state.cycle_count??'-'}/><Metric label="PREDICTION COUNT" value={state?.prediction_count??'-'}/><Metric label="OBSERVATION INDEX" value={last?.observation_index??state?.last_observation_index??'-'}/></div></div>
    <div className="live-grid"><Panel title="Live prediction history" meta={history?.state_source??'CNN prediction history'} className="chart-panel">{points.length?<ResponsiveContainer width="100%" height={260}><AreaChart data={points}><defs><linearGradient id="liveFill" x1="0" y1="0" x2="0" y2="1"><stop stopColor="#fa3eb9" stopOpacity={.38}/><stop offset="1" stopColor="#9853ff" stopOpacity={0}/></linearGradient></defs><CartesianGrid stroke="#39263e" strokeDasharray="3 5"/><XAxis dataKey="index" stroke="#887895"/><YAxis domain={[0,100]} stroke="#887895"/><Tooltip content={<ChartTip/>}/><Area type="monotone" dataKey="soh" name="Predicted SOH %" stroke="#ff48bf" strokeWidth={2.5} fill="url(#liveFill)" isAnimationActive animationDuration={650}/></AreaChart></ResponsiveContainer>:<Empty>{error?'History is unavailable until Twin data loads.':'No prediction history yet. Initialize and start a dataset replay.'}</Empty>}</Panel>
      <Panel title="Replay controls" meta="WebSocket /ws/stream"><div className="control-fields"><label>BATTERY ID<input value={batteryId} disabled={connectionState!=='disconnected'} onChange={e=>{setBatteryId(e.target.value);setProcessedObservation(false);setState(null);setHistory(null);setLast(null);setNotice('Battery selection changed. A different ID is a new Twin; confirm it exists or will be initialized before replay.')}}/></label><label>BATCH<input type="number" min="1" value={batch} onChange={e=>setBatch(e.target.value)}/></label><label>SHEET<input value={sheet} onChange={e=>setSheet(e.target.value)}/></label><label>INTERVAL  |  SECONDS<input type="number" min="0.1" max="10" step="0.1" value={interval} onChange={e=>setInterval(e.target.value)}/></label></div><div className="button-row">{connectionState==='disconnected'?<button className="primary-button" onClick={()=>void openStream()} disabled={working||processedObservation}>{working?'Connecting...':'Initialize & connect'}</button>:connectionState==='connecting'?<button className="primary-button" disabled>Connecting...</button>:connectionState==='disconnecting'?<button className="primary-button" disabled>Disconnecting...</button>:<><button className="primary-button" onClick={()=>send(status==='running'?'pause':'resume')}>{status==='running'?'Pause':'Resume'}</button><button className="secondary-button" onClick={()=>send('status')}>Refresh status</button><button className="secondary-button" onClick={()=>{setConnectionState('disconnecting');socket.current?.close(1000,'User disconnected');setConnected(false);setNotice(processedObservation?'Disconnected. A fresh Twin ID is required before another replay.':'Disconnected before an observation. You may connect again if the server reports a clean stream state.')}}>Disconnect</button><button className="secondary-button" onClick={()=>{send('reset');setNotice('Cursor reset requested. A new Twin ID is required to replay processed observations.')}}>Reset cursor</button></>}<button className="secondary-button" onClick={()=>send('set_interval',{interval:Number(interval)})} disabled={!connected}>Apply interval</button></div><ErrorMessage>{error}</ErrorMessage>{notice&&<p className="notice-text">{notice}</p>}<p className="caveat">The stream uses CNN predictions to update the Twin. Dataset labels are comparison values only. Reset does not reset an already-updated Twin; use a new battery ID for a fresh replay. Disconnecting does not reset backend stream or Twin state. This page does not auto-reconnect; if an observation was processed, use a fresh registered Twin ID. If no observation was processed, retry only after confirming the backend did not advance the stream.</p></Panel></div>
  </>
}

const goalDefaults={goal_id:'maintain_soh',horizon_cycles:100,target_soh:0.8,assessment_scope:'auto'}
function Robot({state}:{state:'idle'|'working'|'done'|'warning'}){return <div className={`robot robot-${state}`} aria-label={`Assessment ${state}`}><div className="robot-aura"/><div className="robot-head"><span className="robot-antenna"/><div className="robot-eyes"><i/><i/></div><span className="robot-mouth"/></div><div className="robot-body"><i/><i/></div><span className="robot-arm left"/><span className="robot-arm right"/></div>}
export function AssessmentPage(){const [mode,setMode]=useState<'goal'|'features'>('goal');return <>{mode==='goal'?<><div className="subnav"><button className="selected" onClick={()=>setMode('features')}>Goal assessment · choose feature workflow ?</button></div><GoalAssessment/></>:<><PageIntro kicker="INTELLIGENCE / FEATURE PREDICTION" title="Estimate health from model inputs." copy="Submit 67 handcrafted battery features to the existing CNN-backed prediction workflow."/><div className="subnav"><button onClick={()=>setMode('goal')}>Goal assessment</button></div><FeaturePredictionPanel/></>}</>}
function GoalAssessment(){
  const [batteryId,setBatteryId]=useBatteryId('assessment')
  const [goalId,setGoalId]=useState(goalDefaults.goal_id)
  const [horizon,setHorizon]=useState(String(goalDefaults.horizon_cycles))
  const [target,setTarget]=useState(String(goalDefaults.target_soh))
  const [scope,setScope]=useState(goalDefaults.assessment_scope)
  const [fault,setFault]=useState(false)
  const [thermal,setThermal]=useState(false)
  const [imbalance,setImbalance]=useState(false)
  const [charging,setCharging]=useState(false)
  const [codes,setCodes]=useState('')
  const [result,setResult]=useState<AnyData|null>(null)
  const [demoResult,setDemoResult]=useState<AnyData|null>(null)
  const [error,setError]=useState('')
  const [evidenceMessage,setEvidenceMessage]=useState('')
  const [busy,setBusy]=useState<'production'|'demo'|null>(null)
  const evidenceBuilder=useRef<((version:number)=>InterventionEvidencePayload|undefined)|null>(null)
  const registerEvidenceBuilder=useCallback((builder:(version:number)=>InterventionEvidencePayload|undefined)=>{evidenceBuilder.current=builder},[])
  const validatedGoal=()=>{
    if(!batteryId.trim())throw new Error('Enter a battery ID first.')
    if(!goalId.trim())throw new Error('Enter a goal ID.')
    const cycles=Number(horizon)
    if(!Number.isInteger(cycles)||cycles<0||cycles>100000)throw new Error('Horizon must be a whole number from 0 to 100000.')
    let soh:number|null=null
    if(target.trim()){soh=Number(target);if(!Number.isFinite(soh)||soh<0||soh>1)throw new Error('Target SOH must be a number between 0 and 1, or left blank.')}
    return {battery_id:batteryId.trim(),goal:{goal_id:goalId.trim(),horizon_cycles:cycles,target_soh:soh,assessment_scope:scope,diagnostic_evidence:null as AnyData|null}}
  }
  const diagnostics=()=>{const evidence:AnyData={};if(fault)evidence.confirmed_fault=true;if(thermal)evidence.thermal_alert=true;if(imbalance)evidence.cell_voltage_imbalance=true;if(charging)evidence.charging_anomaly=true;if(codes.trim())evidence.bms_fault_codes=codes.split(',').map(s=>s.trim()).filter(Boolean);return Object.keys(evidence).length?evidence:null}
  const run=async()=>{
    setError('');setEvidenceMessage('');setResult(null);setDemoResult(null)
    let payload
    try{payload=validatedGoal()}catch(e){setError(e instanceof Error?e.message:'Check the assessment inputs.');return}
    payload.goal.diagnostic_evidence=diagnostics()
    setBusy('production')
    try{
      const draft=evidenceBuilder.current?.(0)
      const evidence=draft?evidenceBuilder.current?.((await getTwinSnapshotMetadata(payload.battery_id)).version):undefined
      const response=await submitAgentDecision({...payload,...(evidence?{intervention_evidence:evidence}:{})})
      setResult(response as unknown as AnyData)
    }catch(e){setError(e instanceof Error?e.message:'Assessment failed.')}finally{setBusy(null)}
  }
  const runDemo=async()=>{
    setError('');setEvidenceMessage('');setResult(null);setDemoResult(null)
    let payload
    try{payload=validatedGoal()}catch(e){setError(e instanceof Error?e.message:'Check the assessment inputs.');return}
    payload.goal.assessment_scope='counterfactual_comparison';payload.goal.diagnostic_evidence=null
    setBusy('demo')
    try{setDemoResult(await request<AnyData>('/api/agent/demo-decide',json({...payload,mode:'illustrative_demo'})))}catch(e){setError(e instanceof Error?e.message:'Illustrative demo failed.')}finally{setBusy(null)}
  }
  return <>
    <PageIntro kicker="INTELLIGENCE / GOAL-DIRECTED ASSESSMENT" title="Ask the twin what comes next." copy="Deterministic tool-using assessment against one registered Digital Twin snapshot. The robot is a visual guide, not an additional agent."/>
    <div className="assessment-grid">
      <Panel title="Assessment brief" meta="GOAL SPEC / V1">
        <div className="control-fields">
          <label>REGISTERED BATTERY ID<input value={batteryId} onChange={event=>setBatteryId(event.target.value)}/></label>
          <label>GOAL ID<input value={goalId} onChange={event=>setGoalId(event.target.value)}/></label>
          <label>HORIZON | CYCLES<input type="number" min="0" max="100000" value={horizon} onChange={event=>setHorizon(event.target.value)}/></label>
          <label>TARGET SOH | FRACTION<input type="number" min="0" max="1" step="0.01" value={target} onChange={event=>setTarget(event.target.value)} placeholder="Optional"/></label>
          <label>ASSESSMENT SCOPE<select value={scope} onChange={event=>setScope(event.target.value)}><option value="auto">Automatic</option><option value="baseline_only">Baseline only</option><option value="counterfactual_comparison">Assess interventions</option></select></label>
          <label>BMS FAULT CODES<input value={codes} onChange={event=>setCodes(event.target.value)} placeholder="Comma separated, if known"/></label>
        </div>
        <div className="check-grid"><label className="check-label"><input type="checkbox" checked={thermal} onChange={event=>setThermal(event.target.checked)}/>Thermal alert</label><label className="check-label"><input type="checkbox" checked={imbalance} onChange={event=>setImbalance(event.target.checked)}/>Cell-voltage imbalance</label><label className="check-label"><input type="checkbox" checked={charging} onChange={event=>setCharging(event.target.checked)}/>Charging anomaly</label></div>
        <label className="check-label"><input type="checkbox" checked={fault} onChange={event=>setFault(event.target.checked)}/> Confirmed fault evidence</label>
        <InterventionEvidenceForm batteryId={batteryId} onRegisterBuilder={registerEvidenceBuilder} onError={setEvidenceMessage}/>
        {evidenceMessage&&<p className="notice-text" role="status">{evidenceMessage}</p>}
        <div className="button-row"><button className="primary-button" onClick={()=>void run()} disabled={busy!==null}>{busy==='production'?'Evaluating tools...':'Run AI assessment'}</button><button className="secondary-button" onClick={()=>void runDemo()} disabled={busy!==null}>{busy==='demo'?'Running demo...':'Run Illustrative Demo'}</button></div>
        <p className="caveat">Manual evidence is kept separate from CNN predictions. Synthetic demo output is isolated and visibly marked. Thermal and charging descriptors are not treated as SOH improvements.</p>
        <ErrorMessage>{error}</ErrorMessage>
      </Panel>
      <div className="robot-panel panel"><Robot state={busy?'working':error?'warning':result||demoResult?'done':'idle'}/><span className="robot-status">{busy?'ASSESSMENT IN PROGRESS':error?'ASSESSMENT NEEDS ATTENTION':result||demoResult?'ASSESSMENT COMPLETE':'READY WHEN YOU ARE'}</span><p>{busy?'Evaluating the registered snapshot and supplied model evidence.':result||demoResult?'Decision and intervention outputs below are returned by the backend.':'Set a goal and evaluate the registered battery state.'}</p>{(result||demoResult)&&<span className="decision-id">{(result??demoResult)?.decision_id??(result??demoResult)?.decision_result?.decision_id}</span>}</div>
    </div>
    {result&&<DecisionResultView result={result} title="Production assessment"/>}
    {demoResult&&<div className="result-stack"><div role="alert" className="demo-warning"><strong>Illustrative demo · synthetic software evidence</strong><p>{demoResult.warning??'Synthetic software conditions are not evidence of real battery eligibility, physical safety, or maintenance effectiveness.'}</p><p>This result is separate from production evidence and does not change or replace a production assessment.</p></div><DecisionResultView result={demoResult.decision_result??{}} title="Illustrative demo decision"/></div>}
  </>
}

function DecisionResultView({result,title}:{result:AnyData;title:string}){
  const assessments=extractModelAssessments(result)
  const candidates=Array.isArray(result.candidate_evaluations)?result.candidate_evaluations as AnyData[]:[]
  const baseline=candidates.find(candidate=>candidate.scenario==='No maintenance')
  const recommendation=recordObject(result.final_recommendation)
  const recommendationStatus=typeof recommendation.status==='string'?readableLabel(recommendation.status):'Unavailable'
  const advisory=recordObject(recommendation.advisory)
  const suggestedIds=Array.isArray(advisory.suggested_intervention_ids)?advisory.suggested_intervention_ids.filter((item):item is string=>typeof item==='string'):[]
  return <div className="result-stack decision-results" aria-live="polite">
    <h3>{title}</h3>
    <div className="metric-row"><Metric label="DECISION STATUS" value={readableLabel(result.termination_status)}/><Metric label="ASSESSMENT PATH" value={readableLabel(result.assessment_path)}/><Metric label="GOAL STATUS" value={readableLabel(result.goal_status)}/><Metric label="TWIN SNAPSHOT" value={result.snapshot_metadata?.snapshot_version??'Unavailable'}/></div>
    <Panel title="Baseline SOH projection" meta="EXPERIMENTAL DIGITAL TWIN BASELINE"><div className="baseline-projection"><strong>{formatSoh(baseline?.projected_soh)}</strong><span>Projected after {baseline?.additional_cycles??'Unavailable'} requested cycles. This baseline is experimental and not a validated physical forecast.</span></div></Panel>
    <Panel title="Maintenance assessments" meta={`${assessments.length} MODEL RESULTS`}><InterventionResults assessments={assessments} suggestedInterventionIds={suggestedIds} emptyMessage="No intervention assessment was run for this scope. Choose automatic or intervention assessment to evaluate Maintenance A and B."/></Panel>
    <Panel title="Evidence used by the decision" meta="PROVENANCE KEPT SEPARATE"><DecisionEvidenceSummary result={result as unknown as AgentDecisionResult}/></Panel>
    <Panel title="Final Agentic AI recommendation" meta={recommendationStatus}><AgenticRecommendation recommendation={recommendation}/></Panel>
    {Array.isArray(result.explanation)&&result.explanation.length>0&&<Panel title="Decision explanation" meta="BACKEND EXPLANATION"><ul className="decision-explanation-list">{result.explanation.map((line:unknown,index:number)=><li key={index}>{String(line)}</li>)}</ul></Panel>}
  </div>
}
type AnalysisTab='counterfactual'|'degradation'|'replay'|'features'
export function AnalysisPage(){const [tab,setTab]=useState<AnalysisTab>('counterfactual');return <><PageIntro kicker="ANALYSIS / SIMULATION & EVIDENCE" title="Compare possibilities. Keep provenance." copy="Counterfactual projections, historical trends, sequential replay, and a catalogue of model inputs."/><div className="subnav">{([['counterfactual','Scenario analysis'],['degradation','Degradation'],['replay','Replay & RUL'],['features','Feature Catalogue']] as [AnalysisTab,string][]).map(([v,label])=><button key={v} className={tab===v?'selected':''} onClick={()=>setTab(v)}>{label}</button>)}</div>{tab==='counterfactual'?<CounterfactualView/>:tab==='degradation'?<DegradationView/>:tab==='replay'?<ReplayView/>:<section className="feature-view"><FeatureExplorer/></section>}</>}
function CounterfactualView(){
  const [batteryId,setBatteryId]=useBatteryId('counterfactual')
  const [additional,setAdditional]=useState('100')
  const [data,setData]=useState<InterventionAssessmentResponse|null>(null)
  const [error,setError]=useState('')
  const [busy,setBusy]=useState(false)
  const run=async()=>{
    setError('');setData(null)
    const cycles=Number(additional)
    if(!batteryId.trim()){setError('Enter a registered battery ID.');return}
    if(!Number.isInteger(cycles)||cycles<0||cycles>100000){setError('Additional cycles must be a whole number from 0 to 100000.');return}
    setBusy(true)
    try{setData(await assessRegisteredInterventions({battery_id:batteryId.trim(),additional_cycles:cycles}))}
    catch(cause){setError(cause instanceof Error?cause.message:'Intervention assessment failed.')}
    finally{setBusy(false)}
  }
  return <>
    <div className="inline-controls"><label>REGISTERED BATTERY<input value={batteryId} onChange={event=>setBatteryId(event.target.value)}/></label><label>ADDITIONAL CYCLES<input type="number" min="0" max="100000" value={additional} onChange={event=>setAdditional(event.target.value)}/></label><button className="primary-button" onClick={()=>void run()} disabled={busy}>{busy?'Assessing...':'Assess interventions'}</button></div>
    <ErrorMessage>{error}</ErrorMessage>
    {busy&&<InterventionResults assessments={[]} loading emptyMessage=""/>}
    {data&&<><div className="metric-row"><Metric label="BASELINE PROJECTED SOH" value={formatSoh(data.baseline.projected_soh)}/><Metric label="TWIN SNAPSHOT VERSION" value={data.snapshot_version}/><Metric label="CNN PREDICTIONS" value={data.prediction_count}/><Metric label="STATE SOURCE" value={data.state_source}/></div><Panel title="Experimental baseline" meta="NO-MAINTENANCE COMPARATOR"><p>{data.notice}</p><p>Projected SOH: {formatSoh(data.baseline.projected_soh)} after {data.baseline.additional_cycles} cycles. This projection is experimental, not a validated physical forecast.</p></Panel><Panel title="Maintenance assessments" meta="NOT SOH COUNTERFACTUALS"><InterventionResults assessments={Object.values(data.interventions)} emptyMessage="The backend returned no intervention model results."/></Panel></>}
    {!busy&&!data&&!error&&<Empty>Assess a registered Twin to see the baseline and available BTMS and charging evidence results.</Empty>}
  </>
}
function DegradationView(){const [sohText,setSohText]=useState('');const [future,setFuture]=useState('25');const [windowSize,setWindowSize]=useState('25');const [degradation,setDegradation]=useState<AnyData|null>(null);const [historical,setHistorical]=useState<AnyData|null>(null);const [busy,setBusy]=useState('');const [error,setError]=useState('');const run=async()=>{setError('');setDegradation(null);let vals:number[];try{vals=JSON.parse(sohText);if(!Array.isArray(vals)||vals.length<3||!vals.every(v=>typeof v==='number'&&Number.isFinite(v)&&v>=0&&v<=1))throw new Error('Enter at least three SOH fractions between 0 and 1.')}catch(e){setError(e instanceof Error?e.message:'Enter valid SOH JSON.');return}const f=Number(future),w=Number(windowSize);if(!Number.isInteger(f)||f<0||f>10000||!Number.isInteger(w)||w<3||w>1000){setError('Future samples must be 0-10000 and window size 3-1000.');return}setBusy('trend');try{setDegradation(await request<AnyData>('/estimate-degradation',json({observed_soh:vals,future_samples:f,window_size:w})))}catch(e){setError(e instanceof Error?e.message:'Trend estimate failed.')}finally{setBusy('')}};const load=async()=>{setError('');setBusy('history');try{setHistorical(await request<AnyData>('/historical-analysis'))}catch(e){setError(e instanceof Error?e.message:'Historical analysis failed.')}finally{setBusy('')}};return <div className="analysis-columns"><Panel title="Observed SOH trend" meta="EXPERIMENTAL FORECAST"><label>OBSERVED SOH  |  JSON ARRAY<textarea value={sohText} onChange={e=>setSohText(e.target.value)} placeholder="[0.95, 0.94, 0.93]"/></label><div className="inline-controls"><label>FUTURE SAMPLES<input type="number" value={future} onChange={e=>setFuture(e.target.value)}/></label><label>WINDOW SIZE<input type="number" value={windowSize} onChange={e=>setWindowSize(e.target.value)}/></label></div><button className="primary-button" onClick={()=>void run()} disabled={busy==='trend'}>{busy==='trend'?'Estimating...':'Estimate degradation'}</button>{degradation&&<div className="result-mini"><b>{degradation.projected_soh_percent}% projected SOH</b><span>Trend: {degradation.trend_percentage_points_per_sample??'-'} pp/sample | window {degradation.window_size_used??'-'} | R-squared {degradation.trend_r_squared??'Unavailable'} ? latest observed {degradation.latest_observed_soh==null?'Unavailable':(degradation.latest_observed_soh*100).toFixed(2)+'%'} </span><p>{degradation.notice}</p><small>Forecast type: {degradation.forecast_type??'Unavailable'} ? observation count: {degradation.observation_count??'-'}</small></div>}</Panel><Panel title="Historical workbook" meta="BACKEND ANALYSIS"><p className="muted-copy">Summarize the available workbook sheets using actual historical observations.</p><button className="secondary-button" onClick={()=>void load()} disabled={busy==='history'}>{busy==='history'?'Loading...':'Load historical analysis'}</button>{historical&&<div className="sheet-list">{(Object.entries(historical.sheets??{}) as [string,AnyData][]).map(([name,s])=><div key={name}><b>{name}</b><span>{s.observation_count} observations</span><strong>{s.last_observed_soh==null?'-':(s.last_observed_soh*100).toFixed(2)+'%'}</strong><small>First {s.first_observed_soh==null?'-':(s.first_observed_soh*100).toFixed(2)}% | net {s.net_change_percentage_points??'-'} pp</small><small>Full trend {s.linear_trend_percentage_points_per_sample??'-'} pp/sample | recent {s.recent_trend_percentage_points_per_sample??'-'} pp/sample (n={s.recent_window_size??'-'})</small><small>R- {s.linear_trend_r_squared??'Unavailable'} ? range {s.minimum_observed_soh==null?'-':(s.minimum_observed_soh*100).toFixed(2)} ? {s.maximum_observed_soh==null?'-':(s.maximum_observed_soh*100).toFixed(2)}%</small></div>)}</div>}</Panel><ErrorMessage>{error}</ErrorMessage></div>}

function ReplayView(){const [batteryId,setBatteryId]=useBatteryId('replay');const [sheet,setSheet]=useState('Sheet1');const [result,setResult]=useState<AnyData|null>(null);const [error,setError]=useState('');const [busy,setBusy]=useState(false);const run=async()=>{setError('');setResult(null);if(!batteryId.trim()){setError('Enter a battery ID.');return}setBusy(true);try{setResult(await request<AnyData>('/replay-battery',json({battery_id:batteryId.trim(),sheet_name:sheet.trim()})))}catch(e){setError(e instanceof Error?e.message:'Replay failed.')}finally{setBusy(false)}};const observations=result?.observations??[];return <><div className="inline-controls"><label>BATTERY ID<input value={batteryId} onChange={e=>setBatteryId(e.target.value)}/></label><label>WORKBOOK SHEET<input value={sheet} onChange={e=>setSheet(e.target.value)}/></label><button className="primary-button" onClick={()=>void run()} disabled={busy}>{busy?'Replaying...':'Run sequential replay'}</button></div><ErrorMessage>{error}</ErrorMessage>{result&&<><div className="metric-row"><Metric label="OBSERVATIONS" value={result.observation_count}/><Metric label="MAE" value={result.mae_percentage_points} unit="pp"/><Metric label="RMSE" value={result.rmse_percentage_points} unit="pp"/><Metric label="RUL" value={result.rul_estimate?.rul_observations??'-'} unit={result.rul_estimate?.unit??'observations'}/></div><Panel title="Prediction against replay observations" meta="DATASET ORDER  |  NOT VERIFIED PHYSICAL CYCLE ORDER">{observations.length?<ResponsiveContainer width="100%" height={280}><LineChart data={observations}><CartesianGrid stroke="#39263e" strokeDasharray="3 5"/><XAxis dataKey="observation_index" stroke="#887895"/><YAxis domain={[0,100]} stroke="#887895"/><Tooltip content={<ChartTip/>}/><Line type="monotone" dataKey="predicted_soh_percent" name="CNN prediction %" stroke="#ff48bf" dot={false}/><Line type="monotone" dataKey="actual_soh_percent" name="Dataset label %" stroke="#a77cff" dot={false}/></LineChart></ResponsiveContainer>:<Empty>No observations returned.</Empty>}</Panel><p className="caveat">Replay follows the workbook's existing row order. It does not establish verified physical cycle order; RUL is reported in observations, not validated physical cycles.</p></>}</>}

function recordObject(value: unknown): AnyData {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as AnyData
    : {}
}

function finiteNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

function readableLabel(value: unknown, fallback = 'Unavailable'): string {
  if (typeof value !== 'string' || !value.trim()) return fallback
  return value.replaceAll('_', ' ').replace(/\s+/g, ' ').trim()
}

function formatSoh(value: unknown): string {
  const number = finiteNumber(value)
  return number === null ? 'Unavailable' : `${(number * 100).toFixed(2)}%`
}

function formatTimestamp(value: unknown): string {
  if (typeof value !== 'string' || !value) return 'Timestamp unavailable'
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString()
}

function DecisionDetailPanel({ record }: { record: AnyData | null }) {
  if (!record) return <Panel title="Decision detail" meta="SELECT A RECORD"><Empty>Select a saved decision to inspect its immutable record.</Empty></Panel>
  const result = recordObject(record.result)
  const recommendation = recordObject(recordObject(record.final_decision).model_based_recommendation ?? result.final_recommendation)
  const advisory = recordObject(recommendation.advisory)
  const suggestedIds = Array.isArray(advisory.suggested_intervention_ids) ? advisory.suggested_intervention_ids.filter((item): item is string => typeof item === 'string') : []
  const goal = recordObject(record.goal_spec)
  const assessments = extractModelAssessments({ ...result, intervention_assessments: record.intervention_assessments })
  const candidates = Array.isArray(result.candidate_evaluations) ? result.candidate_evaluations as AnyData[] : []
  const baselineCandidate = candidates.find(candidate => candidate.scenario === 'No maintenance')
  const baselineRecord = recordObject(record.baseline_result)
  const baselineResult = recordObject(baselineRecord.result ?? baselineRecord)
  const baselineSoh = finiteNumber(baselineCandidate?.projected_soh) ?? finiteNumber(baselineResult.projected_soh)
  const explanations = Array.isArray(record.explanation) ? record.explanation.filter((line:unknown):line is string=>typeof line==='string'&&Boolean(line.trim())) : []
  const decisionStatus = readableLabel(record.decision_status, 'Status unavailable')
  const recommendationStatus = readableLabel(recommendation.status, 'Unavailable')
  const tools = Array.isArray(record.tool_outcomes) ? record.tool_outcomes.map(recordObject) : []
  const emptyMessage = result.assessment_path === 'baseline_only'
    ? 'This decision requested a baseline only; no intervention models were run.'
    : 'No Stage 3 intervention assessments were saved. This legacy record remains available in its original technical payload.'
  return <Panel title="Decision detail" meta="SAVED DECISION REPORT" className="decision-detail-panel">
    <div className="decision-report">
      <header className="decision-report-header"><div><span className="decision-report-kicker">{readableLabel(goal.goal_id ?? record.goal_id,'Goal unavailable')}</span><h4>Decision report</h4><p>{record.battery_id ?? 'Battery identifier unavailable'} · {formatTimestamp(record.created_at_utc)}</p></div><div className="decision-status-pair"><span className={`report-badge workflow-${String(record.decision_status??'unknown').toLowerCase()}`}>Workflow {decisionStatus}</span><span className="report-badge action-none">{recommendation.candidate?'Recommendation generated':'No recommendation'}</span></div></header>
    <section className="decision-report-section"><div className="decision-section-heading"><h5>Baseline SOH projection</h5><span>Experimental Digital Twin baseline</span></div><div className="baseline-projection"><strong>{formatSoh(baselineSoh)}</strong><span>This projection is recorded separately. It is not a validated physical forecast.</span></div></section>
    <section className="decision-report-section"><div className="decision-section-heading"><h5>Maintenance assessments</h5><span>{assessments.length} model results</span></div><InterventionResults assessments={assessments} suggestedInterventionIds={suggestedIds} emptyMessage={emptyMessage}/></section>
    <section className="decision-report-section"><div className="decision-section-heading"><h5>Final Agentic AI recommendation</h5><span>{recommendationStatus}</span></div><AgenticRecommendation recommendation={recommendation}/></section>
    <section className="decision-report-section"><div className="decision-section-heading"><h5>Decision evidence</h5><span>Recorded by the backend</span></div><DecisionEvidenceSummary result={result as unknown as AgentDecisionResult}/></section>
    {explanations.length>0&&<details className="explanation-details"><summary>Decision explanation ({explanations.length} items)</summary><ul>{explanations.map((line,index)=><li key={`${index}-${line}`}>{line}</li>)}</ul></details>}
    <details className="technical-details"><summary><span>Technical execution details</span><small>{tools.length} registered tool outcomes</small></summary>{tools.length?<div className="technical-tool-list">{tools.map((tool,index)=><article className="technical-tool-row" key={tool.outcome_id??`${tool.tool_name}-${index}`}><div className="technical-tool-heading"><b>{readableLabel(tool.tool_name,`Tool ${index+1}`)}</b><span className={`tool-status-badge tool-status-${String(tool.status??'unknown').toLowerCase()}`}>{readableLabel(tool.status,'Status unavailable')}</span></div><small>Execution {tool.execution_order??'Unavailable'} · {tool.executed===true?'Executed':tool.executed===false?'Not executed':'Execution state unavailable'}</small><details className="technical-payload"><summary>Inspect original payload and errors</summary><pre>{JSON.stringify(tool,null,2)}</pre></details></article>)}</div>:<Empty>No registered tool outcomes were stored.</Empty>}{record.failure_details&&<details className="technical-failure-details"><summary>Decision failure details</summary><pre>{JSON.stringify(record.failure_details,null,2)}</pre></details>}</details>
    </div>
  </Panel>
}
export function DecisionsPage(){const [batteryId,setBatteryId]=useBatteryId('decisions');const [items,setItems]=useState<AnyData[]>([]);const [selected,setSelected]=useState<AnyData|null>(null);const [error,setError]=useState('');const [busy,setBusy]=useState(false);const [nextCursor,setNextCursor]=useState<string|null>(null);const [currentCursor,setCurrentCursor]=useState<string|null>(null);const [cursorHistory,setCursorHistory]=useState<(string|null)[]>([]);const load=useCallback(async(cursor:string|null=null,history:(string|null)[]=[])=>{setError('');setBusy(true);try{const query=new URLSearchParams({limit:'50'});if(cursor)query.set('cursor',cursor);const d=await request<AnyData>(`/api/agent/batteries/${encodeURIComponent(batteryId)}/decisions?${query}`);setItems(d.items??[]);setNextCursor(d.next_cursor??null);setCurrentCursor(cursor);setCursorHistory(history);setSelected(null)}catch(e){setItems([]);setNextCursor(null);setCurrentCursor(null);setError(e instanceof Error?e.message:'Could not load decisions.')}finally{setBusy(false)}},[batteryId]);const detail=async(id:string)=>{setError('');try{setSelected(await getDecisionDetail(id) as unknown as AnyData)}catch(e){setError(e instanceof Error?e.message:'Could not load decision detail.')}};useEffect(()=>{const timer=window.setTimeout(()=>void load(),0);return()=>window.clearTimeout(timer)},[load]);return <><PageIntro kicker="DECISIONS / STAGE 4 HISTORY" title="A record of what the system decided." copy="Browse persisted decision records and inspect the evidence, tools, and outcomes saved with each one."><div className="battery-select"><label>BATTERY ID<input value={batteryId} onChange={e=>setBatteryId(e.target.value)} onBlur={()=>void load(null,[])}/></label><button className="icon-button" onClick={()=>void load(null,[])} disabled={busy}>Refresh</button></div></PageIntro><ErrorMessage>{error}</ErrorMessage><div className="decision-layout"><Panel title="Saved decisions" meta={busy?'LOADING':`${items.length} RECORDS`}><div className="decision-list">{items.map((d:AnyData)=><button key={d.decision_id} className={`decision-item${selected?.decision_id===d.decision_id?' selected':''}`} onClick={()=>void detail(d.decision_id)}><span className={`decision-status ${d.decision_status}`}/><span><b>{d.goal_id}</b><small>{new Date(d.created_at).toLocaleString()}  |  {d.battery_id}</small></span><strong>{d.decision_status}</strong></button>)}{!busy&&!items.length&&<Empty>{error?'Decision history unavailable.':'No persisted decisions found for this battery.'}</Empty>}</div><div className="button-row"><button className="secondary-button" disabled={busy||cursorHistory.length===0} onClick={()=>void load(cursorHistory[cursorHistory.length-1]??null,cursorHistory.slice(0,-1))}>Previous page</button><button className="secondary-button" disabled={busy||!nextCursor} onClick={()=>void load(nextCursor,[...cursorHistory,currentCursor])}>Next page</button></div></Panel><DecisionDetailPanel record={selected}/></div></>}
function AdaptiveEvaluation({batteryId,setBatteryId}:{batteryId:string;setBatteryId:(v:string)=>void}){const [goalId,setGoalId]=useState('maintain_soh');const [horizon,setHorizon]=useState('100');const [target,setTarget]=useState('0.8');const [data,setData]=useState<AnyData|null>(null);const [error,setError]=useState('');const [busy,setBusy]=useState(false);const run=async()=>{setError('');setData(null);setBusy(true);try{const [state]=await Promise.all([getTwinState(batteryId)]);const goal={goal_id:goalId.trim(),horizon_cycles:Number(horizon),target_soh:Number(target),assessment_scope:'auto',diagnostic_evidence:null};const response=await request<AnyData>('/api/agent/adaptive-decide',json({battery_id:batteryId,goal,event_watermark:buildAdaptiveWatermark(state)}));setData(response);localStorage.setItem('volttwin-adaptive-result',JSON.stringify(response))}catch(e){setError(e instanceof Error?e.message:'Adaptive evaluation failed.')}finally{setBusy(false)}};return <><Panel title="Evaluation inputs" meta="TWIN STATE WATERMARK"><div className="inline-controls"><label>BATTERY ID<input value={batteryId} onChange={e=>setBatteryId(e.target.value)}/></label><label>GOAL ID<input value={goalId} onChange={e=>setGoalId(e.target.value)}/></label><label>HORIZON<input type="number" min="0" max="100000" value={horizon} onChange={e=>setHorizon(e.target.value)}/></label><label>TARGET SOH<input type="number" min="0" max="1" step=".01" value={target} onChange={e=>setTarget(e.target.value)}/></label><button className="primary-button" onClick={()=>void run()} disabled={busy}>{busy?'Evaluating...':'Evaluate adaptive policy'}</button></div><p className="caveat">The request reads the current registered Twin state and sends its prediction count, version, and observation index as the event watermark.</p></Panel><ErrorMessage>{error}</ErrorMessage>{data&&<><div className="metric-row"><Metric label="EVALUATION STATUS" value={data.evaluation_status??'-'}/><Metric label="EVENT WATERMARK" value={JSON.stringify(data.event_watermark??'-')}/><Metric label="DECISION ID" value={data.decision_id??'-'}/><Metric label="PERSISTENCE" value={data.decision_persistence_status??'-'}/></div><Panel title="Reassessment outcome" meta="ACTUAL API RESPONSE"><pre className="response-json">{JSON.stringify(data,null,2)}</pre></Panel><p className="caveat">The backend does not expose an adaptive event listing endpoint. This view displays only the evaluation response and saved Stage 4 decision links.</p></>}</>}
export function AdaptivePage(){const [batteryId,setBatteryId]=useBatteryId('adaptive');return <><PageIntro kicker="INTELLIGENCE / ADAPTIVE EVALUATION" title="Review policy evaluations." copy="Adaptive policy records remain separate from the BTMS and battery-aware charging assessments shown in Goal Assessment."/><AdaptiveEvaluation batteryId={batteryId} setBatteryId={setBatteryId}/><p className="caveat">The legacy replay-based maintenance recommendation panel has been retired. Use Goal Assessment to evaluate Maintenance A and B against a registered Twin snapshot.</p></>}
