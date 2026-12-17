import { useCallback, useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import FeatureExplorer from '../components/FeatureExplorer'
import VehicleArt from '../components/VehicleArt'
import FeaturePredictionPanel from './FeaturePredictionPanel'
import ActivityOverview from '../components/ActivityOverview'
import { buildAdaptiveWatermark, getTwinHistory, getTwinState, json, request, wsUrl, type TwinHistory, type TwinState } from '../services/api'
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
  const [batteryId,setBatteryId]=useBatteryId('assessment');const [goalId,setGoalId]=useState(goalDefaults.goal_id);const [horizon,setHorizon]=useState(String(goalDefaults.horizon_cycles));const [target,setTarget]=useState(String(goalDefaults.target_soh));const [scope,setScope]=useState(goalDefaults.assessment_scope);const [fault,setFault]=useState(false);const [thermal,setThermal]=useState(false);const [imbalance,setImbalance]=useState(false);const [charging,setCharging]=useState(false);const [codes,setCodes]=useState('');const [result,setResult]=useState<AnyData|null>(null);const [demoResult,setDemoResult]=useState<AnyData|null>(null);const [error,setError]=useState('');const [busy,setBusy]=useState<'production'|'demo'|null>(null)
  const validatedGoal=()=>{if(!batteryId.trim())throw new Error('Enter a battery ID first.');if(!goalId.trim())throw new Error('Enter a goal ID.');const cycles=Number(horizon);if(!Number.isInteger(cycles)||cycles<0||cycles>100000)throw new Error('Horizon must be a whole number from 0 to 100000.');let soh:number|null=null;if(target.trim()){soh=Number(target);if(!Number.isFinite(soh)||soh<0||soh>1)throw new Error('Target SOH must be a number between 0 and 1, or left blank.')}return {battery_id:batteryId.trim(),goal:{goal_id:goalId.trim(),horizon_cycles:cycles,target_soh:soh,assessment_scope:scope,diagnostic_evidence:null as AnyData|null}}}
  const diagnostics=()=>{const evidence:AnyData={};if(fault)evidence.confirmed_fault=true;if(thermal)evidence.thermal_alert=true;if(imbalance)evidence.cell_voltage_imbalance=true;if(charging)evidence.charging_anomaly=true;if(codes.trim())evidence.bms_fault_codes=codes.split(',').map(s=>s.trim()).filter(Boolean);return Object.keys(evidence).length?evidence:null}
  const run=async()=>{setError('');setResult(null);setDemoResult(null);let payload;try{payload=validatedGoal()}catch(e){setError(e instanceof Error?e.message:'Check the assessment inputs.');return}payload.goal.diagnostic_evidence=diagnostics();setBusy('production');try{setResult(await request<AnyData>('/api/agent/decide',json(payload)))}catch(e){setError(e instanceof Error?e.message:'Assessment failed.')}finally{setBusy(null)}}
  const runDemo=async()=>{setError('');setResult(null);setDemoResult(null);let payload;try{payload=validatedGoal()}catch(e){setError(e instanceof Error?e.message:'Check the assessment inputs.');return}payload.goal.assessment_scope='counterfactual_comparison';payload.goal.diagnostic_evidence=null;setBusy('demo');try{setDemoResult(await request<AnyData>('/api/agent/demo-decide',json({...payload,mode:'illustrative_demo'})))}catch(e){setError(e instanceof Error?e.message:'Illustrative demo failed.')}finally{setBusy(null)}}
  return <><PageIntro kicker="INTELLIGENCE / GOAL-DIRECTED ASSESSMENT" title="Ask the twin what comes next." copy="Deterministic tool-using assessment against the registered Digital Twin. The robot is a visual guide, not an additional agent."/><div className="assessment-grid"><Panel title="Assessment brief" meta="GOAL SPEC / V1"><div className="control-fields"><label>REGISTERED BATTERY ID<input value={batteryId} onChange={e=>setBatteryId(e.target.value)}/></label><label>GOAL ID<input value={goalId} onChange={e=>setGoalId(e.target.value)}/></label><label>HORIZON  |  CYCLES<input type="number" min="0" max="100000" value={horizon} onChange={e=>setHorizon(e.target.value)}/></label><label>TARGET SOH  |  FRACTION<input type="number" min="0" max="1" step="0.01" value={target} onChange={e=>setTarget(e.target.value)} placeholder="Optional"/></label><label>ASSESSMENT SCOPE<select value={scope} onChange={e=>setScope(e.target.value)}><option value="auto">Automatic</option><option value="baseline_only">Baseline only</option><option value="counterfactual_comparison">Compare counterfactuals</option></select></label><label>BMS FAULT CODES<input value={codes} onChange={e=>setCodes(e.target.value)} placeholder="Comma separated, if known"/></label></div><div className="check-grid"><label className="check-label"><input type="checkbox" checked={thermal} onChange={e=>setThermal(e.target.checked)}/>Thermal alert</label><label className="check-label"><input type="checkbox" checked={imbalance} onChange={e=>setImbalance(e.target.checked)}/>Cell-voltage imbalance</label><label className="check-label"><input type="checkbox" checked={charging} onChange={e=>setCharging(e.target.checked)}/>Charging anomaly</label></div><label className="check-label"><input type="checkbox" checked={fault} onChange={e=>setFault(e.target.checked)}/> Confirmed fault evidence</label><div className="button-row"><button className="primary-button" onClick={()=>void run()} disabled={busy!==null}>{busy==='production'?'Evaluating tools...':'Run AI assessment'}</button><button className="secondary-button" onClick={()=>void runDemo()} disabled={busy!==null}>{busy==='demo'?'Running demo...':'Run Illustrative Demo'}</button></div><p className="caveat">Production assessment uses documented production feasibility rules only. The illustrative demo is a separate response-only path using synthetic software conditions.</p><ErrorMessage>{error}</ErrorMessage></Panel><div className="robot-panel panel"><Robot state={busy?'working':error?'warning':result||demoResult?'done':'idle'}/><span className="robot-status">{busy?'ASSESSMENT IN PROGRESS':error?'ASSESSMENT NEEDS ATTENTION':result||demoResult?'ASSESSMENT COMPLETE':'READY WHEN YOU ARE'}</span><p>{busy?'Evaluating registered twin evidence and available tools.':result||demoResult?'Decision and tool outcomes below are returned by the backend.':'Set a goal and evaluate the registered battery state.'}</p>{(result||demoResult)&&<span className="decision-id">{(result??demoResult)?.decision_result?.decision_id??(result??demoResult)?.decision_id}</span>}</div></div>
    {result&&<DecisionResultView result={result} title="Production assessment"/>}
    {demoResult&&<div className="result-stack"><div role="alert" className="caveat" style={{border:'1px solid #d69b45',padding:16,borderRadius:10,background:'#2a1b0c',color:'#ffe0a3'}}><strong>Illustrative demo warning</strong><p>{demoResult.warning??'This demo uses synthetic software conditions and is not evidence of real battery eligibility, physical safety, or maintenance effectiveness.'}</p><p>This result does not change or replace a production assessment.</p></div><DecisionResultView result={demoResult.decision_result??{}} title="Illustrative demo decision"/></div>}
  </>
}

function DecisionResultView({result,title}:{result:AnyData;title:string}){
  const candidates:AnyData[]=Array.isArray(result.candidate_evaluations)?result.candidate_evaluations:[];const recommendation=recordObject(result.final_recommendation);const ranking=recordObject(result.utility_ranking);const feasibility=recordObject(result.intervention_feasibility);const outcomes:Array<AnyData>=Array.isArray(result.tool_outcomes)?result.tool_outcomes:[]
  const interventions=candidates.filter(c=>c.scenario&&c.scenario!=='No maintenance')
  const utilities=recordObject(ranking.utilities);const utilityEntries=Object.entries(utilities).filter((entry):entry is [string,number]=>typeof entry[1]==='number'&&Number.isFinite(entry[1]));const maxUtility=Math.max(0,...utilityEntries.map(([,value])=>Math.abs(value)))
  const statusLabel=(value:unknown)=>typeof value==='string'&&value?value.replaceAll('_',' ').replace(/^\w/,letter=>letter.toUpperCase()):'Unavailable'
  return <div className="result-stack"><h3>{title}</h3><div className="metric-row"><Metric label="DECISION STATUS" value={result.termination_status??'-'}/><Metric label="ASSESSMENT PATH" value={result.assessment_path??'-'}/><Metric label="SELECTED ACTION" value={result.selected_action??'No action selected'}/><Metric label="GOAL STATUS" value={result.goal_status??'-'}/></div>
    <Panel title="Final recommendation" meta={recommendation.status?statusLabel(recommendation.status):'UNAVAILABLE'} className="recommendation-panel">{recommendation.status==='recommended'&&recommendation.candidate&&<h3 style={{color:'#ff9bdd',fontSize:22}}>{recommendation.candidate}</h3>}{recommendation.status==='no_recommendation'&&<h3 style={{color:'#ff9bdd',fontSize:22}}>No intervention recommended</h3>}{recommendation.reason&&<p>{recommendation.reason}</p>}</Panel>
    <Panel title="Utility ranking" meta={ranking.formula_version??'SIMULATED UTILITY'}>{ranking.formula&&<p>{ranking.formula}</p>}{utilityEntries.length?<div className="scenario-bars">{utilityEntries.map(([name,value])=><div className="scenario-row" key={name} style={{gridTemplateColumns:'minmax(110px,1fr) minmax(80px,2fr) auto'}}><span>{name}</span><div className="bar-track" aria-label={`${name} simulated utility`}><i style={{width:`${maxUtility?Math.max(2,Math.abs(value)/maxUtility*100):0}%`}}/></div><b>{value.toFixed(4)}</b></div>)}</div>:<Empty>No utility ranking was returned.</Empty>}{Array.isArray(ranking.ranked_groups)&&ranking.ranked_groups.length>0&&<p>Ranked groups: {ranking.ranked_groups.map((group:unknown)=>Array.isArray(group)?group.join(', '):String(group)).join(' · ')}</p>}</Panel>
    <Panel title="Intervention assessments" meta={`${interventions.length} INTERVENTIONS`}>{interventions.length?<div className="scenario-cards">{interventions.map((candidate:AnyData,index:number)=>{const name=String(candidate.scenario);const assessed=recordObject(candidate.feasibility??feasibility[candidate.candidate_label??name]);const missing=Array.isArray(assessed.missing_evidence)?assessed.missing_evidence:[];const reasons=Array.isArray(assessed.reasons)?assessed.reasons.filter((reason:unknown)=>{const item=recordObject(reason);return item.code==='intervention_definition_undocumented'||item.code==='eligibility_requirements_undocumented'||item.code==='required_evidence_missing_or_unaccepted'}):[];return <article className="scenario-card" key={`${name}-${index}`}><span>{candidate.candidate_label??name}</span><strong>{typeof candidate.utility==='number'?candidate.utility.toFixed(4):'Unavailable'}<small> utility</small></strong><small>Feasibility: {statusLabel(candidate.feasibility_status??assessed.status)}</small><small>Eligibility: {statusLabel(candidate.eligibility)}</small>{typeof assessed.explanation==='string'&&<p>{assessed.explanation}</p>}{missing.length>0&&<div><small>Missing documentation or evidence</small><ul>{missing.map((item:unknown,i:number)=><li key={i}>{String(item)}</li>)}</ul></div>}{reasons.map((reason:unknown,i:number)=>{const item=recordObject(reason);return typeof item.explanation==='string'?<p key={i}>{item.explanation}</p>:null})}<details><summary>Technical details</summary><pre className="response-json">{JSON.stringify({candidate,feasibility:assessed},null,2)}</pre></details></article>})}</div>:<Empty>No intervention assessments were returned.</Empty>}</Panel>
    <Panel title="Tool execution" meta={`${outcomes.length} EXECUTIONS`}>{outcomes.length?<div className="tool-list">{outcomes.map((tool:AnyData,index:number)=><article key={index}><span className={`tool-status ${tool.status}`}>{statusLabel(tool.status)}</span><b>{tool.tool_name??'Unavailable'}</b><small>Execution {tool.execution_order??'Unavailable'}</small><details><summary>Technical details</summary><pre className="response-json">{JSON.stringify(tool,null,2)}</pre></details></article>)}</div>:<Empty>No tool execution outcomes were returned.</Empty>}</Panel>
    <details><summary>Full decision details</summary><pre className="response-json">{JSON.stringify(result,null,2)}</pre></details>
  </div>
}

type AnalysisTab='counterfactual'|'degradation'|'replay'|'features'
export function AnalysisPage(){const [tab,setTab]=useState<AnalysisTab>('counterfactual');return <><PageIntro kicker="ANALYSIS / SIMULATION & EVIDENCE" title="Compare possibilities. Keep provenance." copy="Counterfactual projections, historical trends, sequential replay, and a catalogue of model inputs."/><div className="subnav">{([['counterfactual','Scenario analysis'],['degradation','Degradation'],['replay','Replay & RUL'],['features','Feature Catalogue']] as [AnalysisTab,string][]).map(([v,label])=><button key={v} className={tab===v?'selected':''} onClick={()=>setTab(v)}>{label}</button>)}</div>{tab==='counterfactual'?<CounterfactualView/>:tab==='degradation'?<DegradationView/>:tab==='replay'?<ReplayView/>:<section className="feature-view"><FeatureExplorer/></section>}</>}
function CounterfactualView(){const [batteryId,setBatteryId]=useBatteryId('counterfactual');const [additional,setAdditional]=useState('100');const [data,setData]=useState<AnyData|null>(null);const [error,setError]=useState('');const [busy,setBusy]=useState(false);const run=async()=>{setError('');setData(null);const n=Number(additional);if(!Number.isInteger(n)||n<0||n>100000){setError('Additional cycles must be a whole number from 0 to 100000.');return}setBusy(true);try{setData(await request<AnyData>(`/twin/${encodeURIComponent(batteryId)}/counterfactual`,json({additional_cycles:n})))}catch(e){setError(e instanceof Error?e.message:'Scenario evaluation failed.')}finally{setBusy(false)}};const scenarios=data?.scenarios??[];return <><div className="inline-controls"><label>REGISTERED BATTERY<input value={batteryId} onChange={e=>setBatteryId(e.target.value)}/></label><label>ADDITIONAL CYCLES<input type="number" min="0" max="100000" value={additional} onChange={e=>setAdditional(e.target.value)}/></label><button className="primary-button" onClick={()=>void run()} disabled={busy}>{busy?'Simulating...':'Run comparison'}</button></div><ErrorMessage>{error}</ErrorMessage>{data&&<><div className="metric-row"><Metric label="SNAPSHOT PREDICTED SOH" value={Number(data.baseline?.projected_soh_percent??data.snapshot_soh_percent).toFixed(2)} unit="%"/><Metric label="OBSERVATION WATERMARK" value={data.latest_observation_index??'-'}/><Metric label="TWIN VERSION" value={data.snapshot_version??'-'}/></div><Panel title="Counterfactual projected SOH" meta="SIMULATED  |  NOT MEASURED">{scenarios.length?<ResponsiveContainer width="100%" height={290}><BarChart data={scenarios.map((s:AnyData)=>({name:s.scenario??s.name,soh:Number(s.projected_soh_percent??s.projected_soh*100),utility:s.utility}))}><CartesianGrid stroke="#39263e" strokeDasharray="3 5"/><XAxis dataKey="name" stroke="#887895"/><YAxis domain={[0,100]} stroke="#887895"/><Tooltip content={<ChartTip/>}/><Bar dataKey="soh" name="Projected SOH %" radius={[7,7,0,0]}>{scenarios.map((_:AnyData,i:number)=><Cell key={i} fill={i===0?'#655875':i%2?'#ff45b7':'#9453ff'}/>)}</Bar></BarChart></ResponsiveContainer>:<Empty>No scenarios returned.</Empty>}</Panel><div className="scenario-cards">{scenarios.map((s:AnyData,i:number)=><article className="scenario-card" key={i}><span>{s.scenario??s.name??`Scenario ${i+1}`}</span><strong>{Number(s.projected_soh_percent??s.projected_soh*100).toFixed(2)}<small>%</small></strong><small>Utility: {s.utility??'Not provided'}  |  Feasibility: {s.feasibility??'Not provided'}</small></article>)}</div><p className="caveat">Counterfactual outcomes are simulated projections from the registered Twin snapshot, not measured physical battery results.</p></>}</>}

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

function isBaselineScenario(scenario: AnyData): boolean {
  return scenario.scenario_type === 'baseline'
    || String(scenario.scenario_name ?? '').trim().toLowerCase() === 'no maintenance'
}

function feasibilityFor(scenario: AnyData): { status: string | null; reasons: string[] } {
  const resultData = recordObject(scenario.result_data)
  const feasibility = recordObject(scenario.feasibility)
  const resultFeasibility = recordObject(resultData.feasibility)
  const rawStatus = typeof scenario.feasibility === 'string'
    ? scenario.feasibility
    : feasibility.status ?? resultData.feasibility_status ?? resultFeasibility.status
  const status = typeof rawStatus === 'string' ? rawStatus.toLowerCase() : null
  const rawReasons = feasibility.reasons ?? resultFeasibility.reasons
  const reasons = Array.isArray(rawReasons)
    ? rawReasons.map((reason: unknown) => {
      if (typeof reason === 'string') return reason
      const item = recordObject(reason)
      return typeof item.explanation === 'string'
        ? item.explanation
        : typeof item.code === 'string' ? readableLabel(item.code) : ''
    }).filter(Boolean)
    : []
  const explanation = feasibility.explanation ?? resultFeasibility.explanation
  if (!reasons.length && typeof explanation === 'string' && explanation) reasons.push(explanation)
  return { status, reasons: [...new Set(reasons)] }
}

function feasibilityLabel(status: string | null): string {
  if (status === 'feasible') return 'Feasible'
  if (status === 'infeasible' || status === 'not_feasible') return 'Not feasible'
  if (status === 'unknown') return 'Unknown'
  return 'Not recorded'
}

function DecisionDetailPanel({ record }: { record: AnyData | null }) {
  if (!record) {
    return <Panel title="Decision detail" meta="SELECT A RECORD"><Empty>Select a saved decision to inspect its immutable record.</Empty></Panel>
  }

  const result = recordObject(record.result)
  const finalDecision = recordObject(record.final_decision)
  const recommendation = recordObject(finalDecision.model_based_recommendation ?? result.final_recommendation)
  const goal = recordObject(record.goal_spec)
  const rawAction = finalDecision.selected_action ?? result.selected_action
  const hasAction = typeof rawAction === 'string'
    && rawAction.length > 0
    && rawAction !== 'no_intervention_selected'
    && recommendation.status !== 'no_recommendation'
  const actionLabel = hasAction ? readableLabel(rawAction) : 'No recommendation'
  const scenarios = Array.isArray(record.scenarios) ? record.scenarios.map(recordObject) : []
  const baseline = scenarios.find(isBaselineScenario)
  const baselineResult = recordObject(record.baseline_result)
  const baselineSoh = finiteNumber(baseline?.projected_soh) ?? finiteNumber(baselineResult.projected_soh)
  const candidates = scenarios.filter(scenario => !isBaselineScenario(scenario))
  const candidateFeasibility = candidates.map(scenario => ({ scenario, assessment: feasibilityFor(scenario) }))
  const hasCompleteFeasibility = candidates.length > 0
    && candidateFeasibility.every(({ assessment }) => ['feasible', 'infeasible', 'not_feasible', 'unknown'].includes(assessment.status ?? ''))
  const eligibleCount = hasCompleteFeasibility
    ? candidateFeasibility.filter(({ assessment }) => assessment.status === 'feasible').length
    : null
  const explanations = Array.isArray(record.explanation)
    ? record.explanation.filter((line: unknown): line is string => typeof line === 'string' && Boolean(line.trim()))
    : typeof record.explanation === 'string' && record.explanation.trim() ? [record.explanation] : []
  const explanationText = explanations.slice(0, 2).join(' ')
  const showFullExplanation = explanations.length > 2 || explanations.some(line => line.length > 240)
  const decisionStatus = readableLabel(record.decision_status, 'Status unavailable')
  const goalTitle = readableLabel(goal.goal_id ?? record.goal_id, 'Goal unavailable')
  const recommendationReason = typeof recommendation.reason === 'string' ? recommendation.reason : ''
  const noRecommendationReason = eligibleCount === 0
    ? candidateFeasibility.some(({ assessment }) => assessment.status === 'unknown')
      ? 'No candidate passed the recorded eligibility checks. Unknown feasibility remains unknown and is not treated as eligible.'
      : 'No candidate passed the recorded feasibility checks.'
    : recommendationReason || 'The saved decision contains no selected action.'
  const tools = Array.isArray(record.tool_outcomes) ? record.tool_outcomes.map(recordObject) : []

  return <Panel title="Decision detail" meta="SAVED DECISION REPORT" className="decision-detail-panel">
    <div className="decision-report">
      <header className="decision-report-header">
        <div>
          <span className="decision-report-kicker">{goalTitle}</span>
          <h4>Decision report</h4>
          <p>{record.battery_id ?? 'Battery identifier unavailable'} <span aria-hidden="true">·</span> {formatTimestamp(record.created_at_utc)}</p>
        </div>
        <div className="decision-status-pair" aria-label="Workflow and action status">
          <span className={`report-badge workflow-${String(record.decision_status ?? 'unknown').toLowerCase()}`}>Workflow {decisionStatus}</span>
          <span className={`report-badge ${hasAction ? 'action-selected' : 'action-none'}`}>{hasAction ? 'Action selected' : 'No action selected'}</span>
        </div>
      </header>

      <section className="decision-report-section">
        <div className="decision-section-heading"><h5>Decision summary</h5><span>{readableLabel(record.assessment_scope, 'Scope unavailable')}</span></div>
        <div className="decision-summary-card">
          <span className="decision-summary-label">{hasAction ? 'Selected action' : 'Outcome'}</span>
          <strong>{actionLabel}</strong>
          {explanationText && <p className="decision-explanation">{explanationText}</p>}
          {showFullExplanation && <details className="explanation-details"><summary>Read full explanation ({explanations.length} items)</summary><ul>{explanations.map((line, index) => <li key={`${index}-${line}`}>{line}</li>)}</ul></details>}
          {!hasAction && <p className="no-recommendation-reason">{noRecommendationReason}</p>}
          {eligibleCount !== null && <span className="summary-feasibility">{eligibleCount} of {candidates.length} candidates eligible</span>}
        </div>
      </section>

      <section className="decision-report-section">
        <div className="decision-section-heading"><h5>Outcome summary</h5><span>Model-based projected outcomes</span></div>
        <div className="decision-outcome-metrics">
          <article><span>Baseline projected SOH</span><strong>{formatSoh(baselineSoh)}</strong></article>
          {eligibleCount !== null && <article><span>Eligible candidates</span><strong>{eligibleCount} <small>/ {candidates.length}</small></strong></article>}
        </div>
        {candidates.length > 0 && <div className="candidate-outcome-list">
          {candidates.map((scenario, index) => {
            const projected = finiteNumber(scenario.projected_soh)
            const storedDifference = finiteNumber(recordObject(scenario.result_data).difference_vs_baseline)
            const difference = storedDifference ?? (projected !== null && baselineSoh !== null ? projected - baselineSoh : null)
            return <div className="candidate-outcome" key={scenario.scenario_id ?? `${scenario.scenario_name}-${index}`}>
              <span>{readableLabel(scenario.scenario_name, `Candidate ${index + 1}`)}</span>
              <strong>{formatSoh(projected)}</strong>
              <small>{difference === null ? 'Difference unavailable' : `${difference > 0 ? '+' : ''}${(difference * 100).toFixed(2)} pp vs baseline`}</small>
            </div>
          })}
        </div>}
      </section>

      <section className="decision-report-section">
        <div className="decision-section-heading"><h5>Scenario comparison</h5><span>Model-based estimates · not physically validated</span></div>
        {scenarios.length ? <div className="scenario-comparison-list">
          {scenarios.map((scenario, index) => {
            const projected = finiteNumber(scenario.projected_soh)
            const storedDifference = finiteNumber(recordObject(scenario.result_data).difference_vs_baseline)
            const difference = isBaselineScenario(scenario) ? null : storedDifference ?? (projected !== null && baselineSoh !== null ? projected - baselineSoh : null)
            const assessment = feasibilityFor(scenario)
            return <article className="scenario-comparison-row" key={scenario.scenario_id ?? `${scenario.scenario_name}-${index}`}>
              <div><b>{readableLabel(scenario.scenario_name, `Scenario ${index + 1}`)}</b><small>{isBaselineScenario(scenario) ? 'Baseline comparator' : feasibilityLabel(assessment.status)}</small></div>
              <strong>{formatSoh(projected)}</strong>
              <span>{difference === null ? '—' : `${difference > 0 ? '+' : ''}${(difference * 100).toFixed(2)} pp`}</span>
            </article>
          })}
        </div> : <Empty>No scenario outcomes were stored with this decision.</Empty>}
        <p className="decision-model-caveat">These are model-based projections from the saved decision record. They do not validate physical safety or guarantee maintenance effectiveness.</p>
      </section>

      <section className="decision-report-section">
        <div className="decision-section-heading"><h5>Feasibility assessment</h5><span>Recorded model-based eligibility</span></div>
        {candidates.length ? <div className="feasibility-list">
          {candidateFeasibility.map(({ scenario, assessment }, index) => <article className="feasibility-row" key={scenario.scenario_id ?? `${scenario.scenario_name}-${index}`}>
            <div className="feasibility-row-heading"><b>{readableLabel(scenario.scenario_name, `Candidate ${index + 1}`)}</b><span className={`feasibility-badge feasibility-${assessment.status ?? 'unrecorded'}`}>{feasibilityLabel(assessment.status)}</span></div>
            {assessment.reasons.length
              ? <ul>{assessment.reasons.map((reason, reasonIndex) => <li key={`${reasonIndex}-${reason}`}>{reason}</li>)}</ul>
              : <p>{assessment.status ? 'No reason text was stored for this feasibility state.' : 'Feasibility was not recorded for this candidate.'}</p>}
          </article>)}
        </div> : <Empty>No candidate feasibility assessments were stored.</Empty>}
        <p className="decision-model-caveat">Unknown feasibility is displayed as unknown and is never counted as eligible.</p>
      </section>

      <details className="technical-details">
        <summary><span>Technical execution details</span><small>{tools.length} registered tool outcomes</small></summary>
        {tools.length ? <div className="technical-tool-list">
          {tools.map((tool, index) => <article className="technical-tool-row" key={tool.outcome_id ?? `${tool.tool_name}-${index}`}>
            <div className="technical-tool-heading"><b>{readableLabel(tool.tool_name, `Tool ${index + 1}`)}</b><span className={`tool-status-badge tool-status-${String(tool.status ?? 'unknown').toLowerCase()}`}>{readableLabel(tool.status, 'Status unavailable')}</span></div>
            <small>Execution {tool.execution_order ?? '—'} <span>·</span> {tool.executed === true ? 'Executed' : tool.executed === false ? 'Not executed' : 'Execution state unavailable'}</small>
            <details className="technical-payload"><summary>Inspect original payload and errors</summary><pre>{JSON.stringify(tool, null, 2)}</pre></details>
          </article>)}
        </div> : <Empty>No registered tool outcomes were stored.</Empty>}
        {record.failure_details && <details className="technical-failure-details"><summary>Decision failure details</summary><pre>{JSON.stringify(record.failure_details, null, 2)}</pre></details>}
      </details>
    </div>
  </Panel>
}

export function DecisionsPage(){const [batteryId,setBatteryId]=useBatteryId('decisions');const [items,setItems]=useState<AnyData[]>([]);const [selected,setSelected]=useState<AnyData|null>(null);const [error,setError]=useState('');const [busy,setBusy]=useState(false);const [nextCursor,setNextCursor]=useState<string|null>(null);const [currentCursor,setCurrentCursor]=useState<string|null>(null);const [cursorHistory,setCursorHistory]=useState<(string|null)[]>([]);const load=useCallback(async(cursor:string|null=null,history:(string|null)[]=[])=>{setError('');setBusy(true);try{const query=new URLSearchParams({limit:'50'});if(cursor)query.set('cursor',cursor);const d=await request<AnyData>(`/api/agent/batteries/${encodeURIComponent(batteryId)}/decisions?${query}`);setItems(d.items??[]);setNextCursor(d.next_cursor??null);setCurrentCursor(cursor);setCursorHistory(history);setSelected(null)}catch(e){setItems([]);setNextCursor(null);setCurrentCursor(null);setError(e instanceof Error?e.message:'Could not load decisions.')}finally{setBusy(false)}},[batteryId]);const detail=async(id:string)=>{setError('');try{setSelected(await request<AnyData>(`/api/agent/decisions/${encodeURIComponent(id)}`))}catch(e){setError(e instanceof Error?e.message:'Could not load decision detail.')}};useEffect(()=>{const timer=window.setTimeout(()=>void load(),0);return()=>window.clearTimeout(timer)},[load]);return <><PageIntro kicker="DECISIONS / STAGE 4 HISTORY" title="A record of what the system decided." copy="Browse persisted decision records and inspect the evidence, tools, and outcomes saved with each one."><div className="battery-select"><label>BATTERY ID<input value={batteryId} onChange={e=>setBatteryId(e.target.value)} onBlur={()=>void load(null,[])}/></label><button className="icon-button" onClick={()=>void load(null,[])} disabled={busy}>Refresh</button></div></PageIntro><ErrorMessage>{error}</ErrorMessage><div className="decision-layout"><Panel title="Saved decisions" meta={busy?'LOADING':`${items.length} RECORDS`}><div className="decision-list">{items.map((d:AnyData)=><button key={d.decision_id} className={`decision-item${selected?.decision_id===d.decision_id?' selected':''}`} onClick={()=>void detail(d.decision_id)}><span className={`decision-status ${d.decision_status}`}/><span><b>{d.goal_id}</b><small>{new Date(d.created_at).toLocaleString()}  |  {d.battery_id}</small></span><strong>{d.decision_status}</strong></button>)}{!busy&&!items.length&&<Empty>{error?'Decision history unavailable.':'No persisted decisions found for this battery.'}</Empty>}</div><div className="button-row"><button className="secondary-button" disabled={busy||cursorHistory.length===0} onClick={()=>void load(cursorHistory[cursorHistory.length-1]??null,cursorHistory.slice(0,-1))}>Previous page</button><button className="secondary-button" disabled={busy||!nextCursor} onClick={()=>void load(nextCursor,[...cursorHistory,currentCursor])}>Next page</button></div></Panel><DecisionDetailPanel record={selected}/></div></>}
function AdaptiveEvaluation({batteryId,setBatteryId}:{batteryId:string;setBatteryId:(v:string)=>void}){const [goalId,setGoalId]=useState('maintain_soh');const [horizon,setHorizon]=useState('100');const [target,setTarget]=useState('0.8');const [data,setData]=useState<AnyData|null>(null);const [error,setError]=useState('');const [busy,setBusy]=useState(false);const run=async()=>{setError('');setData(null);setBusy(true);try{const [state]=await Promise.all([getTwinState(batteryId)]);const goal={goal_id:goalId.trim(),horizon_cycles:Number(horizon),target_soh:Number(target),assessment_scope:'auto',diagnostic_evidence:null};const response=await request<AnyData>('/api/agent/adaptive-decide',json({battery_id:batteryId,goal,event_watermark:buildAdaptiveWatermark(state)}));setData(response);localStorage.setItem('volttwin-adaptive-result',JSON.stringify(response))}catch(e){setError(e instanceof Error?e.message:'Adaptive evaluation failed.')}finally{setBusy(false)}};return <><Panel title="Evaluation inputs" meta="TWIN STATE WATERMARK"><div className="inline-controls"><label>BATTERY ID<input value={batteryId} onChange={e=>setBatteryId(e.target.value)}/></label><label>GOAL ID<input value={goalId} onChange={e=>setGoalId(e.target.value)}/></label><label>HORIZON<input type="number" min="0" max="100000" value={horizon} onChange={e=>setHorizon(e.target.value)}/></label><label>TARGET SOH<input type="number" min="0" max="1" step=".01" value={target} onChange={e=>setTarget(e.target.value)}/></label><button className="primary-button" onClick={()=>void run()} disabled={busy}>{busy?'Evaluating...':'Evaluate adaptive policy'}</button></div><p className="caveat">The request reads the current registered Twin state and sends its prediction count, version, and observation index as the event watermark.</p></Panel><ErrorMessage>{error}</ErrorMessage>{data&&<><div className="metric-row"><Metric label="EVALUATION STATUS" value={data.evaluation_status??'-'}/><Metric label="EVENT WATERMARK" value={JSON.stringify(data.event_watermark??'-')}/><Metric label="DECISION ID" value={data.decision_id??'-'}/><Metric label="PERSISTENCE" value={data.decision_persistence_status??'-'}/></div><Panel title="Reassessment outcome" meta="ACTUAL API RESPONSE"><pre className="response-json">{JSON.stringify(data,null,2)}</pre></Panel><p className="caveat">The backend does not expose an adaptive event listing endpoint. This view displays only the evaluation response and saved Stage 4 decision links.</p></>}</>}
function LegacyMaintenance({batteryId,setBatteryId}:{batteryId:string;setBatteryId:(v:string)=>void}){const [sheet,setSheet]=useState('Sheet1');const [thermal,setThermal]=useState(false);const [imbalance,setImbalance]=useState(false);const [charging,setCharging]=useState(false);const [confirmed,setConfirmed]=useState(false);const [codes,setCodes]=useState('');const [data,setData]=useState<AnyData|null>(null);const [error,setError]=useState('');const [busy,setBusy]=useState(false);const run=async()=>{setError('');setData(null);setBusy(true);try{setData(await request<AnyData>('/adaptive-maintenance',json({battery_id:batteryId.trim(),sheet_name:sheet.trim(),diagnostic_evidence:{thermal_alert:thermal,cell_voltage_imbalance:imbalance,charging_anomaly:charging,confirmed_fault:confirmed,bms_fault_codes:codes.split(',').map(s=>s.trim()).filter(Boolean)}})))}catch(e){setError(e instanceof Error?e.message:'Maintenance evaluation failed.')}finally{setBusy(false)}};return <><Panel title="Replay-based maintenance evaluation" meta="LEGACY / RULE-BASED"><div className="control-fields"><label>BATTERY ID<input value={batteryId} onChange={e=>setBatteryId(e.target.value)}/></label><label>WORKBOOK SHEET<select value={sheet} onChange={e=>setSheet(e.target.value)}>{Array.from({length:8},(_,i)=>`Sheet${i+1}`).map(name=><option key={name}>{name}</option>)}</select></label><label>BMS FAULT CODES<input value={codes} onChange={e=>setCodes(e.target.value)}/></label></div><div className="check-grid">{([['Thermal alert',thermal,setThermal],['Cell voltage imbalance',imbalance,setImbalance],['Charging anomaly',charging,setCharging],['Confirmed fault',confirmed,setConfirmed]] as [string,boolean,(value:boolean)=>void][]).map(([label,val,set])=><label className="check-label" key={label}><input type="checkbox" checked={val} onChange={e=>set(e.target.checked)}/>{label}</label>)}</div><button className="primary-button" onClick={()=>void run()} disabled={busy}>{busy?'Evaluating...':'Run maintenance recommendation'}</button></Panel><ErrorMessage>{error}</ErrorMessage>{data&&<div className="result-grid"><Panel title="Recommendation" meta={data.recommendation?.urgency??'RULE-BASED'}><h3>{data.recommendation?.recommended_action??data.recommendation?.recommended_scenario??'No action returned'}</h3><p>{data.recommendation?.reason??'No reason returned.'}</p><ul className="evidence-list">{(data.recommendation?.action_steps??[]).map((x:string,i:number)=><li key={i}>{x}</li>)}{(data.recommendation?.required_evidence??[]).map((x:string,i:number)=><li key={`e${i}`}>Evidence: {x}</li>)}</ul></Panel><Panel title="Scenario evidence" meta="SIMULATED PROJECTIONS">{(data.scenarios??[]).map((s:AnyData,i:number)=><div className="detail-row" key={i}><b>{s.scenario}</b><span>{s.projected_soh_percent}%</span><small>{s.difference_vs_baseline??'Difference unavailable'} vs baseline | {s.is_simulation?'Simulation':'Projection type unavailable'}</small><small>Degradation: {JSON.stringify(s.degradation??'Unavailable')} | Recovery assumption: {JSON.stringify(s.recovery_assumption??'Unavailable')}</small></div>)}<p className="caveat">Maintenance effects are not physically validated unless the API explicitly says so.</p><details><summary>Replay, degradation and validation evidence</summary><pre className="response-json">{JSON.stringify({replay:data.replay,degradation_trend:data.degradation_trend,hybrid_projection:data.hybrid_projection,maintenance_effects_validated:data.maintenance_effects_validated,controller_type:data.controller_type,interventions:data.interventions,selected_scenario:data.selected_scenario,decision_factors:data.recommendation?.decision_factors},null,2)}</pre></details></Panel></div>}</>}

export function AdaptivePage(){const [batteryId,setBatteryId]=useBatteryId('adaptive');return <><AdaptiveEvaluation batteryId={batteryId} setBatteryId={setBatteryId}/><LegacyMaintenance batteryId={batteryId} setBatteryId={setBatteryId}/></>}
