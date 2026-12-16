import { Link } from 'react-router-dom'
import VehicleArt from '../components/VehicleArt'

export default function LandingPage() {
  return <main className="landing-page">
    <div className="landing-noise"/><header className="landing-nav"><a className="brand" href="/"><span className="brand-mark">V</span><span>VOLT<span className="brand-light">TWIN</span><small>BATTERY INTELLIGENCE</small></span></a><span className="landing-index">DIGITAL TWIN PLATFORM <i>—</i> 01 / 06</span></header>
    <section className="landing-hero"><div className="landing-copy"><p className="eyebrow"><span className="pulse-mark"/> INTELLIGENCE FOR THE ELECTRIC ERA</p><h1>Intelligence Beyond<br/><em>Battery Health.</em></h1><p className="landing-summary">A living digital twin for every battery. Observe, assess, and decide with explainable intelligence.</p><Link className="primary-button enter-button" to="/overview">Enter VoltTwin <span>↗</span></Link><div className="landing-footnote"><span className="tiny-orbit">✳</span> BUILT FOR TRACEABLE BATTERY DECISIONS</div></div>
      <div className="landing-visual"><div className="visual-grid"/><div className="visual-halo halo-a"/><div className="visual-halo halo-b"/><div className="vehicle-label label-top"><i/> DIGITAL TWIN VISUALIZATION</div><VehicleArt/><div className="vehicle-caption"><span>EV SYSTEM / SIMULATED</span><span>VOLT TWIN <b>01</b></span></div><div className="visual-coordinate">34° 03' N <i>•</i> ELECTRIFIED FUTURE</div></div>
    </section>
    <footer className="landing-footer"><span>VOLT<span className="brand-light">TWIN</span></span><span>OBSERVE <i>·</i> UNDERSTAND <i>·</i> ACT</span><span>© VOLTTWIN / 2026</span></footer>
  </main>
}
