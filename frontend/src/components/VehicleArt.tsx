export default function VehicleArt({ compact = false }: { compact?: boolean }) {
  return <svg className={`vehicle-art${compact ? ' compact' : ''}`} viewBox="0 0 1000 390" role="img" aria-label="Illustrative digital twin vehicle with an illuminated battery pack">
    <defs>
      <linearGradient id="body" x1="0" x2="1" y1="0" y2="1"><stop stopColor="#393141"/><stop offset=".35" stopColor="#111015"/><stop offset=".72" stopColor="#24202b"/><stop offset="1" stopColor="#07070a"/></linearGradient>
      <linearGradient id="glass" x1="0" x2="1"><stop stopColor="#492c56"/><stop offset=".45" stopColor="#11121c"/><stop offset="1" stopColor="#42233e"/></linearGradient>
      <linearGradient id="pink" x1="0" x2="1"><stop stopColor="#ff3dad"/><stop offset=".5" stopColor="#d829ff"/><stop offset="1" stopColor="#8064ff"/></linearGradient>
      <filter id="glow"><feGaussianBlur stdDeviation="9" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
      <radialGradient id="floor"><stop stopColor="#b21d87" stopOpacity=".4"/><stop offset="1" stopColor="#4b1b8a" stopOpacity="0"/></radialGradient>
    </defs>
    <ellipse cx="510" cy="330" rx="430" ry="50" fill="url(#floor)"/>
    <path d="M150 278 Q176 248 245 232 L330 161 Q380 119 470 114 L616 117 Q670 122 729 180 L809 208 Q857 225 878 264 L863 292 797 301 191 301 139 291Z" fill="url(#body)" stroke="#78677f" strokeOpacity=".42" strokeWidth="2"/>
    <path d="M339 158 Q385 128 470 128 L594 131 Q631 134 679 183 L417 183 294 216Z" fill="url(#glass)" stroke="#b54c9e" strokeOpacity=".45" strokeWidth="2"/>
    <path d="M470 132 465 181M600 136 646 183" stroke="#aa72bd" strokeOpacity=".35" strokeWidth="2"/>
    <path d="M166 263 Q240 240 316 240 L430 244 583 240 768 244 Q817 248 853 267" fill="none" stroke="url(#pink)" strokeWidth="5" filter="url(#glow)"/>
    <path d="m156 270 74-14-23 27-63 3ZM830 247l31 11 16 20-51-5Z" fill="#fa55b8" opacity=".8"/>
    <path d="M383 225h244v50H383z" rx="9" fill="#0b0811" stroke="#e13acb" strokeOpacity=".7" strokeWidth="2" filter="url(#glow)"/>
    <path d="M397 235h216v29H397z" rx="5" fill="#35113e"/>
    {[0,1,2,3,4,5,6,7].map((n)=><rect key={n} x={405+n*26} y="241" width="15" height="17" rx="3" fill="url(#pink)" opacity={n%2?.75:1}/>)}
    <path d="M398 251h214" stroke="#ffa4e5" strokeWidth="2" opacity=".8" filter="url(#glow)"/>
    <circle cx="276" cy="285" r="52" fill="#09090d" stroke="#302638" strokeWidth="12"/><circle cx="276" cy="285" r="29" fill="#18131e" stroke="#9c58a0" strokeWidth="3"/><circle cx="276" cy="285" r="8" fill="#ed48cb"/>
    <circle cx="738" cy="285" r="52" fill="#09090d" stroke="#302638" strokeWidth="12"/><circle cx="738" cy="285" r="29" fill="#18131e" stroke="#9c58a0" strokeWidth="3"/><circle cx="738" cy="285" r="8" fill="#ed48cb"/>
    <path d="M205 312H818" stroke="#fd53ce" strokeOpacity=".55" strokeWidth="2" filter="url(#glow)"/>
  </svg>
}
