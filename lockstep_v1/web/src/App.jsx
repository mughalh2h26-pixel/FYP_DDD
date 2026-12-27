import React, { useEffect, useMemo, useRef, useState } from 'react'
import { connectAlerts, fetchAlerts, fetchVehicles } from './api.js'

/* ------------------------------------------------------------------ *
 * LockStep Guard — Fleet Console (FYP-I)
 * Neumorphic console per SRS Table 67. Screens: Dashboard / Map /
 * Reports / Settings. Data comes from the FastAPI backend; if it is
 * not running we fall back to clearly-labelled demo rows.
 * ------------------------------------------------------------------ */

const DEMO_VEHICLES = [
  { vehicle_id: 'ABJ-420', plate_no: 'ABJ-420', operating_mode: 'normal', latest_alert: 'Clear · focused driving', alert_level: 'clear', dot_battery: 87, sim_bars: 4, ear: 0.31, mar: 0.12, steer_quiet_s: 1.2, speed_kmh: 84, lat: 51.0447, lng: -114.0719, age: 'last alert 4h ago' },
  { vehicle_id: 'BCR-882', plate_no: 'BCR-882', operating_mode: 'normal', latest_alert: 'Yawning · drowsiness', alert_level: 'warning', dot_battery: 64, sim_bars: 3, ear: 0.24, mar: 0.58, steer_quiet_s: 4.9, speed_kmh: 92, lat: 51.0601, lng: -113.9982, age: '2 min ago' },
  { vehicle_id: 'HKT-119', plate_no: 'HKT-119', operating_mode: 'normal', latest_alert: 'Emergency · microsleep', alert_level: 'emergency', dot_battery: 71, sim_bars: 4, ear: 0.09, mar: 0.21, steer_quiet_s: 3.4, speed_kmh: 101, lat: 51.0350, lng: -113.9580, age: 'just now' },
  { vehicle_id: 'MNP-305', plate_no: 'MNP-305', operating_mode: 'normal', latest_alert: 'Clear · talkative driving', alert_level: 'clear', dot_battery: 92, sim_bars: 4, ear: 0.33, mar: 0.41, steer_quiet_s: 2.1, speed_kmh: 78, lat: 51.0489, lng: -114.0620, age: 'last alert 1h ago' },
  { vehicle_id: 'KLX-777', plate_no: 'KLX-777', operating_mode: 'normal', latest_alert: 'Distraction · gaze off-road', alert_level: 'warning', dot_battery: 48, sim_bars: 2, ear: 0.29, mar: 0.16, steer_quiet_s: 8.3, speed_kmh: 66, lat: 51.0102, lng: -114.1405, age: '5 min ago' },
  { vehicle_id: 'RTV-214', plate_no: 'RTV-214', operating_mode: 'offline', latest_alert: 'Offline · vehicle powered off', alert_level: 'offline', dot_battery: 34, sim_bars: 0, ear: null, mar: null, steer_quiet_s: null, speed_kmh: null, lat: 51.0201, lng: -114.0201, age: 'last seen 2h ago' },
]

const FILTERS = [
  { key: 'all', label: 'All' },
  { key: 'emergency', label: 'Emergency' },
  { key: 'warning', label: 'Warning' },
  { key: 'clear', label: 'Clear' },
  { key: 'offline', label: 'Offline' },
]

/* ---- helpers ----------------------------------------------------- */

function statusOf(v) {
  const lvl = (v.alert_level || '').toLowerCase()
  if (v.operating_mode === 'offline' || lvl === 'offline') return 'offline'
  if (lvl === 'emergency' || lvl === 'critical' || lvl === 'alert') return 'emergency'
  if (lvl === 'warning' || lvl === 'mild') return 'warning'
  return 'clear'
}

const LEVEL_TO_STATUS = { emergency: 'emergency', critical: 'emergency', alert: 'emergency', warning: 'warning', mild: 'warning', clear: 'clear', info: 'clear', offline: 'offline' }

// status -> the colour class used by .badge / .marker in styles.css
const TONE = { emergency: 'red', warning: 'amber', clear: 'green', offline: 'grey' }
function toneOf(status) {
  return TONE[status] || 'grey'
}

function timeAgo(ts) {
  if (!ts) return ''
  const s = Math.max(0, Math.floor(Date.now() / 1000 - Number(ts)))
  if (s < 60) return 'just now'
  if (s < 3600) return `${Math.floor(s / 60)} min ago`
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`
  return `${Math.floor(s / 86400)} d ago`
}

function batteryFill(pct) {
  return `${Math.max(4, Math.min(100, Number(pct) || 0))}%`
}

function fmt(v, suffix = '', digits = 2) {
  if (v === null || v === undefined || v === '') return '—'
  return `${Number(v).toFixed(digits)}${suffix}`
}

/* ---- inline icons ------------------------------------------------ */

const PATHS = {
  dashboard: <><path d="M3 13 h8 V3 H3 Z" /><path d="M13 21 h8 V11 h-8 Z" /><path d="M3 21 h8 v-5 H3 Z" /><path d="M13 8 h8 V3 h-8 Z" /></>,
  map: <><path d="M12 21 s-6-5.5-6-10 a6 6 0 1 1 12 0 c0 4.5-6 10-6 10z" /><circle cx="12" cy="11" r="2" /></>,
  reports: <><path d="M4 20 V10" /><path d="M10 20 V4" /><path d="M16 20 v-7" /><path d="M22 20 H2" /></>,
  settings: <><circle cx="12" cy="12" r="3" /><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" /></>,
  play: <path d="M8 5v14l11-7z" />,
}

function Icon({ name, stroke = true }) {
  return (
    <svg viewBox="0 0 24 24" style={stroke ? { width: 20, height: 20, stroke: 'currentColor', fill: 'none', strokeWidth: 2, strokeLinecap: 'round', strokeLinejoin: 'round' } : { width: 12, height: 12, fill: 'currentColor' }}>
      {PATHS[name]}
    </svg>
  )
}

/* ---- screens ----------------------------------------------------- */

function SimBars({ n = 0 }) {
  return (
    <span className="sim-bars">
      {[0, 1, 2, 3].map((i) => <span key={i} className={i < n ? 'on' : ''} />)}
    </span>
  )
}

function DotBattery({ pct }) {
  return (
    <span className="dot-batt">
      <span className="bar" style={{ '--fill': batteryFill(pct) }} />
      {pct == null ? '—' : `${Math.round(pct)}%`}
    </span>
  )
}

function Dashboard({ vehicles, filter, setFilter, query, setQuery, onOpen, onLive, selectedId }) {
  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return vehicles.filter((v) => {
      if (filter !== 'all' && statusOf(v) !== filter) return false
      if (!q) return true
      return `${v.plate_no || ''} ${v.vehicle_id || ''} ${v.latest_alert || ''}`.toLowerCase().includes(q)
    })
  }, [vehicles, filter, query])

  return (
    <>
      <div className="toolbar">
        {FILTERS.map((f) => (
          <button key={f.key} className={`filter${filter === f.key ? ' active' : ''}`} onClick={() => setFilter(f.key)}>
            {f.label}
          </button>
        ))}
        <input className="search" placeholder="Search plate, ID or alert…" value={query} onChange={(e) => setQuery(e.target.value)} />
      </div>

      <div className="table-wrap">
        <div className="grid-row col-head">
          <div>Plate</div>
          <div>Location</div>
          <div>Outside</div>
          <div>Cabin</div>
          <div>Recent Alert</div>
          <div>SIM</div>
          <div>Dot</div>
          <div />
        </div>

        {filtered.length === 0 && <div className="empty">No vehicles match this filter.</div>}

        {filtered.map((v) => {
          const st = statusOf(v)
          return (
            <div
              key={v.vehicle_id}
              className={`row grid-row${st === 'offline' ? ' is-offline' : ''}`}
              style={selectedId === v.vehicle_id ? { borderColor: 'var(--ink)' } : undefined}
              onClick={() => onOpen(v.vehicle_id)}
            >
              <div className="plate">{v.plate_no || v.vehicle_id}</div>
              <div className="stack">
                {v.lat != null && v.lng != null ? `${Number(v.lat).toFixed(3)}, ${Number(v.lng).toFixed(3)}` : 'Location unknown'}
                <span className="sub">{v.speed_kmh != null ? `${Math.round(v.speed_kmh)} km/h` : '—'} · {v.operating_mode || 'normal'}</span>
              </div>
              <div className="mono">
                {fmt(v.steer_quiet_s, 's', 1)}
                <span className="sub">quiet</span>
              </div>
              <div className="mono">
                {fmt(v.ear)} / {fmt(v.mar)}
                <span className="sub">EAR / MAR</span>
              </div>
              <div className="stack">
                <span className={`badge ${toneOf(st)}`}>{st.toUpperCase()}</span>
                <span className="sub">{v.latest_alert || 'No data'}{v.age ? ` · ${v.age}` : ''}</span>
              </div>
              <div><SimBars n={Number(v.sim_bars) || 0} /></div>
              <div><DotBattery pct={v.dot_battery} /></div>
              <button
                className="act-btn"
                disabled={st === 'offline'}
                onClick={(e) => { e.stopPropagation(); onLive(v) }}
              >
                Live
              </button>
            </div>
          )
        })}
      </div>
    </>
  )
}

function MapScreen({ vehicles, onOpen }) {
  const pts = useMemo(() => {
    const withCoords = vehicles.filter((v) => v.lat != null && v.lng != null)
    if (withCoords.length === 0) return []
    const lats = withCoords.map((v) => Number(v.lat))
    const lngs = withCoords.map((v) => Number(v.lng))
    const minLat = Math.min(...lats), maxLat = Math.max(...lats)
    const minLng = Math.min(...lngs), maxLng = Math.max(...lngs)
    const spanLat = maxLat - minLat || 1
    const spanLng = maxLng - minLng || 1
    return withCoords.map((v) => ({
      v,
      // y inverted so north is up; pad into 8%..92%
      top: 8 + (1 - (Number(v.lat) - minLat) / spanLat) * 84,
      left: 8 + ((Number(v.lng) - minLng) / spanLng) * 84,
    }))
  }, [vehicles])

  const counts = useMemo(() => {
    const c = { clear: 0, warning: 0, emergency: 0, offline: 0 }
    vehicles.forEach((v) => { c[statusOf(v)]++ })
    return c
  }, [vehicles])

  return (
    <div className="screen">
      <div className="cards">
        <div className="card"><div className="num">{vehicles.length}</div><div className="lbl">Vehicles tracked</div></div>
        <div className="card"><div className="num" style={{ color: 'var(--red)' }}>{counts.emergency}</div><div className="lbl">Emergency</div></div>
        <div className="card"><div className="num" style={{ color: 'var(--amber)' }}>{counts.warning}</div><div className="lbl">Warning</div></div>
        <div className="card"><div className="num" style={{ color: 'var(--green)' }}>{counts.clear}</div><div className="lbl">Clear</div></div>
      </div>

      <div className="map-panel">
        {pts.map(({ v, top, left }) => {
          const st = statusOf(v)
          return (
            <button
              key={v.vehicle_id}
              className={`marker ${toneOf(st)}`}
              style={{ top: `${top}%`, left: `${left}%`, border: 0 }}
              onClick={() => onOpen(v.vehicle_id)}
              title={v.latest_alert || ''}
            >
              {v.plate_no || v.vehicle_id}
            </button>
          )
        })}
        {pts.length === 0 && <div className="empty" style={{ position: 'absolute', inset: 0, display: 'grid', placeItems: 'center' }}>No GPS positions yet.</div>}
      </div>
      <div className="banner demo" style={{ background: 'transparent', color: 'var(--muted)', fontWeight: 500 }}>
        Positions are approximate — the map renders vendor tiles in FYP-II. Markers are clickable.
      </div>
    </div>
  )
}

function ReportsScreen({ alerts }) {
  const stats = useMemo(() => {
    const byLevel = { emergency: 0, warning: 0, clear: 0 }
    alerts.forEach((a) => {
      const st = LEVEL_TO_STATUS[(a.alert_level || '').toLowerCase()] || 'clear'
      if (byLevel[st] != null) byLevel[st]++
    })
    return byLevel
  }, [alerts])

  return (
    <div className="screen">
      <div className="cards">
        <div className="card"><div className="num">{alerts.length}</div><div className="lbl">Alerts in log</div></div>
        <div className="card"><div className="num" style={{ color: 'var(--red)' }}>{stats.emergency}</div><div className="lbl">Emergency</div></div>
        <div className="card"><div className="num" style={{ color: 'var(--amber)' }}>{stats.warning}</div><div className="lbl">Warning</div></div>
      </div>

      <div className="card" style={{ padding: 0 }}>
        <div className="grid-row col-head" style={{ paddingTop: 16 }}>
          <div>Time</div>
          <div>Vehicle</div>
          <div>Type</div>
          <div>Level</div>
          <div>Evidence</div>
          <div />
          <div />
          <div />
        </div>
        {alerts.length === 0 && <div className="empty">No alerts recorded yet. POST to /api/alerts to populate the log.</div>}
        {alerts.map((a, i) => {
          const st = LEVEL_TO_STATUS[(a.alert_level || '').toLowerCase()] || 'clear'
          const vis = a.vision || {}
          const stg = a.steering || {}
          return (
            <div key={a.alert_id || i} className="row grid-row">
              <div className="mono">{(a.started_at || '').replace('T', ' ').slice(5, 16)}<span className="sub">{timeAgo(a.ts)}</span></div>
              <div className="plate">{a.plate_no || a.vehicle_id || '—'}</div>
              <div className="stack">{a.alert_type || '—'}</div>
              <div><span className={`badge ${toneOf(st)}`}>{st.toUpperCase()}</span></div>
              <div className="mono">
                EAR {fmt(vis.ear)} · MAR {fmt(vis.mar)}
                <span className="sub">quiet {fmt(stg.quiet_s, 's', 1)}</span>
              </div>
              <div /><div /><div />
            </div>
          )
        })}
      </div>
    </div>
  )
}

function SettingsScreen({ dark, setDark, threshold, setThreshold }) {
  const seg = (value, options, onPick) => (
    <span className="seg">
      {options.map((o) => (
        <button key={String(o)} className={value === o ? 'on' : ''} onClick={() => onPick(o)}>{o}</button>
      ))}
    </span>
  )

  return (
    <div className="screen">
      <div className="card" style={{ marginBottom: 18 }}>
        <div className="settings-row">
          <div className="k">Theme<small>Neumorphic light / dark</small></div>
          {seg(dark ? 'Dark' : 'Light', ['Light', 'Dark'], (o) => setDark(o === 'Dark'))}
        </div>
        <div className="settings-row">
          <div className="k">Speed gate<small>Detection armed above this speed (config_lockstep.yaml: speed_min_kph)</small></div>
          {seg(threshold.speed, [40, 60, 80], (v) => setThreshold((t) => ({ ...t, speed: v })))}
        </div>
        <div className="settings-row">
          <div className="k">Quiet-wheel suspicion<small>Seconds of stillness before microsleep is suspected (quiet_suspicious_s)</small></div>
          {seg(threshold.quiet, [10, 20, 30], (v) => setThreshold((t) => ({ ...t, quiet: v })))}
        </div>
        <div className="settings-row">
          <div className="k">Critical closure<small>Eye-closure seconds that force an alarm (closure_critical_s)</small></div>
          {seg(threshold.closure, [1.0, 1.5, 2.0], (v) => setThreshold((t) => ({ ...t, closure: v })))}
        </div>
        <div className="settings-row" style={{ borderBottom: 'none' }}>
          <div className="k">Response window<small>Time the driver has to answer a challenge (response_window_s)</small></div>
          {seg(threshold.response, [4, 6, 8], (v) => setThreshold((t) => ({ ...t, response: v })))}
        </div>
      </div>
      <div className="banner demo">
        These controls are a live preview of the tunable thresholds. They are not yet persisted to the vehicle — wiring them to
        <span className="mono"> POST /api/config </span> is FYP-II work (see REQUIREMENTS.md).
      </div>
    </div>
  )
}

/* ---- inspector --------------------------------------------------- */

function Inspector({ vehicle, onClose, onAck, onSos, acked }) {
  if (!vehicle) return null
  const st = statusOf(vehicle)
  const risk = st === 'emergency' ? 0.92 : st === 'warning' ? 0.55 : st === 'offline' ? 0 : 0.15
  const riskColor = risk > 0.75 ? 'var(--red)' : risk > 0.4 ? 'var(--amber)' : 'var(--green)'

  return (
    <aside className="inspector">
      <div className="insp-head">
        <h2>{vehicle.plate_no || vehicle.vehicle_id}</h2>
        <button className="icon-btn" onClick={onClose} aria-label="Close">×</button>
      </div>
      <div className="insp-sub">
        <span className={`badge ${toneOf(st)}`}>{st.toUpperCase()}</span>
        <span style={{ marginLeft: 8 }}>{vehicle.latest_alert || 'No data'}{vehicle.age ? ` · ${vehicle.age}` : ''}</span>
      </div>

      <div className="kv">
        <div className="cell"><div className="k">Speed</div><div className="v">{vehicle.speed_kmh != null ? `${Math.round(vehicle.speed_kmh)} km/h` : '—'}</div></div>
        <div className="cell"><div className="k">Steering quiet</div><div className="v">{fmt(vehicle.steer_quiet_s, 's', 1)}</div></div>
        <div className="cell"><div className="k">EAR (eye)</div><div className="v">{fmt(vehicle.ear)}</div></div>
        <div className="cell"><div className="k">MAR (mouth)</div><div className="v">{fmt(vehicle.mar)}</div></div>
        <div className="cell"><div className="k">Dot battery</div><div className="v">{vehicle.dot_battery != null ? `${Math.round(vehicle.dot_battery)}%` : '—'}</div></div>
        <div className="cell"><div className="k">Mode</div><div className="v">{(vehicle.operating_mode || 'normal')}</div></div>
      </div>

      <div className="section-title">Drowsiness risk</div>
      <div className="risk-bar"><i style={{ width: `${risk * 100}%`, background: riskColor }} /></div>

      <div className="section-title">Evidence (this session)</div>
      <div className="evidence-list">
        <div>Steering quiet — <b>{fmt(vehicle.steer_quiet_s, 's', 1)}</b> <span className="muted">(deterministic, owns hard alarms)</span></div>
        <div>Eye closure — EAR <b>{fmt(vehicle.ear)}</b> <span className="muted">vs personal baseline</span></div>
        <div>Gaze/gaze-off-road — <b>{st === 'warning' && vehicle.latest_alert?.includes('Distraction') ? 'detected' : 'nominal'}</b></div>
        <div>LSTM severe votes — <span className="muted">soft evidence only; cannot clear an alarm</span></div>
      </div>

      <div className="insp-actions">
        <button className="btn ack" disabled={acked} onClick={onAck}>{acked ? 'Acknowledged' : 'Acknowledge'}</button>
        <button className="btn sos" onClick={onSos} disabled={st === 'offline'}>Dispatch SOS</button>
      </div>
    </aside>
  )
}

/* ---- live modal -------------------------------------------------- */

function LiveModal({ vehicle, onClose }) {
  useEffect(() => {
    if (!vehicle) return undefined
    const onKey = (e) => { if (e.key === 'Escape') onClose() }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [vehicle, onClose])

  if (!vehicle) return null
  return (
    <div className="overlay" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <h3>Live — {vehicle.plate_no || vehicle.vehicle_id}</h3>
        <p>Edge-processed · not uploaded to cloud</p>
        <div style={{ position: 'relative', aspectRatio: '16 / 9', borderRadius: 14, background: 'radial-gradient(circle at 30% 20%, #243046 0%, #0f172a 70%)', display: 'grid', placeItems: 'center', overflow: 'hidden', marginBottom: 14 }}>
          <span style={{ position: 'absolute', top: 12, left: 12, padding: '5px 10px', borderRadius: 999, background: 'rgba(15,23,42,.75)', color: '#fff', fontSize: '0.7rem', fontWeight: 700, letterSpacing: '.05em' }}>● LIVE</span>
          <div style={{ color: 'rgba(255,255,255,.55)', fontSize: '0.85rem', fontWeight: 600, textAlign: 'center' }}>
            Camera feed
            <div style={{ marginTop: 4, fontSize: '0.7rem', color: 'rgba(255,255,255,.35)', fontWeight: 500 }}>streaming directly from vehicle</div>
          </div>
        </div>
        <div className="row-btns">
          <button className="btn ack" onClick={onClose}>Close</button>
        </div>
      </div>
    </div>
  )
}

/* ---- app --------------------------------------------------------- */

export default function App() {
  const [screen, setScreen] = useState('dashboard')
  const [dark, setDark] = useState(false)
  const [vehicles, setVehicles] = useState([])
  const [alerts, setAlerts] = useState([])
  const [demo, setDemo] = useState(false)
  const [filter, setFilter] = useState('all')
  const [query, setQuery] = useState('')
  const [selectedId, setSelectedId] = useState(null)
  const [liveVehicle, setLiveVehicle] = useState(null)
  const [acked, setAcked] = useState({})
  const [toast, setToast] = useState('')
  const [threshold, setThreshold] = useState({ speed: 60, quiet: 20, closure: 1.5, response: 6 })
  const wsRef = useRef(null)

  // load initial state; fall back to demo rows if the backend is down
  useEffect(() => {
    let alive = true
    ;(async () => {
      try {
        const [vs, al] = await Promise.all([fetchVehicles(), fetchAlerts(50)])
        if (!alive) return
        if (Array.isArray(vs) && vs.length) {
          setVehicles(vs)
          setAlerts(Array.isArray(al) ? al : [])
        } else {
          setVehicles(DEMO_VEHICLES)
          setDemo(true)
        }
      } catch {
        if (!alive) return
        setVehicles(DEMO_VEHICLES)
        setDemo(true)
      }
    })()
    return () => { alive = false }
  }, [])

  // live alerts over websocket
  useEffect(() => {
    const ws = connectAlerts((msg) => {
      const a = msg?.alert
      if (!a) return
      setAlerts((prev) => [a, ...prev].slice(0, 200))
      if (a.vehicle_id) {
        setVehicles((prev) => prev.map((v) => v.vehicle_id === a.vehicle_id
          ? { ...v, latest_alert: a.alert_type, alert_level: a.alert_level, ear: a.vision?.ear ?? v.ear, mar: a.vision?.mar ?? v.mar, steer_quiet_s: a.steering?.quiet_s ?? v.steer_quiet_s, age: 'just now' }
          : v))
      }
      setToast(`New ${a.alert_level || ''} alert — ${a.plate_no || a.vehicle_id || 'vehicle'}`)
    })
    wsRef.current = ws
    return () => { try { ws?.close() } catch { /* noop */ } }
  }, [])

  useEffect(() => {
    if (!toast) return undefined
    const t = setTimeout(() => setToast(''), 4000)
    return () => clearTimeout(t)
  }, [toast])

  useEffect(() => {
    document.body.classList.toggle('dark', dark)
  }, [dark])

  const selected = vehicles.find((v) => v.vehicle_id === selectedId) || null

  const onOpen = (id) => { setSelectedId(id); setAcked((a) => ({ ...a, [id]: a[id] || false })) }
  const onAck = () => { if (selected) setAcked((a) => ({ ...a, [selected.vehicle_id]: true })) }
  const onSos = () => {
    if (!selected) return
    setToast(`SOS dispatched for ${selected.plate_no || selected.vehicle_id} (prototype — no message sent)`)
  }

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">
            <svg viewBox="0 0 24 24" style={{ width: 22, height: 22, stroke: 'var(--ink)', fill: 'none', strokeWidth: 2 }}>
              <path d="M12 2 L20 5 V11 C20 16 16.5 20 12 22 C7.5 20 4 16 4 11 V5 Z" />
              <path d="M9 12 L11 14 L15 10" />
            </svg>
          </div>
          <div className="brand-text">
            <div className="name">LockStep Guard</div>
            <div className="sub">Fleet Console</div>
          </div>
        </div>

        <nav className="nav">
          {[
            { key: 'dashboard', label: 'Dashboard', icon: 'dashboard' },
            { key: 'map', label: 'Map', icon: 'map' },
            { key: 'reports', label: 'Reports', icon: 'reports' },
            { key: 'settings', label: 'Settings', icon: 'settings' },
          ].map((n) => (
            <button key={n.key} className={`nav-item${screen === n.key ? ' active' : ''}`} onClick={() => setScreen(n.key)}>
              <Icon name={n.icon} />
              {n.label}
            </button>
          ))}
        </nav>

        <div className="dot-legend">
          <b>Legend</b><br />
          ● <span style={{ color: 'var(--green)' }}>Clear</span> · ● <span style={{ color: 'var(--amber)' }}>Warning</span><br />
          ● <span style={{ color: 'var(--red)' }}>Emergency</span> · ● <span style={{ color: 'var(--grey)' }}>Offline</span>
        </div>
      </aside>

      <main className="main">
        <div className="page-head">
          <h1>{screen === 'dashboard' ? 'Fleet Dashboard' : screen === 'map' ? 'Fleet Map' : screen === 'reports' ? 'Reports' : 'Settings'}</h1>
          <div className="meta">{vehicles.length} vehicles tracked · {demo ? 'demo data' : 'live backend'}</div>
        </div>

        {toast && <div className="banner demo" style={{ background: 'var(--ink)', color: '#fff' }}>{toast}</div>}

        {screen === 'dashboard' && (
          <Dashboard
            vehicles={vehicles}
            filter={filter}
            setFilter={setFilter}
            query={query}
            setQuery={setQuery}
            onOpen={onOpen}
            onLive={setLiveVehicle}
            selectedId={selectedId}
          />
        )}
        {screen === 'map' && <MapScreen vehicles={vehicles} onOpen={onOpen} />}
        {screen === 'reports' && <ReportsScreen alerts={alerts} />}
        {screen === 'settings' && <SettingsScreen dark={dark} setDark={setDark} threshold={threshold} setThreshold={setThreshold} />}
      </main>

      {selected && (
        <Inspector
          vehicle={selected}
          onClose={() => setSelectedId(null)}
          onAck={onAck}
          onSos={onSos}
          acked={!!acked[selected.vehicle_id]}
        />
      )}

      <LiveModal vehicle={liveVehicle} onClose={() => setLiveVehicle(null)} />
    </div>
  )
}
