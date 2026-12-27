// Minimal API client. Talks to the FastAPI backend (server/app.py) through the
// Vite dev proxy (/api, /ws) or, in a production build, same-origin.
const BASE = import.meta.env.VITE_API_URL || ''

export async function fetchVehicles() {
  const r = await fetch(`${BASE}/api/vehicles`)
  if (!r.ok) throw new Error(`vehicles ${r.status}`)
  return r.json()
}

export async function fetchAlerts(limit = 50) {
  const r = await fetch(`${BASE}/api/alerts?limit=${limit}`)
  if (!r.ok) throw new Error(`alerts ${r.status}`)
  return r.json()
}

// Live push of new alerts. Returns the socket, or null if the browser blocks it.
export function connectAlerts(onMessage) {
  try {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws'
    const ws = new WebSocket(`${proto}://${location.host}/ws/alerts`)
    ws.onmessage = (e) => {
      try { onMessage(JSON.parse(e.data)) } catch { /* ignore malformed */ }
    }
    ws.onerror = () => {}
    return ws
  } catch {
    return null
  }
}
