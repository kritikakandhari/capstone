import { createContext, useContext, useEffect, useRef, useState, useCallback } from 'react'
import { api, fetchBlobUrl, getToken, setToken } from './api'

/* ---------------- auth ---------------- */
const AuthCtx = createContext(null)
export const useAuth = () => useContext(AuthCtx)

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null)
  const [ready, setReady] = useState(!getToken())

  useEffect(() => {
    if (!getToken()) return
    api('/api/auth/me').then(setUser).catch(() => setToken(null)).finally(() => setReady(true))
  }, [])
  useEffect(() => {
    const out = () => setUser(null)
    window.addEventListener('aquarecon:logout', out)
    return () => window.removeEventListener('aquarecon:logout', out)
  }, [])

  const authenticate = async (mode, email, password) => {
    const r = await api(`/api/auth/${mode}`, { method: 'POST', json: { email, password } })
    setToken(r.token); setUser(r.user)
  }
  const logout = () => { setToken(null); setUser(null) }
  return <AuthCtx.Provider value={{ user, ready, authenticate, logout }}>{children}</AuthCtx.Provider>
}

/* ---------------- system status (real worker readiness) ---------------- */
export function useSystemStatus(intervalMs = 15000) {
  const [status, setStatus] = useState(null)
  const [error, setError] = useState(null)
  const load = useCallback(() => {
    api('/api/system/status').then((s) => { setStatus(s); setError(null) }).catch((e) => setError(e.message))
  }, [])
  useEffect(() => { load(); const t = setInterval(load, intervalMs); return () => clearInterval(t) }, [load, intervalMs])
  return { status, error, reload: load }
}

/* ---------------- authenticated image ---------------- */
export function useAuthImage(path) {
  const [url, setUrl] = useState(null)
  const [err, setErr] = useState(false)
  const last = useRef(null)
  useEffect(() => {
    if (!path) { setUrl(null); return }
    let dead = false
    setErr(false)
    fetchBlobUrl(path).then((u) => { if (dead) URL.revokeObjectURL(u); else { last.current = u; setUrl(u) } }).catch(() => !dead && setErr(true))
    return () => { dead = true; if (last.current) URL.revokeObjectURL(last.current) }
  }, [path])
  return { url, err }
}

/* ---------------- polling ---------------- */
export function usePolling(fn, ms, active = true) {
  const ref = useRef(fn)
  ref.current = fn
  useEffect(() => {
    if (!active) return
    let stop = false
    const tick = async () => { try { await ref.current() } catch { /* surfaced by caller state */ } if (!stop) timer = setTimeout(tick, ms) }
    let timer = setTimeout(tick, 0)
    return () => { stop = true; clearTimeout(timer) }
  }, [ms, active])
}
