const BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '')
const KEY = 'aquarecon.token'

export const getToken = () => localStorage.getItem(KEY)
export const setToken = (t) => (t ? localStorage.setItem(KEY, t) : localStorage.removeItem(KEY))

export class ApiError extends Error {
  constructor(status, message) { super(message); this.status = status }
}

function msg(body, status) {
  const d = body?.detail
  if (typeof d === 'string') return d
  if (Array.isArray(d)) return d.map((e) => `${(e.loc || []).slice(1).join('.')}: ${e.msg}`).join('; ')
  return `Request failed (${status})`
}

export async function api(path, { method = 'GET', json, form, raw } = {}) {
  const headers = {}
  const t = getToken()
  if (t) headers.Authorization = `Bearer ${t}`
  let body
  if (json) { headers['Content-Type'] = 'application/json'; body = JSON.stringify(json) }
  if (form) body = form
  let res
  try {
    res = await fetch(BASE + path, { method, headers, body })
  } catch {
    throw new ApiError(0, 'Cannot reach the AquaRecon API. Is the backend running?')
  }
  if (raw) {
    if (!res.ok) throw new ApiError(res.status, `Request failed (${res.status})`)
    return res
  }
  const data = res.status === 204 ? null : await res.json().catch(() => null)
  if (!res.ok) {
    if (res.status === 401 && t) { setToken(null); window.dispatchEvent(new Event('aquarecon:logout')) }
    throw new ApiError(res.status, msg(data, res.status))
  }
  return data
}

/** Authenticated image/file fetch -> object URL (images need the bearer header, so <img src> can't be used directly). */
export async function fetchBlobUrl(path) {
  const res = await api(path, { raw: true })
  return URL.createObjectURL(await res.blob())
}

export async function downloadFile(path, filename) {
  const res = await api(path, { raw: true })
  const url = URL.createObjectURL(await res.blob())
  const a = document.createElement('a')
  a.href = url; a.download = filename; document.body.appendChild(a); a.click(); a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 2000)
}
