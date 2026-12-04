// Pure helpers for the raw-vs-enhanced comparison. Only real stored metrics go in; anything missing stays null (never filled in).
export const METRICS = [
  { key: 'psnr', label: 'PSNR', unit: 'dB', better: 'higher', d: 2 },
  { key: 'ssim', label: 'SSIM', unit: '', better: 'higher', d: 3 },
  { key: 'lpips', label: 'LPIPS', unit: '', better: 'lower', d: 3 },
]
export const PAIRS = [
  { method: 'Nerfacto (NeRF)', raw: 'E1', enhanced: 'E2' },
  { method: 'Splatfacto (3D Gaussian Splatting)', raw: 'E3', enhanced: 'E4' },
]

/** latest succeeded run per experiment, preferring `full` over `smoke` */
export function pickRuns(runs) {
  const out = {}
  for (const r of runs || []) {
    if (r.status !== 'succeeded') continue
    const cur = out[r.experiment]
    const rank = (x) => (x.preset === 'full' ? 1 : 0)
    if (!cur || rank(r) > rank(cur) || (rank(r) === rank(cur) && new Date(r.created_at) > new Date(cur.created_at))) out[r.experiment] = r
  }
  return out
}

const REFS = [['original_gt', ''], ['original_cc', ' - colour-corrected (exploratory)']]
const val = (run, k, ref = 'original_gt') => {
  const v = run?.metrics?.[ref]?.[k]
  return typeof v === 'number' && Number.isFinite(v) ? v : null
}

/** -> { status: 'pending'|'not_comparable'|'ok', reason, rows:[{metric, raw, enhanced, delta, winner}], views:[...] } */
export function comparePair(pair, picked) {
  const raw = picked[pair.raw], enh = picked[pair.enhanced]
  if (!raw || !enh) return { ...pair, rawId: pair.raw, enhancedId: pair.enhanced, raw, enh, status: 'pending', reason: `${[!raw && pair.raw, !enh && pair.enhanced].filter(Boolean).join(' and ')} not run or imported yet`, rows: [], views: [] }
  if (raw.preset !== enh.preset || raw.steps_trained !== enh.steps_trained)
    return { ...pair, rawId: pair.raw, enhancedId: pair.enhanced, raw, enh, status: 'not_comparable', reason: `different settings (${raw.preset}/${raw.steps_trained ?? '?'} vs ${enh.preset}/${enh.steps_trained ?? '?'} steps); the experiment requires identical settings`, rows: [], views: [] }
  const rows = REFS.flatMap(([ref, suffix]) => {
    if (ref !== 'original_gt' && (!raw.metrics?.[ref] || !enh.metrics?.[ref])) return []   // corrected metrics exist only for runs evaluated with the newer script
    return METRICS.map((m) => {
      const a = val(raw, m.key, ref), b = val(enh, m.key, ref)
      const delta = a != null && b != null ? b - a : null
      const winner = delta == null || delta === 0 ? null : (m.better === 'higher') === (delta > 0) ? 'enhanced' : 'raw'
      return { metric: m, ref, label: m.label + suffix, raw: a, enhanced: b, delta, winner }
    })
  })
  const pa = new Map((raw.per_image || []).map((p) => [p.name, p])), views = []
  for (const p of enh.per_image || []) if (pa.has(p.name)) views.push({ name: p.name, raw: pa.get(p.name).original_gt, enhanced: p.original_gt })
  return { ...pair, rawId: pair.raw, enhancedId: pair.enhanced, raw, enh, status: 'ok', rows, views, smoke: raw.is_smoke || enh.is_smoke }
}
