import { useCallback, useEffect, useState } from 'react'
import { Download, Loader2 } from 'lucide-react'
import { api, downloadFile } from '../lib/api'
import { usePolling } from '../lib/hooks'

const DONE = ['succeeded', 'failed', 'cancelled']
const mb = (n) => `${(n / 2 ** 20).toFixed(1)} MB`
const num = (v, d = 3) => (v == null ? 'not available' : Number(v).toFixed(d))

function Metrics({ m }) {
  if (!m) return <p className="text-sm text-slate-500">Metrics: not available</p>
  const row = (label, k) => (
    <tr key={k}><td className="py-1 pr-4 text-slate-400">{label}</td>
      <td className="pr-4 text-white">{num(m[k]?.psnr, 2)}</td><td className="pr-4 text-white">{num(m[k]?.ssim)}</td><td className="text-white">{num(m[k]?.lpips)}</td></tr>
  )
  return (
    <table className="text-sm"><thead><tr className="text-left text-xs uppercase text-slate-500"><th className="pr-4">Held-out views vs.</th><th className="pr-4">PSNR ↑</th><th className="pr-4">SSIM ↑</th><th>LPIPS ↓</th></tr></thead>
      <tbody>{row('original photos', 'original_gt')}{row('training-domain images', 'own_gt')}</tbody></table>
  )
}

function Run({ id }) {
  const [t, setT] = useState(null)
  const load = useCallback(() => api(`/api/training/${id}`).then(setT), [id])
  useEffect(() => { load() }, [load])
  usePolling(load, 3000, !t || !DONE.includes(t.status))
  if (!t) return <div className="skeleton h-24 rounded-xl" />
  const active = !DONE.includes(t.status)
  return (
    <div className="rounded-xl border border-white/10 p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="font-semibold text-white">{t.experiment} · {t.label} <span className="ml-2 text-xs font-normal text-slate-500">{t.preset}</span> <span className={`ml-1 rounded-full border px-2 py-0.5 text-xs font-normal ${t.imported ? 'border-amber-300/40 text-amber-200' : 'border-cyan-300/40 text-cyan-200'}`}>{t.imported ? 'Imported' : 'Live GPU job'}</span></p>
        <div className="flex items-center gap-2 text-sm">
          <span className={t.status === 'succeeded' ? 'text-emerald-300' : t.status === 'failed' ? 'text-rose-300' : 'text-cyan-300'}>{t.status}</span>
          {active && <button className="btn-ghost" onClick={() => api(`/api/training/${id}/cancel`, { method: 'POST' }).then(setT)}>Cancel</button>}
        </div>
      </div>
      {active && (
        <div className="mt-3"><div className="h-2 overflow-hidden rounded-full bg-white/10"><div className="h-full bg-gradient-to-r from-cyan-300 to-teal-300 transition-all" style={{ width: `${t.pct}%` }} /></div>
          <p className="mt-2 flex items-center gap-2 text-xs text-slate-400"><Loader2 size={13} className="animate-spin" /> {t.pct}% · {t.stage}{t.total_steps ? ` · step ${t.step}/${t.total_steps}` : ''} · {t.message}</p></div>
      )}
      {t.status === 'failed' && (
        <div className="mt-3 text-sm"><p role="alert" className="text-rose-300">{t.error}</p>
          {t.log_tail && <pre className="mt-2 max-h-48 overflow-auto rounded-lg bg-black/40 p-3 text-xs text-slate-400">{t.log_tail}</pre>}</div>
      )}
      {t.status === 'succeeded' && (
        <div className="mt-3 space-y-3">
          {t.is_smoke && <p className="text-xs text-amber-300">Smoke run (2,000 iterations, half resolution): validates the pipeline; not a research result.</p>}
          <Metrics m={t.metrics} />
          {t.report && <p className="text-xs text-slate-500">{t.report.steps_trained} steps · {t.report.env?.gpu} · train {t.report.timings?.train_s}s · eval views {t.report.n_eval_views} · split matches expected: {String(t.report.split_matches_expected)}{t.report.export_error ? ` · export failed: ${t.report.export_error}` : ''}</p>}
          <ul className="divide-y divide-white/5">
            {(t.artifacts || []).map((a) => (
              <li key={a.name} className="flex items-center justify-between gap-3 py-2 text-sm">
                <span className="min-w-0 break-all"><b className="text-white">{a.name}</b> <span className="text-slate-500">{mb(a.size)}</span>{a.note && <><br /><span className="text-slate-400">{a.note}</span></>}</span>
                <button className="btn-ghost shrink-0" onClick={() => downloadFile(`/api/training/${id}/artifact/${encodeURIComponent(a.name)}`, `${t.experiment}_${a.name}`)}><Download size={14} /> Download</button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}

export default function TrainingPanel({ recon }) {
  const [status, setStatus] = useState(null)
  const [exp, setExp] = useState('E1')
  const [preset, setPreset] = useState('smoke')
  const [ids, setIds] = useState((recon.training || []).map((t) => t.id))
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  useEffect(() => { api('/api/training/status').then(setStatus).catch((e) => setErr(e.message)) }, [])
  const ok = ['ready', 'marginal'].includes(recon.report?.readiness?.level)
  const start = async () => {
    setBusy(true); setErr('')
    try { const t = await api(`/api/reconstructions/${recon.id}/training`, { method: 'POST', json: { experiment: exp, preset } }); setIds((x) => [...x, t.id]) } catch (e) { setErr(e.message) } finally { setBusy(false) }
  }
  return (
    <div className="glass p-6">
      <p className="label-sm">Stage 3 · Train a 3D model</p>
      <p className="mt-2 text-sm text-slate-400">Trains Nerfstudio Nerfacto (NeRF) or Splatfacto (Gaussian Splatting) on this reconstruction&apos;s COLMAP poses. Enhanced runs use a geometry-preserving correction, so the original poses stay valid. Needs a CUDA GPU worker.</p>
      {!ok ? <p className="mt-4 text-sm text-amber-300">Not available: reconstruction readiness is “{recon.report?.readiness?.level}”.</p> : (
        <>
          <div className="mt-4 grid gap-2 sm:grid-cols-2">
            {(status?.experiments || []).map((e) => (
              <label key={e.id} className={`cursor-pointer rounded-xl border p-3 text-sm ${exp === e.id ? 'border-cyan-300/60 bg-cyan-300/10' : 'border-white/10'}`}>
                <input type="radio" name="exp" className="mr-2" checked={exp === e.id} onChange={() => setExp(e.id)} /><b className="text-white">{e.id}</b> <span className="text-slate-300">{e.label}</span>
              </label>
            ))}
          </div>
          <div className="mt-3 flex flex-wrap gap-4 text-sm text-slate-300">
            {(status?.presets || []).map((p) => (
              <label key={p.id} className="max-w-xs"><input type="radio" name="preset" className="mr-2" checked={preset === p.id} onChange={() => setPreset(p.id)} /><b>{p.id}</b><br /><span className="text-xs text-slate-500">{p.note}</span></label>
            ))}
          </div>
          {err && <p role="alert" className="mt-3 text-rose-300">{err}</p>}
          <button className="btn-primary mt-4" disabled={busy || !status?.ready} onClick={start}>{busy ? 'Starting…' : 'Start training'}</button>
          {status && !status.ready && <p className="mt-3 text-sm text-amber-300">{status.message}</p>}
        </>
      )}
      {ids.length > 0 && <div className="mt-6 space-y-4">{ids.map((i) => <Run key={i} id={i} />)}</div>}
    </div>
  )
}
