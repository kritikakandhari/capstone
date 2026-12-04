import { useCallback, useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { Download, Loader2 } from 'lucide-react'
import { Page, PageHeader } from '../components/ui'
import Dropzone from '../components/Dropzone'
import CompareSlider from '../components/CompareSlider'
import { api, downloadFile } from '../lib/api'
import { useAuth, useAuthImage, usePolling } from '../lib/hooks'

const DONE = ['succeeded', 'failed', 'cancelled']
const f = (v, d = 3) => (v == null ? 'n/a' : Number(v).toFixed(d))
const mb = (n) => `${(n / 2 ** 20).toFixed(1)} MB`

const Relative = ({ note }) => (
  <p className="rounded-xl border border-amber-300/30 bg-amber-300/5 p-3 text-xs text-amber-100"><b>Relative depth, not metric.</b> {note || 'Warmer = nearer. Per-image scale and shift are unknown, so values are not metres.'}</p>
)

function Img({ path, alt, className = '' }) {
  const { url, err } = useAuthImage(path)
  if (err) return <div className="grid h-40 place-items-center rounded-xl border border-white/10 text-xs text-slate-500">not available</div>
  return url ? <img src={url} alt={alt} className={`w-full rounded-xl border border-white/10 ${className}`} /> : <div className="skeleton h-40 rounded-xl" />
}

function Item({ run, it }) {
  const A = (n) => `/api/depth/${run.id}/artifact/${encodeURIComponent(n)}`
  const I = (tag) => `/api/depth/${run.id}/input/${tag}/${encodeURIComponent(it.name)}`
  const co = useAuthImage(A(`${it.name}__original__depth_color.png`)), ce = useAuthImage(it.variants.enhanced ? A(`${it.name}__enhanced__depth_color.png`) : null)
  const asp = it.size[0] / it.size[1]
  const gm = (t) => it.variants[t]?.gt_metrics
  return (
    <div className="glass p-5">
      <p className="font-semibold text-white">{it.name} <span className="text-xs font-normal text-slate-500">{it.size[0]}×{it.size[1]} · {it.variants.original?.device} · {it.variants.original?.inference_s}s</span></p>
      <div className="mt-3 grid gap-4 sm:grid-cols-2">
        <div><p className="label-sm mb-1">Original image</p><Img path={I('original')} alt={`${it.name} original`} /></div>
        <div><p className="label-sm mb-1">Depth from original (relative)</p><Img path={A(`${it.name}__original__depth_color.png`)} alt={`${it.name} depth from original`} /></div>
        {it.variants.enhanced && <>
          <div><p className="label-sm mb-1">Enhanced image</p><Img path={I('enhanced')} alt={`${it.name} enhanced`} /></div>
          <div><p className="label-sm mb-1">Depth from enhanced (relative)</p><Img path={A(`${it.name}__enhanced__depth_color.png`)} alt={`${it.name} depth from enhanced`} /></div>
        </>}
      </div>
      {it.variants.enhanced && (
        <div className="mt-4 grid gap-4 lg:grid-cols-2">
          <div><p className="label-sm mb-1">Slide: depth from original ⇄ depth from enhanced</p>
            <CompareSlider before={co.url} after={ce.url} beforeLabel="From original" afterLabel="From enhanced" aspect={asp} /></div>
          <div className="text-sm text-slate-300"><p className="label-sm mb-1">Agreement (proxy, not accuracy)</p>
            <p>Spearman rank correlation between the two depth maps: <b className="text-white">{f(it.agreement?.spearman_rho)}</b></p>
            <p>Mean absolute difference (normalised maps): <b className="text-white">{f(it.agreement?.mean_abs_diff_normalized)}</b></p>
            <p className="mt-2 text-xs text-slate-500">{it.agreement?.note} Without ground-truth depth this cannot tell which map is more correct.</p></div>
        </div>
      )}
      <div className="mt-4 text-sm">
        <p className="label-sm mb-1">Accuracy vs ground truth</p>
        {!gm('original') && !gm('enhanced') ? <p className="text-slate-400">Not available: no ground-truth depth was supplied for this image, so no accuracy metric is computed.</p> : (
          <table className="text-left"><thead><tr className="text-xs uppercase text-slate-500"><th className="pr-4">Input</th><th className="pr-4">AbsRel ↓</th><th className="pr-4">RMSE ↓</th><th className="pr-4">δ&lt;1.25 ↑</th><th>Spearman ρ ↑</th></tr></thead>
            <tbody>{['original', 'enhanced'].filter((t) => gm(t)).map((t) => <tr key={t}><td className="pr-4 text-slate-300">{t}</td><td className="pr-4 text-white">{f(gm(t).abs_rel)}</td><td className="pr-4 text-white">{f(gm(t).rmse)}</td><td className="pr-4 text-white">{f(gm(t).delta1)}</td><td className="text-white">{f(gm(t).spearman_rho)}</td></tr>)}</tbody></table>
        )}
        {(gm('original') || gm('enhanced')) && <p className="mt-1 text-xs text-slate-500">{(gm('original') || gm('enhanced')).alignment}. {(gm('original') || gm('enhanced')).n_valid_pixels?.toLocaleString()} valid GT pixels.</p>}
      </div>
    </div>
  )
}

function Run({ id }) {
  const [r, setR] = useState(null), [err, setErr] = useState('')
  const load = useCallback(() => api(`/api/depth/${id}`).then(setR).catch((e) => setErr(e.message)), [id])
  useEffect(() => { setR(null); load() }, [load])
  usePolling(load, 1500, !r || !DONE.includes(r.status))
  if (err) return <p role="alert" className="text-rose-300">{err}</p>
  if (!r) return <div className="skeleton h-40 rounded-2xl" />
  const active = !DONE.includes(r.status)
  return (
    <div className="space-y-5">
      <div className="glass p-5">
        <div className="flex items-center justify-between gap-3"><p className="text-slate-200">{r.status === 'failed' ? r.error : r.message || r.stage} <span className="ml-2 text-xs text-slate-500">{r.status}</span></p>
          {active && <button className="btn-ghost" onClick={() => api(`/api/depth/${id}/cancel`, { method: 'POST' }).then(setR)}>Cancel</button>}</div>
        {active && <div className="mt-3"><div className="h-2 overflow-hidden rounded-full bg-white/10"><div className="h-full bg-gradient-to-r from-cyan-300 to-teal-300 transition-all" style={{ width: `${r.pct}%` }} /></div>
          <p className="mt-2 flex items-center gap-2 text-xs text-slate-400"><Loader2 size={13} className="animate-spin" /> {r.pct}% · {r.stage}</p></div>}
      </div>
      {r.status === 'succeeded' && (
        <>
          <Relative note={r.report?.note} />
          {r.report.items.map((it) => <Item key={it.name} run={r} it={it} />)}
          <div className="glass p-5"><p className="label-sm">Downloads</p>
            <ul className="mt-2 divide-y divide-white/5">{r.artifacts.map((a) => (
              <li key={a.name} className="flex items-center justify-between gap-3 py-2 text-sm"><span className="min-w-0 break-all"><b className="text-white">{a.name}</b> <span className="text-slate-500">{mb(a.size)}</span>{a.note && <><br /><span className="text-slate-400">{a.note}</span></>}</span>
                <button className="btn-ghost shrink-0" onClick={() => downloadFile(`/api/depth/${id}/artifact/${encodeURIComponent(a.name)}?download=1`, a.name)}><Download size={14} /> Download</button></li>))}</ul></div>
        </>
      )}
    </div>
  )
}

export default function Depth() {
  const { user } = useAuth()
  const [sp, setSp] = useSearchParams()
  const [status, setStatus] = useState(null), [orig, setOrig] = useState([]), [enh, setEnh] = useState([]), [gt, setGt] = useState([]), [scale, setScale] = useState('0.001')
  const [busy, setBusy] = useState(false), [err, setErr] = useState('')
  const id = sp.get('d'), jobId = sp.get('job')
  const startFromJob = async () => {
    setBusy(true); setErr('')
    const form = new FormData(); form.append('from_jobs', jobId)
    try { const r = await api('/api/depth', { method: 'POST', form }); setSp({ d: r.id }) } catch (e) { setErr(e.message) } finally { setBusy(false) }
  }
  useEffect(() => { api('/api/depth/status').then(setStatus).catch((e) => setErr(e.message)) }, [])
  const start = async () => {
    setBusy(true); setErr('')
    const form = new FormData()
    orig.forEach((x) => form.append('originals', x)); enh.forEach((x) => form.append('enhanced', x)); gt.forEach((x) => form.append('gt', x)); form.append('gt_scale', scale)
    try { const r = await api('/api/depth', { method: 'POST', form }); setSp({ d: r.id }) } catch (e) { setErr(e.message) } finally { setBusy(false) }
  }
  return (
    <Page>
      <PageHeader eyebrow="Geometry" title="Depth Analysis">Estimated depth for underwater images with Depth Anything V2 Small, for originals and (optionally) their enhanced versions. This is a single-image <b>relative</b> depth estimate, not a range measurement.</PageHeader>
      {!user ? <div className="glass p-8 text-center"><p className="text-slate-300">Sign in to estimate depth.</p><Link to="/login" state={{ from: '/depth' }} className="btn-primary mt-4">Sign in</Link></div> : id ? (
        <><p className="mb-4 text-sm"><button className="text-cyan-300 underline" onClick={() => setSp({})}>← New depth run</button></p><Run id={id} /></>
      ) : (
        <div className="glass space-y-5 p-6">
          <Relative note={status?.note} />
          {jobId && <div className="rounded-xl border border-cyan-300/30 p-4"><p className="text-sm text-slate-200">Use your finished enhancement job directly: its 256×256 input and DiffWater output are compared, with nothing to download or re-upload.</p><button className="btn-primary mt-3" disabled={busy || !status?.ready} onClick={startFromJob}>{busy ? 'Starting…' : 'Estimate depth for original vs enhanced'}</button></div>}
          {status && !status.ready && <p role="alert" className="text-amber-300">{status.message}</p>}
          <div><p className="label-sm mb-2">1 · Original images (required, up to {status?.max_images ?? 8})</p><Dropzone files={orig} setFiles={setOrig} maxFiles={status?.max_images ?? 8} /></div>
          <div><p className="label-sm mb-2">2 · Enhanced versions (optional — same file names as the originals, e.g. downloaded from the Enhancement page)</p><Dropzone files={enh} setFiles={setEnh} maxFiles={status?.max_images ?? 8} /></div>
          <div><p className="label-sm mb-2">3 · Ground-truth depth (optional)</p>
            <p className="mb-2 text-xs text-slate-500">Only if you have real reference depth (e.g. range maps). {status?.gt_formats}. Accuracy metrics are computed only for images that have one.</p>
            <input type="file" multiple accept=".png,.tif,.tiff,.npy" aria-label="Ground-truth depth files" onChange={(e) => setGt([...e.target.files])} className="text-sm" />
            {gt.length > 0 && <label className="ml-3 text-sm text-slate-300">value × <input className="w-24 rounded bg-slate-900 p-1" value={scale} onChange={(e) => setScale(e.target.value)} aria-label="Ground-truth scale to metres" /> = metres</label>}</div>
          {err && <p role="alert" className="text-rose-300">{err}</p>}
          <button className="btn-primary" disabled={busy || !orig.length || !status?.ready} onClick={start}>{busy ? 'Uploading…' : 'Estimate depth'}</button>
        </div>
      )}
    </Page>
  )
}
