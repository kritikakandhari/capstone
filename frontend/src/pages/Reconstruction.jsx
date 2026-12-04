import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { CheckCircle2, Download, FileVideo, Images, Loader2, XCircle } from 'lucide-react'
import { api, downloadFile } from '../lib/api'
import { useAuth, useAuthImage, usePolling } from '../lib/hooks'
import { Page, PageHeader, Stat } from '../components/ui'
import TrainingPanel from '../components/TrainingPanel'

const DONE = ['succeeded', 'failed', 'cancelled']
const STAGES = ['prepare', 'features', 'matching', 'mapping', 'export']
const fmt = (v, d = 3) => (v == null ? 'not available' : typeof v === 'number' ? +v.toFixed(d) : v)
const mb = (n) => `${(n / 2 ** 20).toFixed(1)} MB`

function Upload({ status, onCreated }) {
  const [files, setFiles] = useState([])
  const [fps, setFps] = useState(2)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const input = useRef()
  const isVideo = files.length === 1 && /\.(mp4|mov|avi|mkv|webm|m4v)$/i.test(files[0].name)
  const lim = status?.limits

  const submit = async () => {
    setBusy(true); setErr('')
    const form = new FormData()
    files.forEach((f) => form.append('files', f))
    if (isVideo) form.append('params', JSON.stringify({ fps: Number(fps) }))
    try { onCreated(await api('/api/reconstructions', { method: 'POST', form })) } catch (e) { setErr(e.message) } finally { setBusy(false) }
  }
  return (
    <div className="glass p-6">
      <div onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); setFiles([...e.dataTransfer.files]) }}
        onClick={() => input.current.click()} role="button" tabIndex={0} onKeyDown={(e) => e.key === 'Enter' && input.current.click()}
        className="cursor-pointer rounded-2xl border-2 border-dashed border-white/15 p-10 text-center transition hover:border-cyan-300/50">
        <input ref={input} type="file" multiple hidden accept="image/*,video/*,.tif,.tiff,.mkv" onChange={(e) => setFiles([...e.target.files])} />
        {files.length === 0 ? (
          <><Images className="mx-auto text-cyan-300" /><p className="mt-3 text-slate-200">Drop overlapping images, or a single video</p>
            <p className="mt-1 text-sm text-slate-500">Originals are stored byte-for-byte; resolution and aspect ratio are never changed.</p></>
        ) : (
          <><FileVideo className="mx-auto text-cyan-300" /><p className="mt-3 text-slate-200">{isVideo ? files[0].name : `${files.length} images`} · {mb(files.reduce((a, f) => a + f.size, 0))}</p></>
        )}
      </div>
      {isVideo && (
        <label className="mt-4 block text-sm text-slate-300">Frame sampling rate (frames/s)
          <input type="number" min="0.2" max="10" step="0.1" value={fps} onChange={(e) => setFps(e.target.value)} className="ml-3 w-24 rounded-lg border border-white/15 bg-slate-900 px-2 py-1" />
          <span className="ml-3 text-xs text-slate-500">Blurry and near-duplicate frames are rejected automatically.</span>
        </label>
      )}
      {lim && <p className="mt-4 text-xs text-slate-500">Limits: {lim.min_images}–{lim.max_images} images (20+ recommended) or one video, ≤ {lim.max_upload_mb} MB, {lim.max_per_day} runs/day. Solver: {status.colmap || 'unavailable'}{status.gpu ? ' (GPU)' : ' (CPU)'}.</p>}
      {err && <p role="alert" className="mt-3 text-rose-300">{err}</p>}
      <button className="btn-primary mt-5" disabled={!files.length || busy || !status?.ready} onClick={submit}>{busy ? 'Uploading…' : 'Estimate camera poses'}</button>
      {status && !status.ready && <p className="mt-3 text-sm text-amber-300">{status.message}</p>}
    </div>
  )
}

function Img({ path, alt }) {
  const { url, err } = useAuthImage(path)
  if (err) return <p className="text-sm text-slate-500">not available</p>
  return url ? <img src={url} alt={alt} className="w-full rounded-xl border border-white/10" /> : <div className="skeleton h-48 rounded-xl" />
}

function Result({ r }) {
  const st = r.stats, rd = r.report?.readiness
  const names = new Set((r.artifacts || []).map((a) => a.name))
  const color = { ready: 'text-emerald-300', marginal: 'text-amber-300', not_ready: 'text-rose-300' }[rd?.level]
  return (
    <div className="mt-6 space-y-6">
      {rd && (
        <div className="glass p-6">
          <p className="label-sm">Reconstruction readiness</p>
          <p className={`mt-2 text-2xl font-semibold ${color}`}>{rd.level.replace('_', ' ')}</p>
          <p className="mt-1 text-xs text-slate-500">Thresholds are engineering heuristics for NeRF/3DGS training, not guarantees.</p>
          <ul className="mt-4 grid gap-2 sm:grid-cols-2">
            {rd.checks.map((c) => (
              <li key={c.check} className="flex items-center gap-2 text-sm text-slate-300">
                {c.passed ? <CheckCircle2 size={16} className="text-emerald-300" /> : <XCircle size={16} className="text-rose-300" />}
                {c.check}: <b className="text-white">{fmt(c.value)}</b> <span className="text-slate-500">(need {c.rule})</span>
              </li>
            ))}
          </ul>
        </div>
      )}
      {st && (
        <div className="grid gap-4 sm:grid-cols-4">
          <Stat label="Registered" value={`${st.images_registered}/${st.images_input}`} />
          <Stat label="Sparse points" value={st.points3d?.toLocaleString()} />
          <Stat label="Reprojection error" value={`${fmt(st.mean_reprojection_error_px)} px`} hint="mean, from COLMAP" />
          <Stat label="Mean track length" value={fmt(st.mean_track_length, 2)} />
        </div>
      )}
      {r.report?.unregistered?.length > 0 && <p className="text-sm text-amber-300">Not registered: {r.report.unregistered.join(', ')}</p>}
      {r.report?.rejected_inputs?.length > 0 && <p className="text-sm text-amber-300">Rejected inputs: {r.report.rejected_inputs.map((x) => x.name || x).join(', ')}</p>}
      {r.report?.frame_extraction && (() => { const f = r.report.frame_extraction; return <p className="break-words text-sm text-slate-400">Video: {f.video?.frames_decoded} frames decoded at {f.video?.fps} fps · kept {f.kept} · rejected {f.rejected_blur} blurry, {f.rejected_duplicate} near-duplicate. {f.note}</p> })()}
      <div className="grid gap-5 lg:grid-cols-2">
        {names.has('sparse_topdown.png') && <div><p className="label-sm mb-2">Cameras + sparse points (top-down)</p><Img path={`/api/reconstructions/${r.id}/artifact/sparse_topdown.png`} alt="Top-down view of estimated cameras and sparse points" /></div>}
        {names.has('frames_preview.jpg') && <div><p className="label-sm mb-2">Inputs used</p><Img path={`/api/reconstructions/${r.id}/artifact/frames_preview.jpg`} alt="Contact sheet of input images" /></div>}
      </div>
      <div className="glass p-6">
        <p className="label-sm">Downloads</p>
        <ul className="mt-3 divide-y divide-white/5">
          {(r.artifacts || []).map((a) => (
            <li key={a.name} className="flex items-center justify-between gap-3 py-2 text-sm">
              <span className="min-w-0"><b className="text-white">{a.name}</b> <span className="text-slate-500">{mb(a.size)}</span><br /><span className="text-slate-400">{a.note}</span></span>
              <button className="btn-ghost" onClick={() => downloadFile(`/api/reconstructions/${r.id}/artifact/${a.name}?download=1`, a.name)}><Download size={14} /> Download</button>
            </li>
          ))}
        </ul>
        {r.report?.timings && <p className="mt-3 text-xs text-slate-500">Timings (s): {Object.entries(r.report.timings).map(([k, v]) => `${k.replace('_s', '')} ${v}`).join(' · ')}</p>}
      </div>
    </div>
  )
}

export default function Reconstruction() {
  const { user, ready } = useAuth()
  const [sp, setSp] = useSearchParams()
  const rid = sp.get('r')
  const [status, setStatus] = useState(null)
  const [r, setR] = useState(null)
  const [error, setError] = useState('')
  useEffect(() => { api('/api/reconstruction/status').then(setStatus).catch((e) => setError(e.message)) }, [])
  const load = useCallback(() => api(`/api/reconstructions/${rid}`).then(setR).catch((e) => setError(e.message)), [rid])
  useEffect(() => { setR(null); if (rid && user) load() }, [rid, user, load])
  usePolling(load, 2000, !!rid && !!user && (!r || !DONE.includes(r.status)))

  const cancel = () => api(`/api/reconstructions/${rid}/cancel`, { method: 'POST' }).then(setR)
  if (!ready) return <Page><div className="skeleton h-40 rounded-2xl" /></Page>
  return (
    <Page>
      <PageHeader eyebrow="Stage 2" title="3D Reconstruction — Camera Poses">Upload overlapping images or a video. COLMAP estimates real camera poses, intrinsics and a sparse point cloud; every number below comes from that run. A single photo cannot produce a NeRF/Gaussian-splat scene: it needs many overlapping views. <Link className="text-cyan-300 underline" to="/demo">View the existing reconstructed sample scene.</Link></PageHeader>
      {!user ? (
        <div className="glass p-10 text-center"><p className="text-slate-300">Sign in to run a reconstruction.</p><Link to="/login" state={{ from: '/reconstruction' }} className="btn-primary mt-5">Sign in</Link></div>
      ) : !rid ? (
        <Upload status={status} onCreated={(x) => setSp({ r: x.id })} />
      ) : !r ? (
        error ? <p role="alert" className="text-rose-300">{error}</p> : <div className="skeleton h-40 rounded-2xl" />
      ) : (
        <>
          <div className="glass p-6">
            <div className="flex items-center justify-between gap-4">
              <div><p className="label-sm">{r.input_kind === 'video' ? 'Video' : `${r.n_inputs} images`} · {r.status}</p>
                <p className="mt-1 text-slate-200">{r.status === 'failed' ? r.error : r.message || r.stage}</p></div>
              <div className="flex gap-2">
                {!DONE.includes(r.status) && <button className="btn-ghost" onClick={cancel}>Cancel</button>}
                <button className="btn-ghost" onClick={() => setSp({})}>New run</button>
              </div>
            </div>
            {!DONE.includes(r.status) && (
              <div className="mt-4"><div className="h-2 overflow-hidden rounded-full bg-white/10"><div className="h-full bg-gradient-to-r from-cyan-300 to-teal-300 transition-all" style={{ width: `${r.pct}%` }} /></div>
                <p className="mt-2 flex items-center gap-2 text-xs text-slate-400"><Loader2 size={13} className="animate-spin" /> {r.pct}% · stage: {r.stage} ({STAGES.indexOf(r.stage) + 1 || '…'}/{STAGES.length})</p></div>
            )}
          </div>
          {r.status === 'succeeded' && <Result r={r} />}
          {r.status === 'succeeded' && <div className="mt-6"><Link to={`/reconstruction/${r.id}/results`} className="btn-primary">View experiment results &amp; 3D viewer</Link></div>}
          {r.status === 'succeeded' && <div className="mt-6"><TrainingPanel recon={r} /></div>}
        </>
      )}
    </Page>
  )
}
