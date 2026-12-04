import { useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { ChevronDown, Download, FileJson, Loader2, Sparkles, XCircle, AlertTriangle } from 'lucide-react'
import { api, downloadFile } from '../lib/api'
import { useAuth, useAuthImage, usePolling, useSystemStatus } from '../lib/hooks'
import Dropzone from '../components/Dropzone'
import CompareSlider from '../components/CompareSlider'
import PlyViewer from '../components/PlyViewer'
import ReliefViewer from '../components/ReliefViewer'
import { Page, PageHeader } from '../components/ui'

const ACTIVE = ['queued', 'running']
const f2 = (v, d = 2) => (typeof v === 'number' ? v.toFixed(d) : '—')

const STEP_LABEL = {
  red_compensation: 'Red-channel compensation', white_balance: 'Adaptive white balance', denoise_nlm: 'Denoising', dehaze_udcp: 'Underwater dehazing',
  gamma: 'Exposure / gamma', stretch: 'Contrast stretch', clahe: 'Adaptive contrast (CLAHE)', saturation_limit: 'Saturation limit', unsharp: 'Controlled sharpening',
  tint_guard_wb: 'Tint guard', tint_guard_final: 'Tint guard',
}

function Metric({ label, a, b, d = 2, hint }) {
  return (
    <div className="rounded-xl border border-white/10 bg-white/5 p-3" title={hint}>
      <p className="label-sm">{label}</p>
      <p className="mt-1 font-display text-lg text-white">{f2(a, d)} <span className="text-slate-500">→</span> {f2(b, d)}</p>
    </div>
  )
}

function Result({ job, onChanged }) {
  const m = job.meta || {}, rs = m.restoration
  const done = job.status === 'succeeded'
  const ok = done && rs && !m.restoration_error
  const before = useAuthImage(`/api/jobs/${job.id}/image/original`)
  const after = useAuthImage(ok ? `/api/jobs/${job.id}/image/restored` : null)
  const depth = useAuthImage(ok && m.depth ? `/api/jobs/${job.id}/image/depth` : null)
  const stem = job.input_name.replace(/\.[^.]+$/, '')
  const [busy, setBusy] = useState(false)
  const cancel = async () => { setBusy(true); try { await api(`/api/jobs/${job.id}/cancel`, { method: 'POST' }); onChanged() } finally { setBusy(false) } }
  const aspect = job.orig_size ? job.orig_size[0] / job.orig_size[1] : 1.5
  const pm = rs?.proxy_metrics
  const gpu = m.options && m.options.mode !== 'auto' && m.options.mode !== 'detail'

  return (
    <article className="glass animate-rise p-4 sm:p-6">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <h3 className="truncate font-medium text-white">{job.input_name}</h3>
        <span className="text-xs capitalize text-slate-400">{job.status}{job.orig_size ? ` · ${job.orig_size[0]}×${job.orig_size[1]}` : ''}</span>
      </div>

      {ACTIVE.includes(job.status) && (
        <div className="grid gap-4 md:grid-cols-2">
          <div className="relative overflow-hidden rounded-2xl border border-white/10" style={{ aspectRatio: aspect }}>
            {before.url ? <img src={before.url} alt="original" className="h-full w-full object-fill opacity-70" /> : <div className="skeleton h-full w-full" />}
            <div className="absolute inset-0 grid place-items-center bg-slate-950/40"><Loader2 className="animate-spin text-cyan-200" size={34} /></div>
          </div>
          <div className="flex flex-col justify-center gap-3 text-sm text-slate-300">
            <p><b className="text-white">{job.status === 'queued' ? 'Waiting for a free processing slot…' : gpu ? 'Running DiffWater on the GPU worker…' : 'Enhancing on this computer…'}</b></p>
            <p className="text-slate-400">{gpu ? (m.progress?.message || 'GPU job in progress.') : 'Analysing the image, correcting colour cast, dehazing, adjusting contrast, then estimating depth. This runs locally on the CPU and usually takes a few seconds.'}</p>
            <button className="btn-ghost w-fit" disabled={busy} onClick={cancel}><XCircle size={16} />Cancel</button>
          </div>
        </div>
      )}

      {job.status === 'failed' && <p role="alert" className="rounded-xl border border-rose-400/30 bg-rose-400/10 p-3 text-sm text-rose-200">Enhancement failed: {job.error || m.restoration_error || 'unknown error'}</p>}
      {job.status === 'cancelled' && <p className="text-sm text-slate-400">Cancelled.</p>}
      {done && m.restoration_error && <p role="alert" className="rounded-xl border border-rose-400/30 bg-rose-400/10 p-3 text-sm text-rose-200">Enhancement failed: {m.restoration_error}</p>}

      {ok && (
        <>
          <div className="grid gap-4 lg:grid-cols-2">
            <div><p className="label-sm mb-2">Original</p>{before.url ? <img src={before.url} alt="Original" className="w-full rounded-2xl border border-white/10" /> : <div className="skeleton aspect-video w-full rounded-2xl" />}</div>
            <div><p className="label-sm mb-2">Enhanced</p>{after.url ? <img src={after.url} alt="Enhanced" className="w-full rounded-2xl border border-cyan-300/30" /> : <div className="skeleton aspect-video w-full rounded-2xl" />}</div>
          </div>

          <div className="mt-5">
            <p className="label-sm mb-2">Before / after slider — drag</p>
            {before.url && after.url && <CompareSlider before={before.url} after={after.url} aspect={aspect} beforeLabel="Original" afterLabel="Enhanced" />}
          </div>

          <div className="mt-5 flex flex-wrap gap-3">
            <button className="btn-primary" onClick={() => downloadFile(`/api/jobs/${job.id}/image/restored?download=1`, `${stem}_enhanced.png`)}><Download size={16} />Download enhanced image</button>
            {m.depth && <button className="btn-ghost" onClick={() => downloadFile(`/api/jobs/${job.id}/image/depth?download=1`, `${stem}_depth.png`)}><Download size={16} />Depth map</button>}
            <button className="btn-ghost" onClick={() => downloadFile(`/api/jobs/${job.id}/metadata`, `${job.id}_metadata.json`)}><FileJson size={16} />Metadata</button>
          </div>

          {m.cloud3d && (
            <div className="mt-6">
              <p className="label-sm mb-2">3D relief from this single image (enhanced photo draped over estimated depth)</p>
              {m.cloud3d.grid ? <ReliefViewer key={job.id} jobId={job.id} grid={m.cloud3d.grid} /> : <PlyViewer key={job.id} path={`/api/jobs/${job.id}/cloud`} kind="single_view" />}
              <div className="mt-2 flex flex-wrap items-center gap-3">
                <button className="btn-ghost" onClick={() => downloadFile(`/api/jobs/${job.id}/cloud?download=1`, `${stem}_pointcloud.ply`)}><Download size={16} />Point cloud (.ply)</button>
                <p className="text-xs text-slate-400">{m.cloud3d.note}</p>
              </div>
            </div>
          )}

          <div className="mt-6 grid gap-5 lg:grid-cols-2">
            <div>
              <p className="label-sm mb-2">Relative depth map (Depth Anything V2 Small, CPU)</p>
              {m.depth ? (
                <>
                  {depth.url ? <img src={depth.url} alt="Estimated relative depth" className="w-full rounded-2xl border border-white/10" /> : <div className="skeleton aspect-video w-full rounded-2xl" />}
                  <p className="mt-2 text-xs text-slate-400">Estimated from the enhanced image in {f2(m.depth.inference_s, 1)} s. Warmer/brighter = nearer. {m.depth.note}</p>
                </>
              ) : m.depth_error ? <p className="rounded-xl border border-amber-300/30 bg-amber-300/5 p-3 text-sm text-amber-100">Depth estimation failed: {m.depth_error}</p>
                : (['auto', 'detail'].includes(m.options?.mode) ? <p className="flex items-center gap-2 rounded-xl border border-white/10 bg-white/5 p-3 text-sm text-slate-300"><Loader2 className="animate-spin" size={16} />Estimating depth on the CPU (the first run loads the model and can take a minute on a busy computer)…</p>
                  : <p className="text-sm text-slate-400">Depth estimation runs automatically for the CPU enhancement method.</p>)}
            </div>
            <div className="space-y-4">
              <div>
                <p className="label-sm mb-2">How this image was processed</p>
                <p className="text-sm text-slate-300">{rs.note}</p>
                {m.model && <p className="mt-1 text-xs text-slate-500">Method: {m.model}{m.device ? ` · device: ${m.device}` : ''}</p>}
                {rs.analysis && <p className="mt-2 text-xs text-slate-400">Measured: colour cast <b className="text-slate-200">{rs.analysis.cast}</b>, red loss {f2(rs.analysis.red_loss)}, haze level {f2(rs.analysis.dark_channel_mean)}, mean brightness {f2(rs.analysis.luminance_mean)}, noise ≈ {f2(rs.analysis.noise_sigma_est, 1)}</p>}
                {rs.steps && <ul className="mt-2 flex flex-wrap gap-1.5">{rs.steps.map((s, i) => <li key={i} className="rounded-lg border border-white/10 bg-white/5 px-2 py-1 text-xs text-slate-300">{STEP_LABEL[s.step] || s.step}</li>)}</ul>}
                {rs.warning && <p role="status" className="mt-2 flex gap-1.5 text-xs text-amber-300"><AlertTriangle size={14} className="shrink-0" />{rs.warning}</p>}
                {rs.disclosure && <p className="mt-2 rounded-lg border border-amber-300/30 p-2 text-xs text-amber-200">{rs.disclosure}</p>}
              </div>
              {pm && (
                <div>
                  <p className="label-sm mb-2">No-reference quality proxies (before → after)</p>
                  <div className="grid grid-cols-3 gap-2">
                    <Metric label="UIQM" a={pm.before.uiqm} b={pm.after.uiqm} hint="Underwater image quality measure (proxy)" />
                    <Metric label="UCIQE" a={pm.before.uciqe} b={pm.after.uciqe} d={3} hint="Underwater colour image quality evaluation (proxy)" />
                    <Metric label="Sharpness" a={pm.before.sharpness} b={pm.after.sharpness} d={0} hint="Laplacian variance" />
                  </div>
                  <p className="mt-2 text-xs text-slate-500">Proxies are not accuracy against a ground truth (none exists for an internet photo) and can rise from over-processing; judge by the pictures.</p>
                </div>
              )}
            </div>
          </div>
        </>
      )}
    </article>
  )
}

export default function Enhance() {
  const { user } = useAuth()
  const { status } = useSystemStatus(15000)
  const [params, setParams] = useSearchParams()
  const pid = params.get('project')
  const [files, setFiles] = useState([])
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState('')
  const [adv, setAdv] = useState(false)
  const [method, setMethod] = useState('auto'), [strength, setStrength] = useState(1), [detail, setDetail] = useState(false)
  const [project, setProject] = useState(null)

  const refresh = async () => { if (pid) setProject(await api(`/api/projects/${pid}`)) }
  const depthPending = (j) => j.status === 'succeeded' && ['auto', 'detail'].includes(j.meta?.options?.mode) && !j.meta?.depth && !j.meta?.depth_error
  const active = !project || project.jobs.some((j) => ACTIVE.includes(j.status) || depthPending(j))
  usePolling(refresh, 1200, !!pid && !!user && active)

  const submit = async () => {
    setError(''); setSubmitting(true)
    try {
      const form = new FormData()
      files.forEach((f) => form.append('files', f))
      form.append('mode', method); form.append('strength', String(strength)); form.append('detail', String(detail && method === 'auto'))
      const p = await api('/api/projects', { method: 'POST', form })
      files.forEach((f) => URL.revokeObjectURL(f._preview))
      setFiles([]); setProject(p); setParams({ project: p.id })
    } catch (e) { setError(e.message) } finally { setSubmitting(false) }
  }

  const gpuReady = !!status?.ready
  return (
    <Page>
      <PageHeader eyebrow="Image enhancement" title="Enhance an underwater image">
        Upload any underwater photo. It is analysed and enhanced automatically on this computer (no GPU, no account setup, no waiting for a queue), then a relative depth map is estimated.
      </PageHeader>

      {!user ? (
        <div className="glass p-10 text-center"><p className="font-display text-xl text-white">Sign in to enhance images</p><p className="mt-2 text-slate-400">Results and downloads are tied to your account.</p><Link to="/login" state={{ from: '/enhance' }} className="btn-primary mt-6">Sign in or create an account</Link></div>
      ) : (
        <section className="glass p-5 sm:p-6">
          <Dropzone files={files} setFiles={setFiles} disabled={submitting} />
          <div className="mt-5 flex flex-wrap items-center gap-3">
            <button className="btn-primary" disabled={!files.length || submitting} onClick={submit}>{submitting ? <Loader2 className="animate-spin" size={16} /> : <Sparkles size={16} />}Enhance Image{files.length > 1 ? 's' : ''}</button>
            <button type="button" className="btn-ghost" aria-expanded={adv} onClick={() => setAdv(!adv)}>Advanced settings <ChevronDown size={16} className={adv ? 'rotate-180 transition' : 'transition'} /></button>
          </div>
          {adv && (
            <div className="mt-4 space-y-4 rounded-xl border border-white/10 bg-white/5 p-4 text-sm">
              <fieldset>
                <legend className="label-sm mb-2">Method</legend>
                {[['auto', 'Automatic CPU enhancement (default)', 'Adaptive colour, haze, contrast and sharpness correction measured from your image. Runs locally; no GPU.', true],
                  ['aligned', 'DiffWater diffusion model (optional, GPU worker)', 'Research pipeline: the pretrained DiffWater model runs on a configured GPU worker. Not needed for normal use.', gpuReady],
                  ['advanced', 'DiffWater + Real-ESRGAN detail (optional, GPU worker)', 'Adds learned detail restoration on top of DiffWater.', gpuReady]].map(([k, t, d, en]) => (
                  <label key={k} className={`mb-2 flex gap-3 ${en ? '' : 'opacity-50'}`}>
                    <input type="radio" name="method" disabled={!en} checked={method === k} onChange={() => setMethod(k)} className="mt-1" />
                    <span><span className="text-slate-100">{t}</span>{!en && <span className="ml-2 text-xs text-amber-300">GPU worker not available</span>}<br /><span className="text-xs text-slate-400">{d}</span></span>
                  </label>
                ))}
              </fieldset>
              {method === 'auto' && (
                <>
                  <label className="block"><span className="label-sm">Correction strength: {strength.toFixed(2)}</span>
                    <input type="range" min="0.5" max="1.5" step="0.05" value={strength} onChange={(e) => setStrength(+e.target.value)} className="mt-1 w-full" />
                    <span className="text-xs text-slate-400">1.00 = automatic. Lower = gentler, higher = stronger. The correction is always adapted to the image.</span></label>
                  <label className="flex gap-3"><input type="checkbox" checked={detail} onChange={(e) => setDetail(e.target.checked)} className="mt-1" />
                    <span><span className="text-slate-100">Add Real-ESRGAN detail restoration</span><br /><span className="text-xs text-slate-400">Learned prior (adds plausible texture, not measured). Slow on CPU: only applied to images up to 0.5 megapixels (about 700×700); larger images skip it and say so.</span></span></label>
                </>
              )}
            </div>
          )}
          {error && <p role="alert" className="mt-3 rounded-xl border border-rose-400/30 bg-rose-400/10 p-3 text-sm text-rose-200">{error}</p>}
          <p className="mt-4 text-xs text-slate-500">JPEG, PNG, WebP or BMP, up to 10 MB each. Images larger than 2048 px on the long side are scaled down for processing. Single-image enhancement and depth do not need 3D reconstruction; 3D needs many overlapping photos or a video of one scene (see 3D Reconstruction).</p>
        </section>
      )}

      {project && (
        <section className="mt-10">
          <div className="mb-4 flex items-end justify-between"><h2 className="text-xl font-semibold text-white">{project.name}</h2><span className="text-sm text-slate-400">{project.n_done}/{project.n_jobs} complete</span></div>
          <div className="space-y-6">{project.jobs.map((j) => <Result key={j.id} job={j} onChanged={refresh} />)}</div>
        </section>
      )}
    </Page>
  )
}
