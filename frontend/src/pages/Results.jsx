import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { Download, Upload } from 'lucide-react'
import { Page, PageHeader } from '../components/ui'
import CompareSlider from '../components/CompareSlider'
import PlyViewer from '../components/PlyViewer'
import { api, downloadFile } from '../lib/api'
import { useAuth, useAuthImage } from '../lib/hooks'

const num = (v, d = 3) => (v == null ? 'not available' : Number(v).toFixed(d))
const mb = (n) => `${(n / 2 ** 20).toFixed(1)} MB`

const Badge = ({ run }) => run.imported
  ? <span className="rounded-full border border-amber-300/40 bg-amber-300/10 px-2 py-0.5 text-xs text-amber-200" title="Real results produced in a separate GPU session (e.g. Kaggle) and uploaded; not trained by this website">Imported</span>
  : <span className="rounded-full border border-cyan-300/40 bg-cyan-300/10 px-2 py-0.5 text-xs text-cyan-200" title="Trained by a live GPU worker job started from this website">Live GPU job</span>

function MetricsTable({ data, onPick, picked }) {
  const rows = [...data.runs.filter((r) => r.status === 'succeeded'), ...data.pending.map((p) => ({ pending: true, experiment: p.id, label: p.label }))]
    .sort((a, b) => a.experiment.localeCompare(b.experiment))
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-sm">
        <thead><tr className="text-xs uppercase text-slate-500">
          <th className="py-2 pr-3">Experiment</th><th className="pr-3">Source</th><th className="pr-3">Preset · steps</th>
          <th className="pr-3">PSNR ↑</th><th className="pr-3">SSIM ↑</th><th className="pr-3">LPIPS ↓</th><th className="pr-3">Views</th><th /></tr></thead>
        <tbody className="divide-y divide-white/5">
          {rows.map((r) => r.pending ? (
            <tr key={'p' + r.experiment} className="text-slate-500"><td className="py-2 pr-3"><b>{r.experiment}</b> {r.label}</td><td colSpan={6}>pending — not run or imported yet (no numbers available)</td><td /></tr>
          ) : (
            <tr key={r.id} className={picked === r.id ? 'bg-cyan-300/5' : ''}>
              <td className="py-2 pr-3 text-white"><b>{r.experiment}</b> <span className="text-slate-400">{r.label}</span></td>
              <td className="pr-3"><Badge run={r} /></td>
              <td className="pr-3 text-slate-300"><span className={r.is_smoke ? 'text-amber-300' : ''} title={r.is_smoke ? 'Smoke run: pipeline check, not a research result' : ''}>{r.preset}{r.is_smoke ? ' *' : ''}</span> · {r.steps_trained ?? 'n/a'}</td>
              <td className="pr-3 text-white">{num(r.metrics?.original_gt?.psnr, 2)}</td><td className="pr-3 text-white">{num(r.metrics?.original_gt?.ssim)}</td><td className="pr-3 text-white">{num(r.metrics?.original_gt?.lpips)}</td>
              <td className="pr-3 text-slate-400">{r.report?.n_eval_views ?? 'n/a'}</td>
              <td><button className="btn-ghost" onClick={() => onPick(r.id)}>Open</button></td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-2 text-xs text-slate-500">{data.notes.original_gt} * smoke = pipeline check, not a research result. Metrics are computed on held-out views the model never trained on, read from each run&apos;s stored metrics.json.</p>
    </div>
  )
}

function Compare({ run, names }) {
  const [i, setI] = useState(0)
  const name = names[i]
  const stem = name.replace(/\.[^.]+$/, '')
  const o = useAuthImage(`/api/training/${run.id}/original/${encodeURIComponent(name)}`)
  const r = useAuthImage(`/api/training/${run.id}/render/${encodeURIComponent(stem + '.png')}`)
  const row = run.per_image?.find((p) => p.name === name)
  const [asp, setAsp] = useState(1.5)
  return (
    <div>
      <div className="mb-3 flex flex-wrap gap-2">{names.map((n, k) => <button key={n} className={k === i ? 'btn-primary' : 'btn-ghost'} onClick={() => setI(k)}>{n}</button>)}</div>
      {o.url && <img src={o.url} alt="" className="hidden" onLoad={(e) => setAsp(e.target.naturalWidth / e.target.naturalHeight)} />}
      {o.err || r.err ? <p className="text-sm text-amber-300">This comparison image is not available.</p> : (
        <CompareSlider before={o.url} after={r.url} beforeLabel="Original photo (held out)" afterLabel={`${run.experiment} render`} aspect={asp} />
      )}
      {row && <p className="mt-2 text-xs text-slate-400">{name}: vs original PSNR {num(row.original_gt?.psnr, 2)} · SSIM {num(row.original_gt?.ssim)} · LPIPS {num(row.original_gt?.lpips)}</p>}
    </div>
  )
}

function ImportPanel({ rid, onDone }) {
  const [file, setFile] = useState(null), [exp, setExp] = useState(''), [preset, setPreset] = useState('')
  const [err, setErr] = useState(''), [busy, setBusy] = useState(false)
  const go = async () => {
    setBusy(true); setErr('')
    const form = new FormData(); form.append('bundle', file); if (exp) form.append('experiment', exp); if (preset) form.append('preset', preset)
    try { await api(`/api/reconstructions/${rid}/training/import`, { method: 'POST', form }); setFile(null); onDone() } catch (e) { setErr(e.message) } finally { setBusy(false) }
  }
  return (
    <div className="glass p-6">
      <p className="label-sm">Import real results</p>
      <p className="mt-2 text-sm text-slate-400">Upload a bundle made by <code>python -m worker.recover</code> from a finished Kaggle/Colab session (checkpoint, metrics.json, renders, PLY). Only runs with a valid metrics.json are accepted; nothing is retrained or recomputed, and imported runs are always labelled <b>Imported</b>.</p>
      <div className="mt-4 flex flex-wrap items-center gap-3 text-sm">
        <input type="file" accept=".zip" onChange={(e) => setFile(e.target.files[0])} aria-label="Results bundle (.zip)" />
        <select className="rounded-lg bg-slate-900 p-2" value={exp} onChange={(e) => setExp(e.target.value)} aria-label="Experiment"><option value="">experiment: from run.json</option>{['E1', 'E2', 'E3', 'E4'].map((x) => <option key={x}>{x}</option>)}</select>
        <select className="rounded-lg bg-slate-900 p-2" value={preset} onChange={(e) => setPreset(e.target.value)} aria-label="Preset"><option value="">preset: from run.json</option><option>smoke</option><option>full</option></select>
        <button className="btn-primary" disabled={!file || busy} onClick={go}><Upload size={14} /> {busy ? 'Importing…' : 'Import'}</button>
      </div>
      {err && <p role="alert" className="mt-3 text-sm text-rose-300">{err}</p>}
    </div>
  )
}

export default function Results() {
  const { rid } = useParams()
  const { user } = useAuth()
  const [data, setData] = useState(null), [err, setErr] = useState(''), [pick, setPick] = useState(null)
  const load = useCallback(() => api(`/api/reconstructions/${rid}/results`).then(setData).catch((e) => setErr(e.message)), [rid])
  useEffect(() => { if (user) load() }, [user, load])
  const run = useMemo(() => data?.runs.find((r) => r.id === pick) || [...(data?.runs || [])].reverse().find((r) => r.status === 'succeeded'), [data, pick])
  const names = run?.has_renders ? (run.per_image?.map((p) => p.name) || run.report?.dataset?.eval_names || []) : []
  return (
    <Page>
      <PageHeader eyebrow="Stage 3 · Results" title="3D Reconstruction Results">Real held-out metrics, rendered-vs-photo comparisons and downloadable artifacts for each experiment. Every number comes from a stored run; anything missing says so.</PageHeader>
      <p className="mb-4 text-sm"><Link className="text-cyan-300 underline" to={`/reconstruction?r=${rid}`}>← Back to reconstruction</Link></p>
      {!user ? <p className="text-slate-300">Sign in to see results.</p> : err ? <p role="alert" className="text-rose-300">{err}</p> : !data ? <div className="skeleton h-40 rounded-2xl" /> : (
        <div className="space-y-6">
          <div className="glass p-6"><p className="label-sm">Experiments</p><div className="mt-3"><MetricsTable data={data} onPick={setPick} picked={run?.id} /></div></div>
          {data.sparse_cloud && (
            <div className="glass p-6"><p className="label-sm">COLMAP sparse point cloud (SfM result, not a trained model)</p>
              <div className="mt-3"><PlyViewer path={`/api/reconstructions/${rid}/artifact/points3D.ply`} kind="sparse" /></div></div>
          )}
          {run && (
            <div className="glass p-6">
              <p className="flex flex-wrap items-center gap-2 text-white"><b>{run.experiment}</b> {run.label} <Badge run={run} /></p>
              {run.imported && <p className="mt-1 text-xs text-slate-400">Imported {run.import_meta?.imported_at ? new Date(run.import_meta.imported_at).toLocaleString() : ''} from a separate GPU session. Not trained by this website.</p>}
              {run.is_smoke && <p className="mt-1 text-xs text-amber-300">Smoke run (2,000 iterations, half resolution): validates the pipeline; not a research result.</p>}
              <div className="mt-5 grid gap-6 lg:grid-cols-2">
                <div><p className="label-sm mb-2">3D viewer</p>
                  {run.viewer ? <PlyViewer path={`/api/training/${run.id}/artifact/${encodeURIComponent(run.viewer.artifact)}`} kind={run.viewer.kind} />
                    : <p className="rounded-xl border border-white/10 p-4 text-sm text-slate-400">No viewable 3D export (PLY) is stored for this run{run.experiment === 'E1' || run.experiment === 'E2' ? ' (the Nerfacto point-cloud export has not been verified yet)' : ''}. The checkpoint can still be downloaded.</p>}
                </div>
                <div><p className="label-sm mb-2">Held-out view: original vs render</p>
                  {names.length ? <Compare key={run.id} run={run} names={names} /> : <p className="rounded-xl border border-white/10 p-4 text-sm text-slate-400">No renders stored for this run.</p>}
                </div>
              </div>
              <p className="label-sm mb-2 mt-6">Downloads</p>
              <ul className="divide-y divide-white/5">
                {run.artifacts.map((a) => (
                  <li key={a.name} className="flex items-center justify-between gap-3 py-2 text-sm">
                    <span className="min-w-0 break-all"><b className="text-white">{a.name}</b> <span className="text-slate-500">{mb(a.size)}</span>{a.viewer && <span className="ml-2 text-cyan-300">viewable</span>}</span>
                    <button className="btn-ghost shrink-0" onClick={() => downloadFile(`/api/training/${run.id}/artifact/${encodeURIComponent(a.name)}`, `${run.experiment}_${a.name}`)}><Download size={14} /> Download</button>
                  </li>
                ))}
              </ul>
            </div>
          )}
          <ImportPanel rid={rid} onDone={load} />
        </div>
      )}
    </Page>
  )
}
