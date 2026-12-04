import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Page, PageHeader } from '../components/ui'
import { api, downloadFile } from '../lib/api'
import { useAuth } from '../lib/hooks'

const f = (v, d = 3) => (v == null ? 'n/a' : typeof v === 'number' ? v.toFixed(d) : String(v))
const Badge = ({ ok, children }) => <span className={`rounded-full border px-2 text-[11px] ${ok === true ? 'border-emerald-300/40 text-emerald-200' : ok === false ? 'border-rose-300/40 text-rose-200' : 'border-white/20 text-slate-400'}`}>{children}</span>
const Card = ({ title, sub, children }) => <section className="glass p-6"><h2 className="text-lg font-semibold text-white">{title}</h2>{sub && <p className="text-sm text-slate-400">{sub}</p>}<div className="mt-4">{children}</div></section>
const Err = ({ e }) => e ? <p role="alert" className="mt-3 text-sm text-rose-300">{e}</p> : null
const Files = ({ label, name, multiple = true, accept }) => <label className="block text-sm text-slate-300">{label}<input name={name} type="file" multiple={multiple} accept={accept} className="mt-1 block w-full text-xs text-slate-400" /></label>

function Checks({ list }) {
  return <ul className="mt-2 space-y-1 text-xs">{list.map((c) => <li key={c.check}><Badge ok={c.passed}>{c.passed ? 'pass' : 'fail'}</Badge> <span className="text-slate-300">{c.check}</span> <span className="text-slate-500">{c.detail}</span></li>)}</ul>
}

function ReportCard({ rid }) {
  const [rep, setRep] = useState(null), [err, setErr] = useState('')
  useEffect(() => { setRep(null); setErr(''); if (rid) api(`/api/research/report?reconstruction=${rid}`).then(setRep).catch((e) => setErr(e.message)) }, [rid])
  return (
    <Card title="Experiment report" sub="Training runs (E1–E4) from stored run artifacts. Nothing is estimated or filled in.">
      <Err e={err} />
      {rep && <>
        <div className="overflow-x-auto"><table className="w-full text-left text-xs">
          <thead><tr className="text-slate-500"><th className="py-1 pr-3">Exp</th><th className="pr-3">Kind</th><th className="pr-3">Source</th><th className="pr-3">Steps</th><th className="pr-3">Views</th><th className="pr-3">PSNR</th><th className="pr-3">SSIM</th><th>LPIPS</th></tr></thead>
          <tbody className="divide-y divide-white/5">
            {rep.experiments.length === 0 && <tr><td colSpan="8" className="py-3 text-slate-400">No succeeded or imported runs yet: not available.</td></tr>}
            {rep.experiments.map((e, i) => <tr key={i} className="text-slate-300"><td className="py-1 pr-3 text-white">{e.experiment}</td><td className="pr-3">{e.preset === 'smoke' ? <Badge>smoke test</Badge> : <Badge ok>full run</Badge>}</td><td className="pr-3">{e.source}</td><td className="pr-3">{f(e.steps_trained, 0)}</td><td className="pr-3">{f(e.n_eval_views, 0)}</td><td className="pr-3">{f(e.original_gt_psnr, 2)}</td><td className="pr-3">{f(e.original_gt_ssim)}</td><td>{f(e.original_gt_lpips)}</td></tr>)}
          </tbody></table></div>
        <p className="mt-1 text-[11px] text-slate-500">Scored against the original held-out photos (same reference for both, but it mixes 3D quality with the enhancement's global colour shift: see the Comparison page caution).</p>
        {rep.pairs.map((p) => <div key={p.method} className="mt-3"><span className="text-sm text-white">{p.method} ({p.raw} vs {p.enhanced})</span> {p.comparable === null ? <Badge>pending: {(p.pending || []).join(', ')}</Badge> : <Badge ok={p.comparable}>{p.comparable ? 'identical protocol' : 'NOT comparable'}</Badge>}{p.checks.length > 0 && <Checks list={p.checks} />}</div>)}
        <ul className="mt-4 list-disc space-y-1 pl-5 text-xs text-slate-500">{Object.values(rep.labels).map((l) => <li key={l}>{l}</li>)}</ul>
        <div className="mt-4 flex gap-3">
          <button className="btn-ghost" onClick={() => downloadFile(`/api/research/report?reconstruction=${rid}&format=csv`, 'aquarecon_report.csv').catch((e) => setErr(e.message))}>Download CSV</button>
          <button className="btn-ghost" onClick={() => downloadFile(`/api/research/report?reconstruction=${rid}&format=json`, 'aquarecon_report.json').catch((e) => setErr(e.message))}>Download JSON</button>
        </div></>}
    </Card>
  )
}

function SfmCard({ recons, rid }) {
  const [enh, setEnh] = useState(''), [res, setRes] = useState(null), [err, setErr] = useState('')
  const run = () => { setErr(''); setRes(null); api(`/api/research/sfm-compare?raw=${rid}&enhanced=${enh}`).then(setRes).catch((e) => setErr(e.message)) }
  return (
    <Card title="COLMAP: raw vs enhanced images" sub="Secondary study: upload the enhanced ZIP as its own reconstruction with the same settings, then compare registration, sparse points, reprojection error and track length.">
      <label className="text-sm text-slate-300">Enhanced reconstruction <select className="input ml-2" value={enh} onChange={(e) => setEnh(e.target.value)}><option value="">choose…</option>{recons.filter((r) => r.id !== rid).map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}</select></label>
      <button className="btn-ghost ml-3" disabled={!enh || !rid} onClick={run}>Compare</button><Err e={err} />
      {res && <><Checks list={res.checks} />
        <table className="mt-3 w-full text-left text-xs"><thead><tr className="text-slate-500"><th className="py-1">Metric</th><th>Raw</th><th>Enhanced</th><th>Δ</th></tr></thead>
          <tbody className="divide-y divide-white/5">{res.rows.map((r) => <tr key={r.key} className="text-slate-300"><td className="py-1">{r.label}</td><td>{f(r.raw)}</td><td>{f(r.enhanced)}</td><td>{f(r.delta)}</td></tr>)}</tbody></table>
        {!res.comparable && <p className="mt-2 text-xs text-amber-300">Not comparable: see failed checks.</p>}
        {res.notes.map((n) => <p key={n} className="mt-2 text-[11px] text-slate-500">{n}</p>)}</>}
    </Card>
  )
}

function ZipCard({ rid }) {
  const [res, setRes] = useState(null), [err, setErr] = useState(''), [busy, setBusy] = useState(false)
  const go = (e) => { e.preventDefault(); setErr(''); setRes(null); setBusy(true); api(`/api/research/reconstructions/${rid}/validate-enhanced`, { method: 'POST', form: new FormData(e.target) }).then(setRes).catch((x) => setErr(x.message)).finally(() => setBusy(false)) }
  return (
    <Card title="Validate an enhanced-image ZIP" sub="e.g. enhanced_aligned.zip from Kaggle: checks file names, resolution, readability and that pixels actually changed.">
      <form onSubmit={go} className="flex flex-wrap items-end gap-3"><Files label="Enhanced ZIP" name="enhanced_zip" multiple={false} accept=".zip" /><button className="btn-ghost" disabled={!rid || busy}>{busy ? 'Checking…' : 'Validate'}</button></form><Err e={err} />
      {res && <p className="mt-3 text-sm text-slate-300"><Badge ok={res.valid}>{res.valid ? 'valid' : 'problems found'}</Badge> {res.n_ok}/{res.n_original} images OK ({res.n_enhanced} in ZIP){res.unexpected_files.length > 0 && <span className="text-rose-300"> · unexpected: {res.unexpected_files.join(', ')}</span>}<br /><span className="text-xs text-slate-500">{res.next_step}</span></p>}
    </Card>
  )
}

function ConsistencyCard({ rid }) {
  const [res, setRes] = useState(null), [err, setErr] = useState(''), [busy, setBusy] = useState(false)
  const go = (e) => { e.preventDefault(); setErr(''); setRes(null); setBusy(true); const fd = new FormData(e.target); if (!fd.get('enhanced_zip')?.size) fd.delete('enhanced_zip')
    api(`/api/research/reconstructions/${rid}/consistency`, { method: 'POST', form: fd }).then(setRes).catch((x) => setErr(x.message)).finally(() => setBusy(false)) }
  const row = (k, l) => <tr key={k} className="text-slate-300"><td className="py-1">{l}</td><td>{f(res.raw[k], 2)}</td><td>{res.enhanced ? f(res.enhanced[k], 2) : 'n/a'}</td></tr>
  return (
    <Card title="Multi-view colour consistency (RQ2 proxy)" sub="Colour of the same COLMAP 3D point across views, raw vs enhanced. Lower = more consistent. Uses the shared raw-image camera poses; optional enhanced ZIP.">
      <form onSubmit={go} className="flex flex-wrap items-end gap-3"><Files label="Enhanced ZIP (optional)" name="enhanced_zip" multiple={false} accept=".zip" /><button className="btn-ghost" disabled={busy}>{busy ? 'Sampling…' : 'Measure'}</button></form><Err e={err} />
      {res && <><p className="mt-3 text-xs text-slate-400">{res.n_points.toLocaleString()} points · {res.n_observations.toLocaleString()} observations · {res.patch} patches{!res.enhanced && ' · raw images only (baseline, nothing to compare yet)'}</p>
        <table className="mt-2 w-full text-left text-xs"><thead><tr className="text-slate-500"><th className="py-1">Dispersion (CIELab)</th><th>Raw</th><th>Enhanced</th></tr></thead><tbody>{row('mean_dE', 'Mean ΔE')}{row('median_dE', 'Median ΔE')}{row('mean_ab', 'Mean chroma a*b* only')}{res.global_affine_control && <tr className="text-slate-400"><td className="py-1">Control: ONE global colour map applied to all raw views (mean ΔE / chroma)</td><td colSpan="2">{f(res.global_affine_control.raw.mean_dE, 2)} / {f(res.global_affine_control.raw.mean_ab, 2)}</td></tr>}</tbody></table>
        {res.paired && <p className="mt-2 text-xs text-slate-300">Paired mean ΔE difference (enhanced − raw): {f(res.paired.dE.mean_diff_enh_minus_raw, 2)} (95% bootstrap {f(res.paired.dE.ci95_bootstrap[0], 2)} to {f(res.paired.dE.ci95_bootstrap[1], 2)}); enhanced lower for {(res.paired.dE.frac_points_enhanced_lower * 100).toFixed(0)}% of points.</p>}
        <ul className="mt-3 list-disc space-y-1 pl-5 text-[11px] text-slate-500">{res.limitations.map((l) => <li key={l}>{l}</li>)}</ul></>}
    </Card>
  )
}

function EvalCard() {
  const [res, setRes] = useState(null), [err, setErr] = useState(''), [busy, setBusy] = useState(false)
  const go = (e) => { e.preventDefault(); setErr(''); setRes(null); setBusy(true); const fd = new FormData(e.target); if (!fd.get('manifest')) fd.delete('manifest')
    api('/api/research/enhancement-eval', { method: 'POST', form: fd }).then(setRes).catch((x) => setErr(x.message)).finally(() => setBusy(false)) }
  return (
    <Card title="Enhancement quality (UIQM, UCIQE, PSNR, SSIM)" sub="UIQM/UCIQE are no-reference proxies. PSNR/SSIM need paired reference images AND a dataset provenance manifest; otherwise they are not computed.">
      <form onSubmit={go} className="grid gap-3 sm:grid-cols-3"><Files label="Raw images" name="raw" accept="image/*" /><Files label="Enhanced images (same names)" name="enhanced" accept="image/*" /><Files label="Reference images (optional)" name="reference" accept="image/*" />
        <label className="block text-sm text-slate-300 sm:col-span-3">Dataset manifest JSON (required with references): name, licence, source_url, reference_kind, split
          <textarea name="manifest" rows="3" className="input mt-1 w-full font-mono text-xs" placeholder='{"name":"...","licence":"...","source_url":"...","reference_kind":"pseudo-ground-truth","split":"test"}' /></label>
        <button className="btn-ghost w-fit" disabled={busy}>{busy ? 'Computing…' : 'Evaluate'}</button></form><Err e={err} />
      {res && <><table className="mt-4 w-full text-left text-xs"><thead><tr className="text-slate-500"><th className="py-1">Mean over {res.n_images} images</th>{Object.keys(res.summary.raw).map((k) => <th key={k}>{k.toUpperCase()}</th>)}</tr></thead>
        <tbody>{['raw', 'enhanced'].map((t) => <tr key={t} className="text-slate-300"><td className="py-1">{t}</td>{Object.keys(res.summary.raw).map((k) => <td key={k}>{f(res.summary[t][k])}</td>)}</tr>)}</tbody></table>
        {res.notes.map((n) => <p key={n} className="mt-2 text-[11px] text-slate-500">{n}</p>)}</>}
    </Card>
  )
}

export default function Research() {
  const { user } = useAuth()
  const [recons, setRecons] = useState([]), [rid, setRid] = useState('')
  useEffect(() => { if (user) api('/api/projects').then((ps) => { const l = ps.filter((p) => p.kind === 'reconstruct' && p.reconstructions?.[0]?.status === 'succeeded').map((p) => ({ id: p.reconstructions[0].id, name: p.name })); setRecons(l); setRid((c) => c || l[0]?.id || '') }).catch(() => {}) }, [user])
  if (!user) return <Page><PageHeader eyebrow="Evaluation" title="Research reports" /><p className="glass p-6 text-slate-300"><Link className="text-cyan-300 underline" to="/login">Sign in</Link> to evaluate and export results.</p></Page>
  return (
    <Page>
      <PageHeader eyebrow="Evaluation" title="Research reports">Enhancement metrics, raw-vs-enhanced COLMAP and experiment tables with CSV/JSON export. Smoke tests, full runs, relative depth and unverified features are labelled separately. <Link className="text-cyan-300 underline" to="/demo">Open the reconstructed sample scene (IUI3-RedSea: stored enhancement, depth, E1–E4 results and 3D viewer).</Link></PageHeader>
      <div className="space-y-6">
        <label className="text-sm text-slate-300">Reconstruction <select className="input ml-2" value={rid} onChange={(e) => setRid(e.target.value)}>{recons.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}</select></label>
        {rid ? <><ReportCard rid={rid} /><SfmCard recons={recons} rid={rid} /><ZipCard rid={rid} /><ConsistencyCard rid={rid} /></> : <p className="glass p-6 text-sm text-slate-400">No finished reconstruction yet.</p>}
        <EvalCard />
      </div>
    </Page>
  )
}
