import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../lib/api'
import { useAuth, useSystemStatus } from '../lib/hooks'
import { Page, PageHeader, Stat } from '../components/ui'
import { pickRuns } from '../lib/compare'

const CONFIGS = [['E1', 'Original', 'Nerfacto'], ['E2', 'Original', 'Splatfacto'], ['E3', 'Diffusion-enhanced', 'Nerfacto'], ['E4', 'Diffusion-enhanced', 'Splatfacto']]

export default function Dashboard() {
  const { user } = useAuth()
  const { status } = useSystemStatus(10000)
  const [stats, setStats] = useState(null)
  const [demo, setDemo] = useState(null)
  useEffect(() => { if (user) api('/api/stats').then(setStats).catch(() => {}) }, [user])
  const [exps, setExps] = useState(null)
  useEffect(() => {
    if (!user) return
    api('/api/projects').then(async (ps) => {
      const rs = ps.filter((p) => p.kind === 'reconstruct' && p.reconstructions?.[0]?.status === 'succeeded')
      setExps(await Promise.all(rs.map(async (p) => ({ name: p.name, rid: p.reconstructions[0].id, picked: pickRuns((await api(`/api/reconstructions/${p.reconstructions[0].id}/results`).catch(() => ({ runs: [] }))).runs) }))))
    }).catch(() => setExps([]))
  }, [user])
  useEffect(() => { fetch('/demo/run.json').then((r) => r.json()).then(setDemo).catch(() => {}) }, [])

  return (
    <Page>
      <PageHeader eyebrow="Research analytics" title="Research Dashboard">
        Only measured quantities are shown. Reconstruction metrics appear only for experiments that were actually run or imported from stored artifacts.
      </PageHeader>

      <h2 className="mb-3 text-lg font-semibold text-white">System</h2>
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="GPU worker" value={status ? (status.ready ? 'Ready' : 'Unavailable') : '…'} hint={status?.gpu || status?.message} />
        <Stat label="Queue" value={status?.queue_length} hint="queued + running jobs" />
        <Stat label="Storage" value={status ? (status.storage.ok ? 'OK' : 'Error') : '…'} hint={status?.storage.backend} />
        <Stat label="Executor" value={status?.executor} hint={status?.model_loaded != null ? (status.model_loaded ? 'model loaded' : 'model loads on first job') : undefined} />
      </div>

      <h2 className="mb-3 mt-10 text-lg font-semibold text-white">Your enhancement runs</h2>
      {!user ? <p className="text-slate-400"><Link className="text-cyan-300 underline" to="/login" state={{ from: '/dashboard' }}>Sign in</Link> to see aggregates over your stored jobs.</p> : (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <Stat label="Jobs" value={stats?.total_jobs} hint={stats && `${stats.succeeded} succeeded · ${stats.failed} failed`} />
          <Stat label="Mean inference" value={stats?.mean_inference_s != null ? `${stats.mean_inference_s}s` : 'no data'} hint="per 256² image, measured" />
          <Stat label="GPU time used" value={stats ? `${stats.gpu_seconds_total}s` : '—'} hint="sum of recorded inference time" />
          <Stat label="Devices" value={stats?.devices?.length ? stats.devices.join(', ') : 'none yet'} />
        </div>
      )}

      <h2 className="mb-3 mt-10 text-lg font-semibold text-white">Reference DiffWater inference run <span className="ml-2 rounded-full border border-amber-300/40 px-2 py-0.5 align-middle text-xs font-normal text-amber-200">stored artifact</span></h2>
      <div className="glass overflow-x-auto p-5">
        {demo ? (
          <table className="w-full text-left text-sm">
            <tbody className="divide-y divide-white/5">
              {[['Device', 'NVIDIA T4 (Colab)'], ['torch', demo.torch], ['Diffusion steps', demo.steps], ['Seed', demo.seed], ['Model load', `${demo.model_load_s}s`], ['Inference', `${demo.inference_s}s (${demo.s_per_step}s/step)`], ['Peak host RAM', `${demo.peak_rss_mb} MB`], ['Checkpoint', demo.ckpt]].map(([k, v]) => (
                <tr key={k}><th className="w-48 py-2 pr-4 font-medium text-slate-400">{k}</th><td className="py-2 text-slate-100">{v}</td></tr>
              ))}
            </tbody>
          </table>
        ) : <div className="skeleton h-32 rounded-xl" />}
        <p className="mt-3 text-xs text-slate-500">CPU comparison (Intel i5-1135G7): ≈3.8–4.4 s/step, i.e. ≈2.1–2.4 h per image, which is why a GPU worker is required.</p>
      </div>

      <h2 className="mb-3 mt-10 text-lg font-semibold text-white">Reconstruction experiments</h2>
      {!user ? <p className="text-slate-400"><Link className="text-cyan-300 underline" to="/login" state={{ from: '/dashboard' }}>Sign in</Link> to see your experiment results.</p>
        : exps && !exps.length ? <p className="text-slate-400">No finished reconstruction yet.</p>
        : (exps || []).map((e) => (
          <div key={e.rid} className="glass mb-4 overflow-x-auto p-5">
            <p className="mb-2 text-sm text-slate-300">{e.name} · <Link className="text-cyan-300 underline" to={`/reconstruction/${e.rid}/results`}>results</Link> · <Link className="text-cyan-300 underline" to={`/compare?r=${e.rid}`}>raw vs enhanced</Link> · <Link className="text-cyan-300 underline" to="/research">reports</Link></p>
            <table className="w-full text-left text-sm">
              <thead className="text-xs uppercase tracking-wider text-slate-400"><tr><th className="py-2">ID</th><th>Input</th><th>Method</th><th>PSNR</th><th>SSIM</th><th>LPIPS</th><th>Status</th></tr></thead>
              <tbody className="divide-y divide-white/5">
                {CONFIGS.map(([id, inp, m]) => { const r = e.picked[id], g = r?.metrics?.original_gt, v = (k, d) => (g?.[k] == null ? <span className="text-slate-600">—</span> : g[k].toFixed(d))
                  return <tr key={id}><td className="py-2.5 font-mono text-cyan-200">{id}</td><td>{inp}</td><td>{m}</td><td>{v('psnr', 2)}</td><td>{v('ssim', 3)}</td><td>{v('lpips', 3)}</td>
                    <td className="text-slate-400">{r ? `${r.preset === 'smoke' ? 'smoke test' : 'full run'} · ${r.imported ? 'imported' : 'live GPU'}` : 'not run / not imported'}</td></tr> })}
              </tbody>
            </table>
            <p className="mt-2 text-xs text-slate-500">Metrics vs the original held-out photos. Smoke tests validate the pipeline and are not research results.</p>
          </div>
        ))}
    </Page>
  )
}
