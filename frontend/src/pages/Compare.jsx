import { useEffect, useMemo, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { Page, PageHeader } from '../components/ui'
import BarPair from '../components/BarPair'
import { api } from '../lib/api'
import { useAuth } from '../lib/hooks'
import { METRICS, PAIRS, comparePair, pickRuns } from '../lib/compare'

const f = (v, d) => (v == null ? 'n/a' : v.toFixed(d))
const Src = ({ r }) => <span className={`ml-1 rounded-full border px-1.5 text-[11px] ${r.imported ? 'border-amber-300/40 text-amber-200' : 'border-cyan-300/40 text-cyan-200'}`}>{r.imported ? 'Imported' : 'Live GPU'}</span>

function PairCard({ c }) {
  return (
    <section className="glass p-6" aria-label={c.method}>
      <h2 className="text-lg font-semibold text-white">{c.method}</h2>
      <p className="text-sm text-slate-400">Raw images ({c.raw?.experiment || c.rawId}) vs enhanced images ({c.enh?.experiment || c.enhancedId})</p>
      {c.status !== 'ok' ? (
        <p className={`mt-4 rounded-xl border p-4 text-sm ${c.status === 'pending' ? 'border-white/10 text-slate-400' : 'border-amber-300/30 text-amber-200'}`}>
          {c.status === 'pending' ? 'Pending — ' : 'Not comparable — '}{c.reason}. No numbers are shown.</p>
      ) : (
        <>
          {c.smoke && <p className="mt-3 text-xs text-amber-300">Smoke runs (2,000 iterations, half resolution): a pipeline check, not a research result.</p>}
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead><tr className="text-xs uppercase text-slate-500"><th className="py-2 pr-3">Metric (vs original photos)</th><th className="pr-3">Raw <Src r={c.raw} /></th><th className="pr-3">Enhanced <Src r={c.enh} /></th><th className="pr-3">Δ (enh − raw)</th><th>Better</th></tr></thead>
              <tbody className="divide-y divide-white/5">
                {c.rows.map((r) => (
                  <tr key={r.ref + r.metric.key}><td className="py-2 pr-3 text-slate-300">{r.label || r.metric.label} {r.metric.better === 'higher' ? '↑' : '↓'}</td>
                    <td className="pr-3 text-white">{f(r.raw, r.metric.d)}</td><td className="pr-3 text-white">{f(r.enhanced, r.metric.d)}</td>
                    <td className="pr-3 text-slate-300">{r.delta == null ? 'n/a' : (r.delta > 0 ? '+' : '') + r.delta.toFixed(r.metric.d)}</td>
                    <td className="text-slate-300">{r.winner ? r.winner : r.delta === 0 ? 'tie' : 'n/a'}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
          {c.views.length > 0 && (
            <details className="mt-4"><summary className="cursor-pointer text-sm text-cyan-300">Per held-out view ({c.views.length})</summary>
              <div className="mt-2 overflow-x-auto"><table className="w-full text-left text-xs">
                <thead><tr className="text-slate-500"><th className="py-1 pr-3">View</th>{METRICS.map((m) => <th key={m.key} className="pr-3">{m.label} raw → enh</th>)}</tr></thead>
                <tbody className="divide-y divide-white/5">{c.views.map((v) => (
                  <tr key={v.name}><td className="py-1 pr-3 text-slate-300">{v.name}</td>{METRICS.map((m) => <td key={m.key} className="pr-3 text-white">{f(v.raw?.[m.key], m.d)} → {f(v.enhanced?.[m.key], m.d)}</td>)}</tr>))}</tbody></table></div></details>
          )}
        </>
      )}
    </section>
  )
}

export default function Compare() {
  const { user } = useAuth()
  const [sp, setSp] = useSearchParams()
  const [recons, setRecons] = useState(null), [data, setData] = useState(null), [err, setErr] = useState('')
  const rid = sp.get('r')
  useEffect(() => {
    if (!user) return
    api('/api/projects').then((ps) => {
      const l = ps.filter((p) => p.kind === 'reconstruct' && p.reconstructions?.[0]?.status === 'succeeded').map((p) => ({ id: p.reconstructions[0].id, name: p.name }))
      setRecons(l); if (!rid && l[0]) setSp({ r: l[0].id }, { replace: true })
    }).catch((e) => setErr(e.message))
  }, [user]) // eslint-disable-line
  useEffect(() => { setData(null); if (user && rid) api(`/api/reconstructions/${rid}/results`).then(setData).catch((e) => setErr(e.message)) }, [user, rid])
  const cmp = useMemo(() => { if (!data) return null; const p = pickRuns(data.runs); return PAIRS.map((x) => comparePair(x, p)) }, [data])
  const done = cmp?.filter((c) => c.status === 'ok') || []
  return (
    <Page>
      <PageHeader eyebrow="Experiments" title="Raw vs Enhanced Comparison">Does DiffWater enhancement help 3D reconstruction? Same COLMAP poses, split, seed and iterations in every run; scored on held-out photos the models never trained on. Only stored run metrics are shown.</PageHeader>
      {!user ? <div className="glass p-8 text-center"><p className="text-slate-300">Sign in to compare experiments.</p><Link to="/login" state={{ from: '/compare' }} className="btn-primary mt-4">Sign in</Link></div>
        : err ? <p role="alert" className="text-rose-300">{err}</p>
        : !recons ? <div className="skeleton h-40 rounded-2xl" />
        : !recons.length ? <p className="glass p-6 text-slate-300">No finished reconstruction yet. Run one on the <Link className="text-cyan-300 underline" to="/reconstruction">3D Reconstruction</Link> page, then train or import experiment results.</p>
        : (
          <div className="space-y-6">
            <label className="text-sm text-slate-300">Reconstruction{' '}
              <select className="ml-2 rounded-lg bg-slate-900 p-2" value={rid || ''} onChange={(e) => setSp({ r: e.target.value })}>{recons.map((r) => <option key={r.id} value={r.id}>{r.name || r.id}</option>)}</select>
              {rid && <Link className="ml-4 text-cyan-300 underline" to={`/reconstruction/${rid}/results`}>Results &amp; 3D viewer</Link>}</label>
            {!cmp ? <div className="skeleton h-48 rounded-2xl" /> : (
              <>
                {cmp.map((c) => <PairCard key={c.method} c={c} />)}
                {done.length > 0 && (
                  <section className="glass p-6"><h2 className="text-lg font-semibold text-white">Charts</h2>
                    <div className="mt-4 grid gap-6 sm:grid-cols-2 lg:grid-cols-3">
                      {METRICS.map((m) => <BarPair key={m.key} metric={m} groups={done.map((c) => ({ label: c.raw.experiment + '/' + c.enh.experiment, raw: c.rows.find((r) => r.metric.key === m.key).raw, enhanced: c.rows.find((r) => r.metric.key === m.key).enhanced }))} />)}
                    </div>
                    <p className="mt-3 text-xs text-slate-500"><span className="text-slate-300">■ grey = raw</span> · <span className="text-cyan-300">■ cyan = enhanced</span>. Bars start at zero.</p></section>
                )}
                <p className="text-xs text-slate-500">Metrics are against the <b>original</b> held-out photos, the same reference for raw and enhanced runs. <b>Caution:</b> the enhanced training images differ from the originals by a large global colour/brightness shift (about 12.7 dB PSNR on the 4 held-out views), so a model that reproduces its enhanced training images faithfully is penalised by this plain metric: it mixes 3D quality with that colour shift. Rows marked <i>colour-corrected</i> (when stored) fit a per-image colour map first and remove global colour only; they are exploratory. With only a few held-out views, differences are descriptive and not statistically tested.</p>
              </>
            )}
          </div>
        )}
    </Page>
  )
}
