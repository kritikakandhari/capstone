import { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { Page, PageHeader } from '../components/ui'
import PlyViewer from '../components/PlyViewer'
import SplatViewer from '../components/SplatViewer'
import { api } from '../lib/api'
import { useAuth } from '../lib/hooks'

export default function Viewer() {
  const { user } = useAuth()
  const [sp, setSp] = useSearchParams()
  const [mode, setMode] = useState('splat'), [fail, setFail] = useState('')
  const [recons, setRecons] = useState(null), [data, setData] = useState(null), [err, setErr] = useState(''), [pick, setPick] = useState('')
  const rid = sp.get('rid') || recons?.[0]?.id || ''
  useEffect(() => { if (user) api('/api/projects').then((ps) => setRecons(ps.filter((p) => p.kind === 'reconstruct' && p.reconstructions?.[0]?.status === 'succeeded').map((p) => ({ id: p.reconstructions[0].id, name: p.name })))).catch((e) => setErr(e.message)) }, [user])
  useEffect(() => { setData(null); setPick(''); if (user && rid) api(`/api/reconstructions/${rid}/results`).then(setData).catch((e) => setErr(e.message)) }, [user, rid])
  const items = data ? [...(data.sparse_cloud ? [{ key: 'sparse', label: 'COLMAP sparse point cloud (camera-pose step)', path: `/api/reconstructions/${rid}/artifact/points3D.ply`, kind: 'sparse' }] : []),
    ...data.runs.filter((r) => r.viewer).map((r) => ({ key: r.id, label: `${r.experiment} · ${r.label} · ${r.preset}${r.imported ? ' · imported' : ''}`, path: `/api/training/${r.id}/artifact/${encodeURIComponent(r.viewer.artifact)}`, kind: r.viewer.kind }))] : []
  const cur = items.find((i) => i.key === pick) || items[0]
  useEffect(() => { setFail('') }, [cur?.key])
  const lowMem = typeof navigator !== 'undefined' && navigator.deviceMemory && navigator.deviceMemory < 4
  const useSplat = cur?.kind === 'gaussian_splat' && mode === 'splat' && !fail && !lowMem
  return (
    <Page>
      <PageHeader eyebrow="Interactive" title="3D Viewer">Rotate, zoom and pan real reconstruction outputs: the COLMAP sparse cloud and any exported point cloud / Gaussian-splat file of a trained or imported run. Nothing is shown unless the file exists.</PageHeader>
      {!user ? <p className="glass p-6 text-slate-300"><Link className="text-cyan-300 underline" to="/login" state={{ from: '/viewer' }}>Sign in</Link> to view your reconstructions.</p>
        : err ? <p role="alert" className="glass p-6 text-rose-300">{err}</p>
        : recons && !recons.length ? <p className="glass p-6 text-slate-300">No finished reconstruction yet. Create one on the <Link className="text-cyan-300 underline" to="/reconstruction">3D Reconstruction</Link> page.</p>
        : (
          <div className="space-y-4">
            <div className="flex flex-wrap gap-4 text-sm text-slate-300">
              <label className="block w-full sm:w-auto">Reconstruction <select className="input mt-1 !w-full sm:ml-2 sm:mt-0 sm:!w-auto sm:max-w-xs" value={rid} onChange={(e) => setSp({ rid: e.target.value })}>{(recons || []).map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}</select></label>
              {items.length > 0 && <label className="block w-full sm:w-auto">Model <select className="input mt-1 !w-full sm:ml-2 sm:mt-0 sm:!w-auto sm:max-w-md" value={cur?.key} onChange={(e) => setPick(e.target.value)}>{items.map((i) => <option key={i.key} value={i.key}>{i.label}</option>)}</select></label>}
              {rid && <Link className="self-center text-cyan-300 underline" to={`/reconstruction/${rid}/results`}>Results &amp; metrics</Link>}
            </div>
            {cur?.kind === 'gaussian_splat' && <div className="flex flex-wrap items-center gap-3 text-sm text-slate-300"><span>Rendering:</span>
              <button className={`btn-ghost !px-3 !py-1 ${mode === 'splat' && !fail ? '!border-cyan-300/60' : ''}`} onClick={() => { setMode('splat'); setFail('') }}>Gaussian splats</button>
              <button className={`btn-ghost !px-3 !py-1 ${mode === 'points' || fail ? '!border-cyan-300/60' : ''}`} onClick={() => setMode('points')}>Centre points (low memory)</button>
              {fail && <span className="text-amber-300">Splat renderer failed ({fail}); showing the centre-point preview.</span>}{lowMem && <span className="text-amber-300">Low device memory: centre points by default.</span>}</div>}
            {!data ? <p className="text-slate-400">Loading…</p> : cur ? (useSplat ? <SplatViewer key={cur.key + 's'} path={cur.path} onFail={setFail} /> : <PlyViewer key={cur.key} path={cur.path} kind={cur.kind} />)
              : <p className="glass p-6 text-slate-300">No 3D file stored for this reconstruction yet. Trained models (E1–E4) appear here after you train on a GPU worker or import real results.</p>}
          </div>)}
    </Page>
  )
}
