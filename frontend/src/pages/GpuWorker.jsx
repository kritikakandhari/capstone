import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Page, PageHeader } from '../components/ui'
import { api } from '../lib/api'
import { useAuth } from '../lib/hooks'

const Row = ({ k, v, ok }) => (
  <div className="flex justify-between gap-4 border-b border-white/5 py-1.5 text-sm"><span className="text-slate-400">{k}</span><span className={ok === false ? 'text-amber-300' : ok ? 'text-emerald-300' : 'text-white'}>{v}</span></div>
)
const yn = (b) => (b == null ? 'unknown' : b ? 'yes' : 'no')

export default function GpuWorker() {
  const { user } = useAuth()
  const [st, setSt] = useState(null), [url, setUrl] = useState(''), [token, setToken] = useState(''), [msg, setMsg] = useState(''), [busy, setBusy] = useState(false)
  const km = st?.executor === 'kaggle' || !!st?.kaggle
  const refresh = useCallback(() => api('/api/gpu/status').then(setSt).catch((e) => setMsg(e.message)), [])
  useEffect(() => { if (!user) return; refresh(); const t = setInterval(refresh, 15000); return () => clearInterval(t) }, [user, refresh])
  const act = async (path, method, body, ok) => {
    setBusy(true); setMsg('')
    try {
      const r = await api(path, { method, json: body })
      if (path.endsWith('/test')) setMsg(r.message); else { setSt(r); setToken(''); setMsg(ok) }
    } catch (e) {
      if (e.status === 409 && window.confirm(`${e.message}

Force it? Running jobs will be marked failed.`)) {
        try { const r = await api(path + (method === 'DELETE' ? '?force=true' : ''), { method, json: body && { ...body, force: true } }); setSt(r); setToken(''); setMsg(ok) } catch (e2) { setMsg(e2.message) }
      } else setMsg(e.message)
    } finally { setBusy(false) }
  }
  return (
    <Page>
      <PageHeader eyebrow="Compute" title="GPU worker">Enhancement (DiffWater) and NeRF / Gaussian-Splatting training need a CUDA worker. Depth estimation and COLMAP run on this machine's CPU with no worker. The worker URL and token are kept on the server and are never shown again after you save them.</PageHeader>
      {!user ? <div className="glass p-8 text-center"><Link to="/login" state={{ from: '/gpu' }} className="btn-primary">Sign in</Link></div> : (
        <div className="grid gap-6 lg:grid-cols-2">
          {st?.kaggle && (
            <div className="glass p-6 lg:col-span-2" data-testid="kaggle-status">
              <p className="label-sm mb-3">Automatic GPU via Kaggle (free tier, official API)</p>
              <Row k="1. Kaggle credentials on the server" v={st.kaggle.credentials.ok ? 'found' : 'not found'} ok={st.kaggle.credentials.ok} />
              <Row k="2. Authentication accepted by Kaggle" v={st.kaggle.auth.ok ? `yes${st.kaggle.auth.user ? ` (${st.kaggle.auth.user})` : ''}` : 'no'} ok={st.kaggle.auth.ok} />
              <Row k="3. Worker assets dataset ready, complete and current" v={st.kaggle.assets.ok ? 'yes' : 'no'} ok={st.kaggle.assets.ok} />
              <Row k="4. Job submission available (1 + 2 + 3)" v={st.kaggle.submit_ready ? 'yes' : 'no'} ok={st.kaggle.submit_ready} />
              <Row k="5. GPU execution verified by a real completed job" v={st.kaggle.gpu_verified ? (st.kaggle.verified_job?.at ? `yes (${new Date(st.kaggle.verified_job.at * 1000).toLocaleString()})` : 'yes') : 'not yet'} ok={st.kaggle.gpu_verified ? true : st.kaggle.submit_ready ? false : undefined} />
              <Row k="Accelerator requested" v={st.kaggle.accelerator} />
              {st.kaggle.next && <p className="mt-3 text-sm text-amber-200" role="status">Next: {st.kaggle.next}</p>}
              <p className="mt-2 text-xs text-slate-500">An existing assets dataset alone does not mean the GPU works: only step 5 proves a job ran on a Kaggle GPU. Kaggle queues jobs, enforces a weekly free GPU quota, and offers no step counter; the offline ZIP workflow stays available.</p>
              {st.is_admin && <button className="btn-ghost mt-3" onClick={() => api('/api/gpu/status?refresh=true').then(setSt).catch((e) => setMsg(e.message))}>Re-check with Kaggle now</button>}
            </div>
          )}
          {km && (
            <div className="glass p-6 lg:col-span-2" data-testid="kaggle-mode-note">
              <p className="text-sm text-slate-300">This server is running in <b>Kaggle mode</b>: enhancement jobs go to Kaggle automatically. The remote-tunnel worker interface is disabled in this mode{st?.remote_config_ignored ? ' (a leftover WORKER_URL in the environment is ignored)' : ''}. SfM and depth run on this machine; NeRF / 3DGS training uses the batch workflow (docs/GPU_WORKER.md).</p>
            </div>
          )}
          {!km && (<>
          <div className="glass p-6">
            <p className="label-sm mb-3">Connection status</p>
            {!st ? <p className="text-slate-400">Checking…</p> : <>
              <Row k="Worker" v={st.configured ? (st.host ? `${st.host} (${st.source})` : 'connected') : 'not connected'} ok={st.configured} />
              <Row k="Reachable" v={yn(st.reachable)} ok={st.configured ? !!st.reachable : undefined} />
              <Row k="Token accepted" v={yn(st.authenticated)} ok={st.configured ? !!st.authenticated : undefined} />
              <Row k="GPU" v={st.gpu || 'none reported'} ok={st.configured ? !!st.gpu : undefined} />
              <Row k="VRAM" v={st.vram_total_mb ? `${st.vram_total_mb} MB` : 'n/a'} />
              <Row k="DiffWater checkpoint on worker" v={yn(st.checkpoint_present)} />
              <Row k="Model loaded" v={yn(st.model_loaded)} />
              <Row k="Enhancement available" v={yn(st.capabilities?.enhance)} ok={st.configured ? !!st.capabilities?.enhance : undefined} />
              <Row k="NeRF / 3DGS training available" v={yn(st.capabilities?.train)} ok={st.configured ? !!st.capabilities?.train : undefined} />
              <Row k="Worker busy" v={yn(st.busy)} />
              <Row k="SfM runs on" v={st.mode_sfm === 'remote' ? 'GPU worker' : 'this machine (CPU COLMAP)'} />
              <Row k="Depth runs on" v="this machine" />
              <p className="mt-3 text-sm text-slate-300" role="status">{st.message}</p>
              {st.train_message && st.configured && !st.capabilities?.train && <p className="text-xs text-amber-300">Training: {st.train_message}</p>}
            </>}
            <div className="mt-4 flex gap-3">
              <button className="btn-ghost" onClick={refresh}>Re-test connection</button>
              {st?.configured && st?.can_configure && st?.needs_warmup && <button className="btn-primary" disabled={busy} onClick={() => act('/api/gpu/warmup', 'POST', undefined, 'Model loaded on the worker.')}>Download / load model</button>}
              {st?.configured && st?.can_configure && <button className="btn-ghost" onClick={() => act('/api/gpu/connect', 'DELETE', undefined, 'Disconnected.')}>Disconnect</button>}
            </div>
          </div>
          <div className="glass space-y-3 p-6">
            <p className="label-sm">Connect a worker</p>
            {st && !st.can_configure ? <p className="text-amber-300">Only the site administrator can connect or change the GPU worker{st.is_admin ? ' (and runtime configuration is disabled on this deployment: the host sets WORKER_URL / WORKER_TOKEN)' : ''}.</p> : <>
              <label className="block text-sm text-slate-300">Worker URL<input aria-label="Worker URL" className="mt-1 w-full rounded bg-slate-900 p-2" placeholder="https://xxxx.trycloudflare.com" value={url} onChange={(e) => setUrl(e.target.value)} /></label>
              <label className="block text-sm text-slate-300">Token<input aria-label="Worker token" type="password" autoComplete="off" className="mt-1 w-full rounded bg-slate-900 p-2" value={token} onChange={(e) => setToken(e.target.value)} /></label>
              <div className="flex gap-3">
                <button className="btn-ghost" disabled={busy || !url || !token} onClick={() => act('/api/gpu/test', 'POST', { url, token })}>Test only</button>
                <button className="btn-primary" disabled={busy || !url || !token} onClick={() => act('/api/gpu/connect', 'POST', { url, token }, 'Connected and saved.')}>Test &amp; connect</button>
              </div>
              {msg && <p role="status" className="text-sm text-cyan-200">{msg}</p>}
            </>}
            <p className="text-xs text-slate-500">If a temporary tunnel ends (Kaggle/Colab session over), jobs show "worker lost"; start the worker notebook again and paste the new URL here: no restart of the website is needed. Setup cells: docs/GPU_WORKER.md.</p>
          </div>
          </>)}
        </div>
      )}
    </Page>
  )
}
