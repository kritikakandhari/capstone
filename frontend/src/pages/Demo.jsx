import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, fetchBlobUrl } from '../lib/api'
import { Page, PageHeader, Stat } from '../components/ui'
import CompareSlider from '../components/CompareSlider'
import SplatViewer from '../components/SplatViewer'
import PlyViewer from '../components/PlyViewer'

const F = (kind, name = '') => `/api/demo/file/${kind}${name ? '/' + name : ''}`
const f2 = (v, d = 2) => (typeof v === 'number' ? v.toFixed(d) : 'not available')

/** Authenticated-or-public image: the demo files are public, but we reuse fetchBlobUrl so CompareSlider can take blob URLs like elsewhere. */
function useBlob(path) {
  const [u, setU] = useState(null)
  useEffect(() => { let dead = false; setU(null); fetchBlobUrl(path).then((x) => !dead && setU(x)).catch(() => {}); return () => { dead = true } }, [path])
  return u
}

function Slider({ stem, a, b, la, lb }) {
  const x = useBlob(F(a, stem)), y = useBlob(F(b, stem))
  return x && y ? <CompareSlider before={x} after={y} beforeLabel={la} afterLabel={lb} aspect={3 / 2} /> : <p className="text-slate-400">Loading…</p>
}

const Img = ({ path, alt }) => { const u = useBlob(path); return u ? <img src={u} alt={alt} className="w-full rounded-xl border border-white/10" /> : <div className="h-40 animate-pulse rounded-xl bg-white/5" /> }

const TABS = [['enh', 'Enhancement'], ['depth', 'Depth'], ['3d', '3D reconstruction'], ['cmp', 'Comparison'], ['rep', 'Report']]

export default function Demo() {
  const [d, setD] = useState(null), [err, setErr] = useState(''), [stem, setStem] = useState(''), [tab, setTab] = useState('enh'), [rep, setRep] = useState(null)
  useEffect(() => { api('/api/demo').then((x) => { setD(x); if (x.available) setStem((x.items.find((i) => i.held_out_in_3d) || x.items[0]).stem) }).catch((e) => setErr(e.message)) }, [])
  useEffect(() => { if (!rep && (tab === 'rep' || (d && d.available && !d.assets_present))) api('/api/demo/report').then(setRep).catch((e) => setErr(e.message)) }, [tab, rep, d])
  if (err) return <Page><PageHeader eyebrow="Demo" title="Demo scene">{err}</PageHeader></Page>
  if (!d) return <Page><p className="text-slate-400">Loading…</p></Page>
  if (!d.available) return <Page><PageHeader eyebrow="Demo" title="Demo scene not built">{d.message}</PageHeader></Page>
  if (!d.assets_present) return (
    <Page>
      <PageHeader eyebrow="Research results" title={d.scene.name}>
        Stored results of the four-way experiment (original/enhanced × NeRF/3D Gaussian Splatting) on this multi-view scene. Every number comes from a stored run artifact; nothing is recomputed.
      </PageHeader>
      <p className="mb-6 rounded-xl border border-amber-300/30 bg-amber-300/5 p-4 text-sm text-amber-100">
        The scene photos, renders and 3D files are not published on this deployment because the dataset terms do not allow redistribution; only the stored metrics are shown.
        To see the images and the interactive 3D scene, build the sample locally from your own run artifacts (see the README). Enhancement of your own photos is on the <Link to="/enhance" className="underline">Enhancement</Link> page.
      </p>
      {rep ? <Report rep={rep} d={d} E={d.experiments} /> : <p className="text-slate-400">Loading…</p>}
    </Page>
  )
  const it = d.items.find((i) => i.stem === stem) || d.items[0], E = d.experiments, main = d.choice.main
  return (
    <Page>
      <PageHeader eyebrow="Sample reconstructed scene" title={d.scene.name}>
        Everything on this page is <b>precomputed from stored real runs</b> (GPU training and enhancement done earlier); nothing here needs a live GPU and nothing is recomputed or invented.
        This is the existing multi-view reconstruction of this scene (the research part of the project). Enhancing a new single photo is done on the <Link to="/enhance" className="text-aqua-300 underline">Enhancement</Link> page and is independent of this scene.
      </PageHeader>
      <div className="mb-6 flex flex-wrap gap-2" role="tablist">
        {TABS.map(([k, l]) => <button key={k} role="tab" aria-selected={tab === k} onClick={() => setTab(k)} className={`rounded-full border px-4 py-1.5 text-sm font-medium transition ${tab === k ? 'border-cyan-300 bg-cyan-300 text-slate-900' : 'border-white/15 text-slate-200 hover:bg-white/10'}`}>{l}</button>)}
      </div>

      {tab !== '3d' && tab !== 'rep' && (
        <div className="mb-6 flex gap-2 overflow-x-auto pb-2" aria-label="Scene images">
          {d.items.map((i) => (
            <button key={i.stem} onClick={() => setStem(i.stem)} className={`shrink-0 rounded-lg border p-0.5 ${i.stem === stem ? 'border-aqua-300' : 'border-white/10'}`} title={i.stem + (i.held_out_in_3d ? ' (held-out view)' : '')}>
              <Thumb stem={i.stem} />
            </button>
          ))}
        </div>
      )}

      {tab === 'enh' && (
        <section className="space-y-5">
          <Slider stem={stem} a="image" b="enhanced" la="Original" lb="Enhanced (DiffWater, aligned)" />
          <div className="grid gap-4 sm:grid-cols-3">
            <Stat label="UIQM (proxy)" value={`${f2(it.proxy.before.uiqm)} → ${f2(it.proxy.after.uiqm)}`} hint="no-reference underwater quality proxy" />
            <Stat label="UCIQE (proxy)" value={`${f2(it.proxy.before.uciqe, 3)} → ${f2(it.proxy.after.uciqe, 3)}`} hint="no-reference colourfulness/contrast proxy" />
            <Stat label="Sharpness (proxy)" value={`${f2(it.proxy.before.sharpness, 0)} → ${f2(it.proxy.after.sharpness, 0)}`} hint="Laplacian variance; the aligned mode does not deblur" />
          </div>
          <p className="text-sm text-slate-400">Restore (aligned) keeps the original geometry and resolution ({it.size[0]}×{it.size[1]}) and applies DiffWater's colour/tone residual. These are no-reference proxies, not accuracy against a ground truth (none exists for this scene).
            The enhanced set was produced with the earlier (legacy) preprocessing, disclosed in the report.</p>
        </section>
      )}

      {tab === 'depth' && (
        <section className="space-y-5">
          <div className="grid gap-4 md:grid-cols-3">
            <div><p className="label-sm mb-2">Original photo</p><Img path={F('image', stem)} alt="original" /></div>
            <div><p className="label-sm mb-2">Depth from original</p><Img path={F('depth_original', stem)} alt="depth of original" /></div>
            <div><p className="label-sm mb-2">Depth from enhanced</p><Img path={F('depth_enhanced', stem)} alt="depth of enhanced" /></div>
          </div>
          <div className="grid gap-4 sm:grid-cols-2">
            <Stat label="Spearman agreement" value={f2(it.depth_agreement?.spearman_rho, 3)} hint="original vs enhanced depth — agreement, NOT accuracy" />
            <Stat label="Mean abs difference" value={f2(it.depth_agreement?.mean_abs_diff_normalized, 3)} hint="normalised units" />
          </div>
          <p className="text-sm text-slate-400">{d.depth.model}: relative inverse depth (brighter/warmer = nearer), no metric scale and no ground truth, so no accuracy number is claimed.</p>
        </section>
      )}

      {tab === '3d' && <Recon d={d} E={E} main={main} />}

      {tab === 'cmp' && (
        <section className="space-y-5">
          {it.held_out_in_3d ? (
            <>
              <p className="text-slate-300">Held-out view <b>{stem}</b>: the original photo against what each trained model rendered from that camera (the model never saw this photo).</p>
              <div className="grid gap-4 md:grid-cols-4">
                <div><p className="label-sm mb-2">Original</p><Img path={F('image', stem)} alt="original" /></div>
                {['E3', 'E2', 'E4'].map((e) => <div key={e}><p className="label-sm mb-2">{e} render{e === main ? ' (main)' : ''}</p><Img path={F('render_' + e, stem)} alt={e + ' render'} /></div>)}
              </div>
            </>
          ) : <p className="rounded-xl border border-white/10 bg-white/5 p-4 text-slate-300">This photo was used for training, so it has no held-out render. Pick a thumbnail marked with the 3D tab's held-out views ({d.scene.held_out.join(', ')}) to compare renders.</p>}
          <ExpTable E={E} main={main} />
        </section>
      )}

      {tab === 'rep' && <Report rep={rep} d={d} E={E} />}
    </Page>
  )
}

function Thumb({ stem }) { const u = useBlob(F('thumb', stem)); return u ? <img src={u} alt={stem} className="h-14 w-20 rounded object-cover" /> : <div className="h-14 w-20 rounded bg-white/5" /> }

function Recon({ d, E, main }) {
  const [src, setSrc] = useState(d.assets.splat_E3 ? 'splat_E3' : d.assets.points ? 'points' : '')
  const [fail, setFail] = useState(false)
  const pick = (k) => { setFail(false); setSrc(k) }
  return (
    <section className="space-y-5">
      <div className="flex flex-wrap gap-2">
        {d.assets.splat_E3 && <button onClick={() => pick('splat_E3')} className={src === 'splat_E3' ? 'btn-primary !px-3 !py-1.5' : 'btn-ghost !px-3 !py-1.5'}>E3 Gaussian splat (main)</button>}
        {d.assets.splat_E4 && <button onClick={() => pick('splat_E4')} className={src === 'splat_E4' ? 'btn-primary !px-3 !py-1.5' : 'btn-ghost !px-3 !py-1.5'}>E4 enhanced splat</button>}
        {d.assets.points && <button onClick={() => pick('points')} className={src === 'points' ? 'btn-primary !px-3 !py-1.5' : 'btn-ghost !px-3 !py-1.5'}>COLMAP sparse points</button>}
      </div>
      <div className="h-[28rem] overflow-hidden rounded-2xl border border-white/10">
        {!src ? <p className="p-6 text-slate-400">No 3D asset in this demo pack.</p>
          : src === 'points' ? <PlyViewer key="p" path={F('points')} kind="sparse" />
          : fail ? <PlyViewer key={src + 'f'} path={F(src)} kind="gaussian_splat" />
          : <SplatViewer key={src} path={F(src)} onFail={() => setFail(true)} />}
      </div>
      <div>
        <p className="label-sm mb-2">Rendered views from the {main} model (held-out cameras — the model never saw these photos)</p>
        <div className="grid gap-3 sm:grid-cols-4">{E[main].held_out.map((s) => <div key={s}><Img path={F('render_' + main, s)} alt={main + ' render ' + s} /><p className="mt-1 text-xs text-slate-500">{s}</p></div>)}</div>
        <p className="mt-2 text-xs text-slate-500">If the interactive viewer above stays blank (no WebGL2, remote desktop), these stored renders show the same reconstruction.</p>
      </div>
      {d.assets.topdown && <div className="max-w-xl"><p className="label-sm mb-2">COLMAP top-down camera layout</p><Img path={F('topdown')} alt="COLMAP top-down" /></div>}
      <div className="grid gap-4 sm:grid-cols-4">
        <Stat label="Registered images" value={`${d.colmap.images_registered}/${d.colmap.images_input}`} hint="COLMAP" />
        <Stat label="Sparse 3D points" value={d.colmap.points3d?.toLocaleString()} />
        <Stat label="Reprojection error" value={`${f2(d.colmap.mean_reprojection_error_px, 2)} px`} hint="mean" />
        <Stat label="Training" value={`${E[main].iterations} its`} hint={`${E[main].method}, SMOKE budget, half-res`} />
      </div>
      <div className="rounded-xl border border-white/10 bg-white/5 p-4 text-sm text-slate-300">
        <p className="font-medium text-white">Why {main} is the main reconstruction</p>
        <ul className="mt-2 list-disc space-y-1 pl-5">{d.choice.why.map((w) => <li key={w}>{w}</li>)}</ul>
      </div>
    </section>
  )
}

function ExpTable({ E, main }) {
  const rows = ['E1', 'E2', 'E3', 'E4'].map((k) => E[k]).filter(Boolean)
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[40rem] text-sm">
        <thead><tr className="text-left text-slate-400"><th className="p-2">Run</th><th>Held-out PSNR vs own training photos</th><th>PSNR vs original photos</th><th>SSIM (own)</th><th>LPIPS (own)</th></tr></thead>
        <tbody>
          {rows.map((e) => (
            <tr key={e.id} className="border-t border-white/10">
              <td className="p-2"><b>{e.id}</b>{e.id === main ? ' ★' : ''}<br /><span className="text-xs text-slate-400">{e.label}</span></td>
              {e.metrics_mean ? <><td>{f2(e.metrics_mean.own_gt.psnr)} dB</td><td>{f2(e.metrics_mean.original_gt.psnr)} dB</td><td>{f2(e.metrics_mean.own_gt.ssim, 3)}</td><td>{f2(e.metrics_mean.own_gt.lpips, 3)}</td></>
                : <td colSpan={4} className="text-slate-400">not available — {e.status}</td>}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-2 text-xs text-slate-500">4 held-out views, SMOKE budget: descriptive only. E4/E2 "vs original" PSNR is lowered mainly by the enhancement's colour shift, not necessarily worse geometry.</p>
    </div>
  )
}

function Report({ rep, d, E, main }) {
  if (!rep) return <p className="text-slate-400">Loading…</p>
  return (
    <section className="space-y-6 print:text-black">
      <div className="flex items-center justify-between"><h2 className="text-2xl font-semibold text-white">Project report — {rep.scene.name}</h2><button className="btn-ghost !px-3 !py-1.5 print:hidden" onClick={() => window.print()}>Print / save PDF</button></div>
      <p className="text-slate-300">Pipeline: underwater images → DiffWater enhancement → COLMAP poses → NeRF (Nerfacto) / 3D Gaussian Splatting (Splatfacto) on raw vs enhanced images (four experiments, identical settings). Built {rep.built}.</p>
      <div className="grid gap-4 sm:grid-cols-4">
        <Stat label="Images" value={rep.scene.n_images} /><Stat label="COLMAP registration" value={`${(rep.colmap.registration_rate * 100).toFixed(0)}%`} />
        <Stat label="Depth agreement (mean ρ)" value={f2(rep.depth.mean_spearman, 3)} hint="not accuracy" /><Stat label="Held-out views" value={rep.scene.held_out.length} />
      </div>
      <ExpTable E={E} main={main} />
      {rep.restoration_benchmark && (
        <div><h3 className="mb-2 font-medium text-white">Restoration benchmark (synthetic degradation, full reference)</h3>
          <pre className="overflow-x-auto rounded-xl bg-black/30 p-3 text-xs text-slate-300">{JSON.stringify(rep.restoration_benchmark.arms, null, 1)}</pre>
          <p className="text-xs text-slate-500">{rep.restoration_benchmark.note}</p></div>
      )}
      <div className="rounded-xl border border-amber-400/30 bg-amber-400/5 p-4 text-sm text-amber-100"><p className="mb-2 font-medium">Honest limitations</p><ul className="list-disc space-y-1 pl-5">{rep.caveats.map((c) => <li key={c}>{c}</li>)}</ul></div>
    </section>
  )
}
