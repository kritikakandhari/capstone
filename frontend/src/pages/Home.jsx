import { Link } from 'react-router-dom'
import { ArrowRight, Boxes, Droplets, Layers, Orbit, ScanSearch, Sparkles } from 'lucide-react'
import CompareSlider from '../components/CompareSlider'
import StatusPill from '../components/StatusPill'
import { Page } from '../components/ui'

const STAGES = [
  { icon: Sparkles, t: 'Automatic enhancement', d: 'Per-image adaptive classical pipeline (colour-cast correction, red compensation, dehazing, contrast, denoise) running on the server CPU in seconds. No neural network, no GPU.', s: 'Live', to: '/enhance' },
  { icon: Orbit, t: 'Depth + single-image 3D relief', d: 'Depth Anything V2 Small relative depth, plus a 2.5D relief of the enhanced photo you can tilt in the browser. One viewpoint only: not a multi-view reconstruction.', s: 'Live', to: '/enhance' },
  { icon: ScanSearch, t: 'Pose estimation (COLMAP)', d: 'Structure-from-motion recovers camera poses from many overlapping photos or video frames. Runs on a local machine.', s: 'Local', to: '/reconstruction' },
  { icon: Boxes, t: 'NeRF & Gaussian Splatting', d: 'Nerfstudio Nerfacto and Splatfacto on raw vs. DiffWater-enhanced images under identical settings. Training needs a GPU; stored research results are shown.', s: 'Research (GPU)', to: '/reconstruction' },
  { icon: Layers, t: 'Four-way comparison', d: 'Original/enhanced × NeRF/3DGS with PSNR, SSIM, LPIPS and geometry consistency, from stored run artifacts only.', s: 'Research', to: '/compare' },
]

export default function Home() {
  return (
    <>
      <section className="relative overflow-hidden">
        <Page className="grid items-center gap-12 py-16 lg:grid-cols-2 lg:py-24">
          <div className="animate-rise">
            <StatusPill />
            <h1 className="mt-6 text-5xl font-semibold leading-[1.05] text-white sm:text-6xl">
              Clear water, <span className="bg-gradient-to-r from-cyan-200 via-cyan-300 to-teal-300 bg-clip-text text-transparent">clearer 3D.</span>
            </h1>
            <p className="mt-6 max-w-xl text-lg text-slate-300">
              AquaRecon AI studies whether <strong className="font-semibold text-white">diffusion-based restoration</strong> improves underwater <strong className="font-semibold text-white">NeRF and Gaussian Splatting</strong> reconstruction — and whether it breaks multi-view consistency.
            </p>
            <div className="mt-8 flex flex-wrap gap-3">
              <Link to="/enhance" className="btn-primary">Enhance an image <ArrowRight size={16} /></Link>
              <Link to="/about" className="btn-ghost">Read the methodology</Link>
            </div>
            <dl className="mt-10 grid max-w-md grid-cols-3 gap-4 text-sm">
              {[['2000', 'diffusion steps'], ['256²', 'model resolution'], ['4', 'experiment configs']].map(([a, b]) => (
                <div key={b}><dt className="font-display text-2xl font-semibold text-white">{a}</dt><dd className="text-slate-400">{b}</dd></div>
              ))}
            </dl>
          </div>

          <figure className="animate-rise [animation-delay:150ms]">
            <div className="glass p-3">
              <CompareSlider before="/demo/input_256.png" after="/demo/enhanced_256.png" beforeLabel="Input" afterLabel="DiffWater" />
            </div>
            <figcaption className="mt-3 text-xs leading-relaxed text-slate-400">
              <span className="mr-2 rounded-full border border-amber-300/40 bg-amber-300/10 px-2 py-0.5 font-semibold text-amber-200">Recorded demo</span>
              A real DiffWater run (NVIDIA T4, 2000 steps, 179 s) from our development notebook — not a live result. The source photo is already fairly clear, so the change is mild. Photo: “Coral Reef at Palmyra Atoll National Wildlife Refuge”, U.S. Fish &amp; Wildlife Service – Pacific Region (Jim Maragos), <a className="text-cyan-300 underline" href="https://creativecommons.org/licenses/by/2.0" target="_blank" rel="noreferrer">CC BY 2.0</a>; resized to 256×256 and enhanced.
            </figcaption>
          </figure>
        </Page>
        <svg aria-hidden viewBox="0 0 1440 60" className="block w-full text-trench/60" preserveAspectRatio="none" height="60"><path fill="currentColor" d="M0 30c120-30 240-30 360 0s240 30 360 0 240-30 360 0 240 30 360 0v30H0z" /></svg>
      </section>

      <Page>
        <div className="mb-8 flex items-center gap-3"><Droplets className="text-cyan-300" /><h2 className="text-2xl font-semibold text-white">The pipeline</h2></div>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {STAGES.map(({ icon: I, t, d, s, to }, i) => (
            <Link key={t} to={to} className="glass glass-hover animate-rise group p-6" style={{ animationDelay: `${i * 70}ms` }}>
              <div className="flex items-center justify-between">
                <span className="grid h-11 w-11 place-items-center rounded-xl bg-cyan-300/10 text-cyan-200 ring-1 ring-cyan-200/20"><I size={22} /></span>
                <span className={`rounded-full border px-2.5 py-0.5 text-xs ${s === 'Live' ? 'border-emerald-300/40 text-emerald-200' : 'border-white/15 text-slate-400'}`}>{s}</span>
              </div>
              <h3 className="mt-5 text-lg font-semibold text-white">{t}</h3>
              <p className="mt-2 text-sm leading-relaxed text-slate-400">{d}</p>
            </Link>
          ))}
        </div>
      </Page>
    </>
  )
}
