import { Page, PageHeader } from '../components/ui'

const Sec = ({ title, children }) => (
  <section className="glass p-6"><h2 className="mb-3 text-xl font-semibold text-white">{title}</h2><div className="space-y-3 text-slate-300 leading-relaxed">{children}</div></section>
)
const A = ({ href, children }) => <a className="text-cyan-300 underline" href={href} target="_blank" rel="noreferrer">{children}</a>

export default function About() {
  return (
    <Page>
      <PageHeader eyebrow="About & methodology" title="Diffusion-Enhanced NeRF for Underwater 3D Reconstruction">
        A university capstone investigating whether diffusion-based image restoration, used as a preprocessing stage, improves underwater neural rendering.
      </PageHeader>
      <div className="grid gap-5 lg:grid-cols-2">
        <Sec title="Research questions">
          <p><strong className="text-white">RQ1.</strong> Does diffusion enhancement improve reconstruction quality (rendering, geometry, depth)?</p>
          <p><strong className="text-white">RQ2.</strong> Does independent per-image enhancement introduce multi-view inconsistencies that hurt SfM or radiance-field training?</p>
        </Sec>
        <Sec title="Pipeline">
          <p>Stage 1: pretrained <A href="https://github.com/Guan-MS/DiffWater">DiffWater</A> (conditional DDPM, UIEB checkpoint, 256×256, 2000 steps). Stage 2: COLMAP poses, then Nerfstudio <em>Nerfacto</em> (NeRF) and <em>Splatfacto</em> (Gaussian Splatting).</p>
          <p className="text-sm text-slate-400">Status: single-image enhancement and depth run on CPU in the hosted app; DiffWater (Stage 1 research pathway) and NeRF/3DGS (Stage 2) need a GPU and are reported from stored runs.</p>
        </Sec>
        <Sec title="Experimental design">
          <p>Four configurations — original + NeRF, original + 3DGS, enhanced + NeRF, enhanced + 3DGS — share scene, camera poses, held-out views, resolution, iterations and seed. A second study re-runs COLMAP on enhanced images to measure SfM impact.</p>
        </Sec>
        <Sec title="Metrics">
          <p>PSNR, SSIM and LPIPS on held-out views; UIEB full-reference metrics for enhancement; depth metrics only where ground-truth range data exists. UIEB references are pseudo-ground-truth, and SeaThru-NeRF has no clean reference imagery — these limits are reported, not hidden.</p>
        </Sec>
        <Sec title="Datasets">
          <p>Enhancement: <A href="https://li-chongyi.github.io/proj_benchmark.html">UIEB</A> (non-commercial, no redistribution). Reconstruction: a scene from the <A href="https://github.com/deborahLevy130/seathru_NeRF">SeaThru-NeRF</A> release. Later candidates: EUVP, LSUI, RUIE, Aqualoc, SQUID.</p>
        </Sec>
        <Sec title="Known limitations">
          <ul className="list-disc space-y-1.5 pl-5">
            <li>DiffWater runs at 256×256; larger images are resized, not tiled.</li>
            <li>Diffusion models can hallucinate detail; outputs are not guaranteed to be physically faithful.</li>
            <li>One GPU job at a time; ≈3 min per image on a T4.</li>
            <li>Single images get enhancement only. 3D reconstruction needs many overlapping views or video.</li>
          </ul>
        </Sec>
      </div>
      <p className="mt-8 text-sm text-slate-500">Prior work referenced by the project proposal: SeaThru-NeRF, WaterNeRF, U2NeRF, SP-SeaNeRF.</p>
    </Page>
  )
}
