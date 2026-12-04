import { useEffect, useRef, useState } from 'react'
import { api } from '../lib/api'
import { parsePly } from './PlyViewer'

/** Genuine Gaussian-splat renderer (open-source gsplat.js, MIT, WebGL2): draws each Gaussian with its stored scale, rotation, opacity and base colour
 *  (view-dependent colour / SH beyond degree 0 is not rendered). Loaded lazily; any failure is reported to the parent so it can fall back to the
 *  low-memory centre-point preview. */
export default function SplatViewer({ path, onFail }) {
  const cv = useRef(null)
  const [state, setState] = useState({ loading: true })
  useEffect(() => {
    let dead = false, raf = 0, controls = null, renderer = null
    setState({ loading: true })
    ;(async () => {
      try {
        const res = await api(path, { raw: true })
        const buf = await res.arrayBuffer()
        if (dead) return
        const probe = parsePly(buf.slice(0))   // centre / radius for framing (same robust rule as the point viewer)
        const SPLAT = await import('gsplat')
        const canvas = cv.current
        if (!canvas.getContext('webgl2')) throw new Error('WebGL2 is not available in this browser')
        const scene = new SPLAT.Scene(), camera = new SPLAT.Camera()
        renderer = new SPLAT.WebGLRenderer(canvas)
        const splat = SPLAT.PLYLoader.LoadFromArrayBuffer(buf, scene)
        const N = probe.pos.length / 3; let cx = 0, cy = 0, cz = 0
        for (let i = 0; i < N; i++) { cx += probe.pos[3 * i]; cy += probe.pos[3 * i + 1]; cz += probe.pos[3 * i + 2] }
        cx /= N; cy /= N; cz /= N
        const d = []; for (let i = 0; i < N; i += Math.max(1, Math.floor(N / 5000))) d.push(Math.hypot(probe.pos[3 * i] - cx, probe.pos[3 * i + 1] - cy, probe.pos[3 * i + 2] - cz))
        d.sort((a, b) => a - b); const R = d[Math.floor(d.length * 0.9)] || 1
        controls = new SPLAT.OrbitControls(camera, canvas, 0.5, 0.35, 2.6 * R, true, new SPLAT.Vector3(cx, cy, cz))
        const size = () => { const w = canvas.clientWidth, h = canvas.clientHeight; if (canvas.width !== Math.round(w * devicePixelRatio)) renderer.setSize(w, h) }
        size()
        const frame = () => { size(); controls.update(); renderer.render(scene, camera); raf = requestAnimationFrame(frame) }
        setState({ loading: false, count: splat.data?.vertexCount ?? N })
        frame()
      } catch (e) { if (!dead) { setState({ loading: false, error: e.message }); onFail?.(e.message) } }
    })()
    return () => { dead = true; cancelAnimationFrame(raf); try { controls?.dispose() } catch {} try { renderer?.dispose() } catch {} }
  }, [path])
  return (
    <div>
      <div className="relative overflow-hidden rounded-2xl border border-white/10 bg-slate-950">
        <canvas ref={cv} className="block h-[420px] w-full touch-none" aria-label="Interactive Gaussian splat renderer" data-renderer="gaussian-splat" />
        {state.loading && <p className="absolute inset-0 grid place-items-center text-sm text-slate-400">Loading Gaussian splats…</p>}
        {state.error && <p role="alert" className="absolute inset-0 grid place-items-center p-6 text-center text-sm text-rose-300">Splat renderer unavailable: {state.error}</p>}
      </div>
      {state.count != null && <p className="mt-2 text-xs text-slate-500">Gaussian splat render of {state.count.toLocaleString()} Gaussians (scale, rotation, opacity and base colour; view-dependent colour not rendered). Drag = orbit · wheel = zoom · right-drag = pan.</p>}
    </div>
  )
}
