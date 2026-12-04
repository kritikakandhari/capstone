import { useEffect, useRef, useState } from 'react'
import { api } from '../lib/api'

const TYPES = { float: 4, float32: 4, double: 8, float64: 8, uchar: 1, uint8: 1, char: 1, int8: 1, short: 2, int16: 2, ushort: 2, uint16: 2, int: 4, int32: 4, uint: 4, uint32: 4 }
const MAX_POINTS = 400000
const SH0 = 0.28209479177387814

/** Parses a binary_little_endian PLY (Nerfstudio point cloud or 3DGS export). Returns positions + colours, or throws a readable error. */
export function parsePly(buf) {
  const head = new TextDecoder().decode(new Uint8Array(buf, 0, Math.min(buf.byteLength, 65536)))
  const end = head.indexOf('end_header')
  if (!head.startsWith('ply') || end < 0) throw new Error('Not a PLY file')
  const lines = head.slice(0, head.indexOf('\n', end)).split('\n')
  const dataStart = head.indexOf('\n', end) + 1
  const ascii = lines.some((l) => l.includes('format ascii'))
  if (!ascii && !lines.some((l) => l.includes('binary_little_endian'))) throw new Error('Only binary little-endian or ASCII PLY files are supported')
  let n = 0, inV = false; const props = []
  for (const l of lines) {
    const t = l.trim().split(/\s+/)
    if (t[0] === 'element') { inV = t[1] === 'vertex'; if (inV) n = +t[2] } else if (t[0] === 'property' && inV && t.length === 3 && TYPES[t[1]]) props.push([t[2], t[1]])
  }
  let off = 0; const at = {}
  for (const [name, type] of props) { at[name] = [off, type]; off += TYPES[type] }
  const stride = off
  if (!(at.x && at.y && at.z) || !n) throw new Error('PLY has no vertex positions')
  if (ascii) {  // COLMAP sparse cloud export is ASCII: x y z r g b error
    const rows = new TextDecoder().decode(new Uint8Array(buf, dataStart)).split(/\r?\n/).filter((l) => l.trim()).slice(0, n)
    if (rows.length < n) throw new Error('PLY file is truncated')
    const idx = Object.fromEntries(props.map(([k], i) => [k, i]))
    const st = Math.max(1, Math.ceil(n / MAX_POINTS)), pos = [], col = []
    for (let i = 0; i < n; i += st) {
      const t = rows[i].trim().split(/\s+/).map(Number)
      if (!isFinite(t[idx.x] + t[idx.y] + t[idx.z])) continue
      pos.push(t[idx.x], t[idx.y], t[idx.z])
      col.push(...(idx.red != null ? [t[idx.red] / 255, t[idx.green] / 255, t[idx.blue] / 255] : [0.7, 0.85, 0.9]))
    }
    return { pos: new Float32Array(pos), col: new Float32Array(col), total: n, shown: pos.length / 3, splat: false }
  }
  if (dataStart + n * stride > buf.byteLength) throw new Error('PLY file is truncated')
  const dv = new DataView(buf)
  const rd = (o, type, i) => { const p = dataStart + i * stride + o; return type.startsWith('f') || type === 'double' ? (TYPES[type] === 8 ? dv.getFloat64(p, true) : dv.getFloat32(p, true)) : dv.getUint8(p) }
  const splat = !!(at.f_dc_0 && at.opacity)
  const step = Math.max(1, Math.ceil(n / MAX_POINTS))
  const pos = [], col = []
  for (let i = 0; i < n; i += step) {
    if (splat && 1 / (1 + Math.exp(-rd(...at.opacity, i))) < 0.1) continue   // nearly transparent Gaussians
    const x = rd(...at.x, i), y = rd(...at.y, i), z = rd(...at.z, i)
    if (!isFinite(x + y + z)) continue
    pos.push(x, y, z)
    if (splat) col.push(...['f_dc_0', 'f_dc_1', 'f_dc_2'].map((k) => Math.min(1, Math.max(0, 0.5 + SH0 * rd(...at[k], i)))))
    else if (at.red) col.push(rd(...at.red, i) / 255, rd(...at.green, i) / 255, rd(...at.blue, i) / 255)
    else col.push(0.7, 0.85, 0.9)
  }
  return { pos: new Float32Array(pos), col: new Float32Array(col), total: n, shown: pos.length / 3, splat }
}

const VS = 'attribute vec3 p;attribute vec3 c;uniform mat4 m;uniform float s;varying vec3 v;void main(){v=c;gl_Position=m*vec4(p,1.);gl_PointSize=s;}'
const FS = 'precision mediump float;varying vec3 v;void main(){vec2 d=gl_PointCoord-.5;if(dot(d,d)>.25)discard;gl_FragColor=vec4(v,1.);}'

function mul(a, b) { const o = new Float32Array(16); for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + j] * b[i * 4 + k]; o[i * 4 + j] = s } return o }

export default function PlyViewer({ path, kind }) {
  const cv = useRef(null)
  const [state, setState] = useState({ loading: true })
  useEffect(() => {
    let dead = false, raf = 0
    setState({ loading: true })
    ;(async () => {
      try {
        const res = await api(path, { raw: true })
        const g = parsePly(await res.arrayBuffer())
        if (dead) return
        const canvas = cv.current
        const gl = canvas.getContext('webgl')
        if (!gl) throw new Error('WebGL is not available in this browser')
        const sh = (t, src) => { const s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s); return s }
        const pr = gl.createProgram(); gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(pr); gl.useProgram(pr)
        const buf = (data, name) => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); const l = gl.getAttribLocation(pr, name); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, 3, gl.FLOAT, false, 0, 0) }
        buf(g.pos, 'p'); buf(g.col, 'c')
        // robust framing: centre = mean, radius = 95th percentile distance (3DGS exports contain far-away floaters)
        const N = g.pos.length / 3; let cx = 0, cy = 0, cz = 0
        for (let i = 0; i < N; i++) { cx += g.pos[3 * i]; cy += g.pos[3 * i + 1]; cz += g.pos[3 * i + 2] }
        cx /= N; cy /= N; cz /= N
        const d = []; for (let i = 0; i < N; i += Math.max(1, Math.floor(N / 5000))) d.push(Math.hypot(g.pos[3 * i] - cx, g.pos[3 * i + 1] - cy, g.pos[3 * i + 2] - cz))
        d.sort((a, b) => a - b); const R = d[Math.floor(d.length * 0.95)] || 1
        const cam = kind === 'single_view' ? { yaw: 0.25, pitch: 0.1, dist: 1.5, px: 0, py: 0 } : { yaw: 0.6, pitch: 0.4, dist: 2.6, px: 0, py: 0 }
        const draw = () => {
          const w = canvas.clientWidth, h = canvas.clientHeight
          if (canvas.width !== w * devicePixelRatio) { canvas.width = w * devicePixelRatio; canvas.height = h * devicePixelRatio }
          gl.viewport(0, 0, canvas.width, canvas.height); gl.clearColor(0.02, 0.05, 0.09, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST)
          const cyaw = Math.cos(cam.yaw), syaw = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch)
          const Ry = [cyaw, 0, -syaw, 0, 0, 1, 0, 0, syaw, 0, cyaw, 0, 0, 0, 0, 1], Rx = [1, 0, 0, 0, 0, cp, sp, 0, 0, -sp, cp, 0, 0, 0, 0, 1]
          const T = [1 / R, 0, 0, 0, 0, 1 / R, 0, 0, 0, 0, 1 / R, 0, -cx / R, -cy / R, -cz / R, 1]
          const V = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, cam.px, cam.py, -cam.dist, 1]
          const a = w / h, f = 1.6, n = 0.05, fa = 50
          const P = [f / a, 0, 0, 0, 0, f, 0, 0, 0, 0, (fa + n) / (n - fa), -1, 0, 0, (2 * fa * n) / (n - fa), 0]
          gl.uniformMatrix4fv(gl.getUniformLocation(pr, 'm'), false, mul(P, mul(V, mul(Rx, mul(Ry, T)))))
          gl.uniform1f(gl.getUniformLocation(pr, 's'), Math.max(1.5, 2 * devicePixelRatio))
          gl.drawArrays(gl.POINTS, 0, N)
          raf = requestAnimationFrame(draw)
        }
        let drag = null
        canvas.onpointerdown = (e) => { drag = { x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2 }; canvas.setPointerCapture(e.pointerId) }
        canvas.onpointerup = () => { drag = null }
        canvas.onpointermove = (e) => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY
          if (drag.pan) { cam.px += dx * 0.004; cam.py -= dy * 0.004 } else { cam.yaw += dx * 0.01; cam.pitch = Math.max(-1.5, Math.min(1.5, cam.pitch + dy * 0.01)) } }
        canvas.onwheel = (e) => { e.preventDefault(); cam.dist = Math.max(0.4, Math.min(12, cam.dist * Math.exp(e.deltaY * 0.001))) }
        canvas.oncontextmenu = (e) => e.preventDefault()
        setState({ loading: false, total: g.total, shown: g.shown, splat: g.splat })
        draw()
      } catch (e) { if (!dead) setState({ loading: false, error: e.message }) }
    })()
    return () => { dead = true; cancelAnimationFrame(raf) }
  }, [path])
  return (
    <div>
      <div className="relative overflow-hidden rounded-2xl border border-white/10 bg-slate-950">
        <canvas ref={cv} className="block h-[420px] w-full touch-none" aria-label="Interactive 3D viewer" />
        {state.loading && <p className="absolute inset-0 grid place-items-center text-sm text-slate-400">Loading 3D file…</p>}
        {state.error && <p role="alert" className="absolute inset-0 grid place-items-center p-6 text-center text-sm text-rose-300">Cannot display this file: {state.error}</p>}
      </div>
      {state.shown != null && (
        <p className="mt-2 text-xs text-slate-500">
          {kind === 'sparse' ? 'COLMAP sparse point cloud from structure-from-motion (camera-pose step, not a trained model). ' : kind === 'single_view' ? 'Single-image 2.5D point cloud from relative depth (assumed field of view, not metric, hidden sides are empty). ' : state.splat || kind === 'gaussian_splat' ? 'Preview of the Gaussian centres coloured by their base colour (not a splat render: sizes/rotation/view-dependence are not shown). ' : 'Point cloud preview. '}
          Showing {state.shown.toLocaleString()} of {state.total.toLocaleString()} points. Drag = orbit · Shift-drag = pan · wheel = zoom.
        </p>
      )}
    </div>
  )
}
