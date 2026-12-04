import { useEffect, useRef, useState } from 'react'
import { api, fetchBlobUrl } from '../lib/api'

const VS = 'attribute vec3 p;attribute vec2 t;uniform mat4 m;varying vec2 v;void main(){v=t;gl_Position=m*vec4(p,1.);}'
const FS = 'precision mediump float;varying vec2 v;uniform sampler2D s;void main(){gl_FragColor=vec4(texture2D(s,v).rgb,1.);}'

const f16 = (h) => { const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 31, f = h & 1023; return e === 0 ? s * 5.960464477539063e-8 * f : e === 31 ? 0 : s * Math.pow(2, e - 15) * (1 + f / 1024) }
const mul = (a, b) => { const o = new Float32Array(16); for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + j] * b[i * 4 + k]; o[i * 4 + j] = s } return o }
const norm = (v) => { const l = Math.hypot(...v) || 1; return v.map((x) => x / l) }
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
function lookAt(e, c, u) {
  const z = norm([e[0] - c[0], e[1] - c[1], e[2] - c[2]]), x = norm(cross(u, z)), y = cross(z, x)
  return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -(x[0] * e[0] + x[1] * e[1] + x[2] * e[2]), -(y[0] * e[0] + y[1] * e[1] + y[2] * e[2]), -(z[0] * e[0] + z[1] * e[1] + z[2] * e[2]), 1])
}

/** Single-image 2.5D relief: the ENHANCED photo is draped over a mesh displaced by the relative depth grid. Opens exactly at the photo's own viewpoint; orbit to see the relief.
 *  Triangles that would stretch across depth discontinuities are not drawn (those regions are unseen from the original viewpoint). */
export default function ReliefViewer({ jobId, grid }) {
  const cv = useRef(null), exRef = useRef(1.0)
  const [st, setSt] = useState({ loading: true }), [ex, setEx] = useState(1.0)
  exRef.current = ex
  useEffect(() => {
    let dead = false, raf = 0, rebuild = null
    ;(async () => {
      try {
        const [gw, gh] = grid
        const buf = new Uint16Array(await (await api(`/api/jobs/${jobId}/depthgrid`, { raw: true })).arrayBuffer())
        if (buf.length !== gw * gh) throw new Error('depth grid size mismatch')
        const d = Float32Array.from(buf, f16)
        const url = await fetchBlobUrl(`/api/jobs/${jobId}/image/restored`)
        const img = await new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = () => rej(new Error('texture failed to load')); i.src = url })
        if (dead) return
        const canvas = cv.current, gl = canvas.getContext('webgl')
        if (!gl) throw new Error('WebGL is not available in this browser')
        const sh = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); return o }
        const pr = gl.createProgram(); gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(pr); gl.useProgram(pr)
        const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex)
        const mx = gl.getParameter(gl.MAX_TEXTURE_SIZE), sc = Math.min(1, mx / Math.max(img.width, img.height))
        const tc = document.createElement('canvas'); tc.width = Math.round(img.width * sc); tc.height = Math.round(img.height * sc); tc.getContext('2d').drawImage(img, 0, 0, tc.width, tc.height)
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, tc)
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)

        const asp = img.height / img.width, F = 0.5 / Math.tan(Math.PI / 6)      // image width = 1 unit, 60 deg horizontal FOV (assumed)
        const z0 = new Float32Array(gw * gh); for (let i = 0; i < d.length; i++) z0[i] = 1 / (0.6 + 0.4 * d[i])
        const zm = [...z0].sort((a, b) => a - b)[z0.length >> 1]
        const pos = new Float32Array(gw * gh * 3), uv = new Float32Array(gw * gh * 2)
        for (let j = 0; j < gh; j++) for (let i = 0; i < gw; i++) { const k = j * gw + i; uv[2 * k] = i / (gw - 1); uv[2 * k + 1] = j / (gh - 1) }
        const mk = (n) => { const b = gl.createBuffer(); return b }
        const pb = mk(), tb = mk(), ib = mk(); let nIdx = 0
        const attr = (b, name, n, data, usage) => { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, usage); const l = gl.getAttribLocation(pr, name); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, n, gl.FLOAT, false, 0, 0) }
        attr(tb, 't', 2, uv, gl.STATIC_DRAW)
        rebuild = (e) => {
          const zz = new Float32Array(gw * gh)
          for (let j = 0; j < gh; j++) for (let i = 0; i < gw; i++) {
            const k = j * gw + i, z = Math.max(0.25, zm + e * (z0[k] - zm)); zz[k] = z
            pos[3 * k] = ((i / (gw - 1)) - 0.5) / F * z; pos[3 * k + 1] = -((j / (gh - 1)) - 0.5) * asp / F * z; pos[3 * k + 2] = -z
          }
          const idx = new Uint32Array((gw - 1) * (gh - 1) * 6); let n = 0
          for (let j = 0; j < gh - 1; j++) for (let i = 0; i < gw - 1; i++) {
            const a = j * gw + i, b = a + 1, c = a + gw, dd = c + 1
            const lo = Math.min(zz[a], zz[b], zz[c], zz[dd]), hi = Math.max(zz[a], zz[b], zz[c], zz[dd])
            if (hi / lo > 1.04 + 0.03 * e) continue                                    // depth discontinuity: do not draw a stretched sheet
            idx[n++] = a; idx[n++] = c; idx[n++] = b; idx[n++] = b; idx[n++] = c; idx[n++] = dd
          }
          nIdx = n
          attr(pb, 'p', 3, pos, gl.DYNAMIC_DRAW)
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx.subarray(0, n), gl.STATIC_DRAW)
        }
        gl.getExtension('OES_element_index_uint')
        rebuild(exRef.current)

        const cam = { yaw: 0, pitch: 0, zoom: 1 }, tgt = [0, 0, -zm]
        const draw = () => {
          const w = canvas.clientWidth, h = canvas.clientHeight
          if (canvas.width !== Math.round(w * devicePixelRatio)) { canvas.width = Math.round(w * devicePixelRatio); canvas.height = Math.round(h * devicePixelRatio) }
          gl.viewport(0, 0, canvas.width, canvas.height); gl.clearColor(0.02, 0.05, 0.09, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST)
          const R = zm * cam.zoom, cp = Math.cos(cam.pitch), eye = [tgt[0] + R * Math.sin(cam.yaw) * cp, tgt[1] + R * Math.sin(cam.pitch), tgt[2] + R * Math.cos(cam.yaw) * cp]
          const V = lookAt(eye, tgt, [0, 1, 0])
          // fit the whole photo in the viewport at the initial viewpoint (width- or height-limited)
          const a = w / h
          const tanV = Math.max(0.5 * asp / F, (0.5 / F) / a)                    // half-extent tangent that contains the image
          const f = 1 / tanV, P = new Float32Array([f / a, 0, 0, 0, 0, f, 0, 0, 0, 0, -(40 + 0.05) / (40 - 0.05), -1, 0, 0, -(2 * 40 * 0.05) / (40 - 0.05), 0])
          gl.uniformMatrix4fv(gl.getUniformLocation(pr, 'm'), false, mul(P, V))
          gl.drawElements(gl.TRIANGLES, nIdx, gl.UNSIGNED_INT, 0)
          raf = requestAnimationFrame(draw)
        }
        let drag = null
        canvas.onpointerdown = (e) => { drag = { x: e.clientX, y: e.clientY }; canvas.setPointerCapture(e.pointerId) }
        canvas.onpointerup = () => { drag = null }
        canvas.onpointermove = (e) => { if (!drag) return; cam.yaw = Math.max(-0.45, Math.min(0.45, cam.yaw - (e.clientX - drag.x) * 0.006)); cam.pitch = Math.max(-0.3, Math.min(0.3, cam.pitch + (e.clientY - drag.y) * 0.006)); drag.x = e.clientX; drag.y = e.clientY }
        canvas.ondblclick = () => { cam.yaw = 0; cam.pitch = 0; cam.zoom = 1 }
        canvas.onwheel = (e) => { e.preventDefault(); cam.zoom = Math.max(0.35, Math.min(1.3, cam.zoom * Math.exp(e.deltaY * 0.001))) }
        setSt({ loading: false, tris: nIdx / 3 })
        draw()
      } catch (e) { if (!dead) setSt({ loading: false, error: e.message }) }
    })()
    window.__relief = (e) => rebuild && rebuild(e)
    return () => { dead = true; cancelAnimationFrame(raf) }
  }, [jobId, grid?.[0], grid?.[1]])
  useEffect(() => { window.__relief && window.__relief(ex) }, [ex])
  return (
    <div>
      <div className="relative overflow-hidden rounded-2xl border border-white/10 bg-slate-950">
        <canvas ref={cv} className="block h-[460px] w-full touch-none" aria-label="Interactive 3D relief of the enhanced photo" />
        {st.loading && <p className="absolute inset-0 grid place-items-center text-sm text-slate-400">Building 3D relief…</p>}
        {st.error && <p role="alert" className="absolute inset-0 grid place-items-center p-6 text-center text-sm text-rose-300">Cannot display the 3D relief: {st.error}</p>}
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-4 text-xs text-slate-400">
        <label className="flex items-center gap-2">Depth strength
          <input type="range" min="0.5" max="3" step="0.1" value={ex} onChange={(e) => setEx(+e.target.value)} aria-label="Depth strength" />
          <span className="tabular-nums">{ex.toFixed(1)}×</span></label>
        <span>Drag = tilt/orbit · wheel = zoom · double-click = reset. Opens at the photo's own viewpoint.</span>
      </div>
    </div>
  )
}
