import { useRef, useState, useCallback } from 'react'

/** Before/after slider. Pointer + keyboard accessible. `before`/`after` are image URLs of the SAME size. */
export default function CompareSlider({ before, after, beforeLabel = 'Original', afterLabel = 'Enhanced', className = '', aspect = 1 }) {
  const box = useRef(null)
  const [pos, setPos] = useState(50)
  const dragging = useRef(false)

  const move = useCallback((clientX) => {
    const r = box.current.getBoundingClientRect()
    setPos(Math.min(100, Math.max(0, ((clientX - r.left) / r.width) * 100)))
  }, [])

  return (
    <div
      ref={box}
      style={{ aspectRatio: aspect }}
      className={`relative w-full select-none overflow-hidden rounded-2xl border border-white/10 bg-slate-950 touch-none ${className}`}
      onPointerDown={(e) => { dragging.current = true; e.currentTarget.setPointerCapture(e.pointerId); move(e.clientX) }}
      onPointerMove={(e) => dragging.current && move(e.clientX)}
      onPointerUp={() => (dragging.current = false)}
    >
      {after && <img src={after} alt={afterLabel} draggable={false} className="absolute inset-0 h-full w-full object-fill" />}
      {before && (
        <img src={before} alt={beforeLabel} draggable={false} className="absolute inset-0 h-full w-full object-fill"
          style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }} />
      )}
      <span className="absolute left-3 top-3 rounded-full bg-slate-950/70 px-3 py-1 text-xs font-medium text-slate-200 backdrop-blur">{beforeLabel}</span>
      <span className="absolute right-3 top-3 rounded-full bg-cyan-300/90 px-3 py-1 text-xs font-semibold text-slate-950">{afterLabel}</span>
      <div className="absolute inset-y-0 w-px bg-cyan-200 shadow-[0_0_12px_2px_rgba(103,232,249,.8)]" style={{ left: `${pos}%` }}>
        <button
          role="slider" aria-label="Comparison position" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(pos)}
          onKeyDown={(e) => { if (e.key === 'ArrowLeft') setPos((p) => Math.max(0, p - 4)); if (e.key === 'ArrowRight') setPos((p) => Math.min(100, p + 4)) }}
          className="absolute top-1/2 left-0 grid h-10 w-10 -translate-x-1/2 -translate-y-1/2 cursor-ew-resize place-items-center rounded-full border border-cyan-100/60 bg-slate-950/80 text-cyan-200 backdrop-blur focus-visible:outline-2 focus-visible:outline-cyan-300"
        >
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round"><path d="M9 6l-6 6 6 6M15 6l6 6-6 6" /></svg>
        </button>
      </div>
    </div>
  )
}
