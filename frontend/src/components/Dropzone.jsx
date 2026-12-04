import { useRef, useState } from 'react'
import { ImagePlus, X } from 'lucide-react'

export const ACCEPT = ['image/jpeg', 'image/png', 'image/webp', 'image/bmp']

/** Drag-and-drop multi-image picker with thumbnails. Client checks are convenience only; the server validates again. */
export default function Dropzone({ files, setFiles, maxFiles = 8, maxMb = 10, disabled }) {
  const input = useRef(null)
  const [over, setOver] = useState(false)
  const [warn, setWarn] = useState('')

  const add = (list) => {
    const next = [...files]
    const problems = []
    for (const f of list) {
      if (!ACCEPT.includes(f.type)) { problems.push(`${f.name}: unsupported type`); continue }
      if (f.size > maxMb * 2 ** 20) { problems.push(`${f.name}: over ${maxMb} MB`); continue }
      if (next.length >= maxFiles) { problems.push(`Only ${maxFiles} images per batch`); break }
      next.push(Object.assign(f, { _preview: URL.createObjectURL(f) }))
    }
    setWarn(problems.join(' · '))
    setFiles(next)
  }
  const remove = (i) => { URL.revokeObjectURL(files[i]._preview); setFiles(files.filter((_, k) => k !== i)) }

  return (
    <div>
      <div
        role="button" tabIndex={0} aria-label="Add underwater images"
        onClick={() => !disabled && input.current.click()}
        onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && !disabled && input.current.click()}
        onDragOver={(e) => { e.preventDefault(); setOver(true) }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); if (!disabled) add([...e.dataTransfer.files]) }}
        className={`group grid cursor-pointer place-items-center rounded-2xl border-2 border-dashed px-6 py-12 text-center transition
          ${over ? 'border-cyan-300 bg-cyan-300/10' : 'border-white/15 bg-white/[0.03] hover:border-cyan-300/50 hover:bg-white/[0.06]'} ${disabled ? 'opacity-50' : ''}`}
      >
        <div>
          <div className="mx-auto mb-4 grid h-14 w-14 place-items-center rounded-2xl bg-gradient-to-br from-cyan-300/20 to-teal-300/10 text-cyan-200 ring-1 ring-cyan-200/20 transition group-hover:scale-105">
            <ImagePlus size={26} />
          </div>
          <p className="font-display text-lg text-slate-100">Drop underwater images here</p>
          <p className="mt-1 text-sm text-slate-400">or click to browse · JPEG, PNG, WebP, BMP · up to {maxFiles} images, {maxMb} MB each</p>
        </div>
        <input ref={input} type="file" multiple accept={ACCEPT.join(',')} hidden
          onChange={(e) => { add([...e.target.files]); e.target.value = '' }} />
      </div>
      {warn && <p role="alert" className="mt-2 text-sm text-amber-300">{warn}</p>}
      {files.length > 0 && (
        <ul className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
          {files.map((f, i) => (
            <li key={f.name + i} className="glass group relative overflow-hidden p-1.5">
              <img src={f._preview} alt={f.name} className="aspect-square w-full rounded-xl object-cover" />
              <p className="truncate px-1 pt-1.5 text-xs text-slate-400">{f.name}</p>
              {!disabled && (
                <button onClick={() => remove(i)} aria-label={`Remove ${f.name}`}
                  className="absolute right-2.5 top-2.5 grid h-7 w-7 place-items-center rounded-full bg-slate-950/80 text-slate-200 opacity-0 transition hover:bg-rose-500 group-hover:opacity-100 focus-visible:opacity-100">
                  <X size={14} />
                </button>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
