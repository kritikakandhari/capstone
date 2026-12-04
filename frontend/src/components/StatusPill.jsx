import { useSystemStatus } from '../lib/hooks'

const TONE = {
  ready: ['bg-emerald-400', 'text-emerald-200', 'border-emerald-300/30'],
  loading: ['bg-slate-400', 'text-slate-300', 'border-white/10'],
  down: ['bg-amber-400', 'text-amber-200', 'border-amber-300/30'],
}

export default function StatusPill({ compact = false }) {
  const { status, error } = useSystemStatus()
  let tone = 'loading', label = 'Checking GPU…'
  if (error) { tone = 'down'; label = 'API offline' }
  else if (status) {
    if (status.ready && status.state === 'unverified') { tone = 'down'; label = 'Kaggle GPU: not yet verified' }
    else if (status.ready) { tone = 'ready'; label = status.gpu ? `GPU ready · ${status.gpu}` : 'CPU enhancement (~2.4 h/image)' }
    else { tone = 'down'; label = `GPU ${String(status.state || 'unavailable').replace('_', ' ')}` }
  }
  const [dot, text, border] = TONE[tone]
  return (
    <span title={error || status?.message || ''} className={`inline-flex items-center gap-2 rounded-full border ${border} bg-white/5 px-3 py-1 text-xs ${text}`}>
      <span className={`h-2 w-2 rounded-full ${dot} ${tone === 'ready' ? 'shadow-[0_0_10px_2px_rgba(52,211,153,.7)]' : ''}`} />
      {compact ? (tone === 'ready' ? 'GPU' : status?.state === 'unverified' ? 'GPU ?' : 'GPU off') : label}
    </span>
  )
}
