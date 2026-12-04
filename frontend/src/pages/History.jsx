import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Trash2 } from 'lucide-react'
import { api } from '../lib/api'
import { useAuth } from '../lib/hooks'
import { Page, PageHeader } from '../components/ui'

export default function History() {
  const { user, ready } = useAuth()
  const [items, setItems] = useState(null)
  const [error, setError] = useState('')
  const load = () => api('/api/projects').then(setItems).catch((e) => setError(e.message))
  useEffect(() => { if (user) load() }, [user])

  const del = async (p) => {
    if (!confirm(`Delete "${p.name}" and its stored images?`)) return
    try { await api(`/api/projects/${p.id}`, { method: 'DELETE' }); load() } catch (e) { setError(e.message) }
  }

  if (!ready) return <Page><div className="skeleton h-40 rounded-2xl" /></Page>
  return (
    <Page>
      <PageHeader eyebrow="Your work" title="Project History">Every enhancement batch and 3D reconstruction you ran, with stored outputs and run metadata.</PageHeader>
      {!user ? (
        <div className="glass p-10 text-center"><p className="text-slate-300">Sign in to see your history.</p><Link to="/login" state={{ from: '/history' }} className="btn-primary mt-5">Sign in</Link></div>
      ) : error ? (
        <p role="alert" className="text-rose-300">{error}</p>
      ) : !items ? (
        <div className="space-y-3">{[0, 1, 2].map((i) => <div key={i} className="skeleton h-20 rounded-2xl" />)}</div>
      ) : items.length === 0 ? (
        <div className="glass p-10 text-center"><p className="text-slate-300">No projects yet.</p><Link to="/enhance" className="btn-primary mt-5">Enhance your first image</Link></div>
      ) : (
        <ul className="space-y-3">
          {items.map((p) => (
            <li key={p.id} className="glass glass-hover flex items-center justify-between gap-4 p-4">
              <Link to={p.kind === 'reconstruct' ? `/reconstruction?r=${p.reconstructions?.[0]?.id}` : p.kind === 'depth' ? `/depth?d=${p.depth?.[0]?.id}` : `/enhance?project=${p.id}`} className="min-w-0 flex-1">
                <p className="truncate font-semibold text-white">{p.name}</p>
                <p className="mt-0.5 text-sm text-slate-400">{new Date(p.created_at).toLocaleString()} · {p.kind === 'depth' ? `Relative depth · ${p.depth?.[0]?.names?.length ?? 0} image${p.depth?.[0]?.names?.length === 1 ? '' : 's'}${p.depth?.[0]?.has_enhanced ? ' + enhanced' : ''}${p.depth?.[0]?.has_gt ? ' · with GT' : ''} · ${p.depth?.[0]?.status}` : p.kind === 'reconstruct' ? `3D reconstruction · ${p.reconstructions?.[0]?.n_inputs} ${p.reconstructions?.[0]?.input_kind === 'video' ? 'video' : 'images'}${p.training?.length ? ` · ${p.training.length} training run${p.training.length === 1 ? '' : 's'} (${[...new Set(p.training.map((t) => t.experiment))].join(', ')})` : ''}` : `${p.n_jobs} image${p.n_jobs === 1 ? '' : 's'}`}</p>
              </Link>
              <div className="hidden gap-2 text-xs sm:flex">
                {p.kind === 'reconstruct' ? (p.reconstructions?.[0]?.readiness && <span className="rounded-full border border-emerald-300/30 px-2.5 py-1 text-emerald-200">{p.reconstructions[0].readiness.level.replace('_', ' ')}</span>) : <span className="rounded-full border border-emerald-300/30 px-2.5 py-1 text-emerald-200">{p.n_done} done</span>}
                {p.kind === 'reconstruct' && p.reconstructions?.[0]?.origin && <span className={`rounded-full border px-2.5 py-1 ${p.reconstructions[0].origin === 'research' ? 'border-amber-300/40 text-amber-200' : 'border-cyan-300/40 text-cyan-200'}`}>{p.reconstructions[0].origin === 'research' ? 'Research benchmark' : 'Your upload'}</span>}
                {p.n_active > 0 && <span className="rounded-full border border-cyan-300/30 px-2.5 py-1 text-cyan-200">{p.n_active} active</span>}
                {(p.n_failed > 0 || p.reconstructions?.[0]?.status === 'failed') && <span className="rounded-full border border-rose-300/30 px-2.5 py-1 text-rose-200">failed</span>}
              </div>
              <button onClick={() => del(p)} aria-label={`Delete ${p.name}`} className="rounded-lg p-2 text-slate-500 transition hover:bg-rose-500/15 hover:text-rose-300"><Trash2 size={17} /></button>
            </li>
          ))}
        </ul>
      )}
    </Page>
  )
}
