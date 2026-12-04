import { Link } from 'react-router-dom'

export function PageHeader({ eyebrow, title, children }) {
  return (
    <div className="mb-8 animate-rise">
      {eyebrow && <p className="label-sm mb-2">{eyebrow}</p>}
      <h1 className="text-3xl font-semibold text-white sm:text-4xl">{title}</h1>
      {children && <p className="mt-3 max-w-3xl text-slate-400">{children}</p>}
    </div>
  )
}

export const Page = ({ children, className = '' }) => (
  <div className={`mx-auto max-w-7xl px-4 py-10 sm:px-6 ${className}`}>{children}</div>
)

export function Stat({ label, value, hint }) {
  return (
    <div className="glass p-5">
      <p className="label-sm">{label}</p>
      <p className="mt-2 font-display text-3xl font-semibold text-white">{value ?? '—'}</p>
      {hint && <p className="mt-1 text-xs text-slate-500">{hint}</p>}
    </div>
  )
}

export function NotFound() {
  return (
    <Page>
      <PageHeader eyebrow="404" title="Page not found">That address does not exist. Use the navigation above.</PageHeader>
      <Link to="/" className="btn-ghost">Back to home</Link>
    </Page>
  )
}
