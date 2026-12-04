import { useState } from 'react'
import ErrorBoundary from './ErrorBoundary'
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'
import { Menu, X, LogOut } from 'lucide-react'
import Ocean from './Ocean'
import { useAuth } from '../lib/hooks'

export const NAV = [
  ['/enhance', 'Enhancement'],
  ['/reconstruction', '3D Reconstruction'],
  ['/viewer', 'Viewer'],
  ['/depth', 'Depth'],
  ['/compare', 'Comparison'],
  ['/research', 'Reports'],
  ['/dashboard', 'Research'],
  ['/history', 'History'],
  ['/about', 'Methodology'],
]

export function Logo({ size = 30 }) {
  return (
    <span className="inline-flex items-center gap-2.5">
      <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden>
        <defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor="#67e8f9" /><stop offset="1" stopColor="#14b8a6" /></linearGradient></defs>
        <rect width="32" height="32" rx="9" fill="#06182b" stroke="rgba(103,232,249,.35)" />
        <path d="M5 17c3-4 5-4 8 0s5 4 8 0 4-3 6-1" fill="none" stroke="url(#lg)" strokeWidth="2.6" strokeLinecap="round" />
        <path d="M5 23c3-4 5-4 8 0s5 4 8 0 4-3 6-1" fill="none" stroke="url(#lg)" strokeWidth="2.6" strokeLinecap="round" opacity=".5" />
        <circle cx="22" cy="9" r="2.4" fill="#67e8f9" />
      </svg>
      <span className="font-display text-lg font-semibold tracking-tight text-white">Aqua<span className="text-cyan-300">Recon</span> <span className="text-slate-400 font-normal">AI</span></span>
    </span>
  )
}

export default function Layout() {
  const [open, setOpen] = useState(false)
  const { user, logout } = useAuth()
  const { pathname } = useLocation()
  const link = ({ isActive }) =>
    `rounded-lg px-3 py-1.5 text-sm transition ${isActive ? 'bg-cyan-300/15 text-cyan-100' : 'text-slate-300 hover:bg-white/5 hover:text-white'}`
  return (
    <div className="flex min-h-screen flex-col">
      <Ocean />
      <header className="sticky top-0 z-40 border-b border-white/10 bg-abyss/70 backdrop-blur-xl">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-4 px-4 sm:px-6">
          <Link to="/" aria-label="AquaRecon AI home"><Logo /></Link>
          <nav className="hidden items-center gap-0.5 xl:flex" aria-label="Main">
            {NAV.map(([to, label]) => <NavLink key={to} to={to} className={link}>{label}</NavLink>)}
          </nav>
          <div className="flex items-center gap-3">
            {user ? (
              <button onClick={logout} className="btn-ghost !px-3 !py-1.5" title={user.email}><LogOut size={15} /><span className="hidden sm:inline">Sign out</span></button>
            ) : (
              <Link to="/login" className="btn-primary !px-4 !py-1.5">Sign in</Link>
            )}
            <button className="xl:hidden btn-ghost !px-2.5 !py-2" aria-label="Menu" aria-expanded={open} onClick={() => setOpen(!open)}>{open ? <X size={18} /> : <Menu size={18} />}</button>
          </div>
        </div>
        {open && (
          <nav className="xl:hidden border-t border-white/10 bg-abyss/95 px-4 py-3" aria-label="Mobile">
            <div className="grid grid-cols-2 gap-1">
              {NAV.map(([to, label]) => <NavLink key={to} to={to} className={link} onClick={() => setOpen(false)}>{label}</NavLink>)}
            </div>
          </nav>
        )}
      </header>
      <main className="flex-1"><ErrorBoundary key={pathname}><Outlet /></ErrorBoundary></main>
      <footer className="border-t border-white/10 py-8 text-center text-xs text-slate-500">
        AquaRecon AI · Diffusion-Enhanced Neural Radiance Fields for Underwater 3D Reconstruction · University capstone research prototype
      </footer>
    </div>
  )
}
