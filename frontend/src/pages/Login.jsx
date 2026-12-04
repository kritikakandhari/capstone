import { useState } from 'react'
import { Navigate, useLocation, useNavigate } from 'react-router-dom'
import { Loader2 } from 'lucide-react'
import { useAuth } from '../lib/hooks'
import { Logo } from '../components/Layout'

export default function Login() {
  const { user, authenticate } = useAuth()
  const nav = useNavigate()
  const from = useLocation().state?.from || '/enhance'
  const [mode, setMode] = useState('login')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  if (user) return <Navigate to={from} replace />

  const submit = async (e) => {
    e.preventDefault(); setErr(''); setBusy(true)
    try { await authenticate(mode, email, password); nav(from, { replace: true }) } catch (e2) { setErr(e2.message) } finally { setBusy(false) }
  }
  return (
    <div className="mx-auto grid min-h-[70vh] max-w-md place-items-center px-4 py-12">
      <form onSubmit={submit} className="glass w-full animate-rise p-8">
        <div className="mb-6 flex justify-center"><Logo size={36} /></div>
        <h1 className="text-center text-2xl font-semibold text-white">{mode === 'login' ? 'Welcome back' : 'Create your account'}</h1>
        <div className="mt-6 space-y-4">
          <label className="block"><span className="label-sm">Email</span><input className="input mt-1.5" type="email" autoComplete="email" required value={email} onChange={(e) => setEmail(e.target.value)} /></label>
          <label className="block"><span className="label-sm">Password</span><input className="input mt-1.5" type="password" required minLength={10} maxLength={128} autoComplete={mode === 'login' ? 'current-password' : 'new-password'} value={password} onChange={(e) => setPassword(e.target.value)} />{mode === 'register' && <span className="mt-1 block text-xs text-slate-500">At least 10 characters.</span>}</label>
        </div>
        {err && <p role="alert" className="mt-4 rounded-xl border border-rose-400/30 bg-rose-400/10 p-3 text-sm text-rose-200">{err}</p>}
        <button className="btn-primary mt-6 w-full" disabled={busy}>{busy && <Loader2 className="animate-spin" size={16} />}{mode === 'login' ? 'Sign in' : 'Create account'}</button>
        <p className="mt-5 text-center text-sm text-slate-400">
          {mode === 'login' ? 'New here?' : 'Already registered?'}{' '}
          <button type="button" className="text-cyan-300 hover:underline" onClick={() => { setMode(mode === 'login' ? 'register' : 'login'); setErr('') }}>{mode === 'login' ? 'Create an account' : 'Sign in'}</button>
        </p>
      </form>
    </div>
  )
}
