import { Component } from 'react'

/** Keeps one broken page (e.g. a viewer crash) from blanking the whole app. */
export default class ErrorBoundary extends Component {
  state = { error: null }
  static getDerivedStateFromError(error) { return { error } }
  render() {
    if (!this.state.error) return this.props.children
    return (
      <div role="alert" className="mx-auto my-16 max-w-xl rounded-2xl border border-rose-300/30 p-8 text-center">
        <p className="text-lg font-semibold text-white">Something went wrong on this page</p>
        <p className="mt-2 text-sm text-slate-400">{String(this.state.error.message || this.state.error)}</p>
        <button className="btn-primary mt-5" onClick={() => { this.setState({ error: null }); location.reload() }}>Reload</button>
      </div>
    )
  }
}
