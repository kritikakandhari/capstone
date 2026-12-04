/** Grouped bars (raw vs enhanced) for one metric across methods. Pure SVG; values labelled, not colour-only; axis starts at 0. */
export default function BarPair({ metric, groups }) {
  const vals = groups.flatMap((g) => [g.raw, g.enhanced]).filter((v) => v != null)
  if (!vals.length) return <p className="text-sm text-slate-500">{metric.label}: no data</p>
  const max = Math.max(...vals) * 1.15 || 1
  const W = 300, H = 150, pad = 24, bw = 34
  const gw = (W - pad) / groups.length
  const bar = (v, x, fill, who) => v == null ? <text key={who} x={x + bw / 2} y={H - 28} textAnchor="middle" className="fill-slate-500" fontSize="9">n/a</text> : (
    <g key={who}><rect x={x} y={H - 20 - (v / max) * (H - 44)} width={bw} height={(v / max) * (H - 44)} rx="3" className={fill} />
      <text x={x + bw / 2} y={H - 24 - (v / max) * (H - 44)} textAnchor="middle" className="fill-slate-200" fontSize="10">{v.toFixed(metric.d)}</text></g>)
  return (
    <figure>
      <figcaption className="mb-1 text-xs uppercase text-slate-400">{metric.label}{metric.unit && ` (${metric.unit})`} · {metric.better} is better</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${metric.label}: raw vs enhanced`} className="w-full max-w-sm">
        <line x1={pad} x2={W} y1={H - 20} y2={H - 20} className="stroke-white/20" />
        {groups.map((g, i) => {
          const x0 = pad + i * gw + (gw - 2 * bw - 6) / 2
          return <g key={g.label}>{bar(g.raw, x0, 'fill-slate-400', 'r')}{bar(g.enhanced, x0 + bw + 6, 'fill-cyan-300', 'e')}
            <text x={pad + i * gw + gw / 2} y={H - 6} textAnchor="middle" className="fill-slate-400" fontSize="10">{g.label}</text></g>
        })}
      </svg>
    </figure>
  )
}
