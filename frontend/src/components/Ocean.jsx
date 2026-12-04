// Fixed, non-interactive underwater backdrop: drifting caustic light + rising bubbles.
const bubbles = Array.from({ length: 16 }, (_, i) => ({
  left: `${(i * 37 + 11) % 100}%`, size: 3 + ((i * 7) % 9), dur: 14 + ((i * 5) % 16), delay: -((i * 3) % 18),
}))

export default function Ocean() {
  return (
    <div aria-hidden className="pointer-events-none fixed inset-0 -z-10 overflow-hidden">
      <div className="absolute -top-1/3 left-[-10%] h-[80vh] w-[70vw] rounded-full bg-cyan-400/15 blur-[110px] animate-drift" />
      <div className="absolute top-1/4 right-[-15%] h-[70vh] w-[60vw] rounded-full bg-teal-400/10 blur-[120px] animate-drift [animation-delay:-6s] [animation-direction:alternate-reverse]" />
      <div className="absolute inset-0 opacity-[0.07]" style={{ backgroundImage: 'repeating-linear-gradient(100deg, transparent 0 80px, rgba(165,243,252,.9) 80px 82px)', maskImage: 'linear-gradient(to bottom, black, transparent 70%)' }} />
      {bubbles.map((b, i) => (
        <span key={i} className="absolute bottom-[-20px] rounded-full border border-cyan-200/40 bg-cyan-200/10"
          style={{ left: b.left, width: b.size, height: b.size, animation: `bubble ${b.dur}s linear ${b.delay}s infinite` }} />
      ))}
    </div>
  )
}
