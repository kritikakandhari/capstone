// node frontend/src/lib/compare.test.mjs  — SYNTHETIC inputs (arbitrary numbers) to test the comparison logic only
import assert from 'node:assert'
import { comparePair, pickRuns, PAIRS } from './compare.js'
const run = (experiment, preset, psnr, lpips, extra = {}) => ({ experiment, preset, status: 'succeeded', steps_trained: 2000, created_at: '2026-01-01', is_smoke: preset === 'smoke',
  metrics: { original_gt: { psnr, ssim: 0.5, lpips } }, per_image: [{ name: 'a.png', original_gt: { psnr, ssim: 0.5, lpips } }], ...extra })
let p = pickRuns([run('E1', 'smoke', 20, 0.3), run('E2', 'smoke', 22, 0.2), run('E3', 'smoke', 18, 0.4)])
let [nerf, gs] = PAIRS.map((x) => comparePair(x, p))
assert.equal(nerf.status, 'ok'); assert.equal(nerf.rows[0].winner, 'enhanced'); assert.equal(nerf.rows[2].winner, 'enhanced')   // lower LPIPS wins
assert.equal(gs.status, 'pending'); assert.match(gs.reason, /E4/); assert.equal(gs.rows.length, 0)                              // nothing invented
p = pickRuns([run('E1', 'smoke', 20, 0.3), run('E2', 'full', 22, 0.2, { steps_trained: 30000 })])
assert.equal(comparePair(PAIRS[0], p).status, 'not_comparable')
p = pickRuns([run('E1', 'smoke', 20, 0.3), run('E1', 'full', 25, 0.1), { ...run('E2', 'smoke', 1, 1), status: 'failed' }])
assert.equal(p.E1.preset, 'full'); assert.equal(p.E2, undefined)
p = pickRuns([run('E1', 'smoke', 20, null), run('E2', 'smoke', 21, 0.2)])
assert.equal(comparePair(PAIRS[0], p).rows[2].delta, null)
console.log('compare logic ok')
