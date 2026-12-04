"""Automatic, adaptive, CPU-only underwater image enhancement (classical image processing; NO neural network, NOT DiffWater).

Pipeline (every strength is derived from measurements of THE UPLOADED IMAGE, so a clean image is barely touched and a strongly degraded one is corrected more):
  1. analyse    per-channel robust means, colour-cast type/strength (red loss, green or blue dominance), luminance statistics, haze (dark-channel
                level), noise level, sharpness
  2. red-channel compensation    (Ancuti et al., "Color balance and fusion for underwater image enhancement", TIP 2018) - scaled by measured red loss
  3. adaptive white balance      gray-world on trimmed means, gain-clamped, partial strength, applied in a gamma space
  4. denoise                     non-local means on luminance only when noise is measured to be high (before contrast is amplified)
  5. dehaze                      underwater dark-channel prior (He et al. 2009; UDCP of Drews et al. 2013 uses G/B only), guided-filter-refined
                                 transmission, strength scaled by measured haze
  6. exposure / gamma            luminance-based gamma towards a target mean, highlight-protected
  7. CLAHE on L (LAB)            clip limit and blend scaled by measured contrast deficit
  8. saturation guard            chroma is limited so colours stay natural
  9. controlled sharpening       unsharp mask on luminance with a noise-aware threshold, amount scaled by measured softness
Preserves size and aspect ratio. Memory: float32 working copy only; heavy steps run on a <=1024 px proxy and are upsampled (guided).
Honest limits: classical processing cannot recover detail that is not in the image; it improves colour, contrast and visibility. The optional Real-ESRGAN
step (worker/restore.py:detail_restore) is a learned prior and is applied separately and disclosed."""
import numpy as np
import cv2

MAX_PROXY = 1024


def _lum(x):
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def _trim_mean(ch, lo=1.0, hi=99.0):
    a, b = np.percentile(ch, [lo, hi])
    m = (ch >= a) & (ch <= b)
    return float(ch[m].mean()) if m.any() else float(ch.mean())


def _small(img, side=MAX_PROXY):
    h, w = img.shape[:2]
    f = side / max(h, w)
    return img if f >= 1 else cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)


def _dark_channel(x, r):
    m = x.min(axis=2)
    return cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * r + 1, 2 * r + 1)))


def _guided(I, p, r, eps):
    """Plain guided filter (He et al.) with a gray guide I and input p, both float32 in [0,1]."""
    k = (2 * r + 1, 2 * r + 1)
    mI, mp = cv2.boxFilter(I, -1, k), cv2.boxFilter(p, -1, k)
    cov = cv2.boxFilter(I * p, -1, k) - mI * mp
    var = cv2.boxFilter(I * I, -1, k) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return cv2.boxFilter(a, -1, k) * I + cv2.boxFilter(b, -1, k)


def _tint_guard(x, steps, tag):
    """Keep the magenta/purple axis (LAB a*) of the scene content from drifting: red compensation + gray-world can otherwise give a lavender cast."""
    lab = cv2.cvtColor((np.clip(x, 0, 1) * 255).round().astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    sm = _small(lab, 512)
    mid = (sm[..., 0] > 25) & (sm[..., 0] < 230)
    am = float(np.median(sm[..., 1][mid])) if mid.any() else 128.0
    bm = float(np.median(sm[..., 2][mid])) if mid.any() else 128.0
    target = 127.0 - (max(0.0, 118.0 - bm) * 0.35)      # blue scenes should lean cyan, not violet
    if am > target:
        lab[..., 1] -= (am - target) * 0.9
        x = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
        steps.append(dict(step="tint_guard_" + tag, a_star_shift=round(-(am - target) * 0.9, 2)))
    return x


def analyse(x):
    """x: float32 RGB [0,1]. Returns a dict of measurements (all derived from the image)."""
    s = _small(x, 512)
    m = np.array([_trim_mean(s[..., c]) for c in range(3)])
    R, G, B = m
    lum = _lum(s)
    p1, p50, p99 = np.percentile(lum, [1, 50, 99])
    dc = _dark_channel(s[..., 1:], 7)                  # G/B dark channel (red is attenuated underwater, UDCP)
    gray = cv2.cvtColor((s * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    noise = float(np.median(np.abs(cv2.Laplacian(gray, cv2.CV_32F))) / 0.6745 * 0.2)   # robust Laplacian-based sigma (0-255 scale, rough)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    red_loss = float(np.clip((max(G, B) - R) / (max(G, B) + 1e-6), 0, 1))
    cast_axis = "green" if G > B * 1.08 and G > R * 1.15 else "blue" if B > G * 1.08 and B > R * 1.15 else "neutral"
    return dict(means=[float(v) for v in m], red_loss=red_loss, cast=cast_axis, luminance_mean=float(lum.mean()), luminance_median=float(p50),
                contrast_range=float(p99 - p1), dark_channel_mean=float(dc.mean()), noise_sigma_est=noise, sharpness=sharp,
                dark_fraction=float((lum < 0.12).mean()), saturated_fraction=float((lum > 0.97).mean()))


def enhance(img_rgb_u8: np.ndarray, strength: float = 1.0, sharpen: bool = True):
    """img_rgb_u8: HxWx3 uint8 RGB. strength scales all corrections (0.5 gentle .. 1.5 strong). -> (uint8 RGB, report dict)."""
    x = img_rgb_u8.astype(np.float32) / 255.0
    H, W = x.shape[:2]
    a = analyse(x)
    steps = []
    st = float(np.clip(strength, 0.3, 1.6))

    # 2. red channel compensation (only if red is genuinely depleted)
    R, G, B = a["means"]
    if a["red_loss"] > 0.12:
        alpha = float(np.clip(a["red_loss"] * 0.9, 0, 0.8) * st)
        ref = (G + B * 0.5) / 1.5 if a["cast"] == "green" else G
        x[..., 0] = np.clip(x[..., 0] + alpha * (ref - R) * (1 - x[..., 0]) * x[..., 1], 0, 1)
        steps.append(dict(step="red_compensation", alpha=round(alpha, 3)))

    # 3. adaptive white balance (trimmed gray-world, clamped, partial strength)
    m = np.array([_trim_mean(_small(x, 512)[..., c]) for c in range(3)])
    target = float(np.mean(m))
    gains = np.clip(target / (m + 1e-6), 0.65, 1.5)
    cast_amt = float(np.clip((gains.max() - gains.min()) / 0.8, 0.25, 1.0))     # milder when the image is already balanced
    gains = gains ** (0.7 * cast_amt * min(st, 1.2))
    x = np.clip(x * gains, 0, 1)
    steps.append(dict(step="white_balance", gains=[round(float(g), 3) for g in gains]))
    x = _tint_guard(x, steps, "wb")

    # 4. denoise (luminance only, when noise is measurably high)
    if a["noise_sigma_est"] > 2.0 and H * W <= 2_500_000:
        h = float(np.clip(a["noise_sigma_est"] * 1.2, 2.0, 7.0))
        ycc = cv2.cvtColor((x * 255).round().astype(np.uint8), cv2.COLOR_RGB2YCrCb)
        ycc[..., 0] = cv2.fastNlMeansDenoising(ycc[..., 0], None, h, 5, 15)
        x = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB).astype(np.float32) / 255.0
        steps.append(dict(step="denoise_nlm", h=round(h, 2)))

    # 5. dehaze (underwater dark channel prior; strength from measured haze)
    s = _small(x)
    dcm = a["dark_channel_mean"]
    omega = float(np.clip((dcm - 0.10) * 2.6, 0, 0.8) * st)
    if omega > 0.08:
        dc = _dark_channel(s[..., 1:], 7)
        n = max(1, int(dc.size * 0.001)); idx = np.argpartition(dc.ravel(), -n)[-n:]
        flat = s.reshape(-1, 3)[idx]
        A = np.clip(np.median(flat, axis=0), 0.35, 0.95)
        tr = 1 - omega * _dark_channel((s / A)[..., 1:], 7)
        gray = _lum(s).astype(np.float32)
        tr = np.clip(_guided(gray, tr.astype(np.float32), 30, 1e-3), 0.3, 1.0)
        tr = cv2.resize(tr, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
        x = np.clip((x - A) / tr + A, 0, 1)
        steps.append(dict(step="dehaze_udcp", omega=round(omega, 3), airlight=[round(float(v), 3) for v in A]))

    # 6. exposure / gamma + gentle percentile stretch on luminance
    lum = _lum(x)
    mean = float(lum.mean())
    tgt = 0.47
    gamma = float(np.clip(np.log(tgt) / np.log(np.clip(mean, 0.03, 0.97)), 0.62, 1.25))
    gamma = 1 + (gamma - 1) * min(st, 1.3)
    if abs(gamma - 1) > 0.04:
        x = np.clip(x, 1e-4, 1) ** gamma
        steps.append(dict(step="gamma", gamma=round(gamma, 3)))
    lum = _lum(x)
    lo, hi = np.percentile(lum, [0.5, 99.7])
    if hi - lo < 0.9:
        lo2, hi2 = lo * 0.8, min(1.0, hi + (1 - hi) * 0.4)         # partial stretch: never push to full range
        sc = (lum - lo2) / max(hi2 - lo2, 1e-3)
        new = np.clip(sc, 0, 1)
        x = np.clip(x * (new / (lum + 1e-4))[..., None], 0, 1)
        steps.append(dict(step="stretch", low=round(float(lo2), 3), high=round(float(hi2), 3)))

    # 7. CLAHE on L (only as much as the contrast deficit calls for)
    lab = cv2.cvtColor((x * 255).round().astype(np.uint8), cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    deficit = float(np.clip(1.0 - (np.percentile(L, 99) - np.percentile(L, 1)) / 230.0, 0, 1))
    clip = float(np.clip(1.4 + 3.0 * deficit, 1.4, 3.6) * min(st, 1.3))
    blend = float(np.clip(0.45 + 0.5 * deficit, 0.4, 0.9) * min(st, 1.2))
    tiles = int(np.clip(round(max(H, W) / 160), 4, 10))
    Lc = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(L)
    lab[..., 0] = np.clip(L.astype(np.float32) * (1 - blend) + Lc.astype(np.float32) * blend, 0, 255).round().astype(np.uint8)
    x = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
    steps.append(dict(step="clahe", clip=round(clip, 2), blend=round(blend, 2), tiles=tiles))

    # 8. saturation guard (keep colours natural)
    lab = cv2.cvtColor((x * 255).round().astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    cm = float(np.percentile(chroma, 95))
    LIM = 62.0
    if cm > LIM:
        f = LIM / cm
        lab[..., 1] = 128 + (lab[..., 1] - 128) * f; lab[..., 2] = 128 + (lab[..., 2] - 128) * f
        x = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
        steps.append(dict(step="saturation_limit", factor=round(f, 3)))

    x = _tint_guard(x, steps, "final")
    lab = cv2.cvtColor((np.clip(x, 0, 1) * 255).round().astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    hl = np.clip((lab[..., 0] - 215.0) / 35.0, 0, 1)[..., None]          # bright highlights (lamps, glare) keep no coloured fringe
    if float(hl.max()) > 0:
        lab[..., 1:] = 128 + (lab[..., 1:] - 128) * (1 - 0.85 * hl)
        x = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0

    # 9. controlled sharpening (luminance only; skipped for noisy images; amount from measured softness)
    if sharpen:
        soft = float(np.clip(1.0 - a["sharpness"] / 900.0, 0.15, 1.0))
        amt = float(np.clip(0.35 + 0.9 * soft, 0.35, 1.1) * min(st, 1.2) * (0.5 if a["noise_sigma_est"] > 4 else 1.0))
        sigma = 1.2 if max(H, W) < 1400 else 1.8
        ycc = cv2.cvtColor((x * 255).round().astype(np.uint8), cv2.COLOR_RGB2YCrCb).astype(np.float32)
        Y = ycc[..., 0]
        bl = cv2.GaussianBlur(Y, (0, 0), sigma)
        d = Y - bl
        thr = max(1.5, a["noise_sigma_est"] * 1.0)
        d = np.where(np.abs(d) < thr, 0, d - np.sign(d) * thr)            # soft threshold: no noise amplification
        ycc[..., 0] = np.clip(Y + amt * np.clip(d, -25, 25), 0, 255)       # clipped detail gain: no halos
        x = cv2.cvtColor(ycc.round().astype(np.uint8), cv2.COLOR_YCrCb2RGB).astype(np.float32) / 255.0
        steps.append(dict(step="unsharp", amount=round(amt, 3), sigma=sigma, threshold=round(thr, 2)))

    out = (np.clip(x, 0, 1) * 255).round().astype(np.uint8)
    rep = dict(pipeline="adaptive_classical_cpu", model=None, analysis={k: (round(v, 4) if isinstance(v, float) else v) for k, v in a.items() if k != "means"} | dict(channel_means_rgb=[round(v, 4) for v in a["means"]]),
               steps=steps, strength=st)
    return out, rep
