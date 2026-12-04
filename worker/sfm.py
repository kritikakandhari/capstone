"""Structure-from-Motion pipeline: input zip -> (frame extraction) -> COLMAP -> poses, sparse cloud, stats, readiness.
Pure CPU. Runs inside the GPU worker (production) or in-process (local CPU preprocessing). Nothing here fabricates results:
every pose/point/statistic is parsed from the COLMAP model that was actually produced."""
import threading
import hashlib, io, json, math, os, re, shutil, subprocess, sys, time, zipfile
from pathlib import Path

ROOT = Path(os.environ.get("AQUA_ROOT", Path(__file__).resolve().parents[1]))
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

DEFAULTS = dict(
    fps=2.0,                 # target frame rate when sampling video
    max_frames=120,          # cap on frames kept from a video (uniform subsample beyond this)
    blur_rel=0.6,            # reject frames whose sharpness < blur_rel * median sharpness of all windows
    min_sharpness=5.0,       # absolute floor (variance of Laplacian on <=960px grayscale)
    dedupe_diff=3.0,         # reject frame if mean |diff| (0-255, 64px thumb) to last kept frame is below this
    camera_model="SIMPLE_RADIAL",
    single_camera="auto",    # auto: one shared camera if all images have the same size
    matcher="auto",          # auto: sequential for video, exhaustive for image sets
    sequential_overlap=10,
    max_image_size=1600,     # COLMAP SIFT max image side (does not modify stored images)
    max_num_features=8192,
    timeout_min=90,
    # readiness thresholds (engineering heuristics, reported transparently with each check)
    min_registered=20, min_reg_rate=0.8, max_reproj_px=1.5, min_points=1000, min_track_len=3.0,
)


from .proc import ProcCancelled, ProcError, run_monitored


class SfmCancelled(ProcCancelled):
    pass


class SfmError(ProcError):
    pass


# ------------------------------------------------------------------ COLMAP binary
def find_colmap():
    for c in (os.environ.get("COLMAP_BIN"), shutil.which("colmap"), ROOT / "tools/colmap/bin/colmap.exe",
              ROOT / "tools/colmap/bin/colmap"):
        if c and Path(str(c)).exists():
            return str(c)
        if c and shutil.which(str(c)):
            return shutil.which(str(c))
    try:                                    # no COLMAP executable: use the official pycolmap bindings through worker/colmap_cli.py (CPU only)
        import importlib.util
        if importlib.util.find_spec("pycolmap"):
            return "pycolmap"
    except Exception:
        pass
    return None


def colmap_cmd(binary):
    """Command prefix for `binary` (a path, or the 'pycolmap' sentinel)."""
    return [sys.executable, str(Path(__file__).resolve().with_name("colmap_cli.py"))] if binary == "pycolmap" else [binary]


def colmap_info(binary=None):
    binary = binary or find_colmap()
    if not binary:
        return dict(available=False, message="COLMAP binary not found (set COLMAP_BIN or install colmap).")
    try:
        out = subprocess.run([*colmap_cmd(binary), "help"], capture_output=True, text=True, timeout=30).stdout.splitlines()[0]
    except Exception as e:
        return dict(available=False, message=f"COLMAP failed to start: {e}")
    return dict(available=True, binary=binary, version=out.strip(), gpu="without GPU" not in out)


# ------------------------------------------------------------------ image helpers
def _sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _gray_small(img_bgr, side=960):
    import cv2
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    s = side / max(g.shape)
    return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g


def sharpness(img_bgr):
    import cv2
    return float(cv2.Laplacian(_gray_small(img_bgr), cv2.CV_64F).var())


def probe_image(p):
    """Size + EXIF summary without modifying the file."""
    from PIL import Image
    with Image.open(p) as im:
        ex = {}
        try:
            e = im.getexif()
            sub = e.get_ifd(0x8769) if hasattr(e, "get_ifd") else {}
            ex = dict(make=e.get(271), model=e.get(272), orientation=e.get(274),
                      focal_mm=float(sub[0x920A]) if 0x920A in sub else None,
                      focal_35mm=float(sub[0xA405]) if 0xA405 in sub else None)
        except Exception:
            pass
        return im.width, im.height, {k: v for k, v in ex.items() if v is not None}


# ------------------------------------------------------------------ input unpacking
def unpack_zip(zip_path, dest, max_total=3 * 2**30):
    """Safe extraction: flatten names, whitelist extensions, guard zip bombs. Files are copied byte-for-byte."""
    dest.mkdir(parents=True, exist_ok=True)
    kind, seen, written = None, set(), []
    with zipfile.ZipFile(zip_path) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        if sum(i.file_size for i in infos) > max_total:
            raise SfmError("Archive is too large when unpacked")
        for i in infos:
            name = Path(i.filename).name
            ext = Path(name).suffix.lower()
            k = "image" if ext in IMG_EXT else "video" if ext in VIDEO_EXT else None
            if not k:
                continue
            if kind and kind != k:
                raise SfmError("Upload contains both images and video; send one or the other")
            kind = k
            if name in seen:
                raise SfmError(f"Duplicate file name: {name}")
            seen.add(name)
            with z.open(i) as src, open(dest / name, "wb") as dst:
                shutil.copyfileobj(src, dst)
            written.append(name)
    if not written:
        raise SfmError("No supported images or video found in upload")
    if kind == "video" and len(written) != 1:
        raise SfmError("Send exactly one video")
    return kind, sorted(written)


def prepare_images(raw_dir, images_dir, names, cancelled=None):
    """Image set: keep every user image unchanged; reject only byte-identical duplicates. Blur is reported, not removed."""
    import cv2, numpy as np
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest, rejected, hashes = [], [], {}
    for n, name in enumerate(names):
        if cancelled and cancelled():
            raise SfmCancelled()
        p = raw_dir / name
        h = _sha256(p)
        if h in hashes:
            rejected.append(dict(name=name, reason=f"byte-identical duplicate of {hashes[h]}"))
            continue
        hashes[h] = name
        try:
            w, hh, ex = probe_image(p)
        except Exception:
            rejected.append(dict(name=name, reason="unreadable image"))
            continue
        img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        shutil.copyfile(p, images_dir / name)
        manifest.append(dict(name=name, width=w, height=hh, bytes=p.stat().st_size, sha256=h,
                             sharpness=round(sharpness(img), 2) if img is not None else None, exif=ex))
    return manifest, rejected


def extract_frames(video, images_dir, prm, progress=None, cancelled=None):
    """Sample the sharpest frame in each 1/fps window, then reject blurry and near-duplicate frames."""
    import cv2, numpy as np
    images_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SfmError("Could not open video (unsupported codec?)")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = max(1, int(round(src_fps / max(prm["fps"], 0.05))))
    tmp = images_dir.parent / "_cand"
    tmp.mkdir(exist_ok=True)
    cands, best, idx, n_read = [], None, 0, 0

    def flush(b):
        k = len(cands)
        fn = tmp / f"c{k:05d}.jpg"
        cv2.imwrite(str(fn), b["frame"], [cv2.IMWRITE_JPEG_QUALITY, 95])
        th = cv2.resize(cv2.cvtColor(b["frame"], cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype("float32")
        cands.append(dict(file=fn, src_frame=b["i"], time_s=round(b["i"] / src_fps, 3), sharp=b["s"], thumb=th))

    while True:
        ok, frame = cap.read()  # OpenCV applies rotation metadata, so frames are upright
        if not ok:
            break
        n_read += 1
        if cancelled and cancelled():
            raise SfmCancelled()
        s = sharpness(frame)
        if best is None or s > best["s"]:
            best = dict(frame=frame, s=s, i=idx)
        idx += 1
        if idx % stride == 0:
            flush(best); best = None
            if progress and total:
                progress(min(1.0, idx / total))
    if best is not None:
        flush(best)
    cap.release()
    if not cands:
        raise SfmError("No frames could be decoded from the video")
    med = float(np.median([c["sharp"] for c in cands]))
    thr = max(prm["min_sharpness"], prm["blur_rel"] * med)
    kept, rej_blur, rej_dup, last = [], 0, 0, None
    for c in cands:
        if c["sharp"] < thr:
            rej_blur += 1
            continue
        if last is not None and float(np.abs(c["thumb"] - last).mean()) < prm["dedupe_diff"]:
            rej_dup += 1
            continue
        kept.append(c); last = c["thumb"]
    dropped_cap = 0
    if len(kept) > prm["max_frames"]:
        sel = np.linspace(0, len(kept) - 1, prm["max_frames"]).round().astype(int)
        dropped_cap = len(kept) - len(sel)
        kept = [kept[i] for i in sel]
    manifest = []
    for n, c in enumerate(kept, 1):
        name = f"frame_{n:05d}.jpg"
        shutil.move(str(c["file"]), images_dir / name)
        manifest.append(dict(name=name, width=vw, height=vh, src_frame=c["src_frame"], time_s=c["time_s"],
                             sharpness=round(c["sharp"], 2), bytes=(images_dir / name).stat().st_size))
    shutil.rmtree(tmp, ignore_errors=True)
    rep = dict(video=dict(fps=round(src_fps, 3), frames_decoded=n_read, width=vw, height=vh,
                          duration_s=round(n_read / src_fps, 2)),
               stride=stride, windows=len(cands), median_sharpness=round(med, 2), blur_threshold=round(thr, 2),
               rejected_blur=rej_blur, rejected_duplicate=rej_dup, dropped_for_cap=dropped_cap, kept=len(manifest),
               note="Frames are re-encoded as JPEG (quality 95); frame pixels are otherwise unmodified.")
    return manifest, rep


# ------------------------------------------------------------------ COLMAP runner
def run_colmap(args, log, cancelled, timeout_s, on_line=None, tick=0.5, label="COLMAP", **kw):
    """Run a COLMAP command via the shared monitored runner (cancel, active-time timeout, heartbeat, closed stdin).
    Errors are re-raised as SfmError/SfmCancelled so existing callers are unchanged."""
    try:
        run_monitored(args, log, cancelled, timeout_s, on_line, label=label, tick=tick, **kw)
    except ProcCancelled:
        raise SfmCancelled()
    except ProcError as e:
        raise SfmError(str(e)) from None


# ------------------------------------------------------------------ model parsing
def _qvec2rot(q):
    w, x, y, z = q
    return [[1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y],
            [2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
            [2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y]]


def read_text_model(d):
    """Parse COLMAP TXT model -> cameras, images (with poses), points."""
    cams, imgs, pts = {}, [], []
    for ln in (d / "cameras.txt").read_text().splitlines():
        if ln and not ln.startswith("#"):
            t = ln.split()
            cams[int(t[0])] = dict(camera_id=int(t[0]), model=t[1], width=int(t[2]), height=int(t[3]), params=[float(v) for v in t[4:]])
    lines = [l for l in (d / "images.txt").read_text().splitlines() if not l.startswith("#")]
    for a, b in zip(lines[0::2], lines[1::2]):
        t = a.split()
        q, tv = [float(v) for v in t[1:5]], [float(v) for v in t[5:8]]
        R = _qvec2rot(q)
        C = [-sum(R[r][c] * tv[r] for r in range(3)) for c in range(3)]  # camera centre = -R^T t
        n2d = b.split()
        n_obs = sum(1 for v in n2d[2::3] if v != "-1")
        imgs.append(dict(image_id=int(t[0]), name=t[9], camera_id=int(t[8]), qvec_wxyz=q, tvec=tv, center=C,
                         c2w=[[R[0][0], R[1][0], R[2][0], C[0]], [R[0][1], R[1][1], R[2][1], C[1]],
                              [R[0][2], R[1][2], R[2][2], C[2]], [0, 0, 0, 1]], n_points3d=n_obs))
    for ln in (d / "points3D.txt").read_text().splitlines():
        if ln and not ln.startswith("#"):
            t = ln.split()
            pts.append((float(t[1]), float(t[2]), float(t[3]), int(t[4]), int(t[5]), int(t[6]), float(t[7]), (len(t) - 8) // 2))
    return cams, imgs, pts


def model_stats(imgs, pts, n_input):
    import statistics as st
    err = [p[6] for p in pts]
    trk = [p[7] for p in pts]
    npi = [i["n_points3d"] for i in imgs]
    return dict(images_input=n_input, images_registered=len(imgs),
                registration_rate=round(len(imgs) / n_input, 4) if n_input else 0.0, points3d=len(pts),
                mean_reprojection_error_px=round(sum(err) / len(err), 4) if err else None,
                median_reprojection_error_px=round(st.median(err), 4) if err else None,
                mean_track_length=round(sum(trk) / len(trk), 3) if trk else None,
                median_track_length=st.median(trk) if trk else None, observations=sum(trk),
                points_per_image_min=min(npi) if npi else None, points_per_image_median=st.median(npi) if npi else None)


def assess(stats, prm):
    """Reconstruction-readiness verdict with every check shown. Thresholds are engineering heuristics, not guarantees."""
    def chk(name, val, ok, rule):
        return dict(check=name, value=val, rule=rule, passed=bool(ok) if val is not None else False)
    s = stats
    checks = [
        chk("registered images", s["images_registered"], s["images_registered"] >= prm["min_registered"], f">= {prm['min_registered']}"),
        chk("registration rate", s["registration_rate"], s["registration_rate"] >= prm["min_reg_rate"], f">= {prm['min_reg_rate']}"),
        chk("mean reprojection error (px)", s["mean_reprojection_error_px"], (s["mean_reprojection_error_px"] or 99) <= prm["max_reproj_px"], f"<= {prm['max_reproj_px']}"),
        chk("sparse points", s["points3d"], s["points3d"] >= prm["min_points"], f">= {prm['min_points']}"),
        chk("mean track length", s["mean_track_length"], (s["mean_track_length"] or 0) >= prm["min_track_len"], f">= {prm['min_track_len']}"),
    ]
    failed = [c for c in checks if not c["passed"]]
    if not failed:
        level = "ready"
    elif s["images_registered"] >= 12 and s["registration_rate"] >= 0.6 and (s["mean_reprojection_error_px"] or 99) <= 2.5:
        level = "marginal"
    else:
        level = "not_ready"
    return dict(level=level, checks=checks, reasons=[f"{c['check']}: {c['value']} (need {c['rule']})" for c in failed])


# ------------------------------------------------------------------ artifacts
def write_ply(path, pts):
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty float error\nend_header\n")
        for p in pts:
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {p[3]} {p[4]} {p[5]} {p[6]:.4f}\n")


def topdown_png(path, imgs, pts, size=900):
    """Real projection of the sparse cloud + camera centres onto its two principal axes (no 3D engine needed)."""
    import numpy as np
    from PIL import Image, ImageDraw
    P = np.array([[p[0], p[1], p[2]] for p in pts]) if pts else np.zeros((0, 3))
    C = np.array([i["center"] for i in imgs])
    allp = np.vstack([P, C]) if len(P) else C
    lo, hi = np.percentile(allp, 2, axis=0), np.percentile(allp, 98, axis=0)
    keep = ((P >= lo - (hi - lo)) & (P <= hi + (hi - lo))).all(1) if len(P) else np.array([], bool)
    mu = allp.mean(0)
    _, _, vt = np.linalg.svd(allp - mu, full_matrices=False)
    ax = vt[:2]
    proj = lambda X: (X - mu) @ ax.T
    A = proj(allp)
    mn, mx = np.percentile(A, 1, axis=0), np.percentile(A, 99, axis=0)
    span = max((mx - mn).max(), 1e-9)
    f = lambda X: ((proj(X) - mn) / span * (size - 80) + 40)
    im = Image.new("RGB", (size, size), (4, 14, 26))
    d = ImageDraw.Draw(im)
    if len(P):
        xy = f(P[keep])
        cols = [(p[3], p[4], p[5]) for p, k in zip(pts, keep) if k]
        for (x, y), c in zip(xy, cols):
            d.point((x, y), fill=c)
    for x, y in f(C):
        d.ellipse((x - 5, y - 5, x + 5, y + 5), outline=(103, 232, 249), width=2)
    d.text((14, 12), f"sparse model: {len(pts)} points, {len(imgs)} cameras (principal-axes projection)", fill=(165, 243, 252))
    im.save(path)


def contact_sheet(path, images_dir, names, cols=8, thumb=160):
    from PIL import Image
    names = names[:48]
    rows = math.ceil(len(names) / cols)
    sheet = Image.new("RGB", (cols * thumb, rows * thumb), (4, 14, 26))
    for k, n in enumerate(names):
        try:
            with Image.open(images_dir / n) as im:
                im = im.convert("RGB"); im.thumbnail((thumb, thumb))
                sheet.paste(im, ((k % cols) * thumb, (k // cols) * thumb))
        except Exception:
            pass
    sheet.save(path, quality=85)


# ------------------------------------------------------------------ pipeline
def run_sfm(zip_path, work, params, progress, cancelled, versions=None):
    """progress(stage, pct 0-100, message). Returns result dict {artifacts:{name: path}, report:{...}}."""
    import cv2  # noqa: F401  (fail early if missing)
    prm = {**DEFAULTS, **{k: v for k, v in (params or {}).items() if v is not None}}
    info = colmap_info()
    if not info["available"]:
        raise SfmError(info["message"])
    work.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    timings = {}
    logf = open(work / "colmap.log", "a", encoding="utf-8")
    to = int(prm["timeout_min"] * 60)
    try:
        # 1. unpack + frame extraction / image preparation
        progress("prepare", 1, "Unpacking upload")
        t0 = time.time()
        kind, names = unpack_zip(zip_path, work / "raw")
        images = work / "images"
        if kind == "video":
            progress("prepare", 3, "Extracting frames (blur + duplicate rejection)")
            manifest, frame_report = extract_frames(work / "raw" / names[0], images, prm,
                                                    progress=lambda f: progress("prepare", 3 + 7 * f, "Extracting frames"), cancelled=cancelled)
            rejected = []
        else:
            manifest, rejected = prepare_images(work / "raw", images, names, cancelled)
            frame_report = None
        n_in = len(manifest)
        if n_in < 3:
            raise SfmError(f"Only {n_in} usable image(s); need at least 3 (20+ recommended for NeRF)")
        timings["prepare_s"] = round(time.time() - t0, 1)
        sizes = {(m["width"], m["height"]) for m in manifest}
        single = (len(sizes) == 1) if prm["single_camera"] == "auto" else bool(prm["single_camera"])
        matcher = prm["matcher"] if prm["matcher"] != "auto" else ("sequential" if kind == "video" else "exhaustive")
        db, sparse = work / "database.db", work / "sparse"
        sparse.mkdir(exist_ok=True)
        if db.exists():
            db.unlink()
        gpu = "1" if info["gpu"] and prm.get("use_gpu", True) else "0"
        C = colmap_cmd(info["binary"])

        # 2. features
        progress("features", 10, "Extracting SIFT features")
        t0 = time.time()
        def on_feat(l):
            m = re.search(r"Processed file \[(\d+)/(\d+)\]", l)
            if m:
                progress("features", 10 + 28 * int(m.group(1)) / max(1, int(m.group(2))), f"Features {m.group(1)}/{m.group(2)}")
        run_colmap([*C, "feature_extractor", "--database_path", db, "--image_path", images,
                    "--ImageReader.camera_model", prm["camera_model"], "--ImageReader.single_camera", "1" if single else "0",
                    "--FeatureExtraction.use_gpu", gpu, "--FeatureExtraction.max_image_size", prm["max_image_size"],
                    "--SiftExtraction.max_num_features", prm["max_num_features"]], logf, cancelled, to, on_feat)
        timings["features_s"] = round(time.time() - t0, 1)

        # 3. matching
        progress("matching", 40, f"Matching ({matcher})")
        t0 = time.time()
        cmd = [*C, "exhaustive_matcher" if matcher == "exhaustive" else "sequential_matcher", "--database_path", db,
               "--FeatureMatching.use_gpu", gpu]
        if matcher == "sequential":
            cmd += ["--SequentialMatching.overlap", prm["sequential_overlap"]]
        def on_match(l):
            m = re.search(r"\[(\d+)/(\d+)\]", l)
            if m and "atch" in l:
                progress("matching", 40 + 20 * int(m.group(1)) / max(1, int(m.group(2))), f"Matching {m.group(1)}/{m.group(2)}")
        run_colmap(cmd, logf, cancelled, to, on_match)
        timings["matching_s"] = round(time.time() - t0, 1)

        # 4. mapping
        progress("mapping", 60, "Incremental mapping (poses + sparse points)")
        t0 = time.time()
        def on_map(l):
            m = re.search(r"Registering image #\d+ \((?:num_reg_frames=)?(\d+)\)", l)
            if m:
                progress("mapping", 60 + 30 * min(1.0, int(m.group(1)) / n_in), f"Registered {m.group(1)}/{n_in} images")
        run_colmap([*C, "mapper", "--database_path", db, "--image_path", images, "--output_path", sparse], logf, cancelled, to, on_map)
        timings["mapping_s"] = round(time.time() - t0, 1)

        # 5. pick the best model, export, analyse
        progress("export", 91, "Exporting model and statistics")
        models = sorted(p for p in sparse.iterdir() if p.is_dir())
        if not models:
            raise SfmError("COLMAP could not reconstruct a model: not enough overlap or matchable features between the images.")
        best, best_n = None, -1
        for m in models:
            tx = work / f"txt_{m.name}"
            tx.mkdir(exist_ok=True)
            run_colmap([*C, "model_converter", "--input_path", m, "--output_path", tx, "--output_type", "TXT"], logf, cancelled, 120)
            n = len([l for l in (tx / "images.txt").read_text().splitlines() if l and not l.startswith("#")]) // 2
            if n > best_n:
                best, best_n, best_tx = m, n, tx
        cams, imgs, pts = read_text_model(best_tx)
        if not imgs or not pts:
            raise SfmError("COLMAP model is empty")
        stats = model_stats(imgs, pts, n_in)
        stats["models_found"] = len(models)
        ready = assess(stats, prm)
        run_colmap([*C, "model_analyzer", "--path", best], logf, cancelled, 120)
        art = work / "artifacts"
        art.mkdir(exist_ok=True)
        write_ply(art / "points3D.ply", pts)
        size_by = {m["name"]: m for m in manifest}
        reg = {i["name"] for i in imgs}
        poses = dict(
            convention="COLMAP world frame (scale is arbitrary). 'qvec_wxyz'/'tvec' map world->camera; 'c2w' is camera->world in the "
                       "OpenCV camera convention (x right, y down, z forward). Intrinsics refer to the ORIGINAL image resolution.",
            cameras=list(cams.values()),
            images=[dict(name=i["name"], camera_id=i["camera_id"], width=size_by[i["name"]]["width"], height=size_by[i["name"]]["height"],
                         qvec_wxyz=i["qvec_wxyz"], tvec=i["tvec"], center=i["center"], c2w=i["c2w"], n_points3d=i["n_points3d"])
                    for i in sorted(imgs, key=lambda x: x["name"])])
        (art / "poses.json").write_text(json.dumps(poses, indent=1))
        (art / "images_manifest.json").write_text(json.dumps(manifest, indent=1))
        with zipfile.ZipFile(art / "sparse_model.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for f in best.iterdir():
                z.write(f, f"sparse/0/{f.name}")
            for f in best_tx.iterdir():
                z.write(f, f"sparse_txt/{f.name}")
        if kind == "video":
            with zipfile.ZipFile(art / "frames.zip", "w", zipfile.ZIP_STORED) as z:
                for m in manifest:
                    z.write(images / m["name"], f"images/{m['name']}")
        topdown_png(art / "sparse_topdown.png", imgs, pts)
        contact_sheet(art / "frames_preview.jpg", images, [m["name"] for m in manifest])
        timings["total_s"] = round(time.time() - t_all, 1)
        report = dict(kind=kind, params=prm, matcher=matcher, single_camera=single, colmap=info.get("version"),
                      colmap_gpu=info["gpu"] and gpu == "1", versions=versions or {}, stats=stats, readiness=ready,
                      unregistered=sorted(n for n in (m["name"] for m in manifest) if n not in reg),
                      rejected_inputs=rejected, frame_extraction=frame_report, timings=timings,
                      cameras=list(cams.values()), model_analyzer_tail=(work / "colmap.log").read_text(errors="replace")[-1500:])
        (art / "report.json").write_text(json.dumps(report, indent=1))
        progress("done", 100, "Finished")
        arts = {p.name: str(p) for p in art.iterdir()}
        return dict(artifacts=arts, report=report)
    finally:
        logf.close()


def log_tail(work, n=1500):
    p = Path(work) / "colmap.log"
    return p.read_text(errors="replace")[-n:] if p.exists() else ""
