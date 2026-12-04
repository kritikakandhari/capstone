"""Minimal COLMAP command-line shim on top of `pycolmap` (the official COLMAP Python bindings, same version as the COLMAP release).

Used only when no `colmap` executable is installed (for example on the free hosted API, where the bindings install with pip but the CLI does not).
It implements exactly the five commands worker/sfm.py issues, with the same option names, and lets COLMAP's own C++ logging reach stderr so the
progress lines the pipeline parses ("Processed file [3/20]", "Registering image #5 (3)") are the genuine COLMAP messages. CPU only.

  python worker/colmap_cli.py help
  python worker/colmap_cli.py feature_extractor --database_path DB --image_path DIR [--ImageReader.camera_model M --ImageReader.single_camera 0/1 ...]
  python worker/colmap_cli.py exhaustive_matcher|sequential_matcher --database_path DB [--SequentialMatching.overlap N]
  python worker/colmap_cli.py mapper --database_path DB --image_path DIR --output_path DIR
  python worker/colmap_cli.py model_converter --input_path DIR --output_path DIR --output_type TXT
  python worker/colmap_cli.py model_analyzer --path DIR
"""
import sys
from pathlib import Path


def parse(argv):
    cmd, opts, i = argv[0], {}, 1
    while i < len(argv):
        if argv[i].startswith("--"):
            opts[argv[i][2:]] = argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("--") else "1"
            i += 2
        else:
            i += 1
    return cmd, opts


def main(argv):
    import pycolmap
    pycolmap.logging.logtostderr = True
    pycolmap.logging.minloglevel = 0
    cmd, o = parse(argv)
    if cmd in ("help", "-h", "--help"):
        print(f"COLMAP {pycolmap.__version__} (pycolmap shim, without GPU support)")
        return 0
    if cmd == "feature_extractor":
        fe = pycolmap.FeatureExtractionOptions()
        fe.max_image_size = int(o.get("FeatureExtraction.max_image_size", 1600))
        fe.sift.max_num_features = int(o.get("SiftExtraction.max_num_features", 8192))
        fe.use_gpu = False
        rd = pycolmap.ImageReaderOptions(); rd.camera_model = o.get("ImageReader.camera_model", "SIMPLE_RADIAL")
        mode = pycolmap.CameraMode.SINGLE if o.get("ImageReader.single_camera", "0") == "1" else pycolmap.CameraMode.PER_IMAGE
        pycolmap.extract_features(o["database_path"], o["image_path"], camera_mode=mode, reader_options=rd, extraction_options=fe, device=pycolmap.Device.cpu)
    elif cmd in ("exhaustive_matcher", "sequential_matcher"):
        mo = pycolmap.FeatureMatchingOptions(); mo.use_gpu = False
        if cmd == "exhaustive_matcher":
            pycolmap.match_exhaustive(o["database_path"], matching_options=mo, device=pycolmap.Device.cpu)
        else:
            po = pycolmap.SequentialPairingOptions()
            po.overlap = int(o.get("SequentialMatching.overlap", 10))
            pycolmap.match_sequential(o["database_path"], matching_options=mo, pairing_options=po, device=pycolmap.Device.cpu)
    elif cmd == "mapper":
        out = Path(o["output_path"]); out.mkdir(parents=True, exist_ok=True)
        recs = pycolmap.incremental_mapping(o["database_path"], o["image_path"], str(out))
        if not recs:
            print("No reconstruction could be created", file=sys.stderr)
    elif cmd == "model_converter":
        if o.get("output_type", "TXT").upper() != "TXT":
            print("only --output_type TXT is supported by the shim", file=sys.stderr); return 2
        out = Path(o["output_path"]); out.mkdir(parents=True, exist_ok=True)
        pycolmap.Reconstruction(o["input_path"]).write_text(str(out))
    elif cmd == "model_analyzer":
        print(pycolmap.Reconstruction(o["path"]).summary())
    else:
        print(f"unsupported command: {cmd}", file=sys.stderr); return 2
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: colmap_cli.py <command> [--option value ...]")
    sys.exit(main(sys.argv[1:]))
