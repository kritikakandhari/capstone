"""Run the whole website on this laptop (backend + frontend), no cloud, no GPU, no cost:
    python run_local.py            # start API (:8000) and web app (:5173)
    python run_local.py --demo     # also seed the demo account with the real IUI3-RedSea COLMAP reconstruction first
Then open http://localhost:5173 . GPU features show their real status ("GPU unreachable") unless you set WORKER_URL/WORKER_TOKEN in
backend/.env. Real Kaggle results are added with the 'Import real results' panel on the results page."""
import argparse, os, subprocess, sys, time
from pathlib import Path

root = Path(__file__).resolve().parent
py = root / "backend/.venv/Scripts/python.exe"
ap = argparse.ArgumentParser(); ap.add_argument("--demo", action="store_true"); ap.add_argument("--api-port", default="8000"); ap.add_argument("--web-port", default="5173")
ap.add_argument("--cpu-enhance", action="store_true", help="run the REAL DiffWater model on this CPU (about 2.4 h per image; no GPU needed)")
ap.add_argument("--gpu", choices=["kaggle"], help="automatic free GPU through the official Kaggle API (needs backend/scripts/kaggle_setup.ps1 + kaggle_provision.py --upload once)")
ap.add_argument("--restart", action="store_true", help="first stop OLD AquaRecon API/web servers of THIS folder (only processes whose command line points into this project), then start fresh on the default ports")
ap.add_argument("--open", action="store_true", help="open the browser when ready"); ap.add_argument("--depth", action="store_true", help="also install torch+transformers for depth (large)")
a = ap.parse_args()
if not py.exists():  # first run: create the backend venv (Python 3.11 recommended; 3.14 is too new for the ML stack) and install the API requirements
    print("First run: creating backend/.venv ...")
    mk = subprocess.run(["py", "-3.11", "-m", "venv", str(root / "backend/.venv")]) if os.name == "nt" else subprocess.run([sys.executable, "-m", "venv", str(root / "backend/.venv")])
    if mk.returncode != 0:
        sys.exit("Could not create the venv. Install Python 3.11 (64-bit) from python.org, then re-run.")
    subprocess.run([str(py), "-m", "pip", "install", "-q", "-r", str(root / "backend/requirements.txt")], check=True)
if a.depth:
    subprocess.run([str(py), "-m", "pip", "install", "-q", "-r", str(root / "backend/requirements-depth.txt")], check=True)
def dotenv(name):
    """Value of NAME in backend/.env (the API itself reads that file), so the launcher never overrides what is configured there."""
    f = root / "backend/.env"
    if f.exists():
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            k, _, v = line.partition("=")
            v = v.split(" #")[0].split("	#")[0].strip()      # inline comments ("EXECUTOR=remote   # remote | local | none")
            if k.strip() == name and v:
                return v.strip("\"'")
    return None


def pick(name, default):   # precedence: process environment > backend/.env > default (never silently replaced by 'none')
    return os.environ.get(name) or dotenv(name) or default


env = {**os.environ, "EXECUTOR": pick("EXECUTOR", "none"), "TRAIN_EXECUTOR": pick("TRAIN_EXECUTOR", "none"), "SFM_EXECUTOR": pick("SFM_EXECUTOR", "local")}
if a.gpu == "kaggle":
    # explicit Kaggle mode: nothing inherited from the shell or backend/.env may re-route enhancement to an old tunnel
    stale = [k for k in ("WORKER_URL", "WORKER_TOKEN") if os.environ.get(k) or dotenv(k)]
    env.update(EXECUTOR="kaggle", WORKER_URL="", WORKER_TOKEN="", TRAIN_EXECUTOR="none" if env.get("TRAIN_EXECUTOR") == "remote" else env.get("TRAIN_EXECUTOR", "none"))
    if stale:
        print(f"Kaggle mode: ignoring {', '.join(stale)} from your environment/.env (old tunnel settings).")
if a.cpu_enhance:
    env.update(EXECUTOR="local", LOCAL_ALLOW_CPU="true", MAX_GPU_SECONDS_PER_USER_PER_DAY="86400")
if a.demo:
    subprocess.run([str(py), "scripts/seed_demo.py"], cwd=root / "backend", env=env, check=False)
npm = "npm.cmd" if os.name == "nt" else "npm"
if not (root / "frontend/node_modules").exists():
    subprocess.run([npm, "install"], cwd=root / "frontend", check=True)
import json, socket, urllib.request

SENTINEL = "/api/research/report"   # route that only the current API has (older servers 404 on it)


def port_free(port):
    with socket.socket() as sk:
        sk.settimeout(0.3)
        return sk.connect_ex(("127.0.0.1", port)) != 0


def api_state(port):
    """'current' | 'stale' (an AquaRecon API without the newest routes) | 'other' (something else is listening)."""
    try:
        paths = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/openapi.json", timeout=2))["paths"]
    except Exception:
        return "other"
    return "current" if SENTINEL in paths else "stale"


def ps(script):
    return subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True).stdout.strip()


def owner(port):
    """(pid, command line, parent command line) of the listener on `port`; used only to describe it / stop OUR OWN old servers."""
    if os.name != "nt":
        return None, "", ""
    out = ps(f"$c=Get-NetTCPConnection -LocalPort {port} -State Listen -EA 0|Select -First 1; if($c){{$p=Get-CimInstance Win32_Process -Filter \"ProcessId=$($c.OwningProcess)\"; $q=Get-CimInstance Win32_Process -Filter \"ProcessId=$($p.ParentProcessId)\" -EA 0; \"$($c.OwningProcess)|$($p.CommandLine)|$($q.CommandLine)\"}}")
    pid, _, rest = out.partition("|")
    cmd, _, pcmd = rest.partition("|")
    return (int(pid) if pid.isdigit() else None), cmd, pcmd


def is_ours(cmd, pcmd):
    """True only for an AquaRecon server of THIS folder: uvicorn app.main:app / vite, whose own or parent command line points into this project."""
    here = str(root).lower()
    hay = (cmd + " " + pcmd).lower()
    return here in hay and ("app.main:app" in cmd or "vite" in cmd.lower())


def stop_ours():
    stopped = []
    for port in list(range(8000, 8031)) + list(range(5173, 5204)):
        if port_free(port):
            continue
        pid, cmd, pcmd = owner(port)
        if pid and is_ours(cmd, pcmd) and pid != os.getpid():
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True); stopped.append((port, pid))
    time.sleep(1.5)
    return stopped


def api_executor(port):
    try:
        return json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/system/status", timeout=3)).get("executor")
    except Exception:
        return None


def ask(q):
    try:
        return input(q).strip().lower() == "y"
    except (EOFError, OSError):   # no console attached (e.g. started by a script): never stop anything
        return False


def pick_port(start, avoid=()):
    for p in range(start, start + 30):
        if p not in avoid and port_free(p):
            return p
    sys.exit(f"No free port found from {start}.")


api_port = int(a.api_port)
if a.restart:
    for port, pid in stop_ours():
        print(f"stopped old AquaRecon server on :{port} (pid {pid})")
if not port_free(api_port):
    st = api_state(api_port)
    ex = api_executor(api_port) if st == "current" else None
    if st == "current" and ex == env["EXECUTOR"]:
        print(f"An up-to-date AquaRecon API with executor '{ex}' is already running on :{api_port}; reusing it.")
        reuse_api = True
    else:
        pid, cmd, pcmd = owner(api_port)
        why = (f"an AquaRecon API with executor '{ex}' but you asked for '{env['EXECUTOR']}'" if st == "current" else
               "an OUTDATED AquaRecon API" if st == "stale" else "another program")
        print(f"Port {api_port} is used by {why} (pid {pid}). It is NOT reused" + " and NOT stopped (use --restart to stop old AquaRecon servers of this folder).")
        reuse_api = False
        if st != "other" and "app.main:app" in cmd and pid and is_ours(cmd, pcmd) and ask(f"Stop that old AquaRecon API so the correct one can use :{api_port}? [y/N] "):
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True); time.sleep(1.5)
        if not port_free(api_port):
            api_port = pick_port(api_port + 1)
            print(f"Using :{api_port} for the correct API instead. (An old API on the same database can grab queued SfM/depth jobs: stop it with --restart.)")
else:
    reuse_api = False
web_port = pick_port(int(a.web_port))
env["VITE_PROXY_TARGET"] = f"http://127.0.0.1:{api_port}"
procs = []
if not reuse_api:
    procs.append(subprocess.Popen([str(py), "-m", "uvicorn", "app.main:app", "--port", str(api_port)], cwd=root / "backend", env=env))
procs.append(subprocess.Popen([npm, "run", "dev", "--", "--host", "127.0.0.1", "--port", str(web_port), "--strictPort"], cwd=root / "frontend", env=env))
url = f"http://localhost:{web_port}"
print(f"\nEnhancement executor: {env['EXECUTOR']}" + ("  (Kaggle: the GPU page shows authentication / assets / GPU-verification status)" if env["EXECUTOR"] == "kaggle" else ""))
print(f"API  http://127.0.0.1:{api_port}   Web  {url}   (Ctrl+C stops what this script started)\n")
ok_api = False
for _ in range(60):
    if api_state(api_port) == "current":
        ok_api = True; break
    time.sleep(1)
got = api_executor(api_port) if ok_api else None
print("API check:", f"up to date; enhancement executor = {got}" if ok_api else "WARNING: API did not become ready/current; see the log above")
if ok_api and got != env["EXECUTOR"]:
    print(f"WARNING: the API on :{api_port} reports executor '{got}', not '{env['EXECUTOR']}'. Re-run with --restart.")
if a.open:
    import webbrowser
    for _ in range(60):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{web_port}", timeout=1); break
        except Exception:
            time.sleep(1)
    webbrowser.open(url)
try:
    while all(p.poll() is None for p in procs):
        time.sleep(1)
except KeyboardInterrupt:
    pass
finally:
    for p in procs:
        p.terminate()
