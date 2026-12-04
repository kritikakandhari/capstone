"""Monitored subprocess runner shared by SfM (COLMAP) and training (Nerfstudio).

- never waits for input: stdin is closed, and prompt-like output ("[y/n]", "Would you like ...") kills the process with a clear error
- streams every line to the log file in real time and to `on_line`
- heartbeat: when the process is silent, `on_heartbeat(elapsed_s, silent_s)` fires every `heartbeat_s` and a "[heartbeat]" line is logged
- honours cancel + an ACTIVE-time timeout (a laptop sleep is not counted: each tick adds at most 5 s)
- errors carry the caller's `label` (e.g. "COLMAP", "Training", "Export"), so a training failure is never reported as COLMAP's
"""
import os, queue, re, subprocess, threading, time
from collections import deque


class ProcError(Exception):
    pass


class ProcCancelled(Exception):
    pass


PROMPT_RE = re.compile(r"(\[y/n\]|\(y/n\)|\[Y/n\]|\[y/N\]|would you like to|do you want to|press enter|overwrite\?)", re.I)
NONINTERACTIVE_ENV = {"PYTHONUNBUFFERED": "1", "TERM": "dumb", "CI": "1", "NO_COLOR": "1", "TQDM_DISABLE": "0",
                      "PIP_NO_INPUT": "1", "DEBIAN_FRONTEND": "noninteractive"}


def run_monitored(args, log, cancelled=None, timeout_s=3600, on_line=None, label="Process", tick=0.5, heartbeat_s=30.0,
                  on_heartbeat=None, env=None, tail_lines=25):
    log.write(f"\n$ {' '.join(map(str, args))}\n"); log.flush()
    penv = {**os.environ, **NONINTERACTIVE_ENV, **(env or {})}
    p = subprocess.Popen([str(a) for a in args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, errors="replace", bufsize=1, env=penv)
    q = queue.Queue()
    tail = deque(maxlen=tail_lines)

    def reader():
        for line in p.stdout:
            q.put(line)
        q.put(None)
    threading.Thread(target=reader, daemon=True).start()
    start = last = last_out = last_hb = time.time()
    used, eof = 0.0, False

    def fail(msg):
        p.kill()
        t = "\n".join(l.rstrip() for l in tail if l.strip())
        raise ProcError(f"{label}: {msg}" + (f"\nLast output:\n{t[-1200:]}" if t else ""))
    try:
        while not eof:
            try:
                line = q.get(timeout=tick)
                if line is None:
                    eof = True
                else:
                    last_out = time.time()
                    log.write(line); log.flush()
                    tail.append(line)
                    if PROMPT_RE.search(line) and line.rstrip().endswith(("?", ":", "]", ")")):
                        fail("the tool asked for interactive input, which automated runs never answer "
                             f"(prompt: {line.strip()[:160]!r})")
                    if on_line:
                        on_line(line)
            except queue.Empty:
                pass
            now = time.time(); used += min(now - last, 5.0); last = now
            if cancelled and cancelled():
                p.kill(); raise ProcCancelled()
            if used > timeout_s:
                fail(f"timed out after {timeout_s / 60:g} min of active time (no result yet)")
            if now - max(last_out, last_hb) >= heartbeat_s:
                last_hb = now
                log.write(f"[heartbeat] {label}: running {now - start:.0f}s, no output for {now - last_out:.0f}s\n"); log.flush()
                if on_heartbeat:
                    on_heartbeat(now - start, now - last_out)
        rc = p.wait()
    finally:
        if p.poll() is None:
            p.kill()
    if rc != 0:
        fail(f"exited with code {rc}")
