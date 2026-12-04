"""Minimal Chrome DevTools driver for headless Edge (no extra dependencies beyond `websockets`)."""
import json, subprocess, time, urllib.request, base64
from websockets.sync.client import connect

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

class Browser:
    def __init__(self, port=9333, profile=None):
        profile = profile or f"D:/capstone/runs/ui/prof_{int(time.time())}"
        self.p = subprocess.Popen([EDGE, "--headless=new", f"--remote-debugging-port={port}", f"--user-data-dir={profile}", "--no-first-run",
                                   *(["--disable-gpu", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] if not __import__("os").environ.get("CDP_REAL_GPU") else ["--use-angle=d3d11"]), "--ignore-gpu-blocklist", "--window-size=1280,900", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(60):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json")); break
            except Exception: time.sleep(0.5)
        self.ws = connect(next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"], max_size=None)
        self.i = 0; self.events = []
        self.send("Page.enable"); self.send("Runtime.enable"); self.send("DOM.enable"); self.send("Log.enable")
    def send(self, method, **params):
        self.i += 1; mid = self.i
        self.ws.send(json.dumps(dict(id=mid, method=method, params=params)))
        while True:
            m = json.loads(self.ws.recv())
            if m.get("id") == mid:
                if "error" in m: raise RuntimeError(m["error"])
                return m.get("result", {})
            self.events.append(m)
    def js(self, expr):
        r = self.send("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        return r.get("result", {}).get("value")
    def goto(self, url):
        self.send("Page.navigate", url=url); time.sleep(2.5)
    def wait_text(self, text, t=60):
        end = time.time() + t
        while time.time() < end:
            if self.js(f"document.body.innerText.includes({json.dumps(text)})"): return True
            time.sleep(1)
        return False
    def set_files(self, selector, paths):
        doc = self.send("DOM.getDocument")["root"]["nodeId"]
        n = self.send("DOM.querySelector", nodeId=doc, selector=selector)["nodeId"]
        self.send("DOM.setFileInputFiles", files=paths, nodeId=n)
    def click_text(self, text):
        return self.js("(()=>{const b=[...document.querySelectorAll('button,a')].find(e=>e.innerText.trim().includes(%s));if(b){b.click();return true}return false})()" % json.dumps(text))
    def shot(self, path, w=1280, h=900, mobile=False, full=True):
        self.send("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=mobile); time.sleep(0.8)
        kw = {}
        if full:
            hh = self.js("document.documentElement.scrollHeight"); kw = dict(clip=dict(x=0, y=0, width=w, height=min(hh, 3000), scale=1), captureBeyondViewport=True)
        open(path, "wb").write(base64.b64decode(self.send("Page.captureScreenshot", format="png", **kw)["data"]))
    def close(self):
        self.p.terminate()
