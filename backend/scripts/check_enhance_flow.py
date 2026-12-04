"""Real-browser check of the default workflow on RUNNING servers: sign in, upload unseen images, click Enhance Image, wait for the CPU result, verify original/enhanced
side by side, slider, depth map, downloads (fetched through the same authenticated API), consecutive and large uploads.
  python check_enhance_flow.py [http://127.0.0.1:5173] [image ...]   Screenshots go to SAMPLE_IMAGES/screenshots/."""
import sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cdp import Browser
root = Path(__file__).resolve().parents[2]
args = sys.argv[1:]
WEB = (args.pop(0) if args and args[0].startswith("http") else "http://127.0.0.1:5173").rstrip("/")
imgs = [str(Path(a).resolve()) for a in args] or [str(root / "SAMPLE_IMAGES/wreck_flickr.jpg"), str(root / "SAMPLE_IMAGES/turbid_autowrack.jpg")]
shots = root / "SAMPLE_IMAGES/screenshots"; shots.mkdir(exist_ok=True)
bad = 0
def ok(n, c, x=""):
    global bad; print(("PASS " if c else "FAIL ") + n, x, flush=True); bad += (not c)
br = Browser(port=9571, profile=tempfile.mkdtemp(prefix="enhchk_"))
try:
    br.goto(WEB + "/login"); time.sleep(3)
    br.js("""(()=>{const set=(el,v)=>{Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,v);el.dispatchEvent(new Event('input',{bubbles:true}))};
      const i=document.querySelectorAll('input');set(i[0],'demo@example.com');set(i[1],'aquarecon-demo-2026')})()""")
    br.js("document.querySelector('form button, button.btn-primary')?.click()"); time.sleep(2.5)
    ok("signed in", br.wait_text("Sign out", 10))
    for n, img in enumerate(imgs, 1):
        br.goto(WEB + "/enhance"); time.sleep(2)
        t0 = time.time()
        br.set_files("input[type=file]", [img]); time.sleep(1)
        ok(f"[{n}] Enhance button enabled", br.js("[...document.querySelectorAll('button')].some(b=>b.innerText.includes('Enhance Image')&&!b.disabled)"))
        br.click_text("Enhance Image")
        done = br.wait_text("Download enhanced image", 240)
        ok(f"[{n}] result shown ({time.time() - t0:.0f}s incl. depth)", done)
        if not done:
            print(br.js("document.body.innerText")[:600]); continue
        ok(f"[{n}] depth map appears", br.wait_text("Estimated from the enhanced image", 240))
        time.sleep(2)
        j = br.js("""(async()=>{const imgs=[...document.querySelectorAll('article img')].map(i=>({a:i.alt,w:i.naturalWidth,h:i.naturalHeight}));return JSON.stringify(imgs)})()""")
        print("   images:", j)
        ok(f"[{n}] original+enhanced+depth images loaded", all(k in j for k in ("Original", "Enhanced", "Estimated relative depth")) and '"w":0' not in j)
        ok(f"[{n}] slider present", br.js("!!document.querySelector('article [style*=aspect-ratio]')"))
        txt = br.js("document.body.innerText")
        ok(f"[{n}] honest CPU label (no DiffWater claim)", "adaptive classical CPU" in txt and "NOT DiffWater" in txt and "Automatic CPU restoration" in txt)
        # drag the slider
        br.js("(()=>{const el=document.querySelector('article [style*=aspect-ratio]');const r=el.getBoundingClientRect();for(const [t,x] of [['pointerdown',r.left+r.width*0.8],['pointermove',r.left+r.width*0.2],['pointerup',r.left+r.width*0.2]])el.dispatchEvent(new PointerEvent(t,{clientX:x,clientY:r.top+10,bubbles:true,pointerId:1}))})()")
        # download check through the authenticated API
        d = br.js("""(async()=>{const pid=new URLSearchParams(location.search).get('project');const tok=localStorage.getItem('aquarecon.token');
          const p=await (await fetch('/api/projects/'+pid,{headers:{Authorization:'Bearer '+tok}})).json();const id=p.jobs[0].id;
          const r=await fetch('/api/jobs/'+id+'/image/restored?download=1',{headers:{Authorization:'Bearer '+tok}});const b=await r.blob();
          return JSON.stringify({status:r.status,type:b.type,size:b.size,cd:r.headers.get('content-disposition')})})()""")
        print("   download:", d)
        ok(f"[{n}] enhanced PNG download", '"status":200' in d and "image/png" in d and "attachment" in d)
        br.shot(str(shots / f"enhance_{n}.png"), w=1280, h=900)
    ok("no horizontal overflow", br.js("document.documentElement.scrollWidth<=document.documentElement.clientWidth+2"),
       br.js("(()=>{const W=document.documentElement.clientWidth;return [...document.querySelectorAll('body *')].filter(e=>e.getBoundingClientRect().right>W+2).slice(0,4).map(e=>e.tagName+'.'+String(e.className).slice(0,50)+' '+Math.round(e.getBoundingClientRect().right)).join(' | ')})()"))
    br.goto(WEB + "/demo"); time.sleep(6)
    ok("sample reconstructed scene page loads (Research link)", br.wait_text("IUI3-RedSea", 25))
    nav = br.js("[...document.querySelectorAll('header nav a')].map(a=>a.innerText.trim()).join('|')")
    ok("no Demo item in main navigation", "Demo" not in nav.split("|"), nav)
finally:
    br.close() if hasattr(br, "close") else None
print("FAILED CHECKS:", bad); sys.exit(1 if bad else 0)
