"""Where pi0.5's action expert looks: attention heatmaps over the camera frames, in a browser page.

How it works. pi0.5 runs one transformer over [image tokens | language+state tokens] (the "prefix")
followed by 50 action tokens. At every denoising step the action tokens attend to the prefix: that
is the cross-attention from actions to the scene. This module hooks the LAST layer of the action
expert and keeps the attention weights from the action tokens to the image tokens, averaged over
the 8 heads, the 50 action tokens, the 10 denoising steps of one chunk and the chosen layers.
Each camera gives a 16x16 grid (224 px / 14 px patches) that is drawn over its frame.

Which layers: the MIDDLE ones (6-14 of 18) by default. Measured on held-out frames, the last layer
gives only 5-12% of its attention to the images (the rest goes to the action tokens themselves),
spread almost evenly, with fixed hot spots at the same patches in every camera and every frame
(e.g. row 3, col 0): a position artifact, not the scene. The middle layers give 15-44% to the
images and their focus moves with the scene (the gripper, the case). Some scattered dots on plain
dark background remain: SigLIP-style encoders park attention on empty patches (and those spots
move from frame to frame, so they cannot be filtered out), so treat isolated dots in featureless
areas as noise; a blob on an object (gripper tip, case edge) is the signal. Positions that light up
in all cameras at once are removed (remove_shared_pattern). The colors are scaled to the 99.5th percentile, so one
outlier patch cannot wash out the rest.

Read it with care: attention shows what the last layer weighted, not what caused the action.
It is a hint about where the policy looks, not an explanation of why.

Each predicted chunk becomes one snapshot in the page (http://127.0.0.1:8766, this computer only),
laid out like the episode viewer: snapshots on the left, the cameras on the right, a scrub bar,
play/pause. During a robot run the page follows the newest snapshot until you pick another one.

Used by infer_pi05.py with --attention:
    viz = AttentionViz(policy, preprocess)      # hooks the model, starts the page
    viz.begin()                                 # before a chunk is predicted
    ... policy.predict_action_chunk(...) / select_action(...) ...
    viz.show({"top": frame, ...}, label)        # after: adds a snapshot
"""
import json
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import torch

from lerobot.processor.rename_processor import RenameObservationsProcessorStep

MAX_SNAPSHOTS = 3000   # ~0.3 MB each; the oldest are dropped past this


def remove_shared_pattern(a):
    """a: (cameras, grid, grid). Some patch positions get attention in EVERY camera at once, frame
    after frame (measured: rows/cols (0,9), (12,1), (0,15), (15,3), (3,0)): a position artifact, since
    cameras that see different things cannot all have something interesting in the same spot. Each
    camera's map is taken relative to its own mean, the part every camera shares at a position is
    subtracted, and the camera's scale is restored, so the per-camera shares stay meaningful."""
    if len(a) < 2:
        return a
    scale = a.mean(axis=(1, 2), keepdims=True)
    n = a / np.maximum(scale, 1e-12)
    return np.clip(n - n.min(axis=0, keepdims=True), 0, None) * scale


class AttentionViz:
    def __init__(self, policy, preprocess, layers=range(6, 15), port=8766, open_browser=True, alpha=0.55,
                 title="pi0.5 attention"):
        self.alpha = alpha
        m = policy.model.paligemma_with_expert
        vision = m.paligemma.config.vision_config
        self.grid = vision.image_size // vision.patch_size              # 16
        self.res = tuple(policy.config.image_resolution)                # (224, 224)

        # The model sees cameras in the order of config.image_features, under its own names
        # (base_0_rgb, ...). Map them back to the robot's names (top, ...) for display.
        rename = {}
        for s in preprocess.steps:
            if isinstance(s, RenameObservationsProcessorStep):
                rename = {v: k for k, v in s.rename_map.items()}
        self.cams = [rename.get(k, k).removeprefix("observation.images.") for k in policy.config.image_features]
        self.n_img = len(self.cams) * self.grid * self.grid

        self._maps = []
        all_layers = m.gemma_expert.model.layers
        self.layers = [i % len(all_layers) for i in layers]   # negative indices count from the end
        self._hook_handles = [all_layers[i].self_attn.register_forward_hook(self._hook) for i in self.layers]
        self.title = f"{title} · layers {self.layers[0]}-{self.layers[-1]}" if len(self.layers) > 1 else f"{title} · layer {self.layers[0]}"

        self.snaps = []              # dicts: id, label, time, share, imgs {cam: {"overlay": jpg, "raw": jpg}}
        self._next_id = 0
        self._lock = threading.Lock()
        self._t0 = time.time()
        self.url = self._serve(port)
        print(f"attention viewer: {self.url}")
        if open_browser:
            webbrowser.open(self.url)

    # ------------------------------------------------------------ model side
    def _hook(self, module, inputs, output):
        weights = output[1]   # (batch, heads, action tokens, prefix + action tokens); set by eager attention
        if weights is None or weights.shape[-1] < self.n_img:
            return
        # attention from the action tokens to the image tokens: mean over heads and action tokens
        self._maps.append(weights[0, :, :, : self.n_img].float().mean(dim=(0, 1)).cpu())

    def begin(self):
        """Call before the policy predicts a chunk."""
        self._maps.clear()

    def has_new(self):
        return bool(self._maps)

    def _overlay(self, frame, amap, vmax):
        """frame: (H, W, 3) uint8 RGB. The model saw it resized to 224x224 with centered black
        padding (openpi resize_with_pad), so the grid is cropped to the real image before upscaling."""
        h, w = frame.shape[:2]
        th, tw = self.res
        ratio = max(w / tw, h / th)
        rh, rw = int(h / ratio), int(w / ratio)
        top, left = (th - rh) // 2, (tw - rw) // 2
        heat = cv2.resize(amap.astype(np.float32), (tw, th), interpolation=cv2.INTER_CUBIC)
        heat = heat[top:top + rh, left:left + rw]
        heat = np.clip(cv2.resize(heat, (w, h), interpolation=cv2.INTER_LINEAR) / vmax, 0, 1)
        color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]   # BGR -> RGB
        a = (self.alpha * heat ** 0.5)[..., None]   # stronger tint where attention is high
        return (frame * (1 - a) + color * a).astype(np.uint8)

    @staticmethod
    def _jpg(rgb):
        return cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()

    def show(self, frames, label):
        """frames: {camera name: (H, W, 3) uint8 RGB}. Turns the attention of the chunk just
        predicted into one snapshot. `label` is shown in the list (e.g. 'frame 812', 'step 340')."""
        if not self._maps:
            return
        a = torch.stack(self._maps).mean(0).view(len(self.cams), self.grid, self.grid).numpy()
        self._maps.clear()
        a = remove_shared_pattern(a)
        amaps = dict(zip(self.cams, a))
        total = max(float(a.sum()), 1e-12)
        vmax = max(float(np.percentile(a, 99.5)), 1e-12)   # one scale for all cameras; robust to one outlier patch
        imgs, share = {}, {}
        for cam in self.cams:
            share[cam] = round(float(amaps[cam].sum()) / total, 3)
            if cam in frames:
                imgs[cam] = {"overlay": self._jpg(self._overlay(frames[cam], amaps[cam], vmax)),
                             "raw": self._jpg(frames[cam])}
        with self._lock:
            self.snaps.append({"id": self._next_id, "label": str(label), "time": round(time.time() - self._t0, 1),
                               "share": share, "imgs": imgs})
            self._next_id += 1
            del self.snaps[:-MAX_SNAPSHOTS]

    def close(self):
        for h in self._hook_handles:
            h.remove()

    # ------------------------------------------------------------ page side
    def _serve(self, port):
        viz = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, body, ctype, status=HTTPStatus.OK):
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store" if ctype.startswith("application/json") else "max-age=3600")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path, _, query = self.path.partition("?")
                if path == "/":
                    return self._send(PAGE.replace("%TITLE%", viz.title).encode(), "text/html; charset=utf-8")
                if path == "/api/snapshots":
                    with viz._lock:
                        meta = [{k: s[k] for k in ("id", "label", "time", "share")} | {"cams": list(s["imgs"])}
                                for s in viz.snaps]
                    return self._send(json.dumps({"cams": viz.cams, "snapshots": meta}).encode(), "application/json")
                parts = path.strip("/").split("/")   # img/<id>/<cam>/<overlay|raw>
                if len(parts) == 4 and parts[0] == "img":
                    with viz._lock:
                        snap = next((s for s in viz.snaps if str(s["id"]) == parts[1]), None)
                    img = snap and snap["imgs"].get(parts[2], {}).get(parts[3].removesuffix(".jpg"))
                    if img:
                        return self._send(img, "image/jpeg")
                self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

        for p in range(port, port + 20):   # next free port if this one is taken
            try:
                server = ThreadingHTTPServer(("127.0.0.1", p), Handler)
                break
            except OSError:
                continue
        else:
            raise RuntimeError(f"no free port in {port}-{port + 19}")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{server.server_address[1]}/"


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>%TITLE%</title>
<style>
  :root { color-scheme: light dark; --bg:#f6f6f4; --panel:#fff; --line:#ddd; --text:#1d1d1b; --muted:#6b6b66;
          --accent:#2457c5; --sel:#e8eefb; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#1b1b1a; --panel:#252524; --line:#3a3a38; --text:#ececea; --muted:#9a9a95;
            --accent:#7aa2f7; --sel:#2b3550; } }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.4 system-ui, sans-serif; background:var(--bg); color:var(--text);
         display:grid; grid-template-columns: 290px 1fr; height:100vh; }
  aside { border-right:1px solid var(--line); background:var(--panel); display:flex; flex-direction:column; min-height:0; }
  header { padding:14px 16px; border-bottom:1px solid var(--line); }
  header h1 { font-size:15px; margin:0 0 2px; }
  header .sub { color:var(--muted); font-size:12px; }
  #list { overflow:auto; flex:1; }
  .row { display:flex; align-items:center; gap:10px; padding:8px 16px; border-bottom:1px solid var(--line); cursor:pointer; }
  .row:hover { background:color-mix(in srgb, var(--sel) 50%, transparent); }
  .row.active { background:var(--sel); }
  .row .num { font-weight:600; min-width:34px; font-variant-numeric: tabular-nums; }
  .row .lab { color:var(--muted); font-size:12px; }
  .row .bars { margin-left:auto; display:flex; gap:2px; align-items:flex-end; height:18px; }
  .row .bars span { width:7px; background:var(--accent); border-radius:1px; opacity:.8; }
  footer { padding:12px 16px; border-top:1px solid var(--line); display:flex; flex-direction:column; gap:8px; }
  button { font:inherit; padding:7px 12px; border-radius:6px; border:1px solid var(--line);
           background:var(--panel); color:var(--text); cursor:pointer; }
  button:disabled { opacity:.45; cursor:default; }
  button.on { background:var(--accent); border-color:var(--accent); color:#fff; }
  main { overflow:auto; padding:18px 22px; min-width:0; }
  .bar { display:flex; align-items:center; gap:10px; margin-bottom:14px; flex-wrap:wrap; }
  .bar h2 { margin:0; font-size:17px; margin-right:auto; }
  .grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap:12px; }
  figure { margin:0; background:var(--panel); border:1px solid var(--line); border-radius:8px; overflow:hidden; }
  figure img { width:100%; display:block; background:#000; aspect-ratio:4/3; object-fit:contain; }
  figcaption { padding:6px 10px; color:var(--muted); font-size:12px; display:flex; gap:8px; align-items:center; }
  figcaption .meter { flex:1; height:6px; background:var(--line); border-radius:3px; overflow:hidden; }
  figcaption .meter i { display:block; height:100%; background:var(--accent); }
  #scrub { width:100%; margin:14px 0 4px; }
  .time { color:var(--muted); font-variant-numeric: tabular-nums; }
  .hint { color:var(--muted); font-size:12px; }
  .legend { display:flex; align-items:center; gap:6px; color:var(--muted); font-size:12px; }
  .legend .ramp { width:120px; height:8px; border-radius:4px;
    background:linear-gradient(90deg,#00007f,#0000ff,#00ffff,#ffff00,#ff0000,#7f0000); }
  .empty { color:var(--muted); padding:40px; text-align:center; }
</style>
</head>
<body>
<aside>
  <header><h1>%TITLE%</h1><div class="sub" id="sub">waiting for the first chunk…</div></header>
  <div id="list"></div>
  <footer>
    <button id="live" class="on">Follow live</button>
    <div class="hint">Each row is one predicted chunk. Bars: share of the image attention per camera.</div>
    <div class="hint">↑ ↓ previous/next · space play/pause · o overlay on/off · l follow live</div>
  </footer>
</aside>
<main>
  <div class="bar">
    <h2 id="title">No snapshot yet</h2>
    <span class="time" id="time"></span>
    <button id="play" disabled>Play</button>
    <label class="hint">speed <select id="speed"><option value="1000">1/s</option><option value="400" selected>2.5/s</option><option value="150">7/s</option></select></label>
    <label class="hint"><input type="checkbox" id="overlay" checked> heatmap</label>
    <span class="legend">low <span class="ramp"></span> high</span>
  </div>
  <div class="grid" id="cams"><div class="empty">The page fills in as the policy predicts.</div></div>
  <input type="range" id="scrub" min="0" max="0" value="0" disabled>
</main>
<script>
const $ = id => document.getElementById(id);
let cams = [], snaps = [], cur = -1, live = true, timer = null;

async function poll() {
  try {
    const r = await fetch("/api/snapshots"); const d = await r.json();
    const grew = d.snapshots.length !== snaps.length || (snaps.length && d.snapshots[0].id !== snaps[0].id);
    cams = d.cams; snaps = d.snapshots;
    if (grew) {
      $("sub").textContent = `${snaps.length} chunk${snaps.length === 1 ? "" : "s"} · cameras: ${cams.join(", ")}`;
      $("scrub").max = Math.max(snaps.length - 1, 0); $("scrub").disabled = !snaps.length; $("play").disabled = !snaps.length;
      renderList();
      if (live || cur < 0) show(snaps.length - 1); else show(Math.min(cur, snaps.length - 1));
    }
  } catch (e) { $("sub").textContent = "viewer stopped (the script has exited)"; }
  setTimeout(poll, 500);
}

function bars(s) { return cams.map(c => `<span title="${c} ${(100*(s.share[c]||0)).toFixed(0)}%" style="height:${Math.max(2, 18*(s.share[c]||0))}px"></span>`).join(""); }

function renderList() {
  const list = $("list"); list.innerHTML = "";
  snaps.forEach((s, i) => {
    const row = document.createElement("div");
    row.className = "row" + (i === cur ? " active" : "");
    row.innerHTML = `<span class="num">#${s.id}</span><span class="lab">${s.label} · ${s.time}s</span><span class="bars">${bars(s)}</span>`;
    row.onclick = () => { setLive(false); show(i); };
    list.appendChild(row);
  });
}

function show(i) {
  if (i < 0 || i >= snaps.length) return;
  cur = i; const s = snaps[i];
  $("title").textContent = `Chunk #${s.id} · ${s.label}`;
  $("time").textContent = `${i + 1} / ${snaps.length}`;
  $("scrub").value = i;
  const kind = $("overlay").checked ? "overlay" : "raw";
  let grid = $("cams");
  if (grid.dataset.cams !== cams.join()) {
    grid.innerHTML = ""; grid.dataset.cams = cams.join();
    for (const c of cams) {
      const f = document.createElement("figure"); f.dataset.cam = c;
      f.innerHTML = `<img alt="${c}"><figcaption><span>${c}</span><span class="meter"><i></i></span><span class="pct"></span></figcaption>`;
      grid.appendChild(f);
    }
  }
  for (const f of grid.querySelectorAll("figure")) {
    const c = f.dataset.cam, has = s.cams.includes(c);
    f.querySelector("img").src = has ? `/img/${s.id}/${c}/${kind}.jpg` : "";
    const p = 100 * (s.share[c] || 0);
    f.querySelector(".meter i").style.width = p + "%";
    f.querySelector(".pct").textContent = p.toFixed(0) + "%";
  }
  [...$("list").children].forEach((r, j) => r.classList.toggle("active", j === i));
  $("list").children[i]?.scrollIntoView({ block: "nearest" });
}

function setLive(on) { live = on; $("live").classList.toggle("on", on); if (on) show(snaps.length - 1); }
function togglePlay() {
  if (timer) { clearInterval(timer); timer = null; $("play").textContent = "Play"; return; }
  setLive(false); if (cur >= snaps.length - 1) show(0);
  $("play").textContent = "Pause";
  timer = setInterval(() => { if (cur >= snaps.length - 1) togglePlay(); else show(cur + 1); }, +$("speed").value);
}

$("live").onclick = () => setLive(!live);
$("play").onclick = togglePlay;
$("speed").onchange = () => { if (timer) { togglePlay(); togglePlay(); } };
$("overlay").onchange = () => show(cur);
$("scrub").oninput = () => { setLive(false); show(+$("scrub").value); };
document.addEventListener("keydown", e => {
  if (!snaps.length || e.target.tagName === "SELECT") return;
  if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); setLive(false); show(Math.min(Math.max(cur + (e.key === "ArrowDown" ? 1 : -1), 0), snaps.length - 1)); }
  else if (e.key === " ") { e.preventDefault(); togglePlay(); }
  else if (e.key === "o") { $("overlay").checked = !$("overlay").checked; show(cur); }
  else if (e.key === "l") { setLive(!live); }
});
poll();
</script>
</body>
</html>
"""
