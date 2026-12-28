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
play/pause. During a robot run the page follows the newest picture until you pick another one.
With frame() called from the control loop, the camera frames between plans are kept too, and Play
runs them in real time; the heatmap is always the one of the plan being executed at that moment
(it was computed on the frame that plan started from). Without frames (offline mode), Play steps
through the snapshots.

Used by infer_pi05.py with --attention:
    viz = AttentionViz(policy, preprocess)      # hooks the model, starts the page
    viz.frame({"top": frame, ...})              # optional, every control step: video between plans
    viz.begin()                                 # before a chunk is predicted
    ... policy.predict_action_chunk(...) / select_action(...) ...
    viz.show({"top": frame, ...}, label)        # after: adds a snapshot
"""
import json
import queue
import threading
import time
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import torch

from lerobot.processor.rename_processor import RenameObservationsProcessorStep

MAX_SNAPSHOTS = 3000   # ~0.2 MB each; the oldest are dropped past this
MAX_FRAMES = 9000      # video frames, 10 min at 15 fps (~40 KB each); the oldest are dropped past this
FRAME_SIZE = (400, 300)   # per camera; the cameras are stored side by side in one JPEG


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

        self.snaps = []              # dicts: id, label, time, share, imgs {cam: {"heat": png, "raw": jpg}}
        self._next_id = 0
        self.frames = []             # (time, jpg of all cameras side by side)
        self._first_frame = 0        # id of frames[0]; ids keep counting when old frames are dropped
        self._lock = threading.Lock()
        self._t0 = None              # perf_counter of the first frame or plan: time 0 in the page
        self._plan_time = 0.0
        self.run_id = uuid.uuid4().hex[:8]   # in every image URL, so the browser can't reuse another run's pictures
        self._jobs = queue.Queue()   # images are encoded in a thread, to keep the control loop on time
        threading.Thread(target=self._work, daemon=True).start()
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

    def _clock(self, when):
        when = time.perf_counter() if when is None else when
        if self._t0 is None:
            self._t0 = when
        return round(when - self._t0, 3)

    def begin(self, when=None):
        """Call before the policy predicts a chunk. when: time.perf_counter() of the observation."""
        self._maps.clear()
        self._plan_time = self._clock(when)

    def frame(self, frames, when=None):
        """One video frame, {camera name: (H, W, 3) uint8 RGB}. Only queues it; skipped if encoding falls behind."""
        t = self._clock(when)
        if self._jobs.qsize() < 30:
            self._jobs.put((self._add_frame, (frames, t)))

    def _work(self):
        while True:
            fn, a = self._jobs.get()
            try:
                fn(*a)
            except Exception as e:   # a bad picture must not end the viewer
                print("attention viewer:", repr(e)[:200])
            finally:
                self._jobs.task_done()

    def _add_frame(self, frames, t):
        blank = np.zeros((FRAME_SIZE[1], FRAME_SIZE[0], 3), np.uint8)
        jpg = self._jpg(np.hstack([cv2.resize(frames[c], FRAME_SIZE, interpolation=cv2.INTER_AREA)
                                   if c in frames else blank for c in self.cams]), 80)
        with self._lock:
            self.frames.append((t, jpg))
            drop = len(self.frames) - MAX_FRAMES
            if drop > 0:
                del self.frames[:drop]
                self._first_frame += drop

    def has_new(self):
        return bool(self._maps)

    def _heat(self, shape, amap, vmax):
        """The heatmap as a transparent PNG to lay over the frame. The model saw the frame resized to
        224x224 with centered black padding (openpi resize_with_pad), so the grid is cropped to the
        real image; the page stretches it over the picture."""
        h, w = shape[:2]
        th, tw = self.res
        ratio = max(w / tw, h / th)
        rh, rw = int(h / ratio), int(w / ratio)
        top, left = (th - rh) // 2, (tw - rw) // 2
        heat = cv2.resize(amap.astype(np.float32), (tw, th), interpolation=cv2.INTER_CUBIC)
        heat = np.clip(heat[top:top + rh, left:left + rw] / vmax, 0, 1)
        color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)   # BGR, as imencode wants
        a = (255 * self.alpha * heat ** 0.5).astype(np.uint8)   # stronger tint where attention is high
        return cv2.imencode(".png", np.dstack([color, a]))[1].tobytes()

    @staticmethod
    def _jpg(rgb, quality=85):
        return cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()

    def take(self):
        """The attention of the chunk just predicted, for a later show(maps=...)."""
        maps, self._maps = self._maps, []
        return maps

    def show(self, frames, label, maps=None, when=None):
        """frames: {camera name: (H, W, 3) uint8 RGB}. Turns the attention of the chunk just
        predicted into one snapshot. `label` is shown in the list (e.g. 'frame 812', 'step 340').
        With RTC a chunk is played some time after it was predicted: pass what take() gave and
        `when` (perf_counter) it starts, so playback shows its heatmap from then on."""
        maps = self.take() if maps is None else maps
        if maps:
            self._jobs.put((self._add_snapshot, (maps, frames, str(label),
                                                 self._plan_time if when is None else self._clock(when))))

    def _add_snapshot(self, maps, frames, label, t):
        a = torch.stack(maps).mean(0).view(len(self.cams), self.grid, self.grid).numpy()
        a = remove_shared_pattern(a)
        amaps = dict(zip(self.cams, a))
        total = max(float(a.sum()), 1e-12)
        vmax = max(float(np.percentile(a, 99.5)), 1e-12)   # one scale for all cameras; robust to one outlier patch
        imgs, share = {}, {}
        for cam in self.cams:
            share[cam] = round(float(amaps[cam].sum()) / total, 3)
            if cam in frames:
                imgs[cam] = {"heat": self._heat(frames[cam].shape, amaps[cam], vmax), "raw": self._jpg(frames[cam])}
        with self._lock:
            self.snaps.append({"id": self._next_id, "label": label, "time": t, "share": share, "imgs": imgs})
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
                self.send_header("Cache-Control", "max-age=3600" if ctype.startswith("image/") else "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path, _, query = self.path.partition("?")
                if path == "/":
                    return self._send(PAGE.replace("%TITLE%", viz.title).encode(), "text/html; charset=utf-8")
                if path == "/api/snapshots":   # ?f=N: frame times from frame N on (the page already has the rest)
                    with viz._lock:
                        meta = [{k: s[k] for k in ("id", "label", "time", "share")} | {"cams": list(s["imgs"])}
                                for s in viz.snaps]
                        first = viz._first_frame
                        try:
                            start = max(first, int(query.removeprefix("f=") or 0))
                        except ValueError:
                            start = first
                        times = [t for t, _ in viz.frames[start - first:]]
                    return self._send(json.dumps({"run": viz.run_id, "cams": viz.cams, "snapshots": meta,
                                                  "frames": {"first": first, "from": start, "times": times}}).encode(),
                                      "application/json")
                parts = path.strip("/").split("/")   # <run>/img/<id>/<cam>/<heat|raw>  or  <run>/frame/<id>
                if parts[0] == viz.run_id and len(parts) == 5 and parts[1] == "img":
                    with viz._lock:
                        snap = next((s for s in viz.snaps if str(s["id"]) == parts[2]), None)
                    img = snap and snap["imgs"].get(parts[3], {}).get(parts[4])
                    if img:
                        return self._send(img, "image/png" if parts[4] == "heat" else "image/jpeg")
                if parts[0] == viz.run_id and len(parts) == 3 and parts[1] == "frame" and parts[2].isdigit():
                    with viz._lock:
                        i = int(parts[2]) - viz._first_frame
                        img = viz.frames[i][1] if 0 <= i < len(viz.frames) else None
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
  figure canvas { width:100%; display:block; background:#000; aspect-ratio:4/3; }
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
    <div class="hint">Each row is one plan. Bars: share of the image attention per camera. During playback the heatmap is the one of the plan being executed.</div>
    <div class="hint">↑ ↓ previous/next · space play/pause · o overlay on/off · l follow live</div>
  </footer>
</aside>
<main>
  <div class="bar">
    <h2 id="title">No snapshot yet</h2>
    <span class="time" id="time"></span>
    <button id="play" disabled>Play</button>
    <label class="hint">speed <select id="speed"><option value="0.25">0.25x</option><option value="0.5">0.5x</option><option value="1" selected>1x (real time)</option><option value="2">2x</option><option value="4">4x</option></select></label>
    <label class="hint"><input type="checkbox" id="overlay" checked> heatmap</label>
    <span class="legend">low <span class="ramp"></span> high</span>
  </div>
  <div class="grid" id="cams"><div class="empty">The page fills in as the policy predicts.</div></div>
  <input type="range" id="scrub" min="0" max="0" step="any" value="0" disabled>
</main>
<script>
const $ = id => document.getElementById(id);
let run = null, cams = [], snaps = [], times = [], first = 0;   // times[i] = time of video frame first+i
let T = 0, cur = -1, live = true, playing = false, last = 0, exact = true;   // exact: show the snapshot's own picture

async function poll() {
  try {
    const d = await (await fetch(`/api/snapshots?f=${first + times.length}`)).json();
    if (d.run !== run) {   // another run took over this address: start clean
      const reload = run !== null;
      run = d.run; snaps = []; times = []; first = 0; T = 0; cur = -1; cache.clear(); drawn = ""; stop(); setLive(true, false);
      if (reload) { setTimeout(poll, 0); return; }
    }
    const f = d.frames;
    if (f.from !== first + times.length) { times = []; first = f.from; }
    times.push(...f.times);
    if (f.first > first) { times.splice(0, f.first - first); first = f.first; }
    const grew = d.snapshots.length !== snaps.length || (snaps.length && d.snapshots.at(-1).id !== snaps.at(-1).id);
    cams = d.cams; snaps = d.snapshots;
    if (snaps.length) {
      $("sub").textContent = `${snaps.length} plan${snaps.length === 1 ? "" : "s"} · ${times.length} video frames`;
      $("scrub").disabled = $("play").disabled = false;
      $("scrub").min = start(); $("scrub").max = end();
      if (grew) renderList();
      if (live) seek(end(), !times.length); else if (cur < 0) seek(start(), true); else draw();
    }
  } catch (e) { $("sub").textContent = "viewer stopped (the script has exited)"; }
  setTimeout(poll, 500);
}

// Without video frames the "time" is just the snapshot's position in the list.
const video = () => times.length > 0;
const tOf = i => video() ? snaps[i].time : i;
const start = () => video() ? Math.min(times[0], snaps[0].time) : 0;
const end = () => video() ? Math.max(times.at(-1), snaps.at(-1).time) : snaps.length - 1;
function lastAt(n, at, t) { let lo = 0, hi = n; while (lo < hi) { const m = (lo + hi) >> 1; if (at(m) <= t + 1e-4) lo = m + 1; else hi = m; } return lo - 1; }

function bars(s) { return cams.map(c => `<span title="${c} ${(100*(s.share[c]||0)).toFixed(0)}%" style="height:${Math.max(2, 18*(s.share[c]||0))}px"></span>`).join(""); }

function renderList() {
  const list = $("list"); list.innerHTML = "";
  snaps.forEach((s, i) => {
    const row = document.createElement("div");
    row.className = "row" + (i === cur ? " active" : "");
    row.innerHTML = `<span class="num">#${s.id}</span><span class="lab"></span><span class="bars">${bars(s)}</span>`;
    row.querySelector(".lab").textContent = s.label;
    row.onclick = () => pick(i);
    list.appendChild(row);
  });
}

const cache = new Map();
function load(url) {
  if (!cache.has(url)) {
    const im = new Image(); im.src = url;
    const p = im.decode().then(() => im, () => { cache.delete(url); return null; });
    cache.set(url, p);
    if (cache.size > 150) cache.delete(cache.keys().next().value);
  }
  return cache.get(url);
}

function seek(t, snapshot = false) { T = Math.min(Math.max(t, start()), end()); exact = snapshot; draw(); }

let busy = false, again = false, drawn = "";
async function draw() {
  if (!snaps.length) return;
  if (busy) { again = true; return; }   // a slow picture is skipped, not queued: playback stays in real time
  busy = true;
  try {
    const i = Math.max(0, lastAt(snaps.length, tOf, T)), s = snaps[i];
    const j = video() && !exact ? Math.max(0, lastAt(times.length, k => times[k], T)) : -1;
    const heat = $("overlay").checked;
    highlight(i);
    $("title").textContent = `Plan #${s.id} · ${s.label}`;
    $("time").textContent = video() ? `${T.toFixed(1)} / ${end().toFixed(1)} s` : `${i + 1} / ${snaps.length}`;
    $("scrub").value = T;
    const key = `${run} ${s.id} ${j < 0 ? "snap" : first + j} ${heat}`;
    if (key !== drawn) {
      const base = `/${run}/img/${s.id}`;
      const strip = j >= 0 ? await load(`/${run}/frame/${first + j}`) : null;
      const layers = await Promise.all(cams.map(async c => s.cams.includes(c)
        ? [strip || await load(`${base}/${c}/raw`), heat ? await load(`${base}/${c}/heat`) : null] : [strip, null]));
      buildGrid();
      cams.forEach((c, n) => {
        const fig = $("cams").children[n], g = fig.querySelector("canvas").getContext("2d"), [im, hm] = layers[n];
        g.fillStyle = "#000"; g.fillRect(0, 0, 640, 480);
        if (strip) g.drawImage(strip, n * strip.width / cams.length, 0, strip.width / cams.length, strip.height, 0, 0, 640, 480);
        else if (im) g.drawImage(im, 0, 0, 640, 480);
        if (hm) g.drawImage(hm, 0, 0, 640, 480);
        const p = 100 * (s.share[c] || 0);
        fig.querySelector(".meter i").style.width = p + "%";
        fig.querySelector(".pct").textContent = p.toFixed(0) + "%";
      });
      drawn = key;
    }
    if (playing && j >= 0) for (let k = j + 1; k < Math.min(j + 6, times.length); k++) load(`/${run}/frame/${first + k}`);
  } finally { busy = false; }
  if (again) { again = false; draw(); }
}

function buildGrid() {
  const grid = $("cams");
  if (grid.dataset.cams === cams.join()) return;
  grid.innerHTML = ""; grid.dataset.cams = cams.join();
  for (const c of cams) {
    const f = document.createElement("figure");
    f.innerHTML = `<canvas width="640" height="480"></canvas><figcaption><span>${c}</span><span class="meter"><i></i></span><span class="pct"></span></figcaption>`;
    grid.appendChild(f);
  }
}

function highlight(i) {
  if (i === cur && $("list").children[i]?.classList.contains("active")) return;
  cur = i;
  [...$("list").children].forEach((r, j) => r.classList.toggle("active", j === i));
  $("list").children[i]?.scrollIntoView({ block: "nearest" });
}

function setLive(on, jump = true) { live = on; $("live").classList.toggle("on", on); if (on) { stop(); if (jump && snaps.length) seek(end(), !video()); } }
function pick(i) { setLive(false); stop(); seek(tOf(i), true); }
function stop() { playing = false; $("play").textContent = "Play"; }
function togglePlay() {
  if (playing) return stop();
  const from = live || T >= end() - 0.05 ? start() : T;
  setLive(false); playing = true; $("play").textContent = "Pause"; seek(from, !video());
  last = performance.now(); requestAnimationFrame(tick);
}
function tick(now) {
  if (!playing) return;
  // real time with video; without it, 2.5 snapshots per second
  T = Math.min(T + (now - last) / 1000 * +$("speed").value * (video() ? 1 : 2.5), end());
  last = now; exact = !video(); draw();
  if (T >= end()) stop(); else requestAnimationFrame(tick);
}

$("live").onclick = () => setLive(!live);
$("play").onclick = togglePlay;
$("overlay").onchange = draw;
$("scrub").oninput = () => { setLive(false); stop(); seek(+$("scrub").value, !video()); };
document.addEventListener("keydown", e => {
  if (!snaps.length || e.target.tagName === "SELECT") return;
  if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); pick(Math.min(Math.max(cur + (e.key === "ArrowDown" ? 1 : -1), 0), snaps.length - 1)); }
  else if (e.key === " ") { e.preventDefault(); togglePlay(); }
  else if (e.key === "o") { $("overlay").checked = !$("overlay").checked; draw(); }
  else if (e.key === "l") { setLive(!live); }
});
poll();
</script>
</body>
</html>
"""
