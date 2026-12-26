"""Browse the episodes of a local LeRobot dataset in your web browser and delete any of them.

Usage: python scripts/manage_episodes.py REPO_ID [--root PATH] [--port 8765]

Run it through scripts/05d_episodes.sh, which takes REPO_ID from config.env.
Opens a page on http://127.0.0.1:PORT (only reachable from this computer).

Deleting uses LeRobot's own `lerobot-edit-dataset --operation.type delete_episodes`,
in place. Episodes after a deleted one are renumbered. The version before the most
recent delete is kept in a "<dataset>_old" folder next to the dataset (each delete
replaces it). Only the local copy changes: run scripts/05c_upload.sh afterwards to
update Hugging Face.
"""

import argparse
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from lerobot.datasets import LeRobotDatasetMetadata
from lerobot.utils.constants import HF_LEROBOT_HOME

ap = argparse.ArgumentParser()
ap.add_argument("repo_id")
ap.add_argument("--root", help="local dataset folder (default: $HF_LEROBOT_HOME/REPO_ID)")
ap.add_argument("--port", type=int, default=8765)
ap.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
args = ap.parse_args()

ROOT = (Path(args.root) if args.root else HF_LEROBOT_HOME / args.repo_id).resolve()
if not (ROOT / "meta" / "info.json").exists():
    sys.exit(f"No dataset found at {ROOT}.")

delete_lock = threading.Lock()


def recorder_running() -> bool:
    """True if record_keys.py or lerobot-record is running (it may be writing this dataset)."""
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="ignore")
        except OSError:
            continue
        if "record_keys.py" in cmd or "lerobot-record" in cmd or "lerobot_record" in cmd:
            return True
    return False


def episode_list() -> dict:
    meta = LeRobotDatasetMetadata(args.repo_id, root=ROOT)
    fps = meta.fps
    episodes = []
    for ep in meta.episodes:
        videos = {}
        for key in meta.video_keys:
            rel = meta.video_path.format(
                video_key=key,
                chunk_index=ep[f"videos/{key}/chunk_index"],
                file_index=ep[f"videos/{key}/file_index"],
            )
            mtime = int((ROOT / rel).stat().st_mtime) if (ROOT / rel).exists() else 0
            videos[key.removeprefix("observation.images.")] = {
                "url": f"/files/{rel}?v={mtime}",  # v= busts the browser cache after a delete rewrites the file
                "from": ep[f"videos/{key}/from_timestamp"],
                "to": ep[f"videos/{key}/to_timestamp"],
            }
        episodes.append({
            "index": int(ep["episode_index"]),
            "length": int(ep["length"]),
            "seconds": round(int(ep["length"]) / fps, 1),
            "task": (ep.get("tasks") or [""])[0],
            "videos": videos,
        })
    return {
        "repo_id": args.repo_id,
        "root": str(ROOT),
        "fps": fps,
        "total_frames": meta.total_frames,
        "episodes": episodes,
    }


def delete(indices: list[int]) -> tuple[bool, str]:
    if recorder_running():
        return False, "A recording program is running. Quit it (q) before deleting."
    total = LeRobotDatasetMetadata(args.repo_id, root=ROOT).total_episodes
    if not indices or any(i < 0 or i >= total for i in indices):
        return False, "Invalid episode selection. Reload the page."
    if len(set(indices)) >= total:
        return False, "Can't delete every episode. Delete the dataset folder instead."
    cmd = [
        sys.executable, "-m", "lerobot.scripts.lerobot_edit_dataset",
        f"--repo_id={args.repo_id}",
        f"--root={ROOT}",
        f"--new_root={ROOT}",  # same folder = edit in place (LeRobot moves the original to <name>_old)
        "--operation.type=delete_episodes",
        f"--operation.episode_indices={sorted(set(indices))}",
    ]
    print("+", " ".join(cmd), flush=True)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not (ROOT / "meta" / "info.json").exists():
        tail = "\n".join((result.stderr or result.stdout).strip().splitlines()[-8:])
        print(tail, flush=True)
        backup = ROOT.with_name(ROOT.name + "_old")
        return False, f"Delete failed:\n{tail}\n\nIf the dataset is missing, the original is in {backup}"
    return True, f"Deleted {len(set(indices))} episode(s). The previous version is in {ROOT.name}_old."


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):  # keep the terminal quiet
        pass

    def send_json(self, obj, status=HTTPStatus.OK):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/":
            body = PAGE.encode()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/episodes":
            try:
                self.send_json(episode_list())
            except Exception as e:
                self.send_json({"error": str(e)}, HTTPStatus.INTERNAL_SERVER_ERROR)
        elif path.startswith("/files/"):
            self.send_file(path.removeprefix("/files/"))
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def send_file(self, rel: str):
        file = (ROOT / rel).resolve()
        if not file.is_relative_to(ROOT / "videos") or not file.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        size = file.stat().st_size
        start, end = 0, size - 1
        m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if m and (m.group(1) or m.group(2)):  # browsers need Range support to seek in a video
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:
                start = max(size - int(m.group(2)), 0)
            if start > end:
                self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mimetypes.guess_type(file.name)[0] or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            with open(file, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser cancelled (normal when seeking)

    def do_POST(self):
        if self.path != "/api/delete":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            indices = [int(i) for i in data["episodes"]]
        except (ValueError, KeyError, TypeError):
            self.send_json({"ok": False, "message": "Bad request"}, HTTPStatus.BAD_REQUEST)
            return
        if not delete_lock.acquire(blocking=False):
            self.send_json({"ok": False, "message": "A delete is already running."}, HTTPStatus.CONFLICT)
            return
        try:
            ok, message = delete(indices)
        finally:
            delete_lock.release()
        self.send_json({"ok": ok, "message": message})


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Episodes</title>
<style>
  :root { color-scheme: light dark; --bg:#f6f6f4; --panel:#fff; --line:#ddd; --text:#1d1d1b; --muted:#6b6b66;
          --accent:#2457c5; --sel:#e8eefb; --danger:#b3261e; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#1b1b1a; --panel:#252524; --line:#3a3a38; --text:#ececea; --muted:#9a9a95;
            --accent:#7aa2f7; --sel:#2b3550; --danger:#f2847b; } }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.4 system-ui, sans-serif; background:var(--bg); color:var(--text);
         display:grid; grid-template-columns: 290px 1fr; height:100vh; }
  aside { border-right:1px solid var(--line); background:var(--panel); display:flex; flex-direction:column; min-height:0; }
  header { padding:14px 16px; border-bottom:1px solid var(--line); }
  header h1 { font-size:15px; margin:0 0 2px; }
  header .sub { color:var(--muted); font-size:12px; word-break:break-all; }
  #list { overflow:auto; flex:1; }
  .row { display:flex; align-items:center; gap:10px; padding:8px 16px; border-bottom:1px solid var(--line); cursor:pointer; }
  .row:hover { background:color-mix(in srgb, var(--sel) 50%, transparent); }
  .row.active { background:var(--sel); }
  .row .num { font-weight:600; min-width:34px; font-variant-numeric: tabular-nums; }
  .row .len { color:var(--muted); margin-left:auto; font-variant-numeric: tabular-nums; }
  .row input { width:16px; height:16px; margin:0; }
  footer { padding:12px 16px; border-top:1px solid var(--line); display:flex; flex-direction:column; gap:8px; }
  button { font:inherit; padding:7px 12px; border-radius:6px; border:1px solid var(--line);
           background:var(--panel); color:var(--text); cursor:pointer; }
  button:disabled { opacity:.45; cursor:default; }
  button.danger { background:var(--danger); border-color:var(--danger); color:#fff; }
  main { overflow:auto; padding:18px 22px; min-width:0; }
  .bar { display:flex; align-items:center; gap:10px; margin-bottom:14px; flex-wrap:wrap; }
  .bar h2 { margin:0; font-size:17px; margin-right:auto; }
  .grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap:12px; }
  figure { margin:0; background:var(--panel); border:1px solid var(--line); border-radius:8px; overflow:hidden; }
  figure video { width:100%; display:block; background:#000; aspect-ratio:4/3; }
  figcaption { padding:6px 10px; color:var(--muted); font-size:12px; }
  #scrub { width:100%; margin:14px 0 4px; }
  .time { color:var(--muted); font-variant-numeric: tabular-nums; }
  #msg { white-space:pre-wrap; font-size:12px; }
  #msg.err { color:var(--danger); }
  .hint { color:var(--muted); font-size:12px; }
  .confirm { display:none; flex-direction:column; gap:8px; }
  .confirm.show { display:flex; }
  .empty { color:var(--muted); padding:40px; text-align:center; }
</style>
</head>
<body>
<aside>
  <header><h1 id="title">Episodes</h1><div class="sub" id="sub"></div></header>
  <div id="list"></div>
  <footer>
    <button id="del" class="danger" disabled>Delete selected</button>
    <div class="confirm" id="confirm">
      <div id="confirmText"></div>
      <div style="display:flex; gap:8px">
        <button class="danger" id="yes">Yes, delete</button><button id="no">Cancel</button>
      </div>
    </div>
    <div id="msg"></div>
    <div class="hint">↑ ↓ change episode · space play/pause · x select for deletion</div>
  </footer>
</aside>
<main>
  <div class="bar">
    <h2 id="epTitle">No episode selected</h2>
    <span class="time" id="time"></span>
    <button id="play" disabled>Play</button>
    <label class="hint"><input type="checkbox" id="loop" checked> loop</label>
    <label class="hint">speed <select id="speed"><option>0.5</option><option selected>1</option><option>2</option><option>4</option></select></label>
  </div>
  <div class="grid" id="videos"></div>
  <input type="range" id="scrub" min="0" max="1000" value="0" disabled>
</main>
<script>
const $ = id => document.getElementById(id);
let data = null, current = null, selected = new Set(), busy = false;

async function load(keep) {
  const r = await fetch("/api/episodes");
  data = await r.json();
  if (data.error) { $("msg").textContent = data.error; $("msg").className = "err"; return; }
  $("title").textContent = data.repo_id;
  $("sub").textContent = `${data.episodes.length} episodes · ${data.total_frames} frames · ${data.fps} fps`;
  selected = new Set();
  renderList();
  const n = data.episodes.length;
  if (n) show(Math.min(keep ?? 0, n - 1)); else { $("videos").innerHTML = '<div class="empty">No episodes</div>'; }
}

function renderList() {
  $("list").innerHTML = "";
  for (const ep of data.episodes) {
    const row = document.createElement("div");
    row.className = "row" + (current === ep.index ? " active" : "");
    row.innerHTML = `<input type="checkbox" ${selected.has(ep.index) ? "checked" : ""}>
                     <span class="num">#${ep.index}</span><span class="len">${ep.seconds}s</span>`;
    const box = row.querySelector("input");
    box.onclick = e => { e.stopPropagation(); toggle(ep.index); };
    row.onclick = () => show(ep.index);
    $("list").appendChild(row);
  }
  $("del").disabled = busy || selected.size === 0;
  $("del").textContent = selected.size ? `Delete selected (${selected.size})` : "Delete selected";
}

function toggle(i) { selected.has(i) ? selected.delete(i) : selected.add(i); hideConfirm(); renderList(); }

function vids() { return [...$("videos").querySelectorAll("video")]; }
function ep() { return data.episodes.find(e => e.index === current); }
// Each camera's video file can hold different episodes, so each camera has its OWN
// start (from) and end (to) for this episode. Timing follows the first camera; the
// others are placed at the same time since the episode start, on their own offsets.
function span(v) { v = v || vids()[0]; return v ? [+v.dataset.from, +v.dataset.to] : [0, 0]; }

function show(i) {
  current = i;
  const e = ep();
  $("epTitle").textContent = `Episode #${e.index} · ${e.seconds}s · ${e.length} frames`;
  $("videos").innerHTML = "";
  const cams = Object.entries(e.videos);
  if (!cams.length) $("videos").innerHTML = '<div class="empty">This dataset has no camera videos.</div>';
  for (const [name, v] of cams) {
    const f = document.createElement("figure");
    f.innerHTML = `<video muted playsinline preload="auto"></video><figcaption>${name}</figcaption>`;
    const video = f.querySelector("video");
    video.src = v.url;
    video.dataset.from = v.from; video.dataset.to = v.to;
    video.addEventListener("loadedmetadata", () => { video.currentTime = v.from; });
    $("videos").appendChild(f);
  }
  const first = vids()[0];
  if (first) watch(first);
  $("play").disabled = !first; $("scrub").disabled = !first; $("play").textContent = "Play";
  setSpeed();
  renderList();
  updateTime(0);
  document.querySelector(".row.active")?.scrollIntoView({ block: "nearest" });
}

// Episodes share video files, so playback must stop on the episode's last frame.
// "timeupdate" only fires every ~250 ms, which let up to 0.25 s of the NEXT episode
// show. Check on every presented frame instead (rAF fallback where unsupported).
function watch(video) {
  const loop = () => { if (vids()[0] !== video) return; tick(); schedule(); };
  const schedule = () => video.requestVideoFrameCallback
    ? video.requestVideoFrameCallback(loop) : requestAnimationFrame(loop);
  schedule();
  video.addEventListener("seeked", tick);
}

function tick() {
  const [from, to] = span();
  const lastFrame = to - 1 / data.fps;  // start time of the episode's final frame
  const t = vids()[0].currentTime;
  if (t > lastFrame + 0.5 / data.fps) {
    if ($("loop").checked && !vids()[0].paused) { seek(0); return; }
    vids().forEach(v => { v.pause(); v.currentTime = span(v)[1] - 0.75 / data.fps; });
    $("play").textContent = "Play";
  } else if (!vids()[0].paused) {
    // Keep the other cameras on the first one's time: correct any drift over 2 frames.
    const rel = t - from;
    vids().slice(1).forEach(v => {
      const want = span(v)[0] + rel;
      if (!v.seeking && Math.abs(v.currentTime - want) > 2 / data.fps) v.currentTime = want;
    });
  }
  updateTime(Math.max(0, t - from));
  $("scrub").value = Math.round(1000 * Math.max(0, t - from) / Math.max(to - from, 0.001));
}

function updateTime(t) { const [from, to] = span(); $("time").textContent = `${t.toFixed(1)} / ${(to - from).toFixed(1)}s`; }

function seek(rel) {  // rel: seconds from the episode start
  const [from, to] = span();
  rel = Math.max(0, Math.min(rel, to - from - 0.75 / data.fps));  // never past the last frame
  vids().forEach(v => { v.currentTime = span(v)[0] + rel; });
}

function togglePlay() {
  const vs = vids(); if (!vs.length) return;
  const [from, to] = span();
  if (vs[0].paused) {
    if (vs[0].currentTime >= to - 1 / data.fps || vs[0].currentTime < from) seek(0);
    vs.forEach(v => v.play()); $("play").textContent = "Pause";
  } else { vs.forEach(v => v.pause()); $("play").textContent = "Play"; }
}

function setSpeed() { vids().forEach(v => { v.playbackRate = parseFloat($("speed").value); }); }

$("play").onclick = togglePlay;
$("speed").onchange = setSpeed;
$("scrub").oninput = () => { const [from, to] = span(); seek((to - from) * $("scrub").value / 1000); updateTime((to - from) * $("scrub").value / 1000); };

function hideConfirm() { $("confirm").classList.remove("show"); }
$("del").onclick = () => {
  const list = [...selected].sort((a, b) => a - b);
  $("confirmText").textContent = `Delete episode${list.length > 1 ? "s" : ""} ${list.map(i => "#" + i).join(", ")}? ` +
    "Later episodes will be renumbered.";
  $("confirm").classList.add("show");
};
$("no").onclick = hideConfirm;
$("yes").onclick = async () => {
  hideConfirm(); busy = true; renderList();
  vids().forEach(v => { v.pause(); v.removeAttribute("src"); v.load(); });
  $("msg").className = ""; $("msg").textContent = "Deleting… (re-encoding video can take a while)";
  const keep = current;
  try {
    const r = await fetch("/api/delete", { method: "POST", headers: { "Content-Type": "application/json" },
                                          body: JSON.stringify({ episodes: [...selected] }) });
    const res = await r.json();
    $("msg").className = res.ok ? "" : "err";
    $("msg").textContent = res.ok ? res.message + "\nRun ./scripts/05c_upload.sh to update Hugging Face." : res.message;
  } catch (e) { $("msg").className = "err"; $("msg").textContent = "Delete request failed: " + e; }
  busy = false;
  await load(keep);
};

document.addEventListener("keydown", e => {
  if (!data || !data.episodes.length || e.target.tagName === "SELECT") return;
  const idx = data.episodes.findIndex(x => x.index === current);
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    const next = data.episodes[Math.min(Math.max(idx + (e.key === "ArrowDown" ? 1 : -1), 0), data.episodes.length - 1)];
    show(next.index);
  } else if (e.key === " ") { e.preventDefault(); togglePlay(); }
  else if (e.key === "x") { toggle(current); }
});

load();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Episode viewer for {args.repo_id} ({ROOT})")
    print(f"Open {url}   (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
