#!/usr/bin/env python3
"""Queues one render on a running ComfyUI, records memory, checks the frames.

Used for the test gates in README.md. Needs only the Python standard library,
ffmpeg and ffprobe. Start ComfyUI first with scripts/launch.sh.

Pass rule (fixed before the model test):
  - the run finishes without an error
  - the video has the requested frame count and no flat (black/NaN) frames
  - swap grows by at most --max-swap-gb (default 16; macOS swaps to SSD, fine for occasional renders)
  - memory pressure is "critical" in at most half of the samples
"""
import argparse
import importlib.util
import json
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("graphs", ROOT / "app" / "lvg_ui" / "graphs.py")
graphs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(graphs)

KNOWN_ERRORS = ("MPS backend out of memory", "INT_MAX", "Float8", "float8")
GIB = 1024 ** 3


def api(host, path, data=None, content_type="application/json"):
    req = urllib.request.Request(f"http://{host}{path}", data=data)
    if data is not None:
        req.add_header("Content-Type", content_type)
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = resp.read()
    return json.loads(body) if body else None


def upload_image(host, path):
    boundary = uuid.uuid4().hex
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'.encode(),
        (f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{path.name}"\r\n'
         'Content-Type: application/octet-stream\r\n\r\n').encode() + path.read_bytes() + b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ]
    res = api(host, "/upload/image", b"".join(parts), f"multipart/form-data; boundary={boundary}")
    return f"{res['subfolder']}/{res['name']}" if res.get("subfolder") else res["name"]


def sysctl(name):
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def swap_used_bytes():
    out = sysctl("vm.swapusage") or ""
    m = re.search(r"used = ([\d.]+)([MG])", out)
    if not m:
        return None
    return float(m.group(1)) * (GIB if m.group(2) == "G" else 1024 ** 2)


class Sampler(threading.Thread):
    """Samples system RAM in use, swap in use and kernel memory pressure."""

    def __init__(self, host, every=5.0):
        super().__init__(daemon=True)
        self.host, self.every = host, every
        self.samples = []
        self.stop = threading.Event()

    def sample(self):
        row = {"t": time.time(), "swap_used": swap_used_bytes(),
               "pressure": sysctl("kern.memorystatus_vm_pressure_level")}
        try:
            s = api(self.host, "/system_stats")["system"]
            row["ram_used"] = s["ram_total"] - s["ram_free"]
            row["ram_total"] = s["ram_total"]
        except (OSError, KeyError, ValueError):
            pass
        self.samples.append(row)

    def run(self):
        while not self.stop.is_set():
            self.sample()
            self.stop.wait(self.every)


def check_video(path, expected_frames):
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
         "stream=width,height,nb_read_frames", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout)["streams"][0]
    stats = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vf",
         "signalstats,metadata=print:file=-", "-f", "null", "-"],
        capture_output=True, text=True, check=True).stdout
    ymin = [int(v) for v in re.findall(r"signalstats\.YMIN=(\d+)", stats)]
    ymax = [int(v) for v in re.findall(r"signalstats\.YMAX=(\d+)", stats)]
    flat = [i for i, (lo, hi) in enumerate(zip(ymin, ymax)) if hi - lo <= 2]
    frames = int(probe["nb_read_frames"])
    step = max(1, (frames - 1) // 5)
    sheet = path.with_name(path.stem + "_sheet.png")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(path), "-vf",
         rf"select=not(mod(n\,{step})),scale=480:-2,tile=6x1", "-frames:v", "1", str(sheet)],
        check=True)
    return {"file": str(path), "width": probe["width"], "height": probe["height"],
            "frames": frames, "frames_ok": frames == expected_frames,
            "flat_frames": flat, "contact_sheet": str(sheet)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", choices=sorted(graphs.FAMILIES), default="wan22")
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative", default=graphs.NEGATIVE)
    p.add_argument("--image", type=Path, help="start image: image-to-video")
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--length", type=int, default=81, help="frames, 4n+1")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quality", action="store_true",
                   help="20 steps without the 4-step LoRAs (much slower)")
    p.add_argument("--upscale", action="store_true", help="also save a 2x RealESRGAN video")
    p.add_argument("--tiles", default="512,64,64,8",
                   help="VAEDecodeTiled tile,overlap,temporal,temporal_overlap (fallback 256,64,32,8)")
    p.add_argument("--label", default="render", help="name for the report and output files")
    p.add_argument("--host", default="127.0.0.1:8188")
    p.add_argument("--max-swap-gb", type=float, default=16.0)
    p.add_argument("--timeout-min", type=float, default=180)
    a = p.parse_args()

    try:
        api(a.host, "/system_stats")
    except OSError as e:
        sys.exit(f"render: ComfyUI is not answering on {a.host} ({e}). Start scripts/launch.sh first.")

    image = upload_image(a.host, a.image) if a.image else None
    tiles = tuple(int(x) for x in a.tiles.split(","))
    nodes, _labels = graphs.build(a.family, a.prompt, negative=a.negative, width=a.width,
                                  height=a.height, length=a.length, seed=a.seed, image=image,
                                  upscale=a.upscale, prefix=f"gates/{a.label}", tiles=tiles,
                                  fast=not a.quality)

    sampler = Sampler(a.host)
    sampler.sample()
    baseline = dict(sampler.samples[0])
    try:
        queued = api(a.host, "/prompt", json.dumps({"prompt": nodes, "client_id": uuid.uuid4().hex}).encode())
    except urllib.error.HTTPError as e:
        sys.exit(f"render: ComfyUI rejected the workflow:\n{e.read().decode()}")
    prompt_id = queued["prompt_id"]
    print(f"queued {prompt_id} ({a.family}, {'i2v' if image else 't2v'}, "
          f"{a.width}x{a.height}, {a.length} frames, upscale={a.upscale})", flush=True)
    started = time.time()
    sampler.start()

    entry = None
    shown = 0
    try:
        while time.time() - started < a.timeout_min * 60:
            hist = api(a.host, f"/history/{prompt_id}")
            if hist.get(prompt_id, {}).get("status", {}).get("status_str") in ("success", "error"):
                entry = hist[prompt_id]
                break
            time.sleep(2)
            mins = int((time.time() - started) // 60)
            if mins > shown:
                shown = mins
                print(f"  {mins} min", flush=True)
    except KeyboardInterrupt:
        api(a.host, "/interrupt", b"{}")
        sys.exit("render: interrupted; sent /interrupt to ComfyUI")
    finally:
        sampler.stop.set()
        sampler.join()
    elapsed = time.time() - started

    report = {"label": a.label, "args": {k: str(v) for k, v in vars(a).items()},
              "prompt_id": prompt_id, "elapsed_s": round(elapsed, 1)}
    errors = []
    if entry is None:
        errors.append(f"timed out after {a.timeout_min} min")
    else:
        for kind, data in entry["status"].get("messages", []):
            if kind == "execution_error":
                errors.append(f"{data.get('node_type')}: {data.get('exception_type')}: "
                              f"{data.get('exception_message', '').strip()}")
    report["errors"] = errors
    report["known_error"] = [k for k in KNOWN_ERRORS if any(k in e for e in errors)]

    videos = []
    for out in (entry or {}).get("outputs", {}).values():
        for item in out.get("gifs", []):
            path = Path(item.get("fullpath") or ROOT / "output" / item["subfolder"] / item["filename"])
            videos.append(check_video(path, a.length))
    report["videos"] = videos

    s = sampler.samples
    ram = [x["ram_used"] for x in s if "ram_used" in x]
    swaps = [x["swap_used"] for x in s if x["swap_used"] is not None]
    pressure = [x["pressure"] for x in s if x["pressure"] is not None]
    critical = sum(1 for v in pressure if v == "4")
    report["memory"] = {
        "ram_total_gb": round(s[0].get("ram_total", 0) / GIB, 1),
        "ram_used_before_gb": round(baseline.get("ram_used", 0) / GIB, 1),
        "ram_used_peak_gb": round(max(ram) / GIB, 1) if ram else None,
        "swap_before_gb": round(swaps[0] / GIB, 2) if swaps else None,
        "swap_peak_gb": round(max(swaps) / GIB, 2) if swaps else None,
        "swap_growth_gb": round((max(swaps) - swaps[0]) / GIB, 2) if swaps else None,
        "pressure_critical_share": round(critical / len(pressure), 2) if pressure else None,
        "samples": len(s),
    }

    m = report["memory"]
    checks = {
        "finished_without_error": entry is not None and not errors,
        "frames_ok": bool(videos) and all(v["frames_ok"] for v in videos),
        "no_flat_frames": bool(videos) and not any(v["flat_frames"] for v in videos),
        "swap_growth_ok": m["swap_growth_gb"] is not None and m["swap_growth_gb"] <= a.max_swap_gb,
        "pressure_ok": m["pressure_critical_share"] is not None and m["pressure_critical_share"] <= 0.5,
    }
    report["checks"] = checks
    report["pass"] = all(checks.values())
    report["samples"] = s

    reports = ROOT / "output" / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    out = reports / f"{a.label}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2))

    print(f"\n{'PASS' if report['pass'] else 'FAIL'}  {a.label}  {elapsed / 60:.1f} min")
    for k, v in checks.items():
        print(f"  {'ok ' if v else 'NO '} {k}")
    print(f"  memory: {json.dumps(m)}")
    for e in errors:
        print(f"  error: {e}")
    for v in videos:
        print(f"  video: {v['file']} {v['width']}x{v['height']} {v['frames']} frames, "
              f"flat frames {v['flat_frames'] or 'none'}\n  sheet: {v['contact_sheet']}")
    print(f"  report: {out}")
    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
