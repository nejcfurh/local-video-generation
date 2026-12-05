# local-video-generation

Text-to-video and image-to-video on an Apple Silicon Mac, fully local. ComfyUI with
Wan GGUF models, pinned versions, a small web page to make videos, and a test
script that measures whether a model fits in memory.

Status: **tested on hardware; it runs, but it is not practical on a 48 GB Mac.** See
[Results](#results).

![The web page: prompt, shape, length and model on the left, the first-frame drop area in the middle, finished takes on the right](docs/ui.webp)

## Results

Tested on 2026-12-05 on a MacBook Pro M5 with 48 GB unified memory, using Wan 2.2 A14B
(Q6_K) with the 4-step lightx2v LoRAs. Every row is one `scripts/render.py` run; the
reports were not kept in the repository.

| Run | Size | Frames (length) | Time | Swap growth | Result |
|---|---|---|---|---|---|
| Text-to-video | 1280×720 | 81 (5 s) | – | – | Out of GPU memory in the first sampling step, twice |
| Text-to-video | 832×480 | 81 (5 s) | 24.8 min | 21.5 GB | Video is fine; fails the 16 GB swap limit |
| Image-to-video | 832×480 | 49 (3 s) | 9.9 min | 6.6 GB | Passes every check |
| Text-to-video smoke test | 640×640 | 33 (2 s) | 5.3 min | 5.6 GB | Passes every check at the current 16 GB swap limit |

Every run peaked at 40–44 GB of RAM in use; memory pressure was never critical.

What this means:

- **720p does not fit.** The Metal (MPS) backend runs out of memory before the first
  step finishes. 832×480 is the largest size that renders, so the web page offers
  832×480, 480×832 and 640×640 only.
- **5-second clips need about 21 GB of swap**, which macOS writes to the SSD on every
  render. 3-second clips need about 7 GB.
- **Quality at 4 steps is poor for anything the model has to invent.** In
  image-to-video the start image survives well, but a plane added by the prompt came out
  flat, unlit and malformed. `render.py --quality` runs 20 steps without the LoRAs, which
  should look better; it was not measured, because by estimate it takes about 1.5 hours
  per 3-second clip.
- **Describe the scene; don't give an instruction.** In one comparison with the same
  image and seed, "make a video of a plane flying loops around this island" added no plane; "A
  small white propeller plane flies in wide loops around the rocky island at dusk, aerial
  shot." added one (a single pass, not loops).

Verdict: Wan 2.2 14B runs locally on this machine, but limited to 480p, clips of
3–5 seconds and 10–25 minutes per clip, it is a demonstration, not a tool. Use a cloud video
model, or a Mac with much more unified memory.

## Suitable hardware

What the [Wan 2.2 README](https://github.com/Wan-Video/Wan2.2) states:

| Model | Resolution | Stated requirement |
|---|---|---|
| Wan 2.2 A14B (T2V, I2V; the models used here) | 720p | A GPU with at least 80 GB VRAM, such as an NVIDIA A100 or H100 80 GB, even with its memory-saving options on |
| Wan 2.2 TI2V-5B (one model for both modes) | 720p (1280×704) | A GPU with at least 24 GB VRAM, such as an RTX 4090; a 5-second clip in under 9 minutes |

Recommendations from those figures and the results above:

- **For the 14B models at 720p:** a rented cloud GPU with 80 GB, such as an A100 or H100.
  This is the configuration Wan states for these models.
- **For a machine of your own:** an NVIDIA RTX 4090 or 5090 running TI2V-5B at 720p. It
  is a smaller model than the 14B one tested here, so expect lower quality.
- **For a Mac:** 48 GB is not enough for 720p (measured above). A Mac with 128 GB or
  more of unified memory may fit 720p with the 14B models; that is an estimate, not
  tested. The scripts in this repository target Apple Silicon only; on an NVIDIA machine,
  install ComfyUI directly.

## Requirements

- Apple Silicon Mac, macOS 14 or newer. Tested on 48 GB unified memory (see Results).
- Homebrew `python@3.13`, `git`, `ffmpeg`.
- Disk: about 33 GB for the first test set, up to about 95 GB for every model group.

## Setup

```bash
scripts/install.sh
```

```bash
scripts/download-models.sh --list
```

```bash
scripts/download-models.sh
```

```bash
scripts/launch.sh
```

Then open <http://127.0.0.1:8188/lvg>. Drop a start image for image-to-video, or leave
it empty for text-to-video. The full ComfyUI editor stays at <http://127.0.0.1:8188>.

`install.sh` clones ComfyUI and two custom nodes at the commits in
`config/versions.lock`, creates `.venv` with pinned torch, and writes
`config/requirements.lock.txt` on first run (later runs install from it).

`download-models.sh [group ...]` downloads from `config/models.tsv` and checks size and
sha256 of every file. Default groups: `core wan22-t2v`.

| Group | Contents | Size |
|---|---|---|
| core | UMT5 text encoder Q8_0, Wan 2.1 VAE, RealESRGAN x2 | 6.4 GB |
| wan22-t2v | Wan 2.2 A14B T2V high/low-noise Q6_K + 4-step LoRAs | 26.5 GB |
| wan22-i2v | Wan 2.2 A14B I2V high/low-noise Q6_K + 4-step LoRAs | 26.5 GB |

## Test gates

`scripts/render.py` queues one render on the running ComfyUI, samples memory, checks
every frame, and writes a report to `output/reports/`. It passes only if the run has no
error, the frame count is right, no frame is flat (black or NaN), swap grows by at most
16 GB, and memory pressure is critical in at most half of the samples.

```bash
scripts/render.py --label smoke --width 640 --height 640 --length 33 --prompt "a red fox in snow"
```

```bash
scripts/render.py --label model-test --prompt "a red fox trotting through snow at sunrise"
```

Renders default to 832×480 and 81 frames (about 21 GB of swap growth on 48 GB; see
Results). `--length 49` makes a 3-second clip. `--quality` runs 20 steps at cfg 3.5
without the 4-step LoRAs: slower, untested for quality.

If the model test fails: restart with `LVG_NO_GPU_ONLY=1 scripts/launch.sh` and repeat.

## Licenses

This repository: MIT. Wan 2.1 / 2.2 weights: Apache-2.0. ComfyUI: GPL-3.0.
ComfyUI-GGUF: Apache-2.0. ComfyUI-VideoHelperSuite: GPL-3.0. Real-ESRGAN: BSD-3-Clause.
Nothing from those projects is committed here; the scripts download them.
