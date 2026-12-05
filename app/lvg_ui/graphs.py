"""Builds ComfyUI API-format workflows for Wan 2.2 A14B.

Pure Python with no ComfyUI imports, so scripts/render.py and the UI share it.
Node and input names were read from ComfyUI v0.46.0, ComfyUI-GGUF 6ea2651
and ComfyUI-VideoHelperSuite 775ae69 (pinned in config/versions.lock).
"""

TEXT_ENCODER = "umt5-xxl-encoder-Q8_0.gguf"
VAE = "wan_2.1_vae.safetensors"
UPSCALER = "RealESRGAN_x2plus.pth"
FPS = 16
NEGATIVE = (
    "blurry, low quality, jpeg artifacts, distorted, deformed, extra limbs, "
    "watermark, text, subtitles, static frame, flicker"
)

FAMILIES = {
    "wan22": {
        "label": "Wan 2.2",
        "t2v": {
            "high": "Wan2.2-T2V-A14B-HighNoise-Q6_K.gguf",
            "low": "Wan2.2-T2V-A14B-LowNoise-Q6_K.gguf",
            "lora_high": "wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors",
            "lora_low": "wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors",
        },
        "i2v": {
            "high": "Wan2.2-I2V-A14B-HighNoise-Q6_K.gguf",
            "low": "Wan2.2-I2V-A14B-LowNoise-Q6_K.gguf",
            "lora_high": "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
            "lora_low": "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
        },
    },
}

SHAPES = {"landscape": (832, 480), "portrait": (480, 832), "square": (640, 640)}


class _Graph:
    def __init__(self):
        self.nodes = {}
        self.labels = {}

    def add(self, class_type, label=None, **inputs):
        node_id = str(len(self.nodes) + 1)
        self.nodes[node_id] = {"class_type": class_type, "inputs": inputs}
        if label:
            self.labels[node_id] = label
        return node_id


def _out(node_id, index=0):
    return [node_id, index]


def required_files(family, mode, upscale=False):
    """(folder, filename) pairs a render needs; folder names match ComfyUI's."""
    spec = FAMILIES[family][mode]
    files = [("text_encoders", TEXT_ENCODER), ("vae", VAE)]
    for key, value in spec.items():
        folder = {"lora_high": "loras", "lora_low": "loras"}
        files.append((folder.get(key, "diffusion_models"), value))
    if upscale:
        files.append(("upscale_models", UPSCALER))
    return files


def available(list_files):
    """Families and modes whose files are installed.

    list_files(folder) returns the file names in a ComfyUI model folder.
    """
    result = {}
    for family in FAMILIES:
        modes = [m for m in ("t2v", "i2v")
                 if all(name in list_files(folder) for folder, name in required_files(family, m))]
        if modes:
            result[family] = {"label": FAMILIES[family]["label"], "modes": modes,
                              "upscale": UPSCALER in list_files("upscale_models")}
    return result


def build(family, prompt, *, negative=NEGATIVE, width=832, height=480, length=81,
          seed=0, image=None, upscale=False, prefix="lvg", tiles=(512, 64, 64, 8), fast=True):
    """Returns (api_graph, labels). labels maps node id -> stage name for progress display.

    image: a file name in ComfyUI's input folder; set for image-to-video.
    tiles: VAEDecodeTiled (tile_size, overlap, temporal_size, temporal_overlap).
    fast: 4 steps with the lightx2v LoRAs; False runs 20 steps at cfg 3.5 without them
          and several times slower.
    """
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    if not prompt.strip():
        raise ValueError("prompt is empty")
    if length < 1 or (length - 1) % 4:
        raise ValueError("length must be 4n+1 frames (e.g. 33, 49, 81)")
    if width % 16 or height % 16:
        raise ValueError("width and height must be multiples of 16")

    mode = "i2v" if image else "t2v"
    spec = FAMILIES[family][mode]
    g = _Graph()

    te = g.add("CLIPLoaderGGUF", "Loading text encoder", clip_name=TEXT_ENCODER, type="wan")
    pos = _out(g.add("CLIPTextEncode", "Encoding prompt", text=prompt, clip=_out(te)))
    neg = _out(g.add("CLIPTextEncode", "Encoding prompt", text=negative, clip=_out(te)))
    vae = _out(g.add("VAELoader", "Loading VAE", vae_name=VAE))

    if image:
        img = _out(g.add("LoadImage", "Loading start image", image=image))
        i2v = g.add("WanImageToVideo", "Encoding start image", positive=pos, negative=neg, vae=vae,
                    width=width, height=height, length=length, batch_size=1, start_image=img)
        pos, neg, latent = _out(i2v, 0), _out(i2v, 1), _out(i2v, 2)
    else:
        latent = _out(g.add("EmptyHunyuanLatentVideo", width=width, height=height,
                            length=length, batch_size=1))

    steps, cfg = (4, 1.0) if fast else (20, 3.5)

    def expert(unet, lora, name):
        m = g.add("UnetLoaderGGUF", f"Loading {name} model", unet_name=unet)
        if fast:
            m = g.add("LoraLoaderModelOnly", f"Loading {name} model", model=_out(m),
                      lora_name=lora, strength_model=1.0)
        return _out(g.add("ModelSamplingSD3", model=_out(m), shift=5.0))

    high = expert(spec["high"], spec["lora_high"], "high-noise")
    low = expert(spec["low"], spec["lora_low"], "low-noise")
    common = dict(noise_seed=seed, steps=steps, cfg=cfg, sampler_name="euler",
                  scheduler="simple", positive=pos, negative=neg)
    s1 = g.add("KSamplerAdvanced", "Blocking out the shot", model=high, add_noise="enable",
               latent_image=latent, start_at_step=0, end_at_step=steps // 2,
               return_with_leftover_noise="enable", **common)
    sampled = _out(g.add("KSamplerAdvanced", "Refining detail", model=low,
                         add_noise="disable", latent_image=_out(s1), start_at_step=steps // 2,
                         end_at_step=10000, return_with_leftover_noise="disable", **common))

    tile, overlap, t_size, t_overlap = tiles
    frames = _out(g.add("VAEDecodeTiled", "Decoding frames", samples=sampled, vae=vae,
                        tile_size=tile, overlap=overlap, temporal_size=t_size,
                        temporal_overlap=t_overlap))

    def save(images, name, label):
        g.add("VHS_VideoCombine", label, images=images, frame_rate=FPS, loop_count=0,
              filename_prefix=name, format="video/h264-mp4", pingpong=False, save_output=True,
              pix_fmt="yuv420p", crf=19, save_metadata=True, trim_to_audio=False)

    save(frames, prefix, "Saving video")
    if upscale:
        um = g.add("UpscaleModelLoader", "Loading upscaler", model_name=UPSCALER)
        up = g.add("ImageUpscaleWithModel", "Upscaling 2x", upscale_model=_out(um), image=frames)
        save(_out(up), f"{prefix}_2x", "Saving upscaled video")
    return g.nodes, g.labels
