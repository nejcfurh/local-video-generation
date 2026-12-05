"""Local video UI, loaded by ComfyUI as a custom node (install.sh symlinks it).

Serves the page at /lvg and builds workflows at /lvg/graph. The page itself
queues the workflow on ComfyUI's /prompt and follows progress on /ws, so it
runs on the same origin as ComfyUI and needs no CORS setup.
"""
import os

import folder_paths
from aiohttp import web
from server import PromptServer

from . import graphs

NODE_CLASS_MAPPINGS = {}

_PAGE = os.path.join(os.path.dirname(__file__), "web", "index.html")
_GGUF_ALIAS = {"diffusion_models": "unet_gguf", "text_encoders": "clip_gguf"}


def _list_files(folder):
    names = set(folder_paths.get_filename_list(folder))
    if folder in _GGUF_ALIAS:
        names.update(folder_paths.get_filename_list(_GGUF_ALIAS[folder]))
    return names


routes = PromptServer.instance.routes


@routes.get("/lvg")
async def page(_request):
    return web.FileResponse(_PAGE, headers={"Cache-Control": "no-store"})


@routes.get("/lvg/models")
async def models(_request):
    return web.json_response({"families": graphs.available(_list_files),
                              "shapes": graphs.SHAPES, "fps": graphs.FPS})


@routes.post("/lvg/graph")
async def graph(request):
    body = await request.json()
    installed = graphs.available(_list_files)
    family = body.get("family")
    mode = "i2v" if body.get("image") else "t2v"
    if family not in installed or mode not in installed[family]["modes"]:
        return web.json_response({"error": f"{family} {mode} files are not installed"}, status=400)
    if body.get("upscale") and not installed[family]["upscale"]:
        return web.json_response({"error": "the 2x upscaler is not installed"}, status=400)
    try:
        nodes, labels = graphs.build(
            family, str(body.get("prompt", "")),
            width=int(body["width"]), height=int(body["height"]), length=int(body["length"]),
            seed=int(body["seed"]), image=body.get("image") or None,
            upscale=bool(body.get("upscale")), prefix="lvg/" + family)
    except (KeyError, TypeError, ValueError) as e:
        return web.json_response({"error": str(e)}, status=400)
    return web.json_response({"prompt": nodes, "labels": labels})
