"""Unit tests for app/lvg_ui/graphs.py. Run: python3 -m unittest discover tests"""
import importlib.util
import unittest
from pathlib import Path

_path = Path(__file__).resolve().parent.parent / "app" / "lvg_ui" / "graphs.py"
_spec = importlib.util.spec_from_file_location("graphs", _path)
graphs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(graphs)


def by_class(nodes, class_type):
    return [(i, n) for i, n in nodes.items() if n["class_type"] == class_type]


class BuildTests(unittest.TestCase):
    def assert_links_resolve(self, nodes):
        for node_id, node in nodes.items():
            for name, value in node["inputs"].items():
                if isinstance(value, list):
                    self.assertIn(value[0], nodes, f"node {node_id} input {name} -> {value}")
                    self.assertLess(int(value[0]), int(node_id), "links must point backwards")

    def test_every_combination_builds_with_resolving_links(self):
        for family in graphs.FAMILIES:
            for image in (None, "start.png"):
                for upscale in (False, True):
                    with self.subTest(family=family, image=image, upscale=upscale):
                        nodes, labels = graphs.build(family, "a red fox", image=image, upscale=upscale)
                        self.assert_links_resolve(nodes)
                        self.assertTrue(set(labels) <= set(nodes))
                        saves = by_class(nodes, "VHS_VideoCombine")
                        self.assertEqual(len(saves), 2 if upscale else 1)

    def test_wan22_splits_four_steps_across_both_experts(self):
        nodes, _ = graphs.build("wan22", "a red fox", seed=7)
        (_, high), (_, low) = by_class(nodes, "KSamplerAdvanced")
        self.assertEqual((high["inputs"]["start_at_step"], high["inputs"]["end_at_step"]), (0, 2))
        self.assertEqual(high["inputs"]["return_with_leftover_noise"], "enable")
        self.assertEqual(low["inputs"]["add_noise"], "disable")
        self.assertEqual(low["inputs"]["start_at_step"], 2)
        self.assertEqual(low["inputs"]["latent_image"][0], by_class(nodes, "KSamplerAdvanced")[0][0])
        self.assertEqual({high["inputs"]["noise_seed"], low["inputs"]["noise_seed"]}, {7})
        unets = [n["inputs"]["unet_name"] for _, n in by_class(nodes, "UnetLoaderGGUF")]
        self.assertEqual(unets, [graphs.FAMILIES["wan22"]["t2v"]["high"], graphs.FAMILIES["wan22"]["t2v"]["low"]])

    def test_i2v_routes_conditioning_and_latent_through_wan_image_to_video(self):
        for family in graphs.FAMILIES:
            nodes, _ = graphs.build(family, "a red fox", image="sub/start.png", width=720, height=1280)
            [(i2v_id, i2v)] = by_class(nodes, "WanImageToVideo")
            self.assertEqual((i2v["inputs"]["width"], i2v["inputs"]["height"]), (720, 1280))
            [(_, load)] = by_class(nodes, "LoadImage")
            self.assertEqual(load["inputs"]["image"], "sub/start.png")
            self.assertFalse(by_class(nodes, "EmptyHunyuanLatentVideo"))
            first = by_class(nodes, "KSamplerAdvanced")[0][1]["inputs"]
            self.assertEqual(first["positive"], [i2v_id, 0])
            self.assertEqual(first["negative"], [i2v_id, 1])
            self.assertEqual(first["latent_image"], [i2v_id, 2])
            self.assertNotIn("clip_vision_output", i2v["inputs"])

    def test_rejects_bad_parameters(self):
        with self.assertRaises(ValueError):
            graphs.build("wan22", "fox", length=80)
        with self.assertRaises(ValueError):
            graphs.build("wan22", "fox", width=1000)
        with self.assertRaises(ValueError):
            graphs.build("wan22", "   ")
        with self.assertRaises(ValueError):
            graphs.build("wan30", "fox")

    def test_available_reports_only_complete_sets(self):
        files = {folder: set() for folder in
                 ("text_encoders", "vae", "diffusion_models", "loras", "clip_vision", "upscale_models")}
        for folder, name in graphs.required_files("wan22", "t2v"):
            files[folder].add(name)
        self.assertEqual(graphs.available(lambda f: files[f]),
                         {"wan22": {"label": graphs.FAMILIES["wan22"]["label"], "modes": ["t2v"],
                                    "upscale": False}})
        files["diffusion_models"].discard(graphs.FAMILIES["wan22"]["t2v"]["low"])
        self.assertEqual(graphs.available(lambda f: files[f]), {})

    def test_quality_mode_drops_loras_and_runs_20_steps(self):
        for fast, steps, cfg, loras in ((True, 4, 1.0, 2), (False, 20, 3.5, 0)):
            nodes, _ = graphs.build("wan22", "a red fox", image="start.png", fast=fast)
            samplers = [n["inputs"] for n in nodes.values() if n["class_type"] == "KSamplerAdvanced"]
            self.assertEqual([(s["steps"], s["cfg"]) for s in samplers], [(steps, cfg)] * 2)
            self.assertEqual(samplers[0]["end_at_step"], steps // 2)
            self.assertEqual(samplers[1]["start_at_step"], steps // 2)
            self.assertEqual(sum(n["class_type"] == "LoraLoaderModelOnly" for n in nodes.values()), loras)

    def test_required_files_match_the_download_manifest(self):
        manifest = Path(__file__).resolve().parent.parent / "config" / "models.tsv"
        listed = set()
        for line in manifest.read_text().splitlines():
            if line and not line.startswith("#"):
                _group, folder, url, _size, _sha = line.split("\t")
                listed.add((folder, url.rsplit("/", 1)[1]))
        for family in graphs.FAMILIES:
            for mode in ("t2v", "i2v"):
                for pair in graphs.required_files(family, mode, upscale=True):
                    self.assertIn(pair, listed, f"{family} {mode}")


if __name__ == "__main__":
    unittest.main()
