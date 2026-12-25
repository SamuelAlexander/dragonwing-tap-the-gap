#!/usr/bin/env python3
"""Export DINOv2 ViT-S/14 patch features to a TFLite file for the Dragonwing NPU.

DINOv2 is not in Qualcomm's AI Hub model list, so this uses the raw API. The
position embedding is resized once, here, and stored as a constant: the graph then
has a fixed input size and no resize operator. Input is RGB in [0, 1], channels
last. Output is one 384-number vector per 14x14 pixel patch, not yet normalized.

    python scripts/export_dinov2.py --height 448 --width 448
"""

import argparse
import json
from pathlib import Path

import numpy as np
import qai_hub as hub
import torch

REPO = "facebookresearch/dinov2"


class PatchFeatures(torch.nn.Module):
    """The last block's normalized patch tokens, from an RGB image in [0, 1]."""

    def __init__(self, height, width, name="dinov2_vits14"):
        super().__init__()
        self.net = torch.hub.load(REPO, name, trust_repo=True).eval()
        probe = torch.zeros(1, 1 + (height // 14) * (width // 14), self.net.embed_dim)
        with torch.no_grad():
            pos = self.net.interpolate_pos_encoding(probe, width, height)
        self.register_buffer("pos", pos.clone())
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.skip = 1 + self.net.num_register_tokens

    def forward(self, image):
        x = self.net.patch_embed((image - self.mean) / self.std)
        x = torch.cat((self.net.cls_token, x), dim=1) + self.pos
        if self.net.register_tokens is not None:
            x = torch.cat((x[:, :1], self.net.register_tokens, x[:, 1:]), dim=1)
        for block in self.net.blocks:
            x = block(x)
        return self.net.norm(x)[:, self.skip:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--height", type=int, default=448)
    p.add_argument("--width", type=int, default=448)
    p.add_argument("--name", default="dinov2_vits14")
    p.add_argument("--output-dir", default="models")
    p.add_argument("--profile", action="store_true", help="also run a farm profile")
    a = p.parse_args()
    if a.height % 14 or a.width % 14:
        raise SystemExit("height and width must be multiples of 14")

    model = PatchFeatures(a.height, a.width, a.name).eval()
    image = torch.rand(1, 3, a.height, a.width)
    with torch.no_grad():
        ours = model(image)
        ref = model.net.forward_features((image - model.mean) / model.std)["x_norm_patchtokens"]
    gap = (ours - ref).abs().max().item()
    print(f"wrapper against the original: largest difference {gap:.2e}, shape {tuple(ours.shape)}")
    if gap > 1e-3:
        raise SystemExit("the wrapper does not match the original model")

    out = Path(a.output_dir)
    out.mkdir(exist_ok=True)
    stem = f"{a.name}_{a.width}x{a.height}_float"
    with torch.no_grad():
        traced = torch.jit.trace(model, image, check_trace=False)
    device = hub.Device(attributes="chipset:qualcomm-qcs9075")
    job = hub.submit_compile_job(
        model=traced, input_specs={"image": tuple(image.shape)}, device=device, name=stem,
        options="--target_runtime tflite --output_names patches --force_channel_last_input image")
    job.wait()
    status = job.get_status()
    print(job.job_id, status.code, status.message or "")
    if not status.success:
        raise SystemExit(1)
    path = job.get_target_model().download(str(out / f"{stem}.tflite"))
    info = {"compile_job": job.job_id, "file": Path(path).name,
            "bytes": Path(path).stat().st_size, "wrapper_gap": gap}
    if a.profile:
        prof = hub.submit_profile_job(model=job.get_target_model(), device=device, name=stem)
        prof.wait()
        if prof.get_status().success:
            d = prof.download_profile()
            units = {}
            for layer in d["execution_detail"]:
                units[layer["compute_unit"]] = units.get(layer["compute_unit"], 0) + 1
            info |= {"profile_job": prof.job_id, "farm_layers": units,
                     "farm_ms": d["execution_summary"]["estimated_inference_time"] / 1000}
        else:
            info["profile_error"] = prof.get_status().message
    Path("results/export").mkdir(parents=True, exist_ok=True)
    Path(f"results/export/{stem}.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
