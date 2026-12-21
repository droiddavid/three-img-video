"""Built-in ComfyUI workflows (API format), so you don't have to paste one."""

import random

DEFAULT_NEGATIVE = (
    "cartoon, 3d render, cgi, low poly, flat shading, plastic, toy, illustration, painting, sketch, "
    "blurry, lowres, distorted, deformed furniture, extra objects, text, watermark, logo"
)


def photoreal_prompt(style: str, title: str, labels: list[str]) -> str:
    things = ", ".join(dict.fromkeys(l for l in labels if l))  # de-duplicate, keep order
    base = f"professional architectural interior photograph, {title}" if title else "professional architectural photograph"
    parts = [base]
    if things:
        parts.append(things)
    if style.strip():
        parts.append(style.strip())
    parts.append("photorealistic, natural light, realistic materials and textures, 35mm lens, sharp focus, high detail")
    return ", ".join(parts)


def photoreal_workflow(
    *,
    checkpoint: str,
    image_name: str,
    prompt: str,
    negative: str = DEFAULT_NEGATIVE,
    denoise: float = 0.6,
    steps: int = 30,
    cfg: float = 6.0,
    seed: int | None = None,
    megapixels: float = 1.0,
    controlnet: str | None = None,
    control_image_name: str | None = None,
    control_strength: float = 0.7,
    sampler: str = "dpmpp_2m",
    scheduler: str = "karras",
) -> dict:
    """img2img on the three.js snapshot. With a ControlNet (depth works best) the
    layout is locked to the depth pass, so you can raise denoise for more realism."""
    seed = random.randint(0, 2**48) if seed is None else seed
    wf: dict = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}},
        "2": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "3": {"class_type": "ImageScaleToTotalPixels",
              "inputs": {"image": ["2", 0], "upscale_method": "lanczos", "megapixels": megapixels, "resolution_steps": 8}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["1", 1]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["1", 1]}},
        "6": {"class_type": "VAEEncode", "inputs": {"pixels": ["3", 0], "vae": ["1", 2]}},
        "7": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "seed": seed, "steps": steps, "cfg": cfg,
            "sampler_name": sampler, "scheduler": scheduler,
            "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0], "denoise": denoise}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["1", 2]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "three_img_video/photoreal"}},
    }
    if controlnet:
        wf["10"] = {"class_type": "LoadImage", "inputs": {"image": control_image_name or image_name}}
        wf["11"] = {"class_type": "ImageScaleToTotalPixels",
                    "inputs": {"image": ["10", 0], "upscale_method": "lanczos", "megapixels": megapixels, "resolution_steps": 8}}
        wf["12"] = {"class_type": "ControlNetLoader", "inputs": {"control_net_name": controlnet}}
        wf["13"] = {"class_type": "ControlNetApplyAdvanced", "inputs": {
            "positive": ["4", 0], "negative": ["5", 0], "control_net": ["12", 0], "image": ["11", 0],
            "strength": control_strength, "start_percent": 0.0, "end_percent": 0.85, "vae": ["1", 2]}}
        wf["7"]["inputs"]["positive"] = ["13", 0]
        wf["7"]["inputs"]["negative"] = ["13", 1]
    return wf
