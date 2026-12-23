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



TXT2IMG_NEGATIVE = (
    "blurry, lowres, jpeg artifacts, deformed, distorted, bad anatomy, extra limbs, duplicate, cropped, "
    "text, watermark, logo, signature, frame, border"
)

# Width x height per model family and aspect; multiples of 64, ~1 MP for SDXL, ~0.4 MP for SD1.5.
_SIZES = {
    "sdxl": {"landscape": (1216, 832), "square": (1024, 1024), "portrait": (832, 1216)},
    "sd15": {"landscape": (768, 512), "square": (512, 512), "portrait": (512, 768)},
}


def txt2img_size(family: str, aspect: str) -> tuple[int, int]:
    table = _SIZES.get(family, _SIZES["sdxl"])
    return table.get(aspect, table["landscape"])


def txt2img_workflow(
    *,
    checkpoint: str,
    prompt: str,
    negative: str = TXT2IMG_NEGATIVE,
    count: int = 4,
    width: int = 1216,
    height: int = 832,
    steps: int = 28,
    cfg: float = 5.5,
    seed: int | None = None,
    sampler: str = "dpmpp_2m",
    scheduler: str = "karras",
) -> dict:
    """Text -> `count` different images (one sampler per image, different seeds, so an 8 GB GPU never holds a batch)."""
    seed = random.randint(0, 2**48) if seed is None else seed
    wf: dict = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
    }
    for i in range(count):
        k, d, sv = f"{10 + i * 3}", f"{11 + i * 3}", f"{12 + i * 3}"
        wf[k] = {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "seed": seed + i * 7919, "steps": steps, "cfg": cfg,
            "sampler_name": sampler, "scheduler": scheduler,
            "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0], "denoise": 1.0}}
        wf[d] = {"class_type": "VAEDecode", "inputs": {"samples": [k, 0], "vae": ["1", 2]}}
        wf[sv] = {"class_type": "SaveImage", "inputs": {"images": [d, 0], "filename_prefix": f"three_img_video/gen_{i + 1}"}}
    return wf


# ---------------------------------------------------------------------------
# Local MiniMax H3 (open weights, runs inside ComfyUI, no account needed).
# Mirrors David's "Minimax H3 Ref 2 Img 2 Video" workflow: ref2va UNET + turbo LoRA,
# a short clip conditioned on the photoreal image, and one frame saved as the still.
# ---------------------------------------------------------------------------

H3_STILL_PROMPT = (
    "Photorealistic film still, a real interior photograph taken on location with a full-frame camera, 24mm lens, "
    "at eye level from inside the room, natural daylight through the window. The same room as the first reference: "
    "same furniture in the same places, same colours and materials{objects}. Walls, floor and ceiling enclose the frame; "
    "nothing outside the room is visible. Real wooden floorboards with grain, real fabric weave, painted wall texture, small everyday imperfections, "
    "natural light falloff, soft realistic shadows, subtle sensor grain, true-to-life white balance. "
    "Static camera, no camera movement, nothing moves. One continuous shot. No people. Silence. "
    "It must look like the real world, not a 3D render, not CGI, not a video game, not a miniature or dollhouse."
)


def h3_still_prompt(labels: list[str], extra: str = "") -> str:
    things = ", ".join(dict.fromkeys(l for l in labels if l))
    p = H3_STILL_PROMPT.format(objects=f" ({things})" if things else "")
    return p + (" " + extra.strip() if extra.strip() else "")


def snap_dims(w: int, h: int, megapixels: float = 1.0, multiple: int = 32) -> tuple[int, int]:
    """Keep the source aspect ratio at ~megapixels, rounded to the node's step."""
    import math

    scale = math.sqrt(megapixels * 1024 * 1024 / (w * h))
    return max(multiple, round(w * scale / multiple) * multiple), max(multiple, round(h * scale / multiple) * multiple)


def h3_still_workflow(
    *,
    image_name: str,
    prompt: str,
    width: int,
    height: int,
    unet: str,
    clip: str,
    video_vae: str,
    audio_vae: str | None,
    turbo_lora: str | None,
    layout_image_name: str | None = None,
    steps: int | None = None,
    length: int = 56,
    frame_index: int = 24,
    seed: int | None = None,
) -> dict:
    seed = random.randint(0, 2**48) if seed is None else seed
    steps = steps or (4 if turbo_lora else 20)
    length = max(5, length - ((length - 5) % 17))  # node needs 5 + 17k frames
    frame_index = min(frame_index, length - 1)
    model_ref = ["3", 0]
    wf: dict = {
        "1": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "2": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "4": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip, "type": "minimax", "device": "default"}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": video_vae}},
        "7": {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {
            "clip": ["4", 0], "vae": ["5", 0], "prompt": prompt,
            "width": width, "height": height, "length": length, "ref_image_size": "match",
            "ref_images.ref_image_0": ["1", 0]}},
        "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        "9": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "12": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["9", 0], "guider": ["11", 0], "sampler": ["8", 0], "sigmas": ["10", 0], "latent_image": ["7", 1]}},
        "13": {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["5", 0]}},
        "14": {"class_type": "ImageFromBatch", "inputs": {"image": ["13", 0], "batch_index": frame_index, "length": 1}},
        "15": {"class_type": "SaveImage", "inputs": {"images": ["14", 0], "filename_prefix": "three_img_video/h3_still"}},
    }
    if turbo_lora:
        wf["3"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["2", 0], "lora_name": turbo_lora, "strength_model": 1.0}}
    else:
        model_ref = ["2", 0]
    if audio_vae:
        wf["6"] = {"class_type": "VAELoader", "inputs": {"vae_name": audio_vae}}
        wf["7"]["inputs"]["audio_vae"] = ["6", 0]
    if layout_image_name:
        wf["16"] = {"class_type": "LoadImage", "inputs": {"image": layout_image_name}}
        wf["7"]["inputs"]["ref_images.ref_image_1"] = ["16", 0]
    wf["10"] = {"class_type": "BasicScheduler", "inputs": {"model": model_ref, "scheduler": "simple", "steps": steps, "denoise": 1.0}}
    wf["11"] = {"class_type": "BasicGuider", "inputs": {"model": model_ref, "conditioning": ["7", 0]}}
    return wf


def hunyuan3d_workflow(image_name: str, checkpoint: str, seed: int = 0, steps: int = 20, cfg: float = 6.0,
                       octree_resolution: int = 256, sampling_input: bool = False) -> dict:
    """Image -> untextured 3D mesh (GLB) with ComfyUI's built-in Hunyuan3D-2 nodes (about 5-6 GB of VRAM).

    Same graph as ComfyUI's "Hunyuan3D 2.0 image to model" template: CLIP-vision of the cut-out object,
    flow sampling, voxel decode, surface-net mesh, SaveGLB.
    """
    sampling = {"model": ["1", 0], "shift": 1.0}
    if sampling_input:  # newer ComfyUI builds added a "sampling" dropdown to this node
        sampling["sampling"] = "flow"
    return {
        "1": {"class_type": "ImageOnlyCheckpointLoader", "inputs": {"ckpt_name": checkpoint}},
        "2": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "3": {"class_type": "CLIPVisionEncode", "inputs": {"clip_vision": ["1", 1], "image": ["2", 0], "crop": "center"}},
        "4": {"class_type": "Hunyuan3Dv2Conditioning", "inputs": {"clip_vision_output": ["3", 0]}},
        "5": {"class_type": "ModelSamplingAuraFlow", "inputs": sampling},
        "6": {"class_type": "EmptyLatentHunyuan3Dv2", "inputs": {"resolution": 3072, "batch_size": 1}},
        "7": {"class_type": "KSampler", "inputs": {
            "model": ["5", 0], "positive": ["4", 0], "negative": ["4", 1], "latent_image": ["6", 0],
            "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0}},
        "8": {"class_type": "VAEDecodeHunyuan3D", "inputs": {
            "samples": ["7", 0], "vae": ["1", 2], "num_chunks": 8000, "octree_resolution": octree_resolution}},
        "9": {"class_type": "VoxelToMesh", "inputs": {"voxel": ["8", 0], "algorithm": "surface net", "threshold": 0.6}},
        "10": {"class_type": "SaveGLB", "inputs": {"mesh": ["9", 0], "filename_prefix": "three_img_video/mesh"}},
    }


def inpaint_workflow(image_name: str, checkpoint: str, prompt: str, negative: str, seed: int | None = None,
                     steps: int = 25, cfg: float = 6.0, grow_mask_by: int = 8) -> dict:
    """Paint over the transparent part of image_name (ComfyUI's LoadImage turns transparency into the mask).
    Works with an ordinary checkpoint; a dedicated inpainting checkpoint is better if you have one."""
    seed = random.randint(0, 2**48) if seed is None else seed
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}},
        "2": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["1", 1]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["1", 1]}},
        "5": {"class_type": "VAEEncodeForInpaint", "inputs": {
            "pixels": ["2", 0], "vae": ["1", 2], "mask": ["2", 1], "grow_mask_by": grow_mask_by}},
        "6": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "dpmpp_2m",
            "scheduler": "karras", "positive": ["3", 0], "negative": ["4", 0], "latent_image": ["5", 0], "denoise": 1.0}},
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
        "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": "three_img_video/room_inpaint"}},
    }


def h3_control_length(frames: int) -> int:
    """MiniMax H3 makes 5 + 17k frames (up to 362, about 15 s at 24 fps); the nearest such length not longer
    than frames (at least 5)."""
    frames = min(int(frames), 362)
    return max(5, frames - ((frames - 5) % 17)) if frames >= 5 else 5


def h3_control_video_workflow(
    *,
    reference_names: list[str],
    control_video_name: str,
    prompt: str,
    width: int,
    height: int,
    length: int,
    unet: str,
    clip: str,
    video_vae: str,
    audio_vae: str | None,
    turbo_lora: str | None,
    controlnet_patch: str,
    strength: float = 1.0,
    end_percent: float = 1.0,
    steps: int | None = None,
    seed: int | None = None,
    fps: float = 24.0,
    skip_frames: int = 0,
    blockout_video_name: str | None = None,
    use_control: bool = True,
    blockout_scale: float = 1.0,
    prefix: str = "three_img_video/director",
) -> dict:
    """Local MiniMax H3 'paints over' a rendered animation: the control video (grey set, depth or pose, from the
    three.js stage) fixes where every person is and how they move; the reference pictures (character sheets, objects,
    the place) give the look. reference_names[i] is <Picture i+1> in the prompt (up to 9).
    Nodes: ModelPatchLoader + MiniMaxH3FunControlNetApply (ComfyUI's MiniMax H3 Fun ControlNet Union).
    blockout_video_name: the grey blockout, also given to H3 as its native reference video (<Video 1> in the prompt),
    so the model sees the cuts, lenses and moves it has to copy. skip_frames: where this clip starts in the videos
    (a long film is made as several clips). use_control=False drops the Fun ControlNet (reference video only)."""
    seed = random.randint(0, 2**48) if seed is None else seed
    steps = steps or (4 if turbo_lora else 20)
    length = h3_control_length(length)
    base = ["3", 0] if turbo_lora else ["2", 0]
    wf: dict = {
        "2": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "4": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip, "type": "minimax", "device": "default"}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": video_vae}},
        "20": {"class_type": "ModelPatchLoader", "inputs": {"name": controlnet_patch}},
        "21": {"class_type": "VHS_LoadVideo", "inputs": {
            "video": control_video_name, "force_rate": fps, "custom_width": width, "custom_height": height,
            "frame_load_cap": length, "skip_first_frames": int(skip_frames), "select_every_nth": 1}},
        "22": {"class_type": "MiniMaxH3FunControlNetApply", "inputs": {
            "model": base, "model_patch": ["20", 0], "vae": ["5", 0], "strength": strength,
            "start_percent": 0.0, "end_percent": end_percent, "control_video": ["21", 0]}},
        "7": {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {
            "clip": ["4", 0], "vae": ["5", 0], "prompt": prompt, "width": width, "height": height,
            "length": length, "ref_image_size": "match"}},
        "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        "9": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "10": {"class_type": "BasicScheduler", "inputs": {"model": ["22", 0], "scheduler": "simple", "steps": steps, "denoise": 1.0}},
        "11": {"class_type": "BasicGuider", "inputs": {"model": ["22", 0], "conditioning": ["7", 0]}},
        "12": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["9", 0], "guider": ["11", 0], "sampler": ["8", 0], "sigmas": ["10", 0], "latent_image": ["7", 1]}},
        "13": {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["5", 0]}},
        "23": {"class_type": "VHS_VideoCombine", "inputs": {
            "images": ["13", 0], "frame_rate": fps, "loop_count": 0, "filename_prefix": "three_img_video/director",
            "format": "video/h264-mp4", "pingpong": False, "save_output": True}},
    }
    if blockout_video_name:
        if blockout_video_name == control_video_name and blockout_scale >= 1.0:
            wf["7"]["inputs"]["ref_videos.ref_video_0"] = ["21", 0]
        else:
            wf["24"] = {"class_type": "VHS_LoadVideo", "inputs": {
                "video": blockout_video_name, "force_rate": fps,
                # a smaller copy of the blockout costs the GPU less memory (it is a guide, not the picture)
                "custom_width": max(64, int(width * blockout_scale) // 32 * 32),
                "custom_height": max(64, int(height * blockout_scale) // 32 * 32),
                "frame_load_cap": length, "skip_first_frames": int(skip_frames), "select_every_nth": 1}}
            wf["7"]["inputs"]["ref_videos.ref_video_0"] = ["24", 0]
    if not use_control:
        del wf["22"], wf["20"]
        if not blockout_video_name:
            del wf["21"]
        for k in ("10", "11"):
            wf[k]["inputs"]["model"] = base
    wf["23"]["inputs"]["filename_prefix"] = prefix
    for i, name in enumerate(reference_names[:9]):
        wf[f"30{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        wf["7"]["inputs"][f"ref_images.ref_image_{i}"] = [f"30{i}", 0]
    if turbo_lora:
        wf["3"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["2", 0], "lora_name": turbo_lora, "strength_model": 1.0}}
    if audio_vae:
        wf["6"] = {"class_type": "VAELoader", "inputs": {"vae_name": audio_vae}}
        wf["7"]["inputs"]["audio_vae"] = ["6", 0]
    return wf
