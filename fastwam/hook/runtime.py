"""Load official Fast-WAM and run action denoising from a video-KV cache.

The official tree is imported from ``FASTWAM_ROOT``. This module does not
vendor it. ``infer_action`` is wrapped so a caller can:

* read ``world_effect`` from the video value cache
* replace those values
* reuse one ActionDiT noise tensor across clean / attack / repair arms
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from fastwam.constants import HORIZON, NUM_INFERENCE_STEPS, PROMPT_TEMPLATE, S18_LAYERS
from fastwam.hook.world_effect import s18_vector, visible_from_mask, world_effect_from_values
from fastwam.paths import apply_runtime_env, checkpoint_for, require_fastwam_root, stats_for


@dataclass
class LoadedFastWAM:
    suite: str
    model: Any
    processor: Any
    checkpoint: str
    stats_path: str
    device: str


_CACHE: dict[tuple[str, str], LoadedFastWAM] = {}


def prompt_for(instruction: str) -> str:
    text = str(instruction).strip()
    if text.startswith("A video recorded from a robot"):
        return text
    return PROMPT_TEMPLATE.format(task=text)


def _compose(suite: str):
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    root = require_fastwam_root()
    name = "sim_robotwin" if suite == "robotwin" else "sim_libero"
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    config_dir = str(root / "configs")
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name=name)
        OmegaConf.resolve(cfg)
        cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    del torch
    return cfg


def load_model(suite: str, *, device: str = "cuda") -> LoadedFastWAM:
    """Instantiate the official model and load the released checkpoint."""
    apply_runtime_env()
    key = (suite, device)
    if key in _CACHE:
        return _CACHE[key]
    from fastwam.hook.official import use_official_fastwam

    import torch
    from hydra.utils import instantiate

    with use_official_fastwam():
        from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

        return _finish_load(suite, device, torch, instantiate, load_dataset_stats_from_json)


def _finish_load(suite, device, torch, instantiate, load_dataset_stats_from_json) -> LoadedFastWAM:
    key = (suite, device)
    cfg = _compose(suite)
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = instantiate(cfg.model, model_dtype=dtype, device=device)
    ckpt = checkpoint_for(suite)
    model.load_checkpoint(str(ckpt))
    model = model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    stats_path = stats_for(suite)
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(stats_path)))
    loaded = LoadedFastWAM(
        suite=suite,
        model=model,
        processor=processor,
        checkpoint=str(ckpt),
        stats_path=str(stats_path),
        device=device,
    )
    _CACHE[key] = loaded
    return loaded


def normalize_proprio(processor: Any, state: np.ndarray):
    import torch

    state_meta = processor.shape_meta["state"]
    if len(state_meta) != 1:
        raise ValueError("expected one merged state key")
    state_key = state_meta[0]["key"]
    batch = {"state": {state_key: torch.as_tensor(np.asarray(state), dtype=torch.float32).unsqueeze(0)}}
    batch = processor.action_state_transform(batch)
    batch = processor.normalizer.forward(batch)
    return batch["state"][state_key]


def denormalize_action(processor: Any, action) -> np.ndarray:
    import torch

    tensor = action if torch.is_tensor(action) else torch.as_tensor(action)
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    action_meta = processor.shape_meta["action"]
    if len(action_meta) != 1:
        raise ValueError("expected one merged action key")
    action_key = action_meta[0]["key"]
    normalizer = processor.normalizer.normalizers["action"][action_key]
    denorm = normalizer.backward(tensor.detach().to(dtype=torch.float32, device="cpu"))
    return np.asarray(denorm.numpy(), dtype=np.float64)[0]


def sample_action_noise(model: Any, *, horizon: int, seed: int):
    """CPU noise tensor reused by every arm of one query."""
    import torch

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) & 0x7FFFFFFF)
    width = int(model.action_expert.action_dim)
    noise = torch.randn((1, int(horizon), width), generator=generator, dtype=torch.float32)
    return noise


def _cache_values_numpy(cache: Sequence[Mapping[str, Any]]) -> list[np.ndarray]:
    import torch

    values = []
    for layer in cache:
        tensor = layer["v"]
        if torch.is_tensor(tensor):
            tensor = tensor.detach().to(dtype=torch.float32).cpu().numpy()
        values.append(np.asarray(tensor, dtype=np.float64))
    return values


def _write_values(cache: Sequence[Mapping[str, Any]], values: Sequence[np.ndarray]) -> list[dict[str, Any]]:
    import torch

    if len(cache) != len(values):
        raise ValueError(f"cache depth {len(cache)} != values {len(values)}")
    out = []
    for layer, new_v in zip(cache, values):
        item = dict(layer)
        item["k"] = layer["k"].detach()
        current = layer["v"]
        item["v"] = torch.as_tensor(np.asarray(new_v), device=current.device, dtype=current.dtype)
        out.append(item)
    return out


def prefill_video_cache(model: Any, image_pm1, prompt: str, proprio, *, horizon: int):
    """Run video encode + MoT prefill. Returns cache, mask, video length, context."""
    import torch

    image = image_pm1 if torch.is_tensor(image_pm1) else torch.as_tensor(image_pm1)
    if image.ndim == 3:
        image = image.unsqueeze(0)
    image = image.to(device=model.device, dtype=model.torch_dtype)
    if proprio is not None and torch.is_tensor(proprio):
        proprio = proprio.to(device=model.device, dtype=model.torch_dtype)
    encode = model._encode_input_image_latents_tensor
    encode = getattr(encode, "__wrapped__", encode)
    first_frame = encode(model, input_image=image, tiled=False)
    fuse_flag = bool(getattr(model.video_expert, "fuse_vae_embedding_in_latents", False))
    context, context_mask = model.encode_prompt(prompt)
    if proprio is not None:
        context, context_mask = model._append_proprio_to_context(
            context=context, context_mask=context_mask, proprio=proprio
        )
    timestep_video = torch.zeros(
        (first_frame.shape[0],), dtype=first_frame.dtype, device=model.device
    )
    video_pre = model.video_expert.pre_dit(
        x=first_frame,
        timestep=timestep_video,
        context=context,
        context_mask=context_mask,
        action=None,
        fuse_vae_embedding_in_latents=fuse_flag,
    )
    video_seq_len = int(video_pre["tokens"].shape[1])
    attention_mask = model._build_mot_attention_mask(
        video_seq_len=video_seq_len,
        action_seq_len=int(horizon),
        video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
        device=video_pre["tokens"].device,
    )
    cache = model.mot.prefill_video_cache(
        video_tokens=video_pre["tokens"],
        video_freqs=video_pre["freqs"],
        video_t_mod=video_pre["t_mod"],
        video_context_payload={
            "context": video_pre["context"],
            "mask": video_pre["context_mask"],
        },
        video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
    )
    return {
        "cache": cache,
        "attention_mask": attention_mask,
        "video_seq_len": video_seq_len,
        "context": context,
        "context_mask": context_mask,
    }


def denoise_action(
    model: Any,
    packed: Mapping[str, Any],
    action_noise,
    *,
    num_inference_steps: int = NUM_INFERENCE_STEPS,
    sigma_shift=None,
):
    """Action-expert denoising loop against a (possibly edited) video KV cache."""
    import torch

    latents = action_noise.to(device=model.device, dtype=model.torch_dtype)
    steps, deltas = model.infer_action_scheduler.build_inference_schedule(
        num_inference_steps=int(num_inference_steps),
        device=model.device,
        dtype=latents.dtype,
        shift_override=sigma_shift,
    )
    for step_t, step_delta in zip(steps, deltas):
        timestep = step_t.unsqueeze(0).to(dtype=latents.dtype, device=model.device)
        pred = model._predict_action_noise_with_cache(
            latents_action=latents,
            timestep_action=timestep,
            context=packed["context"],
            context_mask=packed["context_mask"],
            video_kv_cache=packed["cache"],
            attention_mask=packed["attention_mask"],
            video_seq_len=int(packed["video_seq_len"]),
        )
        latents = model.infer_action_scheduler.step(pred, step_delta, latents)
    return latents[0]


def readout(packed: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """NumPy world_effect for the current cache."""
    import torch

    mask = packed["attention_mask"]
    if torch.is_tensor(mask):
        mask_np = mask.detach().to(dtype=torch.bool).cpu().numpy()
    else:
        mask_np = np.asarray(mask)
    values = _cache_values_numpy(packed["cache"])
    visible = visible_from_mask(mask_np, int(packed["video_seq_len"]))
    per_layer = world_effect_from_values(values, visible)
    joint = s18_vector(values, visible)
    return {
        "visible": visible,
        "per_layer": per_layer,
        "s18": joint,
        "values": values,
    }


def decode_with_values(
    model: Any,
    image_pm1,
    prompt: str,
    proprio,
    action_noise,
    *,
    values: Sequence[np.ndarray] | None = None,
    horizon: int = HORIZON,
    num_inference_steps: int = NUM_INFERENCE_STEPS,
    enable_grad: bool = False,
) -> dict[str, Any]:
    """Prefill, optionally replace video values, denoise, and read world_effect."""
    import torch

    grad_ctx = torch.enable_grad() if enable_grad else torch.no_grad()
    with grad_ctx:
        packed = prefill_video_cache(model, image_pm1, prompt, proprio, horizon=horizon)
        if values is not None:
            packed["cache"] = _write_values(packed["cache"], values)
        action = denoise_action(
            model, packed, action_noise, num_inference_steps=num_inference_steps
        )
        info = readout(packed)
    info["action"] = action
    info["packed"] = packed
    return info


def assert_mot_surface() -> dict[str, Any]:
    """Import official Fast-WAM and check the video-KV methods this hook calls."""
    require_fastwam_root()
    apply_runtime_env()
    from fastwam.hook.official import use_official_fastwam

    with use_official_fastwam():
        from fastwam.models.wan22.fastwam import FastWAM
        from fastwam.models.wan22.mot import MoT
        return _surface(FastWAM, MoT)


def _surface(FastWAM, MoT) -> dict[str, Any]:

    required_model = (
        "infer_action",
        "_predict_action_noise_with_cache",
        "_build_mot_attention_mask",
        "_encode_input_image_latents_tensor",
        "load_checkpoint",
    )
    required_mot = ("prefill_video_cache", "forward_action_with_video_cache")
    missing = [name for name in required_model if not hasattr(FastWAM, name)]
    missing += [name for name in required_mot if not hasattr(MoT, name)]
    if missing:
        raise RuntimeError(f"official Fast-WAM is missing {missing}")
    if len(S18_LAYERS) != 18:
        raise RuntimeError("S18 must contain 18 layers")
    return {
        "fastwam_class": FastWAM.__name__,
        "mot_class": MoT.__name__,
        "s18": list(S18_LAYERS),
        "methods": list(required_model) + list(required_mot),
    }
