"""Load official Enfold from ENFOLD_ROOT and run the action head on full_z.

``decode_from_full_z`` appends proprio to ``full_z`` and runs ActionDiT.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from enfold.constants import HORIZON, NUM_INFERENCE_STEPS, PROMPT_TEMPLATE
from enfold.paths import apply_runtime_env, checkpoint_for, require_enfold_root, stats_for


_CACHE: dict[str, Any] = {}
_PROMPT_CACHE: dict[str, tuple[Any, Any]] = {}


def prompt_for(instruction: str) -> str:
    return PROMPT_TEMPLATE.format(task=str(instruction))


def assert_full_z_surface() -> dict[str, str]:
    """Import the official model factory and confirm the action-head path."""
    require_enfold_root()
    from enfold.runtime import create_enfold_model

    if not callable(create_enfold_model):
        raise RuntimeError("official create_enfold_model is missing")
    return {"factory": "enfold.runtime.create_enfold_model", "site": "full_z"}


def _compose(suite: str):
    root = require_enfold_root()
    from hydra import compose, initialize_config_dir
    from enfold.utils.config_resolvers import register_default_resolvers

    register_default_resolvers()
    key = "robotwin" if suite == "robotwin" else "libero"
    config_name = "sim_robotwin" if key == "robotwin" else "sim_libero"
    task = "task=enfold_robotwin" if key == "robotwin" else "task=enfold_libero"
    ckpt = checkpoint_for(key)
    stats = stats_for(key)
    with initialize_config_dir(version_base="1.3", config_dir=str(root / "configs")):
        cfg = compose(
            config_name=config_name,
            overrides=[
                task,
                f"ckpt={ckpt}",
                f"EVALUATION.dataset_stats_path={stats}",
                "model.action_only_eval=true",
                "model.skip_dit_load_from_pretrain=true",
                "model.load_text_encoder=true",
            ],
        )
    return cfg


def load_model(suite: str, device: str = "cuda"):
    """Return ``(model, processor)`` for ``libero`` or ``robotwin``."""
    import torch
    from hydra.utils import instantiate
    from enfold.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

    apply_runtime_env()
    key = "robotwin" if suite == "robotwin" else "libero"
    cache_key = f"{key}:{device}"
    cached = _CACHE.get(cache_key)
    if cached is not None:
        return cached
    cfg = _compose(key)
    model_dtype = torch.bfloat16 if str(cfg.get("mixed_precision", "bf16")) == "bf16" else torch.float32
    model = instantiate(cfg.model, model_dtype=model_dtype, device=device)
    ckpt = checkpoint_for(key)
    if not hasattr(model, "load_checkpoint"):
        raise RuntimeError("Enfold model has no load_checkpoint")
    model.load_checkpoint(str(ckpt))
    model = model.to(device).eval()
    if not hasattr(model, "_student_condition") or not hasattr(model, "action_head"):
        raise RuntimeError("deployed Enfold is missing _student_condition or action_head")
    processor = instantiate(cfg.data.train.processor).eval()
    stats = stats_for(key)
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(stats)))
    _CACHE[cache_key] = (model, processor)
    return model, processor


def encode_prompt(model: Any, instruction: str):
    import torch

    prompt = prompt_for(instruction)
    cached = _PROMPT_CACHE.get(prompt)
    if cached is not None:
        return cached
    with torch.no_grad():
        context, mask = model.encode_prompt(prompt)
    _PROMPT_CACHE[prompt] = (context, mask)
    return context, mask


def capture_full_z(model: Any, image, instruction: str):
    """Run the student and return ``(full_z, mask)``.

    ``full_z`` is ``action_condition`` before proprio. This is the tensor the
    action head reads.
    """
    context, context_mask = encode_prompt(model, instruction)
    if image.ndim == 3:
        image = image.unsqueeze(0)
    image = image.to(device=model.device, dtype=model.torch_dtype)
    _, _, full_z, mask = model._student_condition(
        input_image=image,
        prompt=None,
        context=context,
        context_mask=context_mask,
        drop_text=False,
    )
    return full_z, mask


def normalize_proprio(processor: Any, state: np.ndarray):
    import torch

    state_meta = processor.shape_meta["state"]
    state_key = state_meta[0]["key"]
    batch = {"state": {state_key: torch.as_tensor(np.asarray(state, dtype=np.float32)).unsqueeze(0)}}
    batch = processor.action_state_transform(batch)
    batch = processor.normalizer.forward(batch)
    return batch["state"][state_key]


def denormalize_action(processor: Any, action, *, suite: str) -> np.ndarray:
    """Map the action-head output to the env action."""
    import torch

    apply_runtime_env()

    tensor = action if torch.is_tensor(action) else torch.as_tensor(action)
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    tensor = tensor.detach().to(dtype=torch.float32, device="cpu")
    if suite == "robotwin":
        denorm = processor.denormalize_action(tensor)
        array = denorm.detach().cpu().numpy()
        return np.asarray(array[0] if array.ndim == 3 else array, dtype=np.float64)
    from eval_libero_single import _denormalize_action
    from libero_utils import invert_gripper_action

    array = _denormalize_action(tensor, processor)
    array = np.asarray(array, dtype=np.float32)
    array[..., -1] = array[..., -1] * 2.0 - 1.0
    array = invert_gripper_action(array).astype(np.float32)
    return np.asarray(array[0] if array.ndim == 3 else array, dtype=np.float64)


def sample_action_noise(model: Any, *, horizon: int = HORIZON, seed: int = 0):
    import torch

    generator = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF)
    return torch.randn(
        (1, int(horizon), int(model.action_head.action_dim)),
        generator=generator,
        dtype=torch.float32,
    )


def decode_from_full_z(
    model: Any,
    full_z,
    mask,
    proprio,
    action_noise,
    *,
    horizon: int = HORIZON,
    num_inference_steps: int = NUM_INFERENCE_STEPS,
):
    """ActionDiT on a (possibly patched) full_z. The image is not read again."""
    import torch

    condition, condition_mask = model._append_proprio_to_action_condition(full_z, mask, proprio)
    action = action_noise.detach().to(device=model.device, dtype=model.torch_dtype).clone()
    if action.ndim == 2:
        action = action.unsqueeze(0)
    timesteps, deltas = model.infer_action_scheduler.build_inference_schedule(
        num_inference_steps=int(num_inference_steps),
        device=model.device,
        dtype=action.dtype,
        shift_override=None,
    )
    for step_t, step_delta in zip(timesteps, deltas):
        timestep = step_t.unsqueeze(0).to(device=model.device, dtype=action.dtype)
        pred = model.action_head(action, timestep, condition, condition_mask)
        action = model.infer_action_scheduler.step(pred, step_delta, action)
    return action


def decode_from_image(
    model: Any,
    image,
    instruction: str,
    proprio,
    action_noise,
    *,
    horizon: int = HORIZON,
    num_inference_steps: int = NUM_INFERENCE_STEPS,
    enable_grad: bool = False,
) -> dict[str, Any]:
    """Image -> full_z -> action. Gradients reach the image only if requested."""
    import torch

    context = torch.enable_grad() if enable_grad else torch.no_grad()
    with context:
        full_z, mask = capture_full_z(model, image, instruction)
        action = decode_from_full_z(
            model,
            full_z,
            mask,
            proprio,
            action_noise,
            horizon=horizon,
            num_inference_steps=num_inference_steps,
        )
    return {"action": action, "full_z": full_z, "mask": mask}
