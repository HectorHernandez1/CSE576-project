"""VERL DataProto adapter for VGPO.

The VERL actor/rollout worker must attach `vgpo_focus` (one focus value per response
token) to DataProto.batch before the advantage pass. The upstream VGPO fork does this
inside its actor worker; vanilla VERL does not return hidden states to the driver.
"""

from __future__ import annotations

from .advantages import vgpo_token_advantages


def apply_vgpo_to_dataproto(data, config: dict, *, focus_key: str = "vgpo_focus"):
    """Shape VERL's already-computed GRPO outcome advantages in-place.

    `data.batch[focus_key]` must be [batch,response_length], and `response_mask` plus
    `advantages` must be present. Missing hidden-state focus is an error, never a
    silent GRPO fallback.
    """
    batch = data.batch
    required = {"advantages", "response_mask", focus_key}
    missing = required - set(batch.keys())
    if missing:
        raise RuntimeError(
            "VERL VGPO needs actor-produced visual focus aligned to response tokens; "
            f"missing DataProto.batch keys: {sorted(missing)}"
        )
    visual_rows = batch.get("vgpo_has_visual")
    advantages, metrics = vgpo_token_advantages(
        batch["advantages"], batch[focus_key], batch["response_mask"],
        group_size=int(config.get("group_size", 8)),
        visual_rows=visual_rows,
        use_intra=bool(config.get("use_intra", True)),
        use_inter=bool(config.get("use_inter", True)),
        use_compensation=bool(config.get("use_compensation", True)),
        use_gate=bool(config.get("use_gate", True)),
        late_start=float(config.get("late_start", 0.5)),
        compensation_strength=float(config.get("compensation_strength", 0.3)),
        focus_top_fraction=float(config.get("focus_top_fraction", 0.2)),
    )
    batch["advantages"] = advantages
    return data, {f"vgpo/{name}": float(value.detach().cpu()) for name, value in metrics.items()}


def focus_from_actor_hidden_states(hidden, input_ids, response_length: int, image_token_id: int):
    """Compute response-token visual focus from actor-forward hidden states.

    `hidden` has full prompt+response length. Response hidden states are the positions
    that predict each response token, following causal-LM alignment.
    """
    import torch

    from .advantages import visual_focus_scores

    if hidden.ndim != 3 or input_ids.ndim != 2 or hidden.shape[:2] != input_ids.shape:
        raise ValueError("actor hidden states and input_ids must align as [batch, sequence]")
    prompt_length = input_ids.shape[1] - response_length
    if prompt_length < 1:
        raise ValueError("response length must be shorter than full sequence length")
    # The image prototype comes from visual input locations; focus is aligned to
    # token logits at t-1, which predict response token t.
    response_hidden = hidden[:, prompt_length - 1:prompt_length + response_length - 1]
    if response_hidden.shape[1] != response_length:
        raise ValueError("could not align response hidden states with response tokens")
    image_mask = input_ids.eq(image_token_id)
    response_mask = torch.ones((hidden.shape[0], response_length), device=hidden.device, dtype=torch.bool)
    focus, has_visual = visual_focus_scores(hidden, response_hidden, image_mask, response_mask)
    return focus, has_visual


class VGPOAdvantageMixin:
    """VERL RayPPOTrainer mixin; actor rollout code must populate vgpo_focus first.

    Use with the VERL trainer whose fit loop calls `_fit_compute_advantage`, for
    example `class MMRQRVGPOTrainer(VGPOAdvantageMixin, RayPPOTrainer)`. The upstream
    trainer API changes across releases, so this is intentionally an explicit mixin
    rather than a silent monkey patch of a globally installed VERL package.
    """

    def __init__(self, *args, vgpo_config: dict | None = None, **kwargs):
        self.vgpo_config = dict(vgpo_config or {})
        super().__init__(*args, **kwargs)

    def _fit_compute_advantage(self, batch):
        batch = super()._fit_compute_advantage(batch)
        batch, metrics = apply_vgpo_to_dataproto(
            batch, self.vgpo_config, focus_key=self.vgpo_config.get("focus_key", "vgpo_focus")
        )
        if hasattr(self, "metrics"):
            self.metrics.update(metrics)
        return batch
