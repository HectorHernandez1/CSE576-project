"""VGPO visual-focus scoring and dual-grained advantage shaping.

This is the framework-neutral core shared by the TRL and VERL adapters. Inputs are
already aligned to completion tokens; model-specific hidden-state extraction belongs
in the backend adapters.
"""

from __future__ import annotations


def visual_focus_scores(
    image_hidden: "torch.Tensor",
    completion_hidden: "torch.Tensor",
    image_mask: "torch.Tensor",
    completion_mask: "torch.Tensor",
    eps: float = 1e-6,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Return (rho[B,T], has_visual[B]) from per-token hidden states.

    The visual prototype is the mean hidden state over image placeholder positions.
    Rows without image tokens receive zero focus and `has_visual=False`.
    """
    import torch
    import torch.nn.functional as F

    if image_hidden.ndim != 3 or completion_hidden.ndim != 3:
        raise ValueError("image_hidden and completion_hidden must have shape [batch, tokens, hidden]")
    if image_mask.shape != image_hidden.shape[:2] or completion_mask.shape != completion_hidden.shape[:2]:
        raise ValueError("hidden-state and token-mask dimensions do not align")
    if image_hidden.shape[0] != completion_hidden.shape[0] or image_hidden.shape[2] != completion_hidden.shape[2]:
        raise ValueError("image and completion hidden states must have matching batch and hidden dimensions")

    image_mask = image_mask.to(dtype=torch.bool, device=image_hidden.device)
    completion_mask = completion_mask.to(dtype=torch.bool, device=completion_hidden.device)
    counts = image_mask.sum(dim=1)
    has_visual = counts > 0
    prototype = (image_hidden * image_mask.unsqueeze(-1)).sum(dim=1)
    prototype = prototype / counts.clamp(min=1).unsqueeze(-1)
    similarity = F.cosine_similarity(completion_hidden.float(), prototype[:, None, :].float(), dim=-1, eps=eps)
    focus = ((similarity + 1.0) * 0.5).to(completion_hidden.dtype)
    focus = focus * completion_mask.to(focus.dtype) * has_visual[:, None].to(focus.dtype)
    return focus, has_visual


def vgpo_token_advantages(
    outcome_advantages: "torch.Tensor",
    focus: "torch.Tensor",
    completion_mask: "torch.Tensor",
    group_size: int,
    *,
    visual_rows: "torch.Tensor | None" = None,
    use_intra: bool = True,
    use_inter: bool = True,
    use_compensation: bool = True,
    use_gate: bool = True,
    late_start: float = 0.5,
    compensation_strength: float = 0.3,
    focus_top_fraction: float = 0.2,
    eps: float = 1e-6,
) -> tuple["torch.Tensor", dict[str, "torch.Tensor"]]:
    """Apply VGPO Eq. 5-12 to outcome advantages; return token advantages and metrics.

    Each contiguous `group_size` rows are sampled rollouts for one prompt, matching
    the standard GRPO batching convention. Rows whose focus is all zero (no image)
    get neutral multipliers. `outcome_advantages` may be [B] or [B,1].
    """
    import torch

    if outcome_advantages.ndim == 2 and outcome_advantages.shape[1] == 1:
        outcome_advantages = outcome_advantages[:, 0]
    if outcome_advantages.ndim != 1:
        raise ValueError("outcome_advantages must have shape [batch] or [batch, 1]")
    if focus.ndim != 2 or completion_mask.shape != focus.shape or focus.shape[0] != outcome_advantages.shape[0]:
        raise ValueError("focus, completion_mask, and outcome_advantages batch dimensions must align")
    if group_size < 1 or outcome_advantages.numel() % group_size:
        raise ValueError("local rollout count must be divisible by group_size")
    if not 0.0 <= late_start < 1.0 or not 0.0 < focus_top_fraction <= 1.0:
        raise ValueError("late_start must be in [0,1), focus_top_fraction must be in (0,1]")

    mask = completion_mask.to(device=focus.device, dtype=torch.bool)
    focus = focus.float().clamp(0, 1) * mask
    batch, width = focus.shape
    lengths = mask.sum(dim=1).clamp(min=1)
    steps = torch.arange(width, device=focus.device).expand(batch, -1) + 1
    relative_step = steps / lengths[:, None]

    gate = torch.zeros_like(focus)
    if use_gate:
        tail = mask & (relative_step > late_start)
        for row in range(batch):
            values = focus[row][tail[row]]
            if values.numel():
                threshold = torch.quantile(values, 1.0 - focus_top_fraction)
                gate[row] = (tail[row] & (focus[row] >= threshold)).to(focus.dtype)
    else:
        gate = mask.to(focus.dtype)

    compensated = focus
    if use_compensation:
        compensated = focus * (1.0 + gate * compensation_strength * relative_step)
    compensated = compensated * mask

    # Min-max within trajectory, then zero-center around the valid-token mean.
    row_min = torch.where(mask, compensated, torch.inf).amin(dim=1, keepdim=True)
    row_max = torch.where(mask, compensated, -torch.inf).amax(dim=1, keepdim=True)
    row_min = torch.where(torch.isfinite(row_min), row_min, torch.zeros_like(row_min))
    row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
    scaled = (compensated - row_min) / (row_max - row_min + eps)
    scaled = scaled * mask
    scaled_mean = scaled.sum(dim=1, keepdim=True) / lengths[:, None]
    psi = (scaled - scaled_mean) * mask
    if visual_rows is None:
        visual_rows = focus.sum(dim=1) > 0
    else:
        visual_rows = visual_rows.to(device=focus.device, dtype=torch.bool)
        if visual_rows.shape != (batch,):
            raise ValueError("visual_rows must have shape [batch]")
    psi = psi * visual_rows[:, None]

    # Group-wise min-max and centering of cumulative compensated visual focus.
    scores = compensated.sum(dim=1).view(-1, group_size)
    group_visual = visual_rows.view(-1, group_size)
    inf = torch.full_like(scores, torch.inf)
    ninf = torch.full_like(scores, -torch.inf)
    group_min = torch.where(group_visual, scores, inf).amin(dim=1, keepdim=True)
    group_max = torch.where(group_visual, scores, ninf).amax(dim=1, keepdim=True)
    any_visual = group_visual.any(dim=1, keepdim=True)
    group_min = torch.where(any_visual, group_min, torch.zeros_like(group_min))
    group_max = torch.where(any_visual, group_max, torch.zeros_like(group_max))
    phi_scaled = (scores - group_min) / (group_max - group_min + eps)
    phi_scaled = phi_scaled * group_visual
    visual_count = group_visual.sum(dim=1, keepdim=True).clamp(min=1)
    phi = phi_scaled - phi_scaled.sum(dim=1, keepdim=True) / visual_count
    phi = phi * group_visual
    phi = phi.reshape(-1)
    if not use_inter:
        phi = torch.zeros_like(phi)
    if not use_intra:
        psi = torch.zeros_like(psi)

    token_advantages = outcome_advantages.to(focus.device, dtype=focus.dtype)[:, None]
    token_advantages = token_advantages * (1.0 + psi) * (1.0 + phi[:, None])
    token_advantages = token_advantages * mask
    metrics = {
        "focus_mean": focus.sum() / mask.sum().clamp(min=1),
        "compensated_focus_mean": compensated.sum() / mask.sum().clamp(min=1),
        "intra_factor_abs_mean": psi.abs().sum() / mask.sum().clamp(min=1),
        "inter_factor_abs_mean": phi.abs().sum() / visual_rows.sum().clamp(min=1),
        "visual_row_fraction": visual_rows.float().mean(),
    }
    return token_advantages, metrics
