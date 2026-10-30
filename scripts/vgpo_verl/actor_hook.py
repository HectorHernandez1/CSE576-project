"""Small hook for a VERL actor update that already has the full-sequence forward output.

Call this immediately after the model forward in the actor update path, before its
loss is calculated. Vanilla VERL does not expose this hook itself; the customized
actor class must call it and return the fields to the driver in its DataProto.
"""

from __future__ import annotations


def attach_visual_focus(batch, hidden_states, input_ids, response_mask, image_token_id: int):
    """Attach detached VGPO focus and visual-presence fields to a VERL DataProto."""
    import torch

    from mmrqr.train.vgpo.verl_backend import focus_from_actor_hidden_states

    if hidden_states.ndim == 4:
        # [layers, batch, sequence, hidden] -> final layer
        hidden_states = hidden_states[-1]
    if hidden_states.ndim != 3:
        raise ValueError("hidden_states must be [batch, sequence, hidden] or [layers, batch, sequence, hidden]")
    response_length = response_mask.shape[1]
    focus, has_visual = focus_from_actor_hidden_states(hidden_states, input_ids, response_length, image_token_id)
    if focus.shape != response_mask.shape:
        raise RuntimeError(f"VGPO focus {tuple(focus.shape)} does not align with response mask {tuple(response_mask.shape)}")
    batch.batch["vgpo_focus"] = focus.detach() * response_mask.to(dtype=focus.dtype)
    batch.batch["vgpo_has_visual"] = has_visual.detach().to(dtype=torch.bool)
    return batch
