# VERL backend integration

This backend is intentionally separate from the TRL entry point. Its framework-neutral VGPO formulas live in
`mmrqr/train/vgpo/advantages.py`; `verl_backend.py` provides the DataProto shaping adapter and trainer mixin.

For the selected VERL release, make its actor log-probability forward request `output_hidden_states=True`, then call
`attach_visual_focus` from `actor_hook.py` with the full sequence IDs, response mask and model's image placeholder
token ID. Preserve both added fields (`vgpo_focus`, `vgpo_has_visual`) when returning the DataProto to the driver.
Register a trainer class with the mixin before the version's normal `RayPPOTrainer`, so `_fit_compute_advantage`
first computes standard outcome advantages and the mixin applies VGPO before the actor update.

The hook must run on the same causal sequence whose response tokens are scored. It uses the hidden state immediately
before each response token to match next-token log-probability alignment. Add the VGPO metrics returned by the mixin
to that VERL version's metric collector. If model/response positions are not aligned or the focus field is absent,
training should fail instead of silently using plain GRPO.

`configs/vgpo_verl_adapter.yaml` contains the paper defaults. To compare backends, use the same prompt, MM-RQR
StackExchange split, embedding reward, model, LoRA/full-tune choice, rollout group size, optimizer, seed and checkpoint
selection as `configs/vgpo_trl.yaml`. The complete launcher still needs a VERL-compatible StackExchange converter and
an embedding-reward bridge; those are not part of the upstream VGPO code.
