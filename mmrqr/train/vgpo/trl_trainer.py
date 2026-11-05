"""TRL VGPO trainer adapter for the MM-RQR reward and data pipeline."""

from __future__ import annotations

import inspect

from .advantages import vgpo_token_advantages


def make_vgpo_trainer_class(base_trainer):
    """Create the subclass lazily so importing the project does not require the train extra."""

    class VGPOTrainer(base_trainer):
        def __init__(self, *args, vgpo_config: dict | None = None, **kwargs):
            self.vgpo_config = dict(vgpo_config or {})
            super().__init__(*args, **kwargs)
            if getattr(self, "_image_pad_token_id", None) is None:
                raise RuntimeError("VGPO could not resolve the processor's image placeholder token")

        def _generate_and_score_completions(self, inputs):
            """Shape advantages on the whole rollout batch, before TRL splits it into optimizer microbatches."""
            import torch

            from trl.trainer.utils import split_pixel_values_by_grid, split_tensor_dict, unsplit_pixel_values_by_grid

            generated = super()._generate_and_score_completions(inputs)
            if not self.model.training:
                return generated
            if "advantages" not in generated or "completion_mask" not in generated:
                raise RuntimeError("TRL generation batch omitted advantages or completion_mask; cannot apply VGPO")

            # TRL's own _prepare_inputs follows this same split/unsplit protocol. Run the hidden-state
            # pass a row at a time to bound the extra memory from output_hidden_states on the full Qwen-VL.
            split_batch = split_pixel_values_by_grid(generated)
            batch_size = generated["completion_ids"].shape[0]
            microbatches = split_tensor_dict(split_batch, batch_size)
            focus_rows, visual_rows = [], []
            for microbatch in microbatches:
                microbatch = unsplit_pixel_values_by_grid(microbatch)
                hidden, image_mask, completion_hidden = self._visual_focus(self.model, microbatch)
                prompt_width = microbatch["prompt_ids"].shape[1]
                completion_width = microbatch["completion_ids"].shape[1]
                completion_mask = microbatch["completion_mask"].bool()
                if "tool_mask" in microbatch:
                    completion_mask &= microbatch["tool_mask"].bool()
                image_hidden = hidden[:, :prompt_width + completion_width]
                image_mask = image_mask[:, :prompt_width + completion_width]
                focus, has_visual = self._focus_from_states(
                    image_hidden, image_mask, completion_hidden, completion_mask
                )
                focus_rows.append(focus)
                visual_rows.append(has_visual)
                del hidden, image_hidden, completion_hidden, microbatch

            focus = torch.cat(focus_rows, dim=0)
            visual_rows = torch.cat(visual_rows, dim=0)
            completion_mask = generated["completion_mask"].bool()
            if "tool_mask" in generated:
                completion_mask &= generated["tool_mask"].bool()
            vg = self.vgpo_config
            shaped, metrics = vgpo_token_advantages(
                generated["advantages"], focus, completion_mask,
                group_size=int(vg.get("group_size") or self.args.num_generations),
                visual_rows=visual_rows,
                use_intra=bool(vg.get("use_intra", True)),
                use_inter=bool(vg.get("use_inter", True)),
                use_compensation=bool(vg.get("use_compensation", True)),
                use_gate=bool(vg.get("use_gate", True)),
                late_start=float(vg.get("late_start", 0.5)),
                compensation_strength=float(vg.get("compensation_strength", 0.3)),
                focus_top_fraction=float(vg.get("focus_top_fraction", 0.2)),
            )
            generated = dict(generated)
            generated["advantages"] = shaped
            for name, value in metrics.items():
                self._metrics["train"][f"vgpo/{name}"].append(float(value.detach().cpu()))
            return generated

        def _visual_focus(self, model, inputs):
            import torch

            prompt_ids = inputs["prompt_ids"]
            prompt_mask = inputs["prompt_mask"]
            completion_ids = inputs["completion_ids"]
            completion_mask = inputs["completion_mask"]
            input_ids = torch.cat((prompt_ids, completion_ids), dim=1)
            attention_mask = torch.cat((prompt_mask, completion_mask), dim=1)
            base = model.get_base_model() if hasattr(model, "get_base_model") else model
            try:
                signature = inspect.signature(base.forward)
                accepts_kwargs = any(p.kind == p.VAR_KEYWORD for p in signature.parameters.values())
                supported = set(signature.parameters)
            except (TypeError, ValueError):
                accepts_kwargs, supported = True, set()

            forward = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "output_hidden_states": True,
                "return_dict": True,
                "use_cache": False,
            }
            # Keep only model-forward multimodal fields. Trainer bookkeeping such as num_images
            # and num_tiles is intentionally not forwarded.
            for key in (
                "pixel_values", "image_grid_thw", "pixel_attention_mask", "spatial_shapes",
                "image_sizes", "token_type_ids", "mm_token_type_ids", "image_position_ids",
            ):
                if key in inputs:
                    forward[key] = inputs[key]
            if not accepts_kwargs:
                forward = {key: value for key, value in forward.items() if key in supported}

            with torch.no_grad():
                outputs = model(**forward)
            hidden_states = getattr(outputs, "hidden_states", None)
            if hidden_states is None or len(hidden_states) == 0:
                raise RuntimeError("VGPO requires model output.hidden_states; refusing a GRPO fallback")
            hidden = hidden_states[-1]
            prompt_width = prompt_ids.shape[1]
            completion_width = completion_ids.shape[1]
            # Hidden state at position P-1 predicts completion token 0; subsequent
            # positions predict subsequent completion tokens, as in causal LM loss.
            completion_hidden = hidden[:, prompt_width - 1:prompt_width + completion_width - 1]
            if completion_hidden.shape[:2] != completion_ids.shape:
                raise RuntimeError(
                    f"VGPO completion hidden states {tuple(completion_hidden.shape[:2])} do not align with "
                    f"completion ids {tuple(completion_ids.shape)}"
                )
            image_mask = input_ids.eq(self._image_pad_token_id) & attention_mask.bool()
            return hidden, image_mask, completion_hidden

        @staticmethod
        def _focus_from_states(image_hidden, image_mask, completion_hidden, completion_mask):
            from .advantages import visual_focus_scores

            return visual_focus_scores(image_hidden, completion_hidden, image_mask, completion_mask)

    VGPOTrainer.__name__ = "VGPOTrainer"
    return VGPOTrainer
