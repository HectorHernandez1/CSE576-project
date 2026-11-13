"""VGPO advantage shaping (mmrqr/train/vgpo/advantages.py): shapes and masks, neutral multipliers where there is no
image, zero-centred intra- and inter-trajectory factors, the toggles, and the input checks. CPU torch is enough."""

import pytest

torch = pytest.importorskip("torch")

from mmrqr.train.vgpo.advantages import vgpo_token_advantages, visual_focus_scores  # noqa: E402

GROUP = 4


def _batch(groups=2, width=6, seed=0):
    """Random focus scores, ragged completion masks (every row at least 2 tokens) and outcome advantages."""
    g = torch.Generator().manual_seed(seed)
    b = groups * GROUP
    lengths = torch.randint(2, width + 1, (b,), generator=g)
    mask = torch.arange(width)[None, :] < lengths[:, None]
    focus = torch.rand(b, width, generator=g) * mask
    adv = torch.randn(b, generator=g)
    return adv, focus, mask


def test_visual_focus_scores_shapes_range_and_prototype():
    g = torch.Generator().manual_seed(0)
    image = torch.randn(3, 5, 8, generator=g)
    completion = torch.randn(3, 4, 8, generator=g)
    image_mask = torch.tensor([[1, 1, 0, 0, 0], [0, 0, 0, 0, 0], [1, 1, 1, 1, 1]]).bool()
    completion_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]]).bool()
    focus, has_visual = visual_focus_scores(image, completion, image_mask, completion_mask)
    assert focus.shape == (3, 4) and has_visual.tolist() == [True, False, True]
    assert (focus >= 0).all() and (focus <= 1).all()
    assert focus[1].sum() == 0                      # no image tokens: zero focus, not NaN
    assert focus[0, 3] == 0                          # padded completion positions stay zero
    # a completion token equal to the row's visual prototype has focus 1 ((1 + cos) / 2 with cos = 1)
    completion[2, 0] = image[2].mean(dim=0)
    focus, _ = visual_focus_scores(image, completion, image_mask, completion_mask)
    assert torch.isclose(focus[2, 0], torch.tensor(1.0), atol=1e-5)


def test_without_images_the_grpo_advantages_pass_through():
    adv, focus, mask = _batch()
    out, metrics = vgpo_token_advantages(adv, torch.zeros_like(focus), mask, group_size=GROUP)
    assert torch.allclose(out, adv[:, None] * mask)
    assert metrics["visual_row_fraction"] == 0


def test_no_image_row_inside_a_visual_group_stays_neutral():
    adv, focus, mask = _batch()
    focus[1] = 0
    out, metrics = vgpo_token_advantages(adv, focus, mask, group_size=GROUP)
    assert torch.allclose(out[1], adv[1] * mask[1])
    assert metrics["visual_row_fraction"] == pytest.approx(7 / 8)


def test_shapes_masking_and_the_column_vector_form():
    adv, focus, mask = _batch()
    out, metrics = vgpo_token_advantages(adv, focus, mask, group_size=GROUP)
    assert out.shape == focus.shape
    assert (out[~mask] == 0).all()
    out_col, _ = vgpo_token_advantages(adv[:, None], focus, mask, group_size=GROUP)   # TRL's [B, 1] layout
    assert torch.allclose(out, out_col)
    for key in ("focus_mean", "compensated_focus_mean", "intra_factor_abs_mean", "inter_factor_abs_mean",
                "visual_row_fraction"):
        assert torch.isfinite(metrics[key])


def test_intra_factor_is_zero_centred_within_each_trajectory():
    adv, focus, mask = _batch()
    out, _ = vgpo_token_advantages(torch.ones_like(adv), focus, mask, group_size=GROUP, use_inter=False)
    per_row_mean = (out * mask).sum(dim=1) / mask.sum(dim=1)     # mean of (1 + psi) over the valid tokens
    assert torch.allclose(per_row_mean, torch.ones_like(per_row_mean), atol=1e-5)


def test_inter_factor_is_zero_centred_within_each_group():
    adv, focus, mask = _batch()
    out, _ = vgpo_token_advantages(torch.ones_like(adv), focus, mask, group_size=GROUP, use_intra=False)
    row_multiplier = out[:, 0]                                    # every token of a row shares (1 + phi)
    assert torch.allclose(out, row_multiplier[:, None] * mask)
    assert torch.allclose(row_multiplier.view(-1, GROUP).mean(dim=1), torch.ones(2), atol=1e-5)


def test_both_levels_off_is_grpo():
    adv, focus, mask = _batch()
    out, _ = vgpo_token_advantages(adv, focus, mask, group_size=GROUP, use_intra=False, use_inter=False)
    assert torch.allclose(out, adv[:, None] * mask)


def test_constant_focus_is_neutral():
    adv, focus, _ = _batch()
    mask = torch.ones_like(focus, dtype=torch.bool)               # equal lengths, so the group scores tie too
    out, _ = vgpo_token_advantages(adv, torch.full_like(focus, 0.5), mask, group_size=GROUP, use_compensation=False)
    assert torch.allclose(out, adv[:, None] * mask)


def test_compensation_lifts_focus_and_the_gate_limits_it():
    adv, focus, mask = _batch()
    _, off = vgpo_token_advantages(adv, focus, mask, group_size=GROUP, use_compensation=False)
    _, ungated = vgpo_token_advantages(adv, focus, mask, group_size=GROUP, use_gate=False)
    _, gated = vgpo_token_advantages(adv, focus, mask, group_size=GROUP, use_gate=True)
    assert off["compensated_focus_mean"] == off["focus_mean"]
    assert ungated["compensated_focus_mean"] > ungated["focus_mean"]
    assert ungated["compensated_focus_mean"] >= gated["compensated_focus_mean"] >= gated["focus_mean"]


def test_bad_inputs_raise():
    adv, focus, mask = _batch()
    with pytest.raises(ValueError):
        vgpo_token_advantages(adv, focus, mask, group_size=3)             # 8 rows are not 3-row groups
    with pytest.raises(ValueError):
        vgpo_token_advantages(adv[:-1], focus, mask, group_size=GROUP)
    with pytest.raises(ValueError):
        vgpo_token_advantages(adv, focus, mask, group_size=GROUP, late_start=1.0)
    with pytest.raises(ValueError):
        visual_focus_scores(torch.zeros(2, 3, 4), torch.zeros(2, 3, 5), torch.ones(2, 3), torch.ones(2, 3))
