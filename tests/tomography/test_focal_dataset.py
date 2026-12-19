import numpy as np
import pytest
import torch
from torch.utils.data import default_collate

from quantem.core.ml.optimizer_mixin import OptimizerParams
from quantem.tomography.dataset_models import TomographyFocalINRDataset, clever_k_positions

# Three tilts with a three-image focal series each, stored focal plane by focal plane.
TILTS = np.array([-30.0, 0.0, 30.0])
STEPS = np.array([-0.25, 0.05, 0.2])  # unequal offsets, as read from metadata
DRIFT = np.array([0.05, -0.03, 0.01])
N = 8


def _dset(**kw):
    angles = np.tile(TILTS, len(STEPS))
    defocus = (np.repeat(STEPS, len(TILTS)) + np.tile(DRIFT, len(STEPS))).astype(np.float32)
    stack = np.random.default_rng(0).random((len(angles), N, N)).astype(np.float32)
    args = dict(convergence_angle=0.02, voxel_size_ang=1.0, defocus_init=defocus)
    args.update(kw)
    d = TomographyFocalINRDataset.from_data(stack, angles, **args)
    d.to("cpu")
    return d, defocus


def _batch(d, idx):
    return default_collate([d[int(i)] for i in idx])


class TestRays:
    def test_whole_rings(self):
        for requested, expected in [(1, 1), (7, 7), (8, 19), (19, 19)]:
            k = clever_k_positions(requested, k_max=1.0)
            assert len(k) == expected, f"num_rays={requested}"
            assert np.allclose(k.mean(axis=0), 0.0, atol=1e-12), f"num_rays={requested}"
            assert np.all(np.linalg.norm(k, axis=1) < 1.0), f"num_rays={requested}"

    def test_count_rounds_up_with_warning(self):
        with pytest.warns(UserWarning):
            d, _ = _dset(num_rays=8)
        assert d.num_rays == 19

    def test_constant_density_integrates_to_chord_length(self):
        d, _ = _dset(num_rays=1, defocus_init=None)
        batch = _batch(d, [4 * N + 4])  # projection 0, at -30 deg
        coords = d.get_coords(batch, N, 64)
        assert (coords.abs() <= 1 + 1e-6).all()
        value = d.integrate_rays(torch.ones(len(coords)), 64, 1)
        assert value.item() == pytest.approx(2 / np.cos(np.deg2rad(30.0)), abs=1e-5)

    def test_sub_rays_cross_at_focus(self):
        d, _ = _dset(num_rays=7, defocus_init=np.zeros(9, dtype=np.float32))
        ends = d.create_ray_ends(
            torch.tensor([3.0]), torch.tensor([4.0]), N, torch.tensor([0.0]), torch.zeros(2)
        ).view(2, 7, 3)
        mid = ends.mean(dim=0)  # z = 0 is the focus
        assert torch.allclose(mid, mid[0].expand_as(mid), atol=1e-6)

    def test_integrate_needs_get_coords(self):
        d, _ = _dset()
        with pytest.raises(RuntimeError):
            d.integrate_rays(torch.ones(3), 64, 1)


class TestDefocus:
    def test_per_image(self):
        d, defocus = _dset(learn_defocus=True)
        assert np.allclose(d.z_focus_params.detach(), defocus)
        assert d.get_optimization_parameters() == {"defocus": [d._z_focus_params]}

    def test_fixed_offsets_reproduces_init(self):
        d, defocus = _dset(defocus_model="fixed_offsets")
        assert np.allclose(d.z_focus_params, defocus, atol=1e-7)
        assert np.allclose(d.defocus_base, DRIFT, atol=1e-7)

    def test_explicit_focal_groups(self):
        d, _ = _dset(defocus_model="fixed_offsets", focal_groups=np.zeros(9))
        assert d.defocus_base.shape == (1,)

    def test_scale_stretches_offsets_about_series_mean(self):
        d, _ = _dset(defocus_model="fixed_offsets", learn_defocus_scale=True)
        with torch.no_grad():
            d.defocus_scale.fill_(2.0)
        z = d.z_focus_params.detach().numpy().reshape(len(STEPS), len(TILTS))
        assert np.allclose(z - DRIFT, 2 * STEPS[:, None], atol=1e-6)

    def test_gradients_reach_only_learned_parts(self):
        d, _ = _dset(defocus_model="fixed_offsets", learn_defocus=True)
        assert set(d.get_optimization_parameters()) == {"defocus"}
        d.z_focus_params.pow(2).sum().backward()
        assert d.defocus_base.grad is not None
        assert d.defocus_scale.grad is None

    def test_single_spec_applies_to_every_group(self):
        d, _ = _dset(defocus_model="fixed_offsets", learn_defocus=True, learn_defocus_scale=True)
        d.set_optimizer(OptimizerParams.Adam(lr=1e-3))
        assert len(d.optimizer.param_groups) == 2

    def test_optimizer_learns_the_scale(self):
        target, _ = _dset(defocus_model="fixed_offsets")
        with torch.no_grad():
            target.defocus_scale.fill_(0.9)
        d, _ = _dset(defocus_model="fixed_offsets", learn_defocus=True, learn_defocus_scale=True)
        d.set_optimizer(
            {
                "defocus": OptimizerParams.Adam(lr=1e-2),
                "defocus_scale": OptimizerParams.Adam(lr=1e-2),
            }
        )
        for _ in range(500):
            d.zero_optimizer_grad()
            ((d.z_focus_params - target.z_focus_params) ** 2).sum().backward()
            d.step_optimizer()
        assert d.defocus_scale.item() == pytest.approx(0.9, abs=1e-3)

    def test_clamp(self):
        d, _ = _dset(defocus_model="fixed_offsets", learn_defocus=True)
        with torch.no_grad():
            d.defocus_base.fill_(5.0)
        d.clamp_defocus_(2.0)
        assert torch.all(d.defocus_base == 2.0)

    def test_bad_arguments(self):
        for kw in [
            dict(defocus_model="bogus"),
            dict(defocus_model="fixed_offsets", defocus_init=None),
            dict(learn_defocus_scale=True),
            dict(defocus_init=np.zeros(4, dtype=np.float32)),
            dict(defocus_model="fixed_offsets", focal_groups=np.zeros(4)),
        ]:
            with pytest.raises(ValueError):
                _dset(**kw)
                pytest.fail(f"no error for {kw}")


def test_astigmatism_is_learned_and_moves_rays():
    d, _ = _dset(learn_astigmatism=True)
    assert set(d.get_optimization_parameters()) == {"astigmatism"}
    args = (torch.tensor([3.0]), torch.tensor([4.0]), N, torch.tensor([0.0]))
    plain = d.create_ray_ends(*args, torch.zeros(2))
    stig = d.create_ray_ends(*args, torch.tensor([5.0, 0.0]))
    assert not torch.allclose(plain, stig)


def test_convergence_is_learned_and_scales_the_cone():
    d, _ = _dset(learn_convergence=True)
    assert set(d.get_optimization_parameters()) == {"convergence"}
    args = (torch.tensor([3.0]), torch.tensor([4.0]), N, torch.tensor([0.0]), torch.zeros(2))
    offsets = d.create_ray_ends(*args)[..., :2] - d.create_ray_ends(*args)[:, :1, :2]
    with torch.no_grad():
        d._convergence_params.mul_(2.0)
    wide = d.create_ray_ends(*args)
    assert torch.allclose(wide[..., :2] - wide[:, :1, :2], 2 * offsets, atol=1e-6)
    wide.pow(2).sum().backward()
    assert d._convergence_params.grad is not None
