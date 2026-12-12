import numpy as np
import torch
from losses import LossWeights, deposited_energy, total_loss
from unet3d import DoseUNet, symmetrize_d4

SHIELD_END = 32


def make_batch(n=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    shape = (n, 1, 72, 16, 16)
    mask = torch.ones(shape, dtype=torch.bool)
    mask[:, :, :10] = False
    log_dose = symmetrize_d4(-13 + torch.randn(shape, generator=g))
    log_mass = torch.full(shape, -3.3)
    energy = torch.cat([torch.ones(n, 1), deposited_energy(log_dose, log_mass, mask, SHIELD_END)], 1)
    return {
        "X": torch.rand(n, 4, 72, 16, 16, generator=g),
        "cond": torch.tensor([[0.0, 0.1], [1.0, 0.5]])[:n],
        "log_dose": log_dose, "mask": mask, "log_mass": log_mass, "energy_MeV": energy,
        "rel_error": torch.full(shape, 0.05),
        "spec_gamma": torch.rand(n, 128, generator=g), "spec_neutron": torch.rand(n, 132, generator=g),
    }  # fmt: skip


def perfect(batch):
    return {"log_dose": batch["log_dose"].clone(), "sqrt_gamma": batch["spec_gamma"].sqrt(),
            "sqrt_neutron": batch["spec_neutron"].sqrt()}  # fmt: skip


def test_output_shapes_and_exact_symmetry():
    batch = make_batch()
    out = DoseUNet(base=8).eval()(batch["X"], batch["cond"])
    dose = out["log_dose"]
    assert dose.shape == (2, 1, 72, 16, 16)
    assert out["sqrt_gamma"].shape == (2, 128) and out["sqrt_neutron"].shape == (2, 132)
    torch.testing.assert_close(dose, torch.rot90(dose, 1, (3, 4)))
    torch.testing.assert_close(dose, dose.transpose(3, 4))


def test_perfect_prediction_has_zero_loss_and_errors_increase_it():
    batch = make_batch()
    assert total_loss(perfect(batch), batch, SHIELD_END, LossWeights())["total"] < 1e-5
    worse = perfect(batch)
    worse["log_dose"] = worse["log_dose"] + 0.1
    losses = total_loss(worse, batch, SHIELD_END, LossWeights())
    np.testing.assert_allclose(losses["energy"].item(), 0.1 * np.log(10), rtol=1e-3)
    assert losses["dose"] > 0 and losses["gradient"] < 1e-5


def test_unscored_voxels_never_affect_the_loss():
    batch = make_batch()
    output = perfect(batch)
    output["log_dose"][~batch["mask"]] = 5.0
    assert total_loss(output, batch, SHIELD_END, LossWeights())["total"] < 1e-5


def test_dose_to_energy_conversion():
    # 1 Gy x 1 kg = 1 J = 6.2415e12 MeV
    one = torch.zeros(1, 1, 72, 1, 1)
    mask = torch.zeros_like(one, dtype=torch.bool)
    mask[0, 0, 0] = True
    energy = deposited_energy(one, one, mask, SHIELD_END)
    np.testing.assert_allclose(energy[0].tolist(), [6.2415e12, 0.0], rtol=1e-4)
