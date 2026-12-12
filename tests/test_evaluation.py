import json
import sys

import h5py
import metrics
import numpy as np
import pytest
import torch
from attenuation import fit_attenuation, thickness_series
from baseline import RidgeBaseline
from gamma_index import MAX_GAMMA, gamma_index, passing_rate
from predict import Surrogate
from unet3d import DoseUNet

import common
import generate_scenarios as gs
import preprocess as pp

SPACING = (5.0, 10.0, 10.0)


def falling_dose(shape=(20, 16, 16)):
    return np.exp(-0.05 * np.arange(shape[0]))[:, None, None] * np.ones(shape)


def test_gamma_is_zero_for_identical_doses():
    g = gamma_index(falling_dose(), falling_dose(), SPACING)
    assert np.nanmax(g) == 0.0 and passing_rate(g) == 1.0


@pytest.mark.parametrize("percent, expected", [(1.5, 0.5), (2.9, 2.9 / 3), (9.0, MAX_GAMMA)])
def test_gamma_of_uniform_offset_is_the_dose_term(percent, expected):
    flat = np.ones((8, 8, 8))
    g = gamma_index(flat, flat * (1 + percent / 100), SPACING)
    np.testing.assert_allclose(g, expected, rtol=1e-9)


def test_gamma_on_a_linear_gradient_matches_the_analytic_value():
    # D = slope*z, sabit delta farkı: gamma = (delta/p) / sqrt(1 + (slope*DTA/p)^2)
    z = np.arange(40) * 5.0
    reference = np.broadcast_to((z / z.max())[:, None, None], (40, 5, 5)).copy()
    delta, p, slope = 0.04, 0.03, 1 / z.max()
    g = gamma_index(reference, reference + delta, SPACING)
    expected = (delta / p) / np.sqrt(1 + (slope * 5.0 / p) ** 2)
    np.testing.assert_allclose(g[10:30], expected, rtol=5e-3)


def test_gamma_ignores_low_dose_region():
    g = gamma_index(falling_dose((80, 4, 4)), falling_dose((80, 4, 4)), SPACING)
    assert np.isnan(g[-1]).all() and np.isfinite(g[0]).all()


def test_layers_fill_the_shield_up_to_the_phantom():
    assert metrics.layer_bounds([4, 10], 32) == [(18, 22), (22, 32)]


def test_synthetic_noise_has_the_symmetry_and_spread_of_the_scores():
    noise = metrics.symmetric_noise((200, 16, 16), np.random.default_rng(0))
    np.testing.assert_array_equal(noise, np.rot90(noise, axes=(1, 2)))
    np.testing.assert_array_equal(noise, noise.swapaxes(1, 2))
    assert abs(noise.std() - 1) < 0.03


def test_fit_recovers_known_half_value_layer():
    t = np.linspace(2, 10, 6)
    mu, error = fit_attenuation(t, 3e-13 * np.exp(-0.7 * t), np.full(6, 0.02))
    assert mu == pytest.approx(0.7) and 0 < error < 0.01


def test_thickness_series_is_measurable(xsec):
    series = thickness_series("gamma", "G4_Pb", 1.25, xsec)
    assert len(series) >= 3 and all(s["optical_depth"] <= 6 for s in series)


def test_baseline_recovers_a_quadratic_field():
    rng = np.random.default_rng(0)
    x = rng.random((3, 4, 72, 16, 16))
    cond = np.array([[0, 0.1], [0, 0.4], [0, 0.2]])
    y = -13 + 2 * x[:, 3] - x[:, 1] * x[:, 2]
    model = RidgeBaseline().fit(x, cond, y, np.ones_like(y))
    assert np.abs(model.predict(x, cond) - y).mean() < 0.02
    with pytest.raises(ValueError):
        model.predict(x[:1], np.array([[1.0, 0.1]]))


@pytest.fixture
def synthetic_project(tmp_path, xsec):
    """Geant4 ve preprocess.py olmadan, dataset.h5 ile aynı biçimde yapay veri."""
    rng = np.random.default_rng(1)
    scenarios, groups = [], {"train": [], "val": []}
    for i, particle in enumerate(["gamma", "neutron"] * 3):
        split = "train" if i < 4 else "val"
        s = gs.build_scenario(rng.random(gs.N_DIMENSIONS), particle, xsec)
        s |= {"id": f"{particle[0]}{i:04d}", "split": split, "seed": i}
        scenarios.append(s)
        groups[split].append(s)
    (tmp_path / "scenarios.json").write_text(json.dumps({"scenarios": scenarios}))
    with h5py.File(tmp_path / "dataset.h5", "w") as f:
        f.attrs["channel_low"] = [c[1] for c in pp.CHANNELS]
        f.attrs["channel_high"] = [c[2] for c in pp.CHANNELS]
        f.attrs["voxel_mm_zyx"] = SPACING
        f.attrs["shield_end_slice"] = pp.SHIELD_END
        f["spectrum_edges_MeV/gamma"] = np.geomspace(0.01, 20, 129)
        f["spectrum_edges_MeV/neutron"] = np.geomspace(1e-10, 20, 133)
        for split, members in groups.items():
            x = np.stack([pp.build_input(s, xsec) for s in members])
            mask = np.zeros((len(members), 1, 72, 16, 16), bool)
            for k, s in enumerate(members):
                mask[k, :, pp.SHIELD_END - common.scenario_slices(s) :] = True
            f[f"{split}/X"] = x
            f[f"{split}/id"] = [s["id"] for s in members]
            f[f"{split}/cond"] = np.array(
                [[s["particle"] == "neutron", np.log10(s["energy_MeV"])] for s in members], "f4"
            )
            f[f"{split}/log_dose"] = np.where(mask, -14 + 2 * x[:, 3:4], -20).astype("f4")
            f[f"{split}/rel_error"] = np.where(mask, 0.04, 1.0).astype("f4")
            f[f"{split}/mask"] = mask
            f[f"{split}/energy_MeV"] = np.ones((len(members), 3), "f4")
            f[f"{split}/spec_gamma"] = np.full((len(members), 128), 0.002, "f4")
            f[f"{split}/spec_neutron"] = np.full((len(members), 132), 0.002, "f4")
    model = DoseUNet(base=8)
    torch.save({"model": model.state_dict(), "config": model.config}, tmp_path / "best.pt")
    return tmp_path


def test_dropout_gives_uncertainty_and_ensemble_averages(synthetic_project):
    path = synthetic_project / "best.pt"
    with h5py.File(synthetic_project / "dataset.h5") as f:
        x, cond = f["val/X"][:], f["val/cond"][:]
    single = Surrogate([path], torch.device("cpu"))
    plain = single.predict(x, cond)
    assert (plain.log_dose_std == 0).all()
    assert single.predict(x, cond, samples=4).log_dose_std.max() > 0
    np.testing.assert_array_equal(plain.log_dose, single.predict(x, cond).log_dose)
    pair = Surrogate([path, path], torch.device("cpu")).predict(x, cond)
    np.testing.assert_allclose(pair.log_dose, plain.log_dose, rtol=1e-6)


def test_evaluation_runs_end_to_end(synthetic_project, monkeypatch):
    import evaluate

    root = synthetic_project
    monkeypatch.setattr(sys, "argv", [
        "evaluate.py", str(root / "best.pt"), "--data", str(root / "dataset.h5"),
        "--scenarios", str(root / "scenarios.json"), "--raw", str(root / "raw"),
        "--dropout-samples", "2",
    ])  # fmt: skip
    evaluate.main()
    result = json.loads((root / "eval_val/metrics.json").read_text())
    assert set(result["summary"]) == {"gamma", "neutron"}
    assert result["summary"]["gamma"]["speedup_vs_one_core"] is None  # süre verisi yok
    # Yapay doz girdinin doğrusal işlevidir: basit model iyi, eğitilmemiş ağ kötü olmalı.
    assert result["summary"]["gamma"]["baseline"]["gamma_phantom"] > 0.95
    assert len(list((root / "eval_val").glob("*.png"))) == 16
