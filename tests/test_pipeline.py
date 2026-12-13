"""Veri hattının sağlaması gereken fiziksel ve matematiksel kurallar."""
import json

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

import common
import generate_scenarios as gs
import preprocess as pp
from run_scenarios import execution_order, macro_text, read_status

unit = st.floats(0.0, 1.0, exclude_max=True)
lhs_row = arrays(np.float64, gs.N_DIMENSIONS, elements=unit)
particles = st.sampled_from(["gamma", "neutron"])


@given(arrays(np.float64, st.integers(1, 4), elements=st.floats(1e-9, 40.0)), st.integers(4, 30))
def test_compose_keeps_total_and_fills_every_layer(weights, total):
    counts = gs.compose(total, weights)
    assert sum(counts) == total
    assert min(counts) >= 1


@given(lhs_row, particles)
def test_scenarios_stay_inside_the_design_space(xsec, u, particle):
    s = gs.build_scenario(u, particle, xsec)
    low, high = gs.ENERGY_MEV[particle]
    assert low - 1e-5 <= s["energy_MeV"] <= high + 1e-5
    assert common.MIN_SHIELD_SLICES <= common.scenario_slices(s) <= common.MAX_SHIELD_SLICES
    assert all(a["material"] != b["material"] for a, b in zip(s["layers"], s["layers"][1:]))
    if particle == "gamma":
        assert s["optical_depth"] <= gs.MAX_GAMMA_OPTICAL_DEPTH


@settings(max_examples=50, deadline=None)
@given(lhs_row, particles)
def test_splitting_a_layer_does_not_change_the_input(xsec, u, particle):
    s = gs.build_scenario(u, particle, xsec)
    layers = []
    for layer in s["layers"]:
        first = layer["slices"] // 2
        layers += [layer | {"slices": n} for n in (first, layer["slices"] - first) if n]
    np.testing.assert_array_equal(
        pp.build_input(s, xsec), pp.build_input(s | {"layers": layers}, xsec)
    )


@settings(max_examples=50, deadline=None)
@given(lhs_row, particles)
def test_input_is_finite_symmetric_and_attenuates(xsec, u, particle):
    x = pp.build_input(gs.build_scenario(u, particle, xsec), xsec)
    assert x.shape == (len(pp.CHANNELS), common.DEPTH, common.NXY, common.NXY)
    assert np.isfinite(x).all()
    np.testing.assert_array_equal(x, np.rot90(x, axes=(2, 3)))
    np.testing.assert_array_equal(x, x.swapaxes(2, 3))
    assert (np.diff(x[3], axis=0) <= 1e-6).all()


def test_beam_coverage_preserves_beam_area():
    area = pp.COVERAGE.sum() * common.DXY_MM**2
    assert np.isclose(area, np.pi * common.BEAM_RADIUS_MM**2, rtol=2e-3)


def test_phantom_noise_is_unbiased_at_low_statistics():
    rng = np.random.default_rng(0)
    truth = np.exp(-np.linspace(0, 3, 20_000))
    sem = np.full_like(truth, 0.4)
    expected = np.sqrt((sem**2).sum() / (truth**2).sum())
    assert np.isclose(common.phantom_noise(rng.normal(truth, sem), sem), expected, rtol=0.03)


def test_finished_run_is_reused_only_for_identical_physics(tmp_path, monkeypatch):
    layers = [{"material": "G4_Pb", "slices": 4, "density_g_cm3": 11.0}]
    s = {"id": "g0", "particle": "gamma", "energy_MeV": 1.0, "layers": layers, "split": "train"}
    (tmp_path / "status.json").write_text(json.dumps({"status": "done", "primaries": 1000}))
    (tmp_path / "run.mac").write_text(macro_text(s, 1000), encoding="utf-8")
    (tmp_path / "run.root").touch()
    assert read_status(tmp_path, s) is None  # run.h5 eksik
    (tmp_path / "run.h5").touch()
    assert read_status(tmp_path, s) is not None
    assert read_status(tmp_path, s | {"split": "test"}) is not None
    assert read_status(tmp_path, s | {"energy_MeV": 1.1}) is None
    monkeypatch.setattr(common, "BEAM_RADIUS_MM", 30.0)
    assert read_status(tmp_path, s) is None


def test_interrupted_campaign_stays_balanced():
    scenarios = [{"id": f"g{i:04d}", "particle": "gamma"} for i in range(400)]
    scenarios += [{"id": f"n{i:04d}", "particle": "neutron"} for i in range(200)]
    order = execution_order(scenarios)
    assert sorted(s["id"] for s in order) == sorted(s["id"] for s in scenarios)
    for cut in (30, 150, 450):
        assert abs(sum(s["particle"] == "neutron" for s in order[:cut]) - cut / 3) <= 1


def test_extension_keeps_existing_scenarios_and_only_adds_training_data(xsec):
    rows = np.random.default_rng(0).random((4, gs.N_DIMENSIONS))
    old = [
        gs.build_scenario(u, "neutron", xsec)
        | {"id": f"n{i:04d}", "split": split, "seed": gs.scenario_seed("neutron", i)}
        for i, (u, split) in enumerate(zip(rows, ("train", "val", "test", "train")))
    ]
    new = gs.extend({"lhs_seed": 1, "scenarios": old}, xsec)["scenarios"]
    added = new[len(old) :]
    assert new[: len(old)] == old
    assert len(added) == sum(count for count, _ in gs.NEUTRON_EXTENSION)
    assert {(s["particle"], s["split"]) for s in added} == {("neutron", "train")}
    assert len({s["id"] for s in new}) == len({s["seed"] for s in new}) == len(new)
    slices = [common.scenario_slices(s) for s in added]
    assert min(slices) >= gs.EXTENSION_MIN_SLICES and max(slices) <= common.MAX_SHIELD_SLICES
