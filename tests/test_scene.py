"""Sahne dosyasındaki verinin özgün hacmi koruduğunu denetler."""
import base64

import numpy as np

import build_scene as bs


def unpack(text, shape):
    return np.frombuffer(base64.b64decode(text), "<u2").reshape(shape)


def test_packed_quadrant_restores_the_symmetric_volume():
    rng = np.random.default_rng(0)
    quarter = 10.0 ** rng.uniform(-24, -11, (5, 8, 8))
    quarter[0, 0, 0] = 0.0  # skor yok
    half = np.concatenate([quarter[:, :, ::-1], quarter], axis=2)
    full = np.concatenate([half[:, ::-1], half], axis=1)
    codes = unpack(bs.pack_log(full), quarter.shape)
    assert codes[0, 0, 0] == 0
    valid = quarter > 0
    restored = 10.0 ** (bs.LOG_FLOOR + codes[valid] * bs.LOG_STEP)
    np.testing.assert_allclose(restored, quarter[valid], rtol=5e-4)


def test_selection_always_contains_the_worst_and_best_scenario():
    records = [
        {"id": f"{p[0]}{i}", "particle": p, "unet": {"gamma_phantom": i / 10}}
        for p in ("gamma", "neutron")
        for i in (3, 1, 7, 5, 9, 2)
    ]
    chosen = dict(bs.select(records))
    assert chosen["g1"] == chosen["n1"] == "worst"
    assert chosen["g9"] == chosen["n9"] == "best"
    assert len(chosen) == 10


def test_template_has_exactly_one_data_slot():
    assert bs.TEMPLATE.read_text(encoding="utf-8").count(bs.PLACEHOLDER) == 1
