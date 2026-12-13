#!/usr/bin/env python3
"""Etkileşimli 3B sahneyi tek bir HTML dosyası olarak üretir -> docs/scene.html

Sahne dış kaynak yüklemez: çizim WebGL2 ile, veriler dosyanın içindedir. İnternetsiz açılır.

Her parçacık için, değerlendirme dosyasındaki senaryolar fantom gamma geçme oranına göre
sıralanır ve en kötü, alt çeyrek, ortanca, üst çeyrek ve en iyi olanlar alınır. Yalnızca iyi
örnekleri göstermek modeli olduğundan iyi gösterirdi.
--winner ile optimize.py çıktısı da (Geant4 doğrulaması koşulduysa) eklenir.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import h5py
import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT / d) for d in ("data_pipeline", "models", "evaluation")]

import common  # noqa: E402
import metrics  # noqa: E402
import preprocess  # noqa: E402
from predict import Surrogate  # noqa: E402
from run_scenarios import read_status  # noqa: E402
from train import pick_device  # noqa: E402

TEMPLATE = Path(__file__).with_name("scene_template.html")
PLACEHOLDER = "/*SCENE_DATA*/null"
QUANTILES = {"worst": 0.0, "q25": 0.25, "median": 0.5, "q75": 0.75, "best": 1.0}
LOG_FLOOR, LOG_STEP = -26.0, 3.0e-4  # uint16 nicemleme: adım başına %0.07 doz


def quadrant(volume: np.ndarray) -> np.ndarray:
    """[z,y,x] -> [z,|y|,|x|]: alan D4 simetriktir, dörtte biri bütün bilgiyi taşır."""
    half = volume.shape[-1] // 2
    return volume[:, half:, half:]


def pack_log(volume: np.ndarray) -> str:
    """log10 doz -> base64 uint16; 0 skor yok demektir."""
    values = quadrant(volume)
    codes = np.zeros(values.shape, np.uint16)
    valid = values > 0.0
    codes[valid] = np.clip(np.round((np.log10(values[valid]) - LOG_FLOOR) / LOG_STEP), 1, 65535)
    return base64.b64encode(codes.astype("<u2").tobytes()).decode()


def pack_fraction(volume: np.ndarray) -> str:
    """Bağıl belirsizlik (0-6.5) -> base64 uint16, adım 1e-4"""
    codes = np.clip(np.round(quadrant(volume) * 1.0e4), 0, 65535)
    return base64.b64encode(codes.astype("<u2").tobytes()).decode()


def select(records: list[dict]) -> list[tuple[str, str]]:
    """[(senaryo kimliği, sıra etiketi)]"""
    chosen = []
    for particle in ("gamma", "neutron"):
        group = [r for r in records if r["particle"] == particle]
        ranked = sorted(group, key=lambda r: r["unet"]["gamma_phantom"])
        used = set()
        for label, quantile in QUANTILES.items():
            if not ranked:
                break
            index = round(quantile * (len(ranked) - 1))
            if index not in used:
                used.add(index)
                chosen.append((ranked[index]["id"], label))
    return chosen


def scene_record(scenario: dict, raw: Path, label: str, surrogate, xsec, samples: int) -> dict:
    with h5py.File(raw / scenario["id"] / "run.h5") as f:
        reference = f["voxels/dose"][:].astype(float)
        sem = f["voxels/dose_sem"][:].astype(float)
        cpu_seconds = float(f.attrs["cpu_time_s"])
    n_shield = common.scenario_slices(scenario)
    x = preprocess.build_input(scenario, xsec)[None]
    cond = np.array([[scenario["particle"] == "neutron", np.log10(scenario["energy_MeV"])]])
    prediction = surrogate.predict(x, cond, samples)
    start = preprocess.SHIELD_END - n_shield
    dose = 10.0 ** prediction.log_dose[0, start:].astype(float)
    spread = np.log(10.0) * prediction.log_dose_std[0, start:].astype(float)
    relative = np.divide(sem, reference, out=np.ones_like(sem), where=reference > 0.0)
    spacing = (common.DZ_MM, common.DXY_MM, common.DXY_MM)
    return {
        "id": scenario["id"],
        "label": label,
        "particle": scenario["particle"],
        "energy": scenario["energy_MeV"],
        "layers": [
            {"material": la["material"], "cm": la["slices"] * common.DZ_MM / 10.0,
             "density": la["density_g_cm3"]}
            for la in scenario["layers"]
        ],
        "slices": len(reference),
        "shieldSlices": n_shield,
        "passRate": metrics.phantom_gamma(reference, dose, n_shield, spacing),
        "cpuSeconds": cpu_seconds,
        "mc": pack_log(reference),
        "mcErr": pack_fraction(relative),
        "net": pack_log(dose),
        "netErr": pack_fraction(spread),
    }  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoints", nargs="+", type=Path, help="birden çoğu: Deep Ensemble")
    parser.add_argument("--metrics", type=Path, required=True, help="evaluate.py metrics.json")
    parser.add_argument("--winner", nargs="*", type=Path, default=[], help="optimize.py çıktı klasörleri")
    parser.add_argument("--dropout-samples", type=int, default=20)
    parser.add_argument("--output", type=Path, default=PROJECT / "docs/scene.html")
    args = parser.parse_args()

    document = json.loads(args.metrics.read_text(encoding="utf-8"))
    scenarios = {s["id"]: s for s in common.load_scenarios()}
    surrogate, xsec = Surrogate(args.checkpoints, pick_device()), common.CrossSections()
    records = [
        scene_record(scenarios[name], common.RAW, label, surrogate, xsec, args.dropout_samples)
        for name, label in select(document["scenarios"])
    ]
    for directory in args.winner:
        for scenario in common.load_scenarios(directory / "scenarios.json"):
            raw = directory / "raw"
            status = read_status(raw / scenario["id"], scenario)
            if status is None or status["status"] != "done":
                raise SystemExit(f"{raw / scenario['id']}: Geant4 doğrulaması henüz koşulmamış.")
            if scenario["id"] == "winner":
                records.append(scene_record(scenario, raw, "optimized", surrogate, xsec,
                                            args.dropout_samples))  # fmt: skip

    data = {
        "split": document["split"],
        "models": len(args.checkpoints),
        "logFloor": LOG_FLOOR,
        "logStep": LOG_STEP,
        "dz": common.DZ_MM / 10.0,
        "dxy": common.DXY_MM / 10.0,
        "half": common.NXY // 2,
        "beamRadius": common.BEAM_RADIUS_MM / 10.0,
        "scenarios": records,
    }
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count(PLACEHOLDER) != 1:
        raise SystemExit(f"{TEMPLATE} içinde veri yer tutucusu bir kez bulunmalı.")
    # "<" kaçırılır: veri içindeki bir "</script>" betiği erken kapatamasın.
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(template.replace(PLACEHOLDER, payload), encoding="utf-8")
    print(f"{args.output}: {len(records)} senaryo, {args.output.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
