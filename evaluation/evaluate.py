#!/usr/bin/env python3
"""Modeli Geant4 ile karşılaştırır -> <çıktı>/metrics.json ve şekiller

Geliştirirken --split val kullanın. Test bölümüne yalnızca en sonda, bir kez bakılmalıdır:
test sonucuna göre model değiştirilirse o sonuç artık bağımsız değildir.

Geçme oranının yanında "tavan" da verilir: model kusursuz olsaydı, Geant4'ün kendi istatistik
gürültüsü yüzünden beklenecek geçme oranı. Model ancak bu tavana kadar başarılı görünebilir.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT / "models"), str(PROJECT / "data_pipeline")]

import common  # noqa: E402
import figures  # noqa: E402
import metrics  # noqa: E402
from baseline import RidgeBaseline  # noqa: E402
from dataset import DoseDataset  # noqa: E402
from losses import voxel_weight  # noqa: E402
from predict import Surrogate  # noqa: E402
from train import pick_device  # noqa: E402


def numpy_arrays(dataset: DoseDataset) -> dict[str, np.ndarray]:
    data = {name: tensor.numpy() for name, tensor in dataset.data.items()}
    for name in ("log_dose", "rel_error", "mask", "log_mass"):
        data[name] = data[name][:, 0]
    data["weight"] = voxel_weight(
        torch.from_numpy(data["rel_error"]), torch.from_numpy(data["mask"])
    ).numpy()
    return data


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def inference_seconds(surrogate: Surrogate, x: np.ndarray, cond: np.ndarray) -> float:
    """Tek senaryo için ortanca süre (tek model, dropout'suz); ilk çağrılar ısınmadır."""
    times = []
    for _ in range(25):
        synchronize(surrogate.device)
        start = time.perf_counter()
        surrogate.predict(x[:1], cond[:1])
        synchronize(surrogate.device)
        times.append(time.perf_counter() - start)
    return float(np.median(times[5:])) / len(surrogate.models)


def geant4_core_seconds(raw: Path, scenario_id: str) -> float | None:
    path = raw / scenario_id / "run.h5"
    if not path.exists():
        return None
    with h5py.File(path) as f:
        return float(f.attrs["cpu_time_s"])


def compare(dose, data, k, bounds, shield_end, spacing) -> dict[str, float]:
    """Bir modelin k. senaryodaki doz ölçütleri."""
    mask = data["mask"][k]
    reference = np.where(mask, 10.0 ** data["log_dose"][k], 0.0)
    mass = 10.0 ** data["log_mass"][k]
    weight = data["weight"][k]
    start = bounds[0][0]
    high = np.zeros_like(mask)
    high[shield_end:] = reference[shield_end:] > 0.1 * reference[shield_end:].max()
    interface = metrics.interface_error(reference, dose, weight, bounds, shield_end)
    _, energy_shield, energy_phantom = data["energy_MeV"][k]
    return {
        "gamma_phantom": metrics.phantom_gamma(reference, dose, shield_end, spacing),
        "gamma_shield": metrics.shield_gamma(reference, dose, bounds, spacing),
        "high_dose_error_percent": float(
            100.0 * np.abs(dose[high] / reference[high] - 1.0).mean()
        ),
        "log10_error": metrics.log10_error(reference[start:], dose[start:], weight[start:]),
        "log10_error_interface": interface["interface"],
        "log10_error_interior": interface["interior"],
        "energy_ratio_shield": metrics.deposited_energy(dose * mask, mass, slice(start, shield_end))
        / float(energy_shield),
        "energy_ratio_phantom": metrics.deposited_energy(dose * mask, mass, slice(shield_end, None))
        / float(energy_phantom),
    }


def summarize(records: list[dict], key: str) -> dict[str, float]:
    names = records[0][key]
    with np.errstate(all="ignore"):
        return {
            name: float(np.nanmean([r[key][name] for r in records]))
            for name in names
            if not all(np.isnan(r[key][name]) for r in records)
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoints", nargs="+", type=Path, help="birden çoğu: Deep Ensemble")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--data", type=Path, default=common.DATA / "dataset.h5")
    parser.add_argument("--scenarios", type=Path, default=common.SCENARIOS)
    parser.add_argument("--raw", type=Path, default=common.RAW, help="Geant4 süreleri için")
    parser.add_argument("--dropout-samples", type=int, default=20)
    parser.add_argument("--output", type=Path, help="varsayılan: checkpoint klasörü/eval_<split>")
    args = parser.parse_args()

    device = pick_device()
    surrogate = Surrogate(args.checkpoints, device)
    dataset = DoseDataset(args.data, args.split)
    data = numpy_arrays(dataset)
    train = numpy_arrays(DoseDataset(args.data, "train"))
    baseline = RidgeBaseline().fit(train["X"], train["cond"], train["log_dose"], train["weight"])
    scenarios = {s["id"]: s for s in common.load_scenarios(args.scenarios)}
    with h5py.File(args.data) as f:
        edges = {p: f[f"spectrum_edges_MeV/{p}"][:] for p in ("gamma", "neutron")}

    spacing = (common.DZ_MM, common.DXY_MM, common.DXY_MM)
    shield_end = dataset.shield_end
    output = args.output or args.checkpoints[0].parent / f"eval_{args.split}"
    output.mkdir(parents=True, exist_ok=True)
    seconds = inference_seconds(surrogate, data["X"], data["cond"])

    records, kept = [], {}
    for k, scenario_id in enumerate(dataset.ids):
        layers = scenarios[scenario_id]["layers"]
        bounds = metrics.layer_bounds([layer["slices"] for layer in layers], shield_end)
        one = slice(k, k + 1)
        prediction = surrogate.predict(data["X"][one], data["cond"][one], args.dropout_samples)
        dose = 10.0 ** prediction.log_dose[0].astype(float)
        simple = 10.0 ** baseline.predict(data["X"][one], data["cond"][one])[0]
        mask, rel_error = data["mask"][k], data["rel_error"][k]
        reference = np.where(mask, 10.0 ** data["log_dose"][k], 0.0)
        pretend = metrics.noisy_reference(dose, np.where(mask, rel_error, 0.0), seed=k)

        transmitted = {}
        for particle in ("gamma", "neutron"):
            truth, guess = data[f"spec_{particle}"][k], prediction.spectrum[particle][0]
            present = truth.sum() > 1.0e-4  # daha azı birkaç parçacığa dayanır
            transmitted[f"{particle}_total_ratio"] = (
                float(guess.sum() / truth.sum()) if present else float("nan")
            )
            transmitted[f"{particle}_shape_distance"] = (
                float(np.abs(guess / guess.sum() - truth / truth.sum()).sum() / 2)
                if present
                else float("nan")
            )
        core_seconds = geant4_core_seconds(args.raw, scenario_id)
        records.append({
            "id": scenario_id,
            "particle": scenarios[scenario_id]["particle"],
            "unet": compare(dose, data, k, bounds, shield_end, spacing),
            "baseline": compare(simple, data, k, bounds, shield_end, spacing),
            "ceiling": {
                "gamma_phantom": metrics.phantom_gamma(pretend, dose, shield_end, spacing),
                "gamma_shield": metrics.shield_gamma(pretend, dose, bounds, spacing),
            },
            "spectrum": transmitted,
            "coverage": metrics.coverage(reference, dose, rel_error, prediction.log_dose_std[0], mask),
            "geant4_core_seconds": core_seconds,
        })  # fmt: skip
        kept[scenario_id] = (reference, rel_error, dose, simple, prediction, bounds, layers)

    summary = {}
    for particle in ("gamma", "neutron"):
        group = [r for r in records if r["particle"] == particle]
        if not group:
            continue
        timed = [r["geant4_core_seconds"] for r in group if r["geant4_core_seconds"] is not None]
        summary[particle] = {
            "n": len(group),
            **{key: summarize(group, key)
               for key in ("unet", "baseline", "ceiling", "spectrum", "coverage")},
            "geant4_core_seconds_mean": float(np.mean(timed)) if timed else None,
            "speedup_vs_one_core": float(np.mean(timed)) / seconds if timed else None,
        }  # fmt: skip
        # Şekil için en kötü ve ortanca senaryo: yalnızca iyi örnekleri göstermek yanıltırdı.
        ranked = sorted(group, key=lambda r: r["unet"]["gamma_phantom"])
        for label, record in (("en_kotu", ranked[0]), ("ortanca", ranked[len(ranked) // 2])):
            name = record["id"]
            reference, rel_error, dose, simple, prediction, bounds, layers = kept[name]
            k = dataset.ids.index(name)
            title = f"{name}, {scenarios[name]['energy_MeV']:.2f} MeV " + (
                "gama" if particle == "gamma" else "nötron"
            )
            prefix = f"{particle}_{label}"
            dz, dx = common.DZ_MM / 10, common.DXY_MM / 10
            figures.depth_dose(output / f"{prefix}_derinlik.png", title, reference, rel_error, dose,
                               simple, bounds, [layer["material"] for layer in layers],
                               shield_end, dz)  # fmt: skip
            figures.lateral_profiles(output / f"{prefix}_yanal.png", title, reference, rel_error,
                                     dose, shield_end, dz, dx)  # fmt: skip
            figures.dose_maps(output / f"{prefix}_harita.png", title, reference, dose,
                              prediction.log_dose_std[0], bounds, shield_end, dz, dx)  # fmt: skip
            figures.spectra(
                output / f"{prefix}_spektrum.png", title,
                {p: data[f"spec_{p}"][k] for p in edges},
                {p: prediction.spectrum[p][0] for p in edges}, edges,
            )  # fmt: skip

    document = {
        "split": args.split,
        "checkpoints": [str(p) for p in args.checkpoints],
        "criterion": "gamma %3 / 5 mm, global, eşik %10",
        "device": str(device),
        "inference_seconds": seconds,
        "summary": summary,
        "scenarios": records,
    }
    # JSON'da NaN yoktur; tanımsız ölçütler null yazılır.
    clean = json.loads(json.dumps(document), parse_constant=lambda _: None)
    (output / "metrics.json").write_text(
        json.dumps(clean, indent=1, ensure_ascii=False), encoding="utf-8"
    )

    print(f"{output}: {len(records)} senaryo ({args.split}), çıkarım {1000 * seconds:.1f} ms")
    for particle, s in summary.items():
        print(
            f"  {particle:8s} n={s['n']:<3d} fantom gamma %3/5 mm: U-Net %{100 * s['unet']['gamma_phantom']:.1f}"
            f", basit %{100 * s['baseline']['gamma_phantom']:.1f}"
            f", gürültü tavanı %{100 * s['ceiling']['gamma_phantom']:.1f}"
            f" | yüksek doz hatası %{s['unet']['high_dose_error_percent']:.1f}"
        )
        if s["speedup_vs_one_core"]:
            print(f"           hızlanma: tek CPU çekirdeğine göre {s['speedup_vs_one_core']:,.0f} kat")


if __name__ == "__main__":
    main()
