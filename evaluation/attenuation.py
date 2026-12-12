#!/usr/bin/env python3
"""Tek malzemeli zırhta yarı ve onda bir değer kalınlığı (HVL, TVL): model ve Geant4

  plan     kalınlık serisini senaryo dosyası olarak yazar (Geant4 için run_scenarios.py ile koşulur)
  compare  modelin, varsa Geant4'ün HVL/TVL değerini verir

HVL burada geniş demet değeridir: fantomun ilk diliminde, merkez eksendeki dozun kalınlıkla
üstel azalmasına uydurulan eğimden gelir ve saçılan ışınları içerir. Dar demet ln2/mu'dan büyüktür.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT / "models"), str(PROJECT / "data_pipeline")]

import common  # noqa: E402
from metrics import central_axis  # noqa: E402

MAX_POINTS = 8
MAX_OPTICAL_DEPTH = 6.0


def thickness_series(particle: str, material: str, energy: float, xsec) -> list[dict]:
    density = float(xsec.density[material])
    per_slice = xsec.total(particle, material, energy) * density * common.DZ_MM / 10.0
    last = common.MAX_SHIELD_SLICES
    if particle == "gamma":
        last = min(last, int(MAX_OPTICAL_DEPTH / per_slice))
    if last < common.MIN_SHIELD_SLICES + 2:
        raise SystemExit("Bu malzeme ve enerjide ölçülebilir en az üç kalınlık yok.")
    counts = np.unique(
        np.linspace(common.MIN_SHIELD_SLICES, last, MAX_POINTS).round().astype(int)
    )
    return [
        {
            "id": f"hvl{n:02d}",
            "particle": particle,
            "energy_MeV": round(energy, 5),
            "layers": [{"material": material, "slices": int(n), "density_g_cm3": round(density, 4)}],
            "optical_depth": round(per_slice * int(n), 4),
            "split": "hvl",
            "seed": 3_000_001 + 10 * int(n),
        }
        for n in counts
    ]


def fit_attenuation(thickness_cm, dose, rel_error=None) -> tuple[float, float]:
    """ln(doz) = a - mu t ağırlıklı en küçük kareler -> (mu, sigma_mu) [1/cm]."""
    design = np.stack([np.ones_like(thickness_cm), -thickness_cm], axis=1)
    sigma = np.ones_like(dose) if rel_error is None else rel_error
    scaled = design / sigma[:, None]
    covariance = np.linalg.inv(scaled.T @ scaled)
    _, mu = covariance @ scaled.T @ (np.log(dose) / sigma)
    if mu <= 0:
        raise SystemExit("Doz kalınlıkla azalmıyor; HVL tanımsız.")
    error = float(np.sqrt(covariance[1, 1])) if rel_error is not None else float("nan")
    return float(mu), error


def report(name: str, mu: float, error: float) -> dict[str, float]:
    result = {"mu_eff_per_cm": mu, "HVL_cm": np.log(2) / mu, "TVL_cm": np.log(10) / mu}
    if np.isfinite(error):
        result["HVL_sigma_cm"] = np.log(2) / mu**2 * error
    uncertainty = f" ± {result['HVL_sigma_cm']:.3f}" if "HVL_sigma_cm" in result else ""
    print(f"  {name:7s} HVL {result['HVL_cm']:.3f}{uncertainty} cm   TVL {result['TVL_cm']:.3f} cm")
    return {k: float(v) for k, v in result.items()}


def entrance_dose(volume: np.ndarray, first_phantom_slice: int) -> float:
    return float(central_axis(volume)[first_phantom_slice])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("plan", "compare"))
    parser.add_argument("checkpoints", nargs="*", type=Path)
    parser.add_argument("--particle", choices=("gamma", "neutron"), default="gamma")
    parser.add_argument("--material", default="G4_Pb")
    parser.add_argument("--energy", type=float, default=0.6617, help="MeV")
    args = parser.parse_args()

    xsec = common.CrossSections()
    series = thickness_series(args.particle, args.material, args.energy, xsec)
    directory = common.DATA / "hvl" / f"{args.particle}_{args.material}_{args.energy:g}MeV"
    if args.action == "plan":
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "scenarios.json"
        path.write_text(json.dumps({"scenarios": series}, indent=1), encoding="utf-8")
        print(f"{path}: {len(series)} kalınlık. Geant4 koşusu:")
        print(f"python data_pipeline/run_scenarios.py --scenarios '{path}' --out '{directory}/raw'")
        return

    if not args.checkpoints:
        parser.error("compare için en az bir checkpoint gerekli")
    import preprocess
    from predict import Surrogate
    from run_scenarios import read_status
    from train import pick_device

    x = np.stack([preprocess.build_input(s, xsec) for s in series])
    cond = np.array([[s["particle"] == "neutron", np.log10(s["energy_MeV"])] for s in series])
    thickness = np.array([common.scenario_slices(s) for s in series]) * common.DZ_MM / 10.0
    log_dose = Surrogate(args.checkpoints, pick_device()).predict(x, cond).log_dose
    dose = np.array([entrance_dose(10.0**d, preprocess.SHIELD_END) for d in log_dose.astype(float)])

    print(f"{args.material}, {args.energy:g} MeV {args.particle}, {thickness[0]}-{thickness[-1]} cm")
    results = {"unet": report("U-Net", *fit_attenuation(thickness, dose))}
    reference, errors = [], []
    for s in series:
        record = read_status(directory / "raw" / s["id"], s)
        if record is None or record["status"] != "done":
            break
        with h5py.File(directory / "raw" / s["id"] / "run.h5") as f:
            first = int(f.attrs["n_shield_slices"])
            value = entrance_dose(f["voxels/dose"][:].astype(float), first)
            errors.append(entrance_dose(f["voxels/dose_sem"][:].astype(float), first) / value)
            reference.append(value)
    if len(reference) == len(series):
        fit = fit_attenuation(thickness, np.array(reference), np.array(errors))
        results["geant4"] = report("Geant4", *fit)
    else:
        print("  Geant4 serisi henüz koşulmadı (önce plan).")
    output = args.checkpoints[0].parent / f"hvl_{directory.name}.json"
    output.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
