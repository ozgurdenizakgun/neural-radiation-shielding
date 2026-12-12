#!/usr/bin/env python3
"""Ham Geant4 çıktılarını eğitime hazır tensörlere çevirir -> data/dataset.h5

Her bölüm (train/val/test) için, n örnek ve [D,H,W] = [72,16,16]:
  X            [n,4,D,H,W]  ağ girdisi, sabit sınırlarla yaklaşık [0,1]'e ölçekli
  cond         [n,2]        [nötron mu, log10(E / 1 MeV)]
  log_dose     [n,1,D,H,W]  log10(doz [Gy/birincil]); maske dışında LOG_DOSE_FILL
  rel_error    [n,1,D,H,W]  dozun bağıl standart hatası (kayıp ağırlığı için); maske dışında 1
  mask         [n,1,D,H,W]  hedefin geçerli olduğu vokseller
  spec_gamma / spec_neutron (+ _sem)  çıkış düzlemi spektrumu [1/birincil/bin]
  energy_MeV   [n,3]        birincil başına [kaynak, zırhta depolanan, fantomda depolanan]
  id           [n]

X kanalları:
  0  Z_eff
  1  log10 yoğunluk [g/cm3]
  2  log10 etkileşim katsayısı [1/cm]: gamada kaynak enerjisinde toplam zayıflama,
     nötronda termal soğurma. Bor içeriğini yalnızca bu kanal gösterir.
  3  log10 saçılmamış kaynak akısı [1/cm2/birincil]: demet geometrisi, kaynak enerjisi ve
     önündeki malzemenin zayıflatması tek haritada (Beer-Lambert)

Fantom her örnekte aynı dilimlerdedir (32-71); zırh 32. dilimde biter, önü havadır.
Zırhın önündeki hava skorlanmadığından maske orada kapalıdır.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np
import uproot

import common

SHIELD_END = common.DEPTH - common.PHANTOM_SLICES
MIN_COEFFICIENT = 1.0e-5
MIN_FLUENCE = 1.0e-8
LOG_DOSE_FILL = -20.0

# Sabit ölçek sınırları: veriden hesaplanmadığı için bölümler arası sızıntı olmaz ve
# eğitilmiş model yeni bir geometriye aynı dönüşümle uygulanır.
CHANNELS = [
    ("effective_z", 0.0, 82.0),
    ("log10_density_g_cm3", -3.0, 1.3),
    ("log10_interaction_per_cm", -5.0, 1.0),
    ("log10_uncollided_fluence_per_cm2", -8.0, -1.5),
]


def beam_coverage() -> np.ndarray:
    """Her yanal vokselin dairesel demetle örtülen alan kesri, [H,W]."""
    sub = 50
    edge = common.NXY * common.DXY_MM / 2.0
    centres = -edge + (np.arange(common.NXY * sub) + 0.5) * common.DXY_MM / sub
    inside = np.add.outer(centres**2, centres**2) <= common.BEAM_RADIUS_MM**2
    return inside.reshape(common.NXY, sub, common.NXY, sub).mean(axis=(1, 3))


COVERAGE = beam_coverage()


def slice_materials(scenario: dict) -> list[tuple[str, float]]:
    """DEPTH dilimin (malzeme, yoğunluk) listesi."""
    shield = [
        (layer["material"], layer["density_g_cm3"])
        for layer in scenario["layers"]
        for _ in range(layer["slices"])
    ]
    padding = [("G4_AIR", None)] * (SHIELD_END - len(shield))
    phantom = [("G4_WATER", None)] * common.PHANTOM_SLICES
    return padding + shield + phantom


def build_input(scenario: dict, xsec: common.CrossSections) -> np.ndarray:
    """Yalnızca senaryodan üretilir; çıkarım sırasında da aynı işlev kullanılır."""
    particle, energy = scenario["particle"], scenario["energy_MeV"]
    slices = [(m, xsec.density[m] if d is None else d) for m, d in slice_materials(scenario)]
    zeff = np.array([xsec.zeff[m] for m, _ in slices])
    density = np.array([d for _, d in slices])
    total = np.array([xsec.total(particle, m, energy) * d for m, d in slices])
    if particle == "gamma":
        coefficient = total
    else:
        coefficient = np.array([xsec.thermal_absorption[m] * d for m, d in slices])

    tau = total * common.DZ_MM / 10.0
    tau_front = np.concatenate([[0.0], np.cumsum(tau)[:-1]])
    slice_average = np.exp(-tau_front) * -np.expm1(-tau) / tau
    beam_area_cm2 = np.pi * (common.BEAM_RADIUS_MM / 10.0) ** 2
    fluence = slice_average[:, None, None] * COVERAGE / beam_area_cm2

    def spread(values: np.ndarray) -> np.ndarray:
        return np.broadcast_to(values[:, None, None], fluence.shape)

    physical = [
        spread(zeff),
        spread(np.log10(density)),
        spread(np.log10(np.maximum(coefficient, MIN_COEFFICIENT))),
        np.log10(np.maximum(fluence, MIN_FLUENCE)),
    ]
    return np.stack(
        [(c - lo) / (hi - lo) for c, (_, lo, hi) in zip(physical, CHANNELS)]
    ).astype(np.float32)


def load_targets(directory: Path, scenario: dict) -> dict[str, np.ndarray]:
    with h5py.File(directory / "run.h5") as f:
        dose = f["voxels/dose"][:].astype(np.float64)
        sem = f["voxels/dose_sem"][:].astype(np.float64)
        edep = f["voxels/edep"][:].astype(np.float64)
        source_energy = float(f.attrs["primary_energy_MeV"])
    start = common.DEPTH - dose.shape[0]
    n_shield = common.scenario_slices(scenario)

    shape = (1, common.DEPTH, common.NXY, common.NXY)
    log_dose = np.full(shape, LOG_DOSE_FILL, np.float32)
    rel_error = np.ones(shape, np.float32)
    mask = np.zeros(shape, bool)
    valid = dose > 0.0
    log_dose[0, start:][valid] = np.log10(dose[valid])
    rel_error[0, start:][valid] = sem[valid] / dose[valid]
    mask[0, start:] = valid

    targets = {
        "log_dose": log_dose,
        "rel_error": rel_error,
        "mask": mask,
        "energy_MeV": np.array(
            [source_energy, edep[:n_shield].sum(), edep[n_shield:].sum()], np.float32
        ),
    }
    with uproot.open(directory / "run.root") as f:
        for particle in ("gamma", "neutron"):
            histogram = f[f"{particle}_energy"]
            targets[f"spec_{particle}"] = histogram.values().astype(np.float32)
            targets[f"spec_{particle}_sem"] = histogram.errors().astype(np.float32)
    return targets


def spectrum_edges(directory: Path) -> dict[str, np.ndarray]:
    with uproot.open(directory / "run.root") as f:
        return {p: f[f"{p}_energy"].axis().edges() for p in ("gamma", "neutron")}


def completed(raw: Path, scenarios: list[dict]) -> tuple[list[dict], set[str]]:
    """Bu senaryo listesiyle üretilmiş ve denetimden geçmiş koşular."""
    from run_scenarios import scenario_hash

    ready, binaries = [], set()
    for scenario in scenarios:
        path = raw / scenario["id"] / "status.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        if record["status"] == "done" and record["scenario_hash"] == scenario_hash(scenario):
            ready.append(scenario)
            binaries.add(record["binary_sha256"])
    return ready, binaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenarios", type=Path, default=common.SCENARIOS)
    parser.add_argument("--raw", type=Path, default=common.RAW)
    parser.add_argument("--output", type=Path, default=common.DATA / "dataset.h5")
    args = parser.parse_args()

    scenarios = common.load_scenarios(args.scenarios)
    ready, binaries = completed(args.raw, scenarios)
    if not ready:
        raise SystemExit(f"{args.raw} altında tamamlanmış senaryo yok.")
    if len(binaries) > 1:
        print(f"UYARI: koşular {len(binaries)} farklı shieldsim derlemesinden geliyor.")
    xsec = common.CrossSections()

    temporary = args.output.with_suffix(".tmp")
    with h5py.File(temporary, "w") as out:
        out.attrs["channels"] = [name for name, _, _ in CHANNELS]
        out.attrs["channel_low"] = [low for _, low, _ in CHANNELS]
        out.attrs["channel_high"] = [high for _, _, high in CHANNELS]
        out.attrs["cond"] = ["is_neutron", "log10_energy_MeV"]
        out.attrs["voxel_mm_zyx"] = [common.DZ_MM, common.DXY_MM, common.DXY_MM]
        out.attrs["shield_end_slice"] = SHIELD_END
        for particle, edges in spectrum_edges(args.raw / ready[0]["id"]).items():
            out[f"spectrum_edges_MeV/{particle}"] = edges

        for split in ("train", "val", "test"):
            members = [s for s in ready if s["split"] == split]
            if not members:
                continue
            group = out.create_group(split)
            group["id"] = [s["id"] for s in members]
            group["cond"] = np.array(
                [[s["particle"] == "neutron", np.log10(s["energy_MeV"])] for s in members],
                np.float32,
            )
            for i, scenario in enumerate(members):
                sample = {"X": build_input(scenario, xsec)}
                sample |= load_targets(args.raw / scenario["id"], scenario)
                for name, array in sample.items():
                    if i == 0:
                        group.create_dataset(
                            name, (len(members), *array.shape), array.dtype,
                            chunks=(1, *array.shape), compression="lzf",
                        )  # fmt: skip
                    group[name][i] = array
            print(f"{split:5s}: {len(members)} örnek, X {group['X'].shape}")
    os.replace(temporary, args.output)
    print(f"{args.output}: {len(ready)}/{len(scenarios)} senaryo")


if __name__ == "__main__":
    main()
