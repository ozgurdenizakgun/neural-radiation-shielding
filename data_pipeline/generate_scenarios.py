#!/usr/bin/env python3
"""Latin Hypercube Sampling ile zırh senaryoları üretir -> data/scenarios.json

Örneklenen değişkenler: kaynak enerjisi, toplam kalınlık, katman sayısı, katman
malzemeleri, kalınlık payları ve yoğunluk çarpanları.

Kaynaklar monoenerjetiktir. Taşınım kaynağa göre doğrusal olduğundan Co-60 veya Cf-252
gibi spektrumlar, eğitilen modelin enerji üzerinden ağırlıklı toplamıyla elde edilir.

--extend, var olan listeye yalnızca eğitimde kullanılacak kalın zırhlı nötron senaryoları
ekler. Eski senaryolar, bölümleri ve koşulmuş sonuçları aynen geçerli kalır.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess

import numpy as np
from scipy.stats import qmc

import common

# malzeme -> nominal yoğunluğa göre çarpan aralığı (gözeneklilik, alaşım, karışım farkı)
MATERIALS = {
    "G4_Pb": (0.95, 1.00),
    "G4_W": (0.85, 1.00),
    "G4_CONCRETE": (0.90, 1.10),
    "G4_POLYETHYLENE": (0.97, 1.03),
    "PE_B4C_5": (0.95, 1.00),
    "PE_B4C_20": (0.90, 1.00),
}
TABLE_MATERIALS = [*MATERIALS, "G4_WATER", "G4_AIR"]

ENERGY_MEV = {"gamma": (0.5, 3.0), "neutron": (0.5, 14.1)}  # log-düzgün
MAX_LAYERS = 4

# Demet eksenindeki en büyük optik kalınlık. Varyans azaltma olmadan exp(-6) = %0.25'ten
# az saçılmamış geçişte fantom dozu gecelik bütçeyle ölçülemez. Nötronda uygulanmaz:
# 15 cm'de saçılan nötronlar dozu zaten taşır.
MAX_GAMMA_OPTICAL_DEPTH = 6.0

# --extend ile eklenen gruplar: (sayı, enerji aralığı [MeV]). İlk eğitimde doğrulama
# hataları kalın zırhlarda, özellikle düşük enerjide toplandığından örnekler oraya yoğunlaşır.
NEUTRON_EXTENSION = [(120, (0.5, 3.0)), (80, (0.5, 14.1))]
EXTENSION_MIN_SLICES = 16  # 8 cm

SPLITS = {"train": 0.8, "val": 0.1, "test": 0.1}

# Sütunlar: enerji, toplam kalınlık, katman sayısı, sonra katman başına malzeme/pay/yoğunluk
N_DIMENSIONS = 3 + 3 * MAX_LAYERS


def compose(total: int, weights: np.ndarray) -> list[int]:
    """total dilimi paylara göre böler (en büyük kalan yöntemi); her katman >= 1 dilim."""
    ideal = (total - len(weights)) * weights / weights.sum()
    counts = np.floor(ideal).astype(int)
    for i in np.argsort(counts - ideal, kind="stable")[: total - len(weights) - counts.sum()]:
        counts[i] += 1
    return (counts + 1).tolist()


def build_scenario(
    u: np.ndarray,
    particle: str,
    xsec: common.CrossSections,
    energy_range: tuple[float, float] | None = None,
    min_slices: int = common.MIN_SHIELD_SLICES,
) -> dict:
    low, high = energy_range or ENERGY_MEV[particle]
    energy = round(low * (high / low) ** u[0], 5)
    n_layers = min(int(u[2] * MAX_LAYERS), MAX_LAYERS - 1) + 1
    u_material, u_share, u_density = u[3:].reshape(3, MAX_LAYERS)[:, :n_layers]

    # Komşu katmanlar farklı malzemeden: önceki malzeme seçenekler arasından çıkarılır.
    names: list[str] = []
    for value in u_material:
        options = [m for m in MATERIALS if not names or m != names[-1]]
        names.append(options[min(int(value * len(options)), len(options) - 1)])
    densities = []
    for name, value in zip(names, u_density):
        lo, hi = MATERIALS[name]
        densities.append(round(xsec.density[name] * (lo + (hi - lo) * value), 4))

    weights = -np.log1p(-u_share) + 1.0e-9  # Dirichlet(1): paylar simpleks üzerinde düzgün
    attenuation = [xsec.total(particle, m, energy) * d for m, d in zip(names, densities)]

    def optical_depth(counts: list[int]) -> float:
        return sum(n * common.DZ_MM / 10.0 * mu for n, mu in zip(counts, attenuation))

    # Kalınlık, izin verilen değerler üzerinden seçilir; örnek reddetmek LHS'yi bozardı.
    allowed = []
    for total in range(min_slices, common.MAX_SHIELD_SLICES + 1):
        counts = compose(total, weights)
        if particle == "neutron" or optical_depth(counts) <= MAX_GAMMA_OPTICAL_DEPTH:
            allowed.append(counts)
    if not allowed:
        raise RuntimeError(f"Optik kalınlık sınırı en ince zırhı bile dışlıyor: {names}")
    counts = allowed[min(int(u[1] * len(allowed)), len(allowed) - 1)]

    return {
        "particle": particle,
        "energy_MeV": energy,
        "layers": [
            {"material": m, "slices": n, "density_g_cm3": d}
            for m, n, d in zip(names, counts, densities)
        ],
        "optical_depth": round(optical_depth(counts), 4),
    }


def assign_splits(count: int, rng: np.random.Generator) -> list[str]:
    n_val = math.floor(count * SPLITS["val"])
    n_test = math.floor(count * SPLITS["test"])
    labels = ["val"] * n_val + ["test"] * n_test + ["train"] * (count - n_val - n_test)
    return rng.permutation(labels).tolist()


def scenario_seed(particle: str, index: int) -> int:
    return 1_000_000 * (1 + ["gamma", "neutron"].index(particle)) + 10 * index + 1


def extend(document: dict, xsec: common.CrossSections) -> dict:
    """Listenin sonuna NEUTRON_EXTENSION gruplarını, tümü eğitim bölümünde, ekler."""
    if "neutron_extension" in document:
        raise SystemExit("Senaryo listesi zaten genişletilmiş.")
    scenarios = list(document["scenarios"])
    index = sum(s["particle"] == "neutron" for s in scenarios)
    for group, (count, energy_range) in enumerate(NEUTRON_EXTENSION):
        rng = np.random.default_rng([document["lhs_seed"], 100 + group])
        for u in qmc.LatinHypercube(d=N_DIMENSIONS, rng=rng).random(count):
            scenario = build_scenario(u, "neutron", xsec, energy_range, EXTENSION_MIN_SLICES)
            scenario |= {
                "id": f"n{index:04d}", "split": "train", "seed": scenario_seed("neutron", index),
            }  # fmt: skip
            scenarios.append(scenario)
            index += 1
    return document | {
        "neutron_extension": [list(group) for group in NEUTRON_EXTENSION], "scenarios": scenarios,
    }  # fmt: skip


def write_document(document: dict) -> None:
    """Atomik yazar: liste bozulursa koşulmuş senaryolar eşleştirilemez."""
    temporary = common.SCENARIOS.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=1), encoding="utf-8")
    temporary.replace(common.SCENARIOS)


def summarize(scenarios: list[dict]) -> None:
    for particle in ("gamma", "neutron"):
        group = [s for s in scenarios if s["particle"] == particle]
        if not group:
            continue
        thickness = np.array([common.scenario_slices(s) for s in group]) * common.DZ_MM / 10.0
        depth = np.array([s["optical_depth"] for s in group])
        energy = np.array([s["energy_MeV"] for s in group])
        print(
            f"  {particle:8s} n={len(group)}  E {energy.min():.2f}-{energy.max():.2f} MeV  "
            f"kalınlık {thickness.min():.1f}-{thickness.max():.1f} cm (ort. {thickness.mean():.1f})"
            f"  optik kalınlık {depth.min():.2f}-{depth.max():.2f} (ort. {depth.mean():.2f})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gamma", type=int, default=400)
    parser.add_argument("--neutron", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2209)
    parser.add_argument("--force", action="store_true", help="var olan senaryo listesini değiştir")
    parser.add_argument("--extend", action="store_true",
                        help="var olan listeye eğitim için kalın zırhlı nötron senaryoları ekle")  # fmt: skip
    args = parser.parse_args()

    if args.extend:
        if not common.SCENARIOS.exists():
            raise SystemExit(f"{common.SCENARIOS} yok; önce --extend olmadan çalıştırın.")
        old = json.loads(common.SCENARIOS.read_text(encoding="utf-8"))
        new = extend(old, common.CrossSections())
        write_document(new)
        added = new["scenarios"][len(old["scenarios"]):]
        print(f"{common.SCENARIOS}: {len(new['scenarios'])} senaryo, {len(added)} yeni:")
        summarize(added)
        return

    if common.SCENARIOS.exists() and not args.force:
        raise SystemExit(
            f"{common.SCENARIOS} zaten var. Değiştirmek, koşulmuş senaryoları geçersiz kılar; "
            "eminseniz --force verin."
        )
    common.DATA.mkdir(exist_ok=True)
    print("Tesir kesiti tablosu Geant4'ten üretiliyor...")
    subprocess.run(
        [str(common.BUILD / "xsectable"), str(common.XSEC_TABLE), *TABLE_MATERIALS],
        check=True,
        env=common.geant4_environment(),
        stdout=subprocess.DEVNULL,
    )
    xsec = common.CrossSections()

    scenarios = []
    for offset, (particle, count) in enumerate((("gamma", args.gamma), ("neutron", args.neutron))):
        if count == 0:
            continue
        samples = qmc.LatinHypercube(d=N_DIMENSIONS, rng=args.seed + offset).random(count)
        splits = assign_splits(count, np.random.default_rng([args.seed, offset]))
        for i, (u, split) in enumerate(zip(samples, splits)):
            scenario = build_scenario(u, particle, xsec)
            scenario["id"] = f"{particle[0]}{i:04d}"
            scenario["split"] = split
            scenario["seed"] = scenario_seed(particle, i)
            scenarios.append(scenario)

    write_document({"lhs_seed": args.seed, "scenarios": scenarios})
    print(f"{common.SCENARIOS}: {len(scenarios)} senaryo")
    summarize(scenarios)


if __name__ == "__main__":
    main()
