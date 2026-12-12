#!/usr/bin/env python3
"""Tersine zırh tasarımı: kısıtlar altında dozu en aza indiren katman dizilimini arar.

  amaç = D + lambda * sigma

D, fantomdaki ortalama (ya da en yüksek) dozun MC Dropout örnekleri üzerindeki ortalaması,
sigma ise standart sapmasıdır. Ölçüt her dropout örneğinde ayrı hesaplanır: voksel
sigmalarının ortalaması, vokseller arası ilişkiyi yok sayardı.

MC Dropout eğitim dışına çıkıldığını her zaman fark etmez. Bu yüzden eğitim verisinin
kapsadığı bölge (katman sayısı, kalınlık, optik kalınlık, enerji, malzeme) ayrıca kesin sınırdır.

Arama, diferansiyel evrimle ayrık tasarımlar (5 mm dilimler) üzerinde yapılır. Aramada en iyi
görünen tasarımlar daha çok dropout örneğiyle yeniden puanlanır; yoksa şanslı gürültü kazanırdı.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import differential_evolution
from scipy.stats import qmc

PROJECT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT / d) for d in ("data_pipeline", "models", "evaluation")]

import common  # noqa: E402
import generate_scenarios as gs  # noqa: E402
import preprocess  # noqa: E402
from predict import Surrogate  # noqa: E402

Design = tuple[tuple[str, int], ...]  # demet sırasında (malzeme, dilim sayısı)

DZ_CM = common.DZ_MM / 10.0
N_GENES = 2 + 2 * gs.MAX_LAYERS  # toplam kalınlık, katman sayısı, malzemeler, paylar
MIN_TRAINING_SET = 100  # daha azıyla eğitilen model yalnızca hattı sınamaya yarar
BARE: Design = (("G4_AIR", common.MIN_SHIELD_SLICES),)  # Geant4 en az bir katman ister

LABELS = {"G4_Pb": "Pb", "G4_W": "W", "G4_CONCRETE": "Beton", "G4_POLYETHYLENE": "PE",
          "PE_B4C_5": "PE+%5 B4C", "PE_B4C_20": "PE+%20 B4C", "G4_AIR": "Hava"}  # fmt: skip
ALIASES = {
    "pb": "G4_Pb", "lead": "G4_Pb", "kursun": "G4_Pb", "kurşun": "G4_Pb",
    "w": "G4_W", "tungsten": "G4_W",
    "concrete": "G4_CONCRETE", "beton": "G4_CONCRETE",
    "pe": "G4_POLYETHYLENE", "polietilen": "G4_POLYETHYLENE",
    "bpe5": "PE_B4C_5", "bpe20": "PE_B4C_20",
    **{name.lower(): name for name in gs.MATERIALS},
}  # fmt: skip


def material_name(text: str) -> str:
    name = ALIASES.get(text.lower())
    if name is None:
        raise argparse.ArgumentTypeError(
            f"'{text}' desteklenmiyor: model bu malzemeyi eğitimde görmedi, tahmini güvenilmez "
            f"olurdu. Seçenekler: {', '.join(gs.MATERIALS)}. Yeni malzeme için "
            "generate_scenarios.py içindeki MATERIALS genişletilip veri ve model yeniden üretilmeli."
        )
    return name


def make_scenario(design: Design, particle: str, energy: float, xsec) -> dict:
    """Nominal yoğunluklu senaryo; run_scenarios.py ve build_input ile aynı biçim."""
    layers = [
        {"material": m, "slices": n, "density_g_cm3": round(xsec.density[m], 4)} for m, n in design
    ]
    depth = sum(
        layer["slices"] * DZ_CM * layer["density_g_cm3"]
        * xsec.total(particle, layer["material"], energy)
        for layer in layers
    )  # fmt: skip
    return {"particle": particle, "energy_MeV": round(energy, 5), "layers": layers,
            "optical_depth": round(depth, 4)}  # fmt: skip


def areal_density(scenario: dict) -> float:
    """Zırhın alansal kütlesi [g/cm2]"""
    return sum(la["slices"] * DZ_CM * la["density_g_cm3"] for la in scenario["layers"])


def domain_violations(scenario: dict) -> list[str]:
    """Senaryo eğitim verisinin kapsadığı bölgenin dışındaysa nedenleri."""
    particle = scenario["particle"]
    low, high = gs.ENERGY_MEV[particle]
    slices = common.scenario_slices(scenario)
    problems = []
    if not low <= scenario["energy_MeV"] <= high:
        problems.append(f"enerji {low:g}-{high:g} MeV dışında")
    if not common.MIN_SHIELD_SLICES <= slices <= common.MAX_SHIELD_SLICES:
        problems.append(
            f"toplam kalınlık {common.MIN_SHIELD_SLICES * DZ_CM:g}-"
            f"{common.MAX_SHIELD_SLICES * DZ_CM:g} cm dışında"
        )
    if particle == "gamma" and scenario["optical_depth"] > gs.MAX_GAMMA_OPTICAL_DEPTH:
        problems.append(f"optik kalınlık {gs.MAX_GAMMA_OPTICAL_DEPTH:g} üstünde")
    return problems


class Problem:
    """Kaynak ve kısıtlar; [0,1]^N_GENES içindeki her noktayı uygulanabilir bir tasarıma çevirir."""

    def __init__(self, particle, energy, materials, max_thickness_cm, max_areal_density, xsec):
        low, high = gs.ENERGY_MEV[particle]
        if not low <= energy <= high:
            raise ValueError(f"{particle} için eğitim aralığı {low:g}-{high:g} MeV")
        self.particle, self.energy, self.xsec = particle, energy, xsec
        self.materials = list(dict.fromkeys(materials))
        self.max_areal_density = max_areal_density
        self.max_slices = min(int(max_thickness_cm / DZ_CM + 1.0e-9), common.MAX_SHIELD_SLICES)
        if self.max_slices < common.MIN_SHIELD_SLICES:
            raise ValueError(f"en az {common.MIN_SHIELD_SLICES * DZ_CM:g} cm kalınlık gerekli")

    def scenario(self, design: Design) -> dict:
        return make_scenario(design, self.particle, self.energy, self.xsec)

    def feasible(self, design: Design) -> bool:
        scenario = self.scenario(design)
        return (
            areal_density(scenario) <= self.max_areal_density + 1.0e-9
            and common.scenario_slices(scenario) <= self.max_slices
            and not domain_violations(scenario)
        )

    def decode(self, genes: np.ndarray) -> Design | None:
        """Kalınlık yalnızca uygulanabilir değerler arasından seçilir; hiçbiri yoksa None."""
        n_layers = min(int(genes[1] * gs.MAX_LAYERS), gs.MAX_LAYERS - 1) + 1
        if len(self.materials) == 1:
            n_layers = 1
        u_material, u_share = genes[2:].reshape(2, gs.MAX_LAYERS)[:, :n_layers]
        names: list[str] = []
        for value in u_material:
            options = [m for m in self.materials if not names or m != names[-1]]
            names.append(options[min(int(value * len(options)), len(options) - 1)])
        weights = -np.log1p(-np.minimum(u_share, 1.0 - 1.0e-9)) + 1.0e-9
        allowed = []
        for total in range(common.MIN_SHIELD_SLICES, self.max_slices + 1):
            design = tuple(zip(names, gs.compose(total, weights)))
            if self.feasible(design):
                allowed.append(design)
        return allowed[min(int(genes[0] * len(allowed)), len(allowed) - 1)] if allowed else None


class Evaluator:
    """Tasarımları toplu çıkarımla puanlar."""

    def __init__(self, surrogate: Surrogate, problem: Problem, metric: str, batch: int = 32):
        self.surrogate, self.problem = surrogate, problem
        self.metric, self.batch = metric, batch

    def score(self, designs: list[Design], samples: int) -> tuple[np.ndarray, np.ndarray]:
        """Dozun dropout ortalaması ve standart sapması [Gy/birincil], her tasarım için."""
        p = self.problem
        cond = np.array([p.particle == "neutron", np.log10(p.energy)], np.float32)
        blocks = []
        for i in range(0, len(designs), self.batch):
            part = designs[i : i + self.batch]
            x = np.stack([preprocess.build_input(p.scenario(d), p.xsec) for d in part])
            values = []
            for out in self.surrogate.passes(x, np.tile(cond, (len(part), 1)), samples):
                phantom = 10.0 ** out["log_dose"][:, 0, preprocess.SHIELD_END :].flatten(1)
                value = phantom.mean(dim=1) if self.metric == "mean" else phantom.amax(dim=1)
                values.append(value.cpu().numpy().astype(float))
            blocks.append(np.stack(values))
        doses = np.concatenate(blocks, axis=1)
        return doses.mean(axis=0), doses.std(axis=0, ddof=1)


def finalists(scores: dict[Design, float], orders: int = 8, per_order: int = 8) -> list[Design]:
    """En iyi malzeme sıralarının her birinden en iyi birkaç kalınlık bölüşümü."""
    groups: dict[tuple[str, ...], list[Design]] = {}
    for design in sorted(scores, key=scores.get):
        groups.setdefault(tuple(m for m, _ in design), []).append(design)
    return [d for group in list(groups.values())[:orders] for d in group[:per_order]]


def search(
    evaluator: Evaluator, penalty: float, generations: int, population: int, samples: int,
    final_samples: int, seed: int, top: int = 3,
) -> tuple[list[dict], dict]:  # fmt: skip
    """En iyi `top` reçete (her biri farklı malzeme sırası) ve arama özeti."""
    torch.manual_seed(seed)
    problem = evaluator.problem
    scores: dict[Design, float] = {}

    def objective(genes: np.ndarray) -> np.ndarray:
        designs = [problem.decode(g) for g in genes.T]
        new = [d for d in dict.fromkeys(designs) if d is not None and d not in scores]
        if new:
            mean, sigma = evaluator.score(new, samples)
            scores.update(zip(new, (mean + penalty * sigma).tolist()))
        return np.array([scores.get(d, np.inf) for d in designs])

    start = time.perf_counter()
    differential_evolution(
        objective, [(0.0, 1.0)] * N_GENES, maxiter=generations, vectorized=True,
        updating="deferred", polish=False, rng=seed,
        init=qmc.LatinHypercube(d=N_GENES, rng=seed).random(population),
    )  # fmt: skip
    if not scores:
        raise ValueError("bu kısıtlarda, eğitim bölgesi içinde uygulanabilir zırh bulunamadı")

    candidates = finalists(scores)
    mean, sigma = evaluator.score([BARE, *candidates], final_samples)
    bare, mean, sigma = mean[0], mean[1:], sigma[1:]
    recipes: dict[tuple[str, ...], dict] = {}
    for k in np.argsort(mean + penalty * sigma):
        design = candidates[k]
        order = tuple(m for m, _ in design)
        if order in recipes:
            continue
        scenario = problem.scenario(design)
        recipes[order] = {
            "layers": scenario["layers"],
            "thickness_cm": common.scenario_slices(scenario) * DZ_CM,
            "areal_density_g_cm2": areal_density(scenario),
            "optical_depth": scenario["optical_depth"],
            "dose_Gy_per_primary": float(mean[k]),
            "dose_sigma_Gy_per_primary": float(sigma[k]),
            "relative_uncertainty": float(sigma[k] / mean[k]),
            "objective": float(mean[k] + penalty * sigma[k]),
            "reduction_factor": float(bare / mean[k]),
        }
        if len(recipes) == top:
            break
    info = {"designs_evaluated": len(scores), "seconds": time.perf_counter() - start}
    return list(recipes.values()), info


def format_layers(layers: list[dict]) -> str:
    return " | ".join(f"{LABELS[la['material']]} {la['slices'] * DZ_CM:g}" for la in layers)


def print_table(recipes: list[dict]) -> None:
    width = max(len(format_layers(r["layers"])) for r in recipes)
    print(f"\n #  {'Katmanlar, kaynaktan fantoma [cm]':{max(width, 33)}s}  Toplam   Ağırlık  "
          "Doz [Gy/birincil]  Azaltım  Belirsizlik")  # fmt: skip
    for i, r in enumerate(recipes, 1):
        print(
            f"{i:2d}  {format_layers(r['layers']):{max(width, 33)}s} {r['thickness_cm']:5.1f} cm "
            f"{r['areal_density_g_cm2']:6.1f} g/cm2  {r['dose_Gy_per_primary']:14.3e}  "
            f"{r['reduction_factor']:6.1f}x  %{100 * r['relative_uncertainty']:.1f}"
        )


def write_verification(directory: Path, problem: Problem, recipe: dict) -> None:
    """Kazanan zırhı ve azaltım çarpanının paydası olan zırhsız durumu Geant4 için yazar."""
    from run_scenarios import macro_text

    winner = tuple((la["material"], la["slices"]) for la in recipe["layers"])
    scenarios = [
        problem.scenario(design) | {"id": name, "split": "verify", "seed": seed}
        for name, design, seed in (("winner", winner, 4_000_001), ("bare", BARE, 4_000_011))
    ]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "scenarios.json"
    path.write_text(json.dumps({"scenarios": scenarios}, indent=1), encoding="utf-8")
    (directory / "winner.mac").write_text(macro_text(scenarios[0], 1_000_000), encoding="utf-8")
    print(f"\nGeant4 doğrulaması (gece koşusu bittikten sonra), sonuç {directory / 'raw'} altında:")
    print(f"python data_pipeline/run_scenarios.py --scenarios '{path}' --out '{directory / 'raw'}'")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--particle", choices=("gamma", "neutron"), required=True)
    parser.add_argument("--energy", type=float, required=True, help="kaynak enerjisi [MeV]")
    parser.add_argument("--max-thickness", type=float, required=True, help="cm, en çok 15")
    parser.add_argument("--max-areal-density", type=float, required=True, help="g/cm2")
    parser.add_argument("--materials", nargs="+", type=material_name, default=list(gs.MATERIALS),
                        help="aday havuzu, ör. Pb W concrete PE BPE5 BPE20")  # fmt: skip
    parser.add_argument("--metric", choices=("mean", "max"), default="mean",
                        help="fantomdaki ortalama (toplam enerjiyle orantılı) ya da en yüksek doz")  # fmt: skip
    parser.add_argument("--penalty", type=float, default=1.0, help="belirsizlik cezası lambda")
    parser.add_argument("--checkpoint", nargs="+", type=Path,
                        default=[PROJECT / "runs/unet/best.pt"], help="birden çoğu: ensemble")  # fmt: skip
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--population", type=int, default=60)
    parser.add_argument("--samples", type=int, default=8, help="aramada dropout örneği")
    parser.add_argument("--final-samples", type=int, default=32, help="finalistlerde dropout örneği")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, help="varsayılan: checkpoint klasörü/optimize_...")
    args = parser.parse_args()
    if min(args.samples, args.final_samples) < 2:
        parser.error("standart sapma için en az 2 dropout örneği gerekli")
    if args.population < 5 or args.generations < 1 or args.penalty < 0:
        parser.error("--population >= 5, --generations >= 1 ve --penalty >= 0 olmalı")
    missing = [str(p) for p in args.checkpoint if not p.exists()]
    if missing:
        parser.error(f"model bulunamadı: {', '.join(missing)} (önce models/train.py)")
    return args


def main() -> None:
    args = parse_arguments()
    from train import pick_device

    surrogate = Surrogate(args.checkpoint, pick_device())
    try:
        problem = Problem(args.particle, args.energy, args.materials, args.max_thickness,
                          args.max_areal_density, common.CrossSections())  # fmt: skip
        recipes, info = search(
            Evaluator(surrogate, problem, args.metric), args.penalty, args.generations,
            args.population, args.samples, args.final_samples, args.seed,
        )  # fmt: skip
    except ValueError as error:
        raise SystemExit(f"Hata: {error}") from None

    print(f"{args.particle} {args.energy:g} MeV, en çok {problem.max_slices * DZ_CM:g} cm ve "
          f"{args.max_areal_density:g} g/cm2, lambda = {args.penalty:g}")  # fmt: skip
    print(f"{info['designs_evaluated']} farklı tasarım, {info['seconds']:.1f} s")
    print_table(recipes)
    print("\nSıralama doz + lambda * sigma değerine göredir. Azaltım, modelin zırhsız fantom tahminine göredir. Eğitimde zırhsız örnek yoktur;"
          " kesin çarpan aşağıdaki Geant4 koşularından hesaplanmalıdır.")  # fmt: skip
    if args.max_thickness > common.MAX_SHIELD_SLICES * DZ_CM:
        print(f"NOT: kalınlık, eğitim sınırı olan {common.MAX_SHIELD_SLICES * DZ_CM:g} cm'ye çekildi.")
    if args.particle == "gamma" and recipes[0]["optical_depth"] > 0.9 * gs.MAX_GAMMA_OPTICAL_DEPTH:
        print(f"NOT: kazanan, eğitim verisinin optik kalınlık sınırına ({gs.MAX_GAMMA_OPTICAL_DEPTH:g})"
              " dayandı. Kısıtlarınız daha kalınına izin verse de model orada denenmedi.")  # fmt: skip
    if surrogate.n_training < MIN_TRAINING_SET:
        print(f"UYARI: model yalnızca {surrogate.n_training} örnekle eğitilmiş. Bu reçetelerin "
              "fiziksel anlamı yoktur.")  # fmt: skip

    output = args.output or args.checkpoint[0].parent / (
        f"optimize_{args.particle}_{args.energy:g}MeV"
    )
    write_verification(output, problem, recipes[0])
    settings = {k: v for k, v in vars(args).items() if k not in ("checkpoint", "output")}
    settings["checkpoint"] = [str(p) for p in args.checkpoint]
    document = {"settings": settings, "search": info, "recipes": recipes}
    (output / "recipes.json").write_text(
        json.dumps(document, indent=1, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
