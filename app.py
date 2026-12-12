"""Etkileşimli zırh demosu: streamlit run app.py

Kenar çubuğundaki her değişiklikte vekil model yeniden çalışır. Tahminler Geant4 değildir;
eğitim verisinin dışına çıkan ya da yetersiz eğitilmiş modelle üretilen sonuçlarda uyarı çıkar.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import streamlit as st

PROJECT = Path(__file__).resolve().parent
sys.path[:0] = [str(PROJECT / d) for d in ("data_pipeline", "models", "evaluation", "optimization")]

import common  # noqa: E402
import figures  # noqa: E402  (grafik biçimini ve Agg arka ucunu ayarlar)
import generate_scenarios as gs  # noqa: E402
import metrics  # noqa: E402
import optimize  # noqa: E402
import preprocess  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from predict import Prediction, Surrogate  # noqa: E402
from train import pick_device  # noqa: E402

DZ_CM = common.DZ_MM / 10.0
DX_CM = common.DXY_MM / 10.0
SHIELD_END = preprocess.SHIELD_END
# src/RunAction.cc ile aynı logaritmik binler
SPECTRUM_EDGES_MEV = {
    "gamma": np.geomspace(1.0e-2, 20.0, 129),
    "neutron": np.geomspace(1.0e-10, 20.0, 133),
}
PARTICLES = {"gamma": "Gama", "neutron": "Nötron"}
DEFAULT_LAYERS = [("G4_Pb", 3.0), ("PE_B4C_5", 3.0), ("G4_W", 1.0), ("G4_CONCRETE", 2.0)]


@st.cache_resource(show_spinner="Model yükleniyor...")
def load_surrogate(path: str, modified: float) -> Surrogate:
    """modified önbellek anahtarıdır: model yeniden eğitilince dosya tekrar okunur."""
    surrogate = Surrogate([Path(path)], pick_device())
    x = np.zeros((1, len(preprocess.CHANNELS), common.DEPTH, common.NXY, common.NXY), np.float32)
    for samples in (0, 2):  # ilk çağrı GPU çekirdeklerini derler; süre ölçümüne girmesin
        surrogate.predict(x, np.zeros((1, 2), np.float32), samples)
    return surrogate


@st.cache_resource
def load_cross_sections() -> common.CrossSections:
    return common.CrossSections()


@st.cache_data(ttl=600)
def geant4_timings() -> list[tuple[str, float, float, float]]:
    """Tamamlanmış koşuların (parçacık, log10 E, optik kalınlık, çekirdek-saniye) listesi."""
    if not common.SCENARIOS.exists():
        return []
    timings = []
    for s in common.load_scenarios():
        try:
            record = json.loads((common.RAW / s["id"] / "status.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        if record["status"] == "done":
            timings.append((s["particle"], np.log10(s["energy_MeV"]), s["optical_depth"],
                            record["core_seconds"]))  # fmt: skip
    return timings


def estimated_core_seconds(scenario: dict) -> float | None:
    """Enerji ve optik kalınlıkça en yakın beş Geant4 koşusunun ortanca süresi."""
    rows = [t[1:] for t in geant4_timings() if t[0] == scenario["particle"]]
    if len(rows) < 5:
        return None
    table = np.array(rows)
    span = np.maximum(np.ptp(table[:, :2], axis=0), 1.0e-9)
    here = np.array([np.log10(scenario["energy_MeV"]), scenario["optical_depth"]])
    distance = np.linalg.norm((table[:, :2] - here) / span, axis=1)
    return float(np.median(table[np.argsort(distance)[:5], 2]))


def mark_layers(axis, scenario: dict, bounds: list[tuple[int, int]], color: str) -> None:
    """Malzeme sınırlarını çizer, katman adlarını eksenin üstüne yazar."""
    start = bounds[0][0]
    names = [optimize.LABELS[layer["material"]] for layer in scenario["layers"]]
    for (a, b), name in zip([*bounds, (SHIELD_END, common.DEPTH)], [*names, "Su fantomu"]):
        if b < common.DEPTH:
            axis.axvline((b - start) * DZ_CM, color=color, linewidth=0.8)
        axis.text(((a + b) / 2 - start) * DZ_CM, 1.02, name, transform=axis.get_xaxis_transform(),
                  ha="center", va="bottom", color=figures.MUTED, fontsize=8,
                  rotation=90 if (b - a) * DZ_CM < 3 else 0)  # fmt: skip


def dose_map(scenario: dict, bounds, prediction: Prediction):
    start, middle = bounds[0][0], common.NXY // 2
    image = 10.0 ** prediction.log_dose[0, start:, middle].T.astype(float)
    half = common.NXY * DX_CM / 2
    figure, axis = plt.subplots(figsize=(8, 2.9), layout="constrained")
    drawn = axis.imshow(
        image, extent=(0, image.shape[1] * DZ_CM, -half, half), origin="lower", aspect="auto",
        interpolation="nearest", cmap=figures.BLUES, norm=LogNorm(image.min(), image.max()),
    )  # fmt: skip
    mark_layers(axis, scenario, bounds, figures.INK)
    axis.set(xlabel="Zırh ön yüzünden derinlik [cm]", ylabel="x [cm]")
    figure.colorbar(drawn, ax=axis, label="Doz [Gy / birincil]")
    return figure


def depth_dose(scenario: dict, bounds, prediction: Prediction):
    start = bounds[0][0]
    z = (np.arange(start, common.DEPTH) - start + 0.5) * DZ_CM
    # Merkezdeki dört voksel D4 simetrisiyle özdeştir; ortalamaları sigmayı küçültmez.
    log_dose = metrics.central_axis(prediction.log_dose[0])[start:].astype(float)
    spread = 2.0 * metrics.central_axis(prediction.log_dose_std[0])[start:].astype(float)
    figure, axis = plt.subplots(figsize=(8, 3.4), layout="constrained")
    axis.grid(axis="y", color=figures.GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.fill_between(z, 10.0 ** (log_dose - spread), 10.0 ** (log_dose + spread),
                      color=figures.MODEL, alpha=0.2, linewidth=0, label="MC Dropout ±2σ")  # fmt: skip
    axis.plot(z, 10.0**log_dose, color=figures.MODEL, linewidth=1.8, label="U-Net")
    axis.set_yscale("log")
    mark_layers(axis, scenario, bounds, "#c2c2c2")
    axis.set(xlabel="Zırh ön yüzünden derinlik [cm]", ylabel="Doz [Gy / birincil]")
    axis.legend(loc="best")
    return figure


def exit_spectra(prediction: Prediction):
    figure, axes = plt.subplots(1, 2, figsize=(8, 2.8), layout="constrained")
    for axis, (particle, edges) in zip(axes, SPECTRUM_EDGES_MEV.items()):
        counts = prediction.spectrum[particle][0]
        axis.stairs(counts / np.diff(np.log(edges)), edges, color=figures.MODEL, linewidth=1.5)
        axis.set(xscale="log", xlabel="Enerji [MeV]", ylim=(0, None),
                 title=f"{'Foton' if particle == 'gamma' else 'Nötron'}: "
                       f"{counts.sum():.3g} / birincil")  # fmt: skip
        axis.grid(axis="y", color=figures.GRID, linewidth=0.6)
    axes[0].set_ylabel("E·dN/dE  [1 / birincil]")
    return figure


def show(figure) -> None:
    st.pyplot(figure)
    plt.close(figure)


def sidebar(checkpoints: list[Path]) -> tuple[Path, str, float, optimize.Design, int]:
    with st.sidebar:
        st.header("Kaynak")
        particle = st.radio("Parçacık", list(PARTICLES), format_func=PARTICLES.get, horizontal=True)
        low, high = gs.ENERGY_MEV[particle]
        energy = st.slider("Enerji [MeV]", low, high, min(2.0, high), 0.01, key=f"E_{particle}")
        st.header("Zırh, kaynaktan fantoma")
        n_layers = st.slider("Katman sayısı", 1, gs.MAX_LAYERS, 2)
        design = []
        for i, (material, thickness) in enumerate(DEFAULT_LAYERS[:n_layers]):
            options = list(gs.MATERIALS)
            name = st.selectbox(f"{i + 1}. katman", options, options.index(material),
                                format_func=optimize.LABELS.get, key=f"material_{i}")  # fmt: skip
            cm = st.slider(f"{i + 1}. kalınlık [cm]", DZ_CM, common.MAX_SHIELD_SLICES * DZ_CM,
                           thickness, DZ_CM, key=f"thickness_{i}")  # fmt: skip
            design.append((name, round(cm / DZ_CM)))
        st.header("Model")
        path = st.selectbox("Checkpoint", checkpoints, format_func=lambda p: p.parent.name)
        samples = st.slider("MC Dropout örneği", 5, 50, 20)
    return path, particle, energy, tuple(design), samples


def main() -> None:
    st.set_page_config(page_title="Radyasyon zırhı vekil modeli", layout="wide")
    st.title("Radyasyon zırhı vekil modeli")
    checkpoints = sorted(
        (PROJECT / "runs").glob("*/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    if not checkpoints or not common.XSEC_TABLE.exists():
        st.error("Eğitilmiş model (runs/*/best.pt) ve data/xsec_table.h5 gerekli; bkz. README.")
        st.stop()

    path, particle, energy, design, samples = sidebar(checkpoints)
    surrogate = load_surrogate(str(path), path.stat().st_mtime)
    xsec = load_cross_sections()
    scenario = optimize.make_scenario(design, particle, energy, xsec)
    if common.scenario_slices(scenario) > common.MAX_SHIELD_SLICES:
        st.error(f"Toplam kalınlık en çok {common.MAX_SHIELD_SLICES * DZ_CM:g} cm olabilir.")
        st.stop()
    if surrogate.n_training < optimize.MIN_TRAINING_SET:
        st.error(f"Bu model yalnızca {surrogate.n_training} örnekle eğitildi. Sayılar ve şekiller "
                 "arayüzü denemek içindir, fiziksel anlamları yoktur.")  # fmt: skip
    for problem in optimize.domain_violations(scenario):
        st.warning(f"Eğitim bölgesinin dışında: {problem}. Tahmine güvenilmez.")

    cond = np.array([[particle == "neutron", np.log10(energy)]], np.float32)
    start = time.perf_counter()
    x = preprocess.build_input(scenario, xsec)[None]
    prepared = time.perf_counter()
    surrogate.predict(x, cond)  # sonuç CPU'ya kopyalandığından süre GPU işini de kapsar
    finished = time.perf_counter()
    prediction = surrogate.predict(x, cond, samples)
    dropout_seconds = time.perf_counter() - finished
    geant4_seconds = estimated_core_seconds(scenario)

    cards = st.columns(3)
    cards[0].metric("Çıkarım süresi", f"{1000 * (finished - prepared):.1f} ms")
    cards[1].metric(
        "Tahmini hızlanma",
        f"{geant4_seconds / (finished - start):,.0f}x" if geant4_seconds else "veri yok",
    )
    cards[2].metric("Zırh ağırlığı", f"{optimize.areal_density(scenario):.1f} g/cm²")
    note = f"Girdi hazırlama {1000 * (prepared - start):.1f} ms, {samples} MC Dropout geçişi {1000 * dropout_seconds:.0f} ms."
    if geant4_seconds:
        note += (f" Hızlanma: benzer beş Geant4 koşusunun ortanca süresi ({geant4_seconds:,.0f} "
                 "çekirdek-saniye, %4-5 gürültü hedefi) / girdi hazırlama + tek çıkarım.")  # fmt: skip
    st.caption(note)

    bounds = metrics.layer_bounds([n for _, n in design], SHIELD_END)
    st.subheader("Orta düzlemde doz")
    show(dose_map(scenario, bounds, prediction))
    left, right = st.columns(2)
    with left:
        st.subheader("Merkez eksende derinlik-doz")
        show(depth_dose(scenario, bounds, prediction))
    with right:
        st.subheader("Çıkış düzlemi spektrumu")
        show(exit_spectra(prediction))
        st.caption("Spektrum fantomdan geri saçılan parçacıkları da içerir.")


main()
