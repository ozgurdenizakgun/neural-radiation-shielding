"""Doğrulama şekilleri. Renkler varlığa bağlıdır: siyah Geant4, mavi U-Net, turuncu basit model."""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from metrics import central_axis  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
MODEL, BASELINE = "#257de0", "#f47230"
BLUES = LinearSegmentedColormap.from_list("dose", ["#cce3fd", "#519ced", "#1757ac", "#0e2c5a"])
DIVERGING = LinearSegmentedColormap.from_list("difference", ["#1757ac", "#efefef", "#b3261e"])
NAMES = {"G4_Pb": "Pb", "G4_W": "W", "G4_CONCRETE": "Beton", "G4_POLYETHYLENE": "PE",
         "PE_B4C_5": "PE+%5 B4C", "PE_B4C_20": "PE+%20 B4C"}  # fmt: skip

plt.rcParams.update({
    "font.size": 9, "text.color": INK, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 10, "axes.titlelocation": "left",
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})  # fmt: skip


def _save(figure, path: Path) -> None:
    figure.savefig(path)
    plt.close(figure)


def depth_dose(path: Path, title: str, reference, rel_error, model, baseline, bounds, materials,
               shield_end: int, dz_cm: float) -> None:  # fmt: skip
    """Merkez eksende doz (log) ve altında Geant4'e oranı; z = 0 zırhın ön yüzüdür."""
    start = bounds[0][0]
    z = (np.arange(start, len(reference)) - start + 0.5) * dz_cm
    mc, net, simple = (central_axis(d)[start:] for d in (reference, model, baseline))
    # Merkezdeki dört voksel D4 katlamasıyla aynı değerdir; hata bu yüzden ortalamayla azalmaz.
    error = central_axis(rel_error)[start:]
    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(7, 4.8), sharex=True, height_ratios=[3, 1.2], layout="constrained"
    )
    for axis in (top, bottom):
        axis.grid(axis="y", color=GRID, linewidth=0.6)
        axis.set_axisbelow(True)
        for _, edge in bounds:
            axis.axvline((edge - start) * dz_cm, color="#c2c2c2", linewidth=0.8)
    regions = [*zip(bounds, (NAMES.get(m, m) for m in materials)),
               ((shield_end, len(reference)), "Su fantomu")]  # fmt: skip
    for (a, b), name in regions:
        top.text(((a + b) / 2 - start) * dz_cm, 1.02, name, transform=top.get_xaxis_transform(),
                 ha="center", va="bottom", color=MUTED, fontsize=8,
                 rotation=90 if (b - a) * dz_cm < 3 else 0)  # fmt: skip
    top.errorbar(z, mc, yerr=mc * error, fmt="o", ms=3, color=INK, elinewidth=0.8, label="Geant4")
    top.plot(z, net, color=MODEL, linewidth=1.8, label="U-Net")
    top.plot(z, simple, color=BASELINE, linewidth=1.2, linestyle="--", label="Basit model")
    top.set(yscale="log", ylabel="Doz [Gy / birincil]")
    top.legend(loc="best")
    valid = mc > 0
    bottom.fill_between(z[valid], 1 - error[valid], 1 + error[valid], color="#d9d9d9", linewidth=0)
    bottom.plot(z[valid], net[valid] / mc[valid], color=MODEL, linewidth=1.8)
    bottom.plot(z[valid], simple[valid] / mc[valid], color=BASELINE, linewidth=1.2, linestyle="--")
    bottom.axhline(1.0, color=MUTED, linewidth=0.8)
    bottom.set(ylim=(0.7, 1.3), ylabel="Oran / Geant4", xlabel="Zırh ön yüzünden derinlik [cm]")
    figure.suptitle(title + "  (gri bant: Geant4 ±1σ)", x=0.01, ha="left", fontsize=10)
    _save(figure, path)


def lateral_profiles(path: Path, title: str, reference, rel_error, model, shield_end: int,
                     dz_cm: float, dx_cm: float) -> None:  # fmt: skip
    """Fantomda üç derinlikte yanal profil, her biri kendi ekseninde."""
    n = reference.shape[-1]
    x = (np.arange(n) - (n - 1) / 2) * dx_cm
    figure, axes = plt.subplots(1, 3, figsize=(8, 2.8), layout="constrained")
    for axis, depth_cm in zip(axes, (1.0, 5.0, 10.0)):
        k = shield_end + int(depth_cm / dz_cm)
        mc = reference[k, n // 2]
        axis.errorbar(x, mc, yerr=mc * rel_error[k, n // 2], fmt="o", ms=3, color=INK,
                      elinewidth=0.8, label="Geant4")  # fmt: skip
        axis.plot(x, model[k, n // 2], color=MODEL, linewidth=1.8, label="U-Net")
        axis.grid(axis="y", color=GRID, linewidth=0.6)
        axis.set_ylim(bottom=0)
        axis.set(title=f"Suda {depth_cm:g}-{depth_cm + dz_cm:g} cm", xlabel="x [cm]")
    axes[0].set_ylabel("Doz [Gy / birincil]")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper right", ncols=2)
    figure.suptitle(title, x=0.01, ha="left", fontsize=10)
    _save(figure, path)


def dose_maps(path: Path, title: str, reference, model, uncertainty, bounds, shield_end: int,
              dz_cm: float, dx_cm: float) -> None:  # fmt: skip
    """Merkez kesit: Geant4, model, yüzde fark ve model belirsizliği."""
    start, middle = bounds[0][0], reference.shape[1] // 2
    mc, net = reference[start:, middle].T, model[start:, middle].T
    valid = mc > 0
    difference = np.full(mc.shape, np.nan)
    difference[valid] = 100.0 * (net[valid] / mc[valid] - 1.0)
    spread = 100.0 * np.log(10.0) * uncertainty[start:, middle].T
    half = reference.shape[2] * dx_cm / 2
    extent = (0, mc.shape[1] * dz_cm, -half, half)
    norm = LogNorm(mc[valid].min(), mc.max())
    panels = [
        ("Geant4", np.where(valid, mc, np.nan), {"cmap": BLUES, "norm": norm}, "Gy / birincil"),
        ("U-Net", net, {"cmap": BLUES, "norm": norm}, "Gy / birincil"),
        ("Fark (U-Net / Geant4 - 1), renk ±%30'da doyar", difference, {"cmap": DIVERGING, "vmin": -30, "vmax": 30}, "%"),
        ("U-Net belirsizliği (1σ)", spread, {"cmap": BLUES, "vmin": 0}, "%"),
    ]
    figure, axes = plt.subplots(4, 1, figsize=(7, 7.5), sharex=True, layout="constrained")
    for axis, (name, image, style, unit) in zip(axes, panels):
        drawn = axis.imshow(image, extent=extent, origin="lower", aspect="auto",
                            interpolation="nearest", **style)  # fmt: skip
        for _, edge in bounds:
            axis.axvline((edge - start) * dz_cm, color=INK, linewidth=0.6)
        axis.set(title=name, ylabel="x [cm]")
        extend = "both" if style["cmap"] is DIVERGING else "neither"
        figure.colorbar(drawn, ax=axis, label=unit, extend=extend)
    axes[-1].set_xlabel("Zırh ön yüzünden derinlik [cm]  (çizgiler: malzeme sınırları)")
    figure.suptitle(title, x=0.01, ha="left", fontsize=10)
    _save(figure, path)


def spectra(path: Path, title: str, reference: dict, model: dict, edges: dict) -> None:
    """Çıkış düzlemi spektrumu, birim logaritmik enerji (letarji) başına."""
    shown = [p for p in ("gamma", "neutron") if reference[p].sum() > 0]
    if not shown:
        return
    figure, axes = plt.subplots(1, len(shown), figsize=(4 * len(shown), 2.8), squeeze=False,
                                layout="constrained")  # fmt: skip
    for axis, particle in zip(axes[0], shown):
        width = np.diff(np.log(edges[particle]))
        axis.stairs(reference[particle] / width, edges[particle], color=INK, label="Geant4")
        axis.stairs(model[particle] / width, edges[particle], color=MODEL, linewidth=1.5,
                    label="U-Net")  # fmt: skip
        axis.set(xscale="log", xlabel="Enerji [MeV]",
                 title={"gamma": "Foton", "neutron": "Nötron"}[particle])  # fmt: skip
        axis.grid(axis="y", color=GRID, linewidth=0.6)
    axes[0][0].set_ylabel("E·dN/dE  [1 / birincil]")
    axes[0][0].legend()
    figure.suptitle(title, x=0.01, ha="left", fontsize=10)
    _save(figure, path)
