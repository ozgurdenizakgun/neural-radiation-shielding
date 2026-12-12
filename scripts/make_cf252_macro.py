#!/usr/bin/env python3
"""Cf-252 kendiliğinden fisyon nötron spektrumunu (Watt) GPS makrosu olarak yazar.

p(E) = C exp(-E/a) sinh(sqrt(b E)),  a = 1.025 MeV, b = 2.926 1/MeV
Ortalama enerji: 3a/2 + a^2 b/4 = 2.306 MeV

GPS'te yerleşik Watt dağılımı yoktur; spektrum nokta nokta (Arb) verilir.
"""
import argparse
import math
from pathlib import Path

A_MEV = 1.025
B_PER_MEV = 2.926
E_MIN_MEV = 1.0e-3
E_MAX_MEV = 15.0
N_POINTS = 250

HEADER = """\
# scripts/make_cf252_macro.py tarafından üretildi; elle düzenlemeyin.
# Cf-252 fisyon nötronları (Watt, a = {a} MeV, b = {b} 1/MeV), 4 cm yarıçaplı paralel demet.
# Yalnızca nötron bileşeni: Cf-252'nin anlık fisyon gamaları dahil DEĞİLDİR.
/gps/particle neutron
/gps/pos/type Beam
/gps/pos/shape Circle
/gps/pos/centre 0. 0. -10. cm
/gps/pos/radius 4. cm
/gps/direction 0 0 1
/gps/ene/type Arb
/gps/ene/diffspec true
/gps/hist/type arb
"""


def watt(energy_mev: float) -> float:
    return math.exp(-energy_mev / A_MEV) * math.sinh(math.sqrt(B_PER_MEV * energy_mev))


def main() -> None:
    default = Path(__file__).resolve().parent.parent / "macros/sources/cf252_beam.mac"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", type=Path, default=default)
    output = parser.parse_args().output

    ratio = (E_MAX_MEV / E_MIN_MEV) ** (1.0 / (N_POINTS - 1))
    energies = [E_MIN_MEV * ratio**i for i in range(N_POINTS)]
    lines = [f"/gps/hist/point {e:.6e} {watt(e):.6e}" for e in energies]
    output.write_text(
        HEADER.format(a=A_MEV, b=B_PER_MEV) + "\n".join(lines) + "\n/gps/hist/inter Lin\n",
        encoding="utf-8",
    )
    print(f"{output}: {N_POINTS} points")


if __name__ == "__main__":
    main()
