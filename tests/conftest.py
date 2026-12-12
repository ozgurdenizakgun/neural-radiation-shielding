import h5py
import numpy as np
import pytest

import common
import generate_scenarios as gs


@pytest.fixture(scope="session")
def xsec(tmp_path_factory):
    """Geant4 gerektirmeyen, biçimi xsectable ile aynı yapay tablo."""
    path = tmp_path_factory.mktemp("xsec") / "table.h5"
    names = gs.TABLE_MATERIALS
    n = len(names)
    energy = np.geomspace(0.1, 19.9, 50)
    density = {"G4_Pb": 11.35, "G4_W": 19.3, "G4_CONCRETE": 2.3, "G4_AIR": 0.0012}
    with h5py.File(path, "w") as f:
        f["material"] = names
        f["density_g_cm3"] = [density.get(m, 1.0) for m in names]
        f["effective_z"] = np.linspace(5.0, 82.0, n)
        f["electrons_per_g"] = np.full(n, 3.0e23)
        for particle in ("gamma", "neutron"):
            f[f"{particle}/energy_MeV"] = energy
            f[f"{particle}/total_cm2_g"] = np.outer(np.linspace(0.8, 1.2, n), 0.08 / energy**0.5)
        f["neutron/thermal_absorption_cm2_g"] = np.geomspace(1e-3, 5.0, n)
    return common.CrossSections(path)
