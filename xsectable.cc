// Veri hattı için kütle tesir kesiti tablosu: xsectable <çıktı.h5> <malzeme> [malzeme ...]
// Tablo, simülasyonla aynı malzeme ve fizik listesinden üretilir.
#include "ActionInitialization.hh"
#include "CLHEP/Units/SystemOfUnits.h"
#include "DetectorConstruction.hh"
#include "G4DynamicParticle.hh"
#include "G4EmCalculator.hh"
#include "G4Exception.hh"
#include "G4Gamma.hh"
#include "G4HadronicProcess.hh"
#include "G4Material.hh"
#include "G4Neutron.hh"
#include "G4ProcessManager.hh"
#include "G4ProcessVector.hh"
#include "G4RunManager.hh"
#include "G4RunManagerFactory.hh"
#include "Hdf5Writer.hh"
#include "MaterialFactory.hh"
#include "PhysicsList.hh"
#include "SimulationConfig.hh"

#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace
{
constexpr std::size_t kPoints = 2000;
constexpr G4double kMassUnit = CLHEP::cm2 / CLHEP::g;

std::vector<G4double> LogGrid(G4double low, G4double high)
{
  std::vector<G4double> grid(kPoints);
  for (std::size_t i = 0; i < kPoints; ++i) {
    grid[i] = low * std::pow(high / low, static_cast<G4double>(i) / (kPoints - 1));
  }
  return grid;
}

/// Nötron makroskopik tesir kesiti; absorptionOnly ise elastik saçılma hariç.
/// Geant4'te B-10(n,alpha) tepkimesi "inelastic" süreci altındadır.
G4double NeutronCrossSection(const G4Material* material, G4double energy, G4bool absorptionOnly)
{
  const G4DynamicParticle neutron(G4Neutron::Definition(), G4ThreeVector(0., 0., 1.), energy);
  const auto& processes = *G4Neutron::Definition()->GetProcessManager()->GetProcessList();
  G4double total = 0.;
  for (std::size_t i = 0; i < processes.size(); ++i) {
    auto* process = dynamic_cast<G4HadronicProcess*>(processes[i]);
    if (process == nullptr) continue;
    if (absorptionOnly && process->GetProcessSubType() == fHadronElastic) continue;
    total += process->GetCrossSectionDataStore()->ComputeCrossSection(&neutron, material);
  }
  return total;
}
}  // namespace

int main(int argc, char** argv)
{
  if (argc < 3) {
    std::cerr << "Usage: xsectable OUTPUT.h5 MATERIAL [MATERIAL ...]\n";
    return 2;
  }
  const std::vector<std::string> names(argv + 2, argv + argc);

  SimulationConfig config;
  std::unique_ptr<G4RunManager> runManager(
    G4RunManagerFactory::CreateRunManager(G4RunManagerType::SerialOnly));
  auto* detector = new DetectorConstruction(config);
  for (const auto& name : names) detector->AddLayer(name, 5. * CLHEP::mm, -1.);
  runManager->SetUserInitialization(detector);
  runManager->SetUserInitialization(new PhysicsList(config.hadronicModel));
  runManager->SetUserInitialization(new ActionInitialization(config));
  runManager->Initialize();
  runManager->BeamOn(0);  // yalnızca fizik tablolarını kurar

  const auto gammaGrid = LogGrid(0.1 * CLHEP::MeV, 10. * CLHEP::MeV);
  const auto neutronGrid = LogGrid(0.1 * CLHEP::MeV, 19.9 * CLHEP::MeV);
  constexpr G4double kThermalEnergy = 0.0253 * CLHEP::eV;

  std::vector<G4float> gammaTable;
  std::vector<G4float> neutronTable;
  std::vector<G4float> thermalAbsorption;
  std::vector<G4float> density;
  std::vector<G4float> effectiveZ;
  std::vector<G4float> electronsPerGram;
  G4EmCalculator calculator;

  for (const auto& name : names) {
    const auto* material = MaterialFactory::Get(name);
    const G4double rho = material->GetDensity();
    for (const G4double energy : gammaGrid) {
      G4double mu = 0.;
      for (const char* process : {"phot", "compt", "conv", "Rayl"}) {
        mu += calculator.ComputeCrossSectionPerVolume(energy, G4Gamma::Definition(), process,
                                                      material);
      }
      gammaTable.push_back(static_cast<G4float>(mu / rho / kMassUnit));
    }
    for (const G4double energy : neutronGrid) {
      neutronTable.push_back(
        static_cast<G4float>(NeutronCrossSection(material, energy, false) / rho / kMassUnit));
    }
    thermalAbsorption.push_back(static_cast<G4float>(
      NeutronCrossSection(material, kThermalEnergy, true) / rho / kMassUnit));
    density.push_back(static_cast<G4float>(rho / (CLHEP::g / CLHEP::cm3)));
    effectiveZ.push_back(static_cast<G4float>(MaterialFactory::EffectiveZ(material)));
    electronsPerGram.push_back(
      static_cast<G4float>(material->GetElectronDensity() / rho * CLHEP::g));
  }

  const auto inMeV = [](const std::vector<G4double>& grid) {
    std::vector<G4float> out;
    for (const G4double energy : grid) out.push_back(static_cast<G4float>(energy / CLHEP::MeV));
    return out;
  };
  const std::size_t count = names.size();
  Hdf5Writer file(argv[1]);
  file.WriteStrings("material", names);
  file.WriteDataset("density_g_cm3", density, {count});
  file.WriteDataset("effective_z", effectiveZ, {count});
  file.WriteDataset("electrons_per_g", electronsPerGram, {count});
  file.WriteDataset("gamma/energy_MeV", inMeV(gammaGrid), {kPoints});
  file.WriteDataset("gamma/total_cm2_g", gammaTable, {count, kPoints});
  file.WriteDataset("neutron/energy_MeV", inMeV(neutronGrid), {kPoints});
  file.WriteDataset("neutron/total_cm2_g", neutronTable, {count, kPoints});
  file.WriteDataset("neutron/thermal_absorption_cm2_g", thermalAbsorption, {count});
  std::cout << argv[1] << ": " << count << " materials\n";
  return 0;
}
