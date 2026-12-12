#include "RunAction.hh"

#include "CLHEP/Units/SystemOfUnits.h"
#include "DetectorConstruction.hh"
#include "AnalysisIds.hh"
#include "G4AnalysisManager.hh"
#include "G4Exception.hh"
#include "G4Material.hh"
#include "G4RunManager.hh"
#include "G4Version.hh"
#include "Hdf5Writer.hh"
#include "MaterialFactory.hh"
#include "Run.hh"

#include <algorithm>
#include <string>
#include <vector>

namespace
{
const DetectorConstruction& Detector()
{
  return *static_cast<const DetectorConstruction*>(
    G4RunManager::GetRunManager()->GetUserDetectorConstruction());
}

struct QuantityOutput
{
  Run::Quantity quantity;
  G4double unit;
  const char* unitName;
};

const QuantityOutput kOutputs[] = {
  {Run::kEdep, CLHEP::MeV, "MeV/primary"},
  {Run::kDose, CLHEP::gray, "Gy/primary"},
  {Run::kFluxGamma, 1. / CLHEP::cm2, "1/cm2/primary"},
  {Run::kFluxNeutron, 1. / CLHEP::cm2, "1/cm2/primary"},
};
}  // namespace

RunAction::RunAction(const SimulationConfig& config) : fConfig(config)
{
  BookAnalysis();
}

void RunAction::BookAnalysis() const
{
  auto* analysis = G4AnalysisManager::Instance();
  analysis->SetVerboseLevel(0);
  analysis->SetDefaultFileType("root");
  if (fConfig.savePhaseSpace) analysis->SetNtupleMerging(true);

  // Enerji eksenleri logaritmiktir. Nötron ekseni termal bölgeyi (0.025 eV) kapsar.
  constexpr G4int kGammaBins = 128;
  constexpr G4double kGammaMin = 10. * CLHEP::keV;
  constexpr G4int kNeutronBins = 132;
  constexpr G4double kNeutronMin = 1.e-4 * CLHEP::eV;
  constexpr G4double kEnergyMax = 20. * CLHEP::MeV;
  constexpr G4int kCosBins = 20;

  // Kimlikler AnalysisIds.hh ile aynı sırada.
  analysis->CreateH1("gamma_energy", "Exit plane photons;E [MeV];1/primary", kGammaBins,
                     kGammaMin, kEnergyMax, "MeV", "none", "log");
  analysis->CreateH1("neutron_energy", "Exit plane neutrons;E [MeV];1/primary", kNeutronBins,
                     kNeutronMin, kEnergyMax, "MeV", "none", "log");
  analysis->CreateH2("gamma_energy_cos", "Exit plane photons;E [MeV];cos(theta)", kGammaBins,
                     kGammaMin, kEnergyMax, kCosBins, 0., 1., "MeV", "none", "none", "none",
                     "log", "linear");
  analysis->CreateH2("neutron_energy_cos", "Exit plane neutrons;E [MeV];cos(theta)",
                     kNeutronBins, kNeutronMin, kEnergyMax, kCosBins, 0., 1., "MeV", "none",
                     "none", "none", "log", "linear");

  if (fConfig.savePhaseSpace) {
    analysis->CreateNtuple("phase_space", "Particles entering the exit plane along +z");
    analysis->CreateNtupleIColumn("event");
    analysis->CreateNtupleIColumn("pdg");
    analysis->CreateNtupleDColumn("energy_MeV");
    analysis->CreateNtupleDColumn("x_mm");
    analysis->CreateNtupleDColumn("y_mm");
    analysis->CreateNtupleDColumn("u");
    analysis->CreateNtupleDColumn("v");
    analysis->CreateNtupleDColumn("w");
    analysis->CreateNtupleDColumn("weight");
    analysis->FinishNtuple();
  }
}

G4Run* RunAction::GenerateRun()
{
  const auto& detector = Detector();
  return new Run({static_cast<std::size_t>(detector.GetNx()),
                  static_cast<std::size_t>(detector.GetNy()), detector.GetShield().slices.size(),
                  detector.GetPhantom().slices.size(), detector.HasD4Symmetry()});
}

G4String RunAction::StemForRun(G4int runId) const
{
  // İlk koşu adı olduğu gibi kullanır; aynı süreçteki sonrakiler üzerine yazmaz.
  return runId == 0 ? fConfig.outputStem
                    : G4String(fConfig.outputStem + "_run" + std::to_string(runId));
}

void RunAction::BeginOfRunAction(const G4Run* run)
{
  auto* analysis = G4AnalysisManager::Instance();
  analysis->Reset();
  analysis->OpenFile(StemForRun(run->GetRunID()) + ".root");
  if (IsMaster()) fTimer.Start();
}

void RunAction::EndOfRunAction(const G4Run* run)
{
  auto* analysis = G4AnalysisManager::Instance();

  // İşçi histogramları bu noktada ana iş parçacığında birleşmiş durumdadır.
  if (IsMaster() && run->GetNumberOfEvent() > 0) {
    const G4double perPrimary = 1. / run->GetNumberOfEvent();
    analysis->ScaleH1(AnalysisIds::kGammaEnergy, perPrimary);
    analysis->ScaleH1(AnalysisIds::kNeutronEnergy, perPrimary);
    analysis->ScaleH2(AnalysisIds::kGammaEnergyAngle, perPrimary);
    analysis->ScaleH2(AnalysisIds::kNeutronEnergyAngle, perPrimary);
  }
  analysis->Write();
  analysis->CloseFile(false);

  if (!IsMaster() || run->GetNumberOfEvent() == 0) return;

  fTimer.Stop();
  const auto& localRun = *static_cast<const Run*>(run);
  const auto& detector = Detector();
  if (detector.HasD4Symmetry() && !localRun.SourceIsD4Symmetric()) {
    G4Exception("RunAction::EndOfRunAction", "Scoring002", FatalException,
                "/grid/symmetry d4 is on, but the sampled source is not D4-symmetric about the "
                "z axis. Centre the source or use /grid/symmetry none.");
  }
  WriteVoxelFile(localRun, detector);
  PrintSummary(localRun);
}

void RunAction::WriteVoxelFile(const Run& run, const DetectorConstruction& detector) const
{
  const auto& shield = detector.GetShield();
  const auto& phantom = detector.GetPhantom();
  const std::size_t depth = shield.slices.size() + phantom.slices.size();
  const std::vector<std::size_t> shape = {depth, static_cast<std::size_t>(detector.GetNy()),
                                          static_cast<std::size_t>(detector.GetNx())};
  const std::size_t voxels = shape[0] * shape[1] * shape[2];

  Hdf5Writer file(StemForRun(run.GetRunID()) + ".h5");

  // --- Voksel tensörleri: birincil başına ortalama ve standart hata ---
  std::vector<G4float> mean(voxels);
  std::vector<G4float> error(voxels);
  for (const auto& output : kOutputs) {
    for (std::size_t i = 0; i < voxels; ++i) {
      mean[i] = static_cast<G4float>(run.Mean(output.quantity, i) / output.unit);
      error[i] = static_cast<G4float>(run.StandardError(output.quantity, i) / output.unit);
    }
    const std::string path = std::string("voxels/") + Run::QuantityName(output.quantity);
    file.WriteDataset(path, mean, shape);
    file.WriteAttribute(path, "unit", std::string(output.unitName));
    file.WriteDataset(path + "_sem", error, shape);
    file.WriteAttribute(path + "_sem", "unit", std::string(output.unitName));
  }

  // --- Dilim başına malzeme özellikleri (malzeme yalnızca z'ye bağlıdır) ---
  std::vector<G4float> zCentre;
  std::vector<G4float> density;
  std::vector<G4float> electronDensity;
  std::vector<G4float> effectiveZ;
  std::vector<std::string> names;
  for (const auto* block : {&shield, &phantom}) {
    for (std::size_t k = 0; k < block->slices.size(); ++k) {
      const auto* material = block->slices[k];
      zCentre.push_back(static_cast<G4float>(
        (block->zFront + (static_cast<G4double>(k) + 0.5) * detector.GetDz()) / CLHEP::mm));
      density.push_back(
        static_cast<G4float>(material->GetDensity() / (CLHEP::g / CLHEP::cm3)));
      electronDensity.push_back(
        static_cast<G4float>(material->GetElectronDensity() * CLHEP::cm3));
      effectiveZ.push_back(static_cast<G4float>(MaterialFactory::EffectiveZ(material)));
      names.push_back(material->GetName());
    }
  }
  file.WriteDataset("slices/z_mm", zCentre, {depth});
  file.WriteDataset("slices/density_g_cm3", density, {depth});
  file.WriteDataset("slices/electron_density_per_cm3", electronDensity, {depth});
  file.WriteDataset("slices/effective_z", effectiveZ, {depth});
  file.WriteStrings("slices/material", names);

  // --- Koşu üstverisi ---
  const auto& balance = run.GetEnergyBalance();
  const G4double n = run.GetNumberOfEvent();
  file.WriteAttribute("/", "n_primaries", static_cast<G4double>(run.GetNumberOfEvent()));
  file.WriteAttribute("/", "n_shield_slices", static_cast<G4double>(shield.slices.size()));
  file.WriteAttribute("/", "voxel_dx_mm", detector.GetDx() / CLHEP::mm);
  file.WriteAttribute("/", "voxel_dy_mm", detector.GetDy() / CLHEP::mm);
  file.WriteAttribute("/", "voxel_dz_mm", detector.GetDz() / CLHEP::mm);
  file.WriteAttribute("/", "primary_energy_MeV", balance.primary / n / CLHEP::MeV);
  file.WriteAttribute("/", "deposited_energy_MeV", balance.deposited / n / CLHEP::MeV);
  file.WriteAttribute("/", "leaked_energy_MeV", balance.leaked / n / CLHEP::MeV);
  file.WriteAttribute("/", "wall_time_s", fTimer.GetRealElapsed());
  file.WriteAttribute("/", "cpu_time_s", fTimer.GetUserElapsed() + fTimer.GetSystemElapsed());
  file.WriteAttribute("/", "seed", static_cast<G4double>(fConfig.seed));
  file.WriteAttribute("/", "source_particle", std::string(run.GetSourceParticle()));
  file.WriteAttribute("/", "symmetry", std::string(detector.HasD4Symmetry() ? "d4" : "none"));
  file.WriteAttribute("/", "hadronic_model", std::string(fConfig.hadronicModel));
  file.WriteAttribute("/", "flux_estimator",
                      std::string(fConfig.fluxEstimator == FluxEstimator::kPassage
                                    ? "G4PSPassageCellFlux"
                                    : "G4PSCellFlux"));
  file.WriteAttribute("/", "geant4_version", std::string(G4Version));
}

void RunAction::PrintSummary(const Run& run) const
{
  const std::size_t shieldVoxels = run.GetShieldVoxels();
  G4double inShield = 0.;
  G4double inPhantom = 0.;
  G4double maxDose = 0.;
  for (std::size_t i = 0; i < run.GetVoxels(); ++i) {
    (i < shieldVoxels ? inShield : inPhantom) += run.Mean(Run::kEdep, i);
    if (i >= shieldVoxels) maxDose = std::max(maxDose, run.Mean(Run::kDose, i));
  }

  // Dozu en yüksek dozun %10'unu aşan fantom voksellerinde ortalama bağıl belirsizlik
  G4double relative = 0.;
  std::size_t counted = 0;
  for (std::size_t i = shieldVoxels; i < run.GetVoxels(); ++i) {
    const G4double dose = run.Mean(Run::kDose, i);
    if (dose > 0.1 * maxDose) {
      relative += run.StandardError(Run::kDose, i) / dose;
      ++counted;
    }
  }

  const G4double n = run.GetNumberOfEvent();
  const auto& balance = run.GetEnergyBalance();
  const G4double deposited = balance.deposited / n;
  const G4double out = balance.deposited + balance.leaked;

  G4cout << "\n--- Run " << run.GetRunID() << " summary (per primary) ---\n"
         << "Primaries            : " << run.GetNumberOfEvent() << "\n"
         << "Primary energy       : " << balance.primary / n / CLHEP::MeV << " MeV\n"
         << "Deposited in shield  : " << inShield / CLHEP::MeV << " MeV\n"
         << "Deposited in phantom : " << inPhantom / CLHEP::MeV << " MeV\n"
         << "Deposited in air     : " << (deposited - inShield - inPhantom) / CLHEP::MeV
         << " MeV\n"
         << "Leaked from world    : " << balance.leaked / n / CLHEP::MeV << " MeV\n"
         << "(Deposited+leaked)/primary : " << (balance.primary > 0. ? out / balance.primary : 0.)
         << "  (1 for photons; differs for neutrons because of reaction Q-values)\n"
         << "Phantom dose rel. error    : " << (counted > 0 ? 100. * relative / counted : 0.)
         << " % (mean over " << counted << " voxels above 10% of max)\n"
         << "Wall / CPU time      : " << fTimer.GetRealElapsed() << " s / "
         << fTimer.GetUserElapsed() + fTimer.GetSystemElapsed() << " s\n"
         << "Output               : " << StemForRun(run.GetRunID()) << ".{h5,root}\n"
         << G4endl;
}
