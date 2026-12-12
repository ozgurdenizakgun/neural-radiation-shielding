#include "Run.hh"

#include "CLHEP/Units/SystemOfUnits.h"
#include "DetectorConstruction.hh"
#include "G4Event.hh"
#include "G4Exception.hh"
#include "G4HCofThisEvent.hh"
#include "G4ParticleDefinition.hh"
#include "G4PrimaryParticle.hh"
#include "G4PrimaryVertex.hh"
#include "G4SDManager.hh"
#include "G4THitsMap.hh"

#include <algorithm>
#include <cmath>

Run::Run(const Grid& grid)
  : fGrid(grid), fOrbit(grid.nx * grid.ny), fMultiplicity(grid.nx * grid.ny, 0.)
{
  for (std::size_t iy = 0; iy < grid.ny; ++iy) {
    for (std::size_t ix = 0; ix < grid.nx; ++ix) {
      std::size_t rx = ix;
      std::size_t ry = iy;
      if (grid.d4Symmetry) {
        const std::size_t a = std::min(ix, grid.nx - 1 - ix);
        const std::size_t b = std::min(iy, grid.ny - 1 - iy);
        rx = std::max(a, b);
        ry = std::min(a, b);
      }
      const std::size_t representative = ry * grid.nx + rx;
      fOrbit[iy * grid.nx + ix] = representative;
      fMultiplicity[representative] += 1.;
    }
  }
  fEventValue.assign(GetVoxels(), 0.);
  for (auto& tally : fTallies) {
    tally.sum.assign(GetVoxels(), 0.);
    tally.sum2.assign(GetVoxels(), 0.);
  }
}

const char* Run::QuantityName(Quantity quantity)
{
  static constexpr const char* kNames[kNumQuantities] = {"edep", "dose", "flux_gamma",
                                                         "flux_neutron"};
  return kNames[quantity];
}

std::size_t Run::Representative(std::size_t voxel) const
{
  const std::size_t perSlice = fOrbit.size();
  return voxel - voxel % perSlice + fOrbit[voxel % perSlice];
}

void Run::ResolveCollections()
{
  // Duyarlı dedektörler yalnızca işçi iş parçacıklarında vardır; bu yüzden
  // kimlikler kurucuda değil ilk olayda çözülür.
  auto* manager = G4SDManager::GetSDMpointer();
  for (G4int q = 0; q < kNumQuantities; ++q) {
    const G4String name = QuantityName(static_cast<Quantity>(q));
    fShieldIds[q] =
      manager->GetCollectionID(DetectorConstruction::ShieldDetectorName() + "/" + name);
    fPhantomIds[q] =
      manager->GetCollectionID(DetectorConstruction::PhantomDetectorName() + "/" + name);
    if (fShieldIds[q] < 0 || fPhantomIds[q] < 0) {
      G4Exception("Run::ResolveCollections", "Scoring001", FatalException,
                  ("Missing hits collection '" + name + "'.").c_str());
    }
  }
  fResolved = true;
}

void Run::RecordSource(const G4Event* event)
{
  const auto* vertex = event->GetPrimaryVertex();
  if (vertex == nullptr || vertex->GetPrimary() == nullptr) return;
  const auto* primary = vertex->GetPrimary();
  if (fSourceParticle.empty()) {
    fSourceParticle = primary->GetParticleDefinition()->GetParticleName();
  }
  const G4double x = vertex->GetX0() / CLHEP::mm;
  const G4double y = vertex->GetY0() / CLHEP::mm;
  const G4double u = primary->GetMomentumDirection().x();
  const G4double v = primary->GetMomentumDirection().y();
  const std::array<G4double, kMoments> moments = {x, y, x * x - y * y, x * y,
                                                  u, v, u * u - v * v, u * v};
  for (std::size_t i = 0; i < kMoments; ++i) {
    fMomentSum[i] += moments[i];
    fMomentSum2[i] += moments[i] * moments[i];
  }
}

void Run::RecordEvent(const G4Event* event)
{
  G4Run::RecordEvent(event);
  RecordSource(event);

  auto* collections = event->GetHCofThisEvent();
  if (collections == nullptr) return;
  if (!fResolved) ResolveCollections();

  const auto gather = [this, collections](G4int id, std::size_t offset) {
    const auto* hits = static_cast<G4THitsMap<G4double>*>(collections->GetHC(id));
    if (hits == nullptr) return;
    for (const auto& [index, value] : *hits->GetMap()) {
      if (*value == 0.) continue;
      const std::size_t voxel = Representative(offset + static_cast<std::size_t>(index));
      if (fEventValue[voxel] == 0.) fTouched.push_back(voxel);
      fEventValue[voxel] += *value;
    }
  };
  for (G4int q = 0; q < kNumQuantities; ++q) {
    gather(fShieldIds[q], 0);
    gather(fPhantomIds[q], GetShieldVoxels());
    auto& tally = fTallies[q];
    for (const std::size_t voxel : fTouched) {
      const G4double value = fEventValue[voxel] / fMultiplicity[voxel % fOrbit.size()];
      tally.sum[voxel] += value;
      tally.sum2[voxel] += value * value;
      fEventValue[voxel] = 0.;
    }
    fTouched.clear();
  }
}

void Run::Merge(const G4Run* other)
{
  const auto* local = static_cast<const Run*>(other);
  for (G4int q = 0; q < kNumQuantities; ++q) {
    auto& mine = fTallies[q];
    const auto& theirs = local->fTallies[q];
    for (std::size_t i = 0; i < mine.sum.size(); ++i) {
      mine.sum[i] += theirs.sum[i];
      mine.sum2[i] += theirs.sum2[i];
    }
  }
  for (std::size_t i = 0; i < kMoments; ++i) {
    fMomentSum[i] += local->fMomentSum[i];
    fMomentSum2[i] += local->fMomentSum2[i];
  }
  if (fSourceParticle.empty()) fSourceParticle = local->fSourceParticle;
  fBalance.primary += local->fBalance.primary;
  fBalance.deposited += local->fBalance.deposited;
  fBalance.leaked += local->fBalance.leaked;
  G4Run::Merge(other);
}

void Run::AddEnergyBalance(G4double primary, G4double deposited, G4double leaked)
{
  fBalance.primary += primary;
  fBalance.deposited += deposited;
  fBalance.leaked += leaked;
}

G4double Run::Mean(Quantity quantity, std::size_t voxel) const
{
  return numberOfEvent > 0 ? fTallies[quantity].sum[Representative(voxel)] / numberOfEvent : 0.;
}

G4double Run::StandardError(Quantity quantity, std::size_t voxel) const
{
  if (numberOfEvent < 2) return 0.;
  const G4double mean = Mean(quantity, voxel);
  const G4double meanSquare =
    fTallies[quantity].sum2[Representative(voxel)] / numberOfEvent;
  return std::sqrt(std::max(0., meanSquare - mean * mean) / (numberOfEvent - 1));
}

G4bool Run::SourceIsD4Symmetric() const
{
  constexpr G4double kSigmas = 5.;
  constexpr G4double kRoundOff = 1.e-9;
  if (numberOfEvent < 2) return true;
  for (std::size_t i = 0; i < kMoments; ++i) {
    const G4double mean = fMomentSum[i] / numberOfEvent;
    const G4double variance = std::max(0., fMomentSum2[i] / numberOfEvent - mean * mean);
    if (std::abs(mean) > kSigmas * std::sqrt(variance / (numberOfEvent - 1)) + kRoundOff) {
      return false;
    }
  }
  return true;
}
