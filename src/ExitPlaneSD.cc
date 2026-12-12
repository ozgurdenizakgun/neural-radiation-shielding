#include "ExitPlaneSD.hh"

#include "AnalysisIds.hh"
#include "CLHEP/Units/SystemOfUnits.h"
#include "G4AnalysisManager.hh"
#include "G4EventManager.hh"
#include "G4Event.hh"
#include "G4Gamma.hh"
#include "G4Neutron.hh"
#include "G4Step.hh"
#include "G4StepPoint.hh"
#include "G4Track.hh"

ExitPlaneSD::ExitPlaneSD(const G4String& name, G4bool savePhaseSpace)
  : G4VSensitiveDetector(name), fSavePhaseSpace(savePhaseSpace)
{}

G4bool ExitPlaneSD::ProcessHits(G4Step* step, G4TouchableHistory*)
{
  const auto* pre = step->GetPreStepPoint();
  const G4double cosTheta = pre->GetMomentumDirection().z();
  if (pre->GetStepStatus() != fGeomBoundary || cosTheta <= 0.) return false;

  const auto* particle = step->GetTrack()->GetDefinition();
  const G4bool isGamma = particle == G4Gamma::Definition();
  if (!isGamma && particle != G4Neutron::Definition()) return false;

  const G4double energy = pre->GetKineticEnergy() / CLHEP::MeV;
  const G4double weight = pre->GetWeight();

  auto* analysis = G4AnalysisManager::Instance();
  analysis->FillH1(isGamma ? AnalysisIds::kGammaEnergy : AnalysisIds::kNeutronEnergy, energy,
                   weight);
  analysis->FillH2(isGamma ? AnalysisIds::kGammaEnergyAngle : AnalysisIds::kNeutronEnergyAngle,
                   energy, cosTheta, weight);

  if (fSavePhaseSpace) {
    const auto& position = pre->GetPosition();
    const auto& direction = pre->GetMomentumDirection();
    const auto* event = G4EventManager::GetEventManager()->GetConstCurrentEvent();
    analysis->FillNtupleIColumn(0, event->GetEventID());
    analysis->FillNtupleIColumn(1, particle->GetPDGEncoding());
    analysis->FillNtupleDColumn(2, energy);
    analysis->FillNtupleDColumn(3, position.x() / CLHEP::mm);
    analysis->FillNtupleDColumn(4, position.y() / CLHEP::mm);
    analysis->FillNtupleDColumn(5, direction.x());
    analysis->FillNtupleDColumn(6, direction.y());
    analysis->FillNtupleDColumn(7, direction.z());
    analysis->FillNtupleDColumn(8, weight);
    analysis->AddNtupleRow();
  }
  return true;
}
