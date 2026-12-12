#include "SteppingAction.hh"

#include "CLHEP/Units/PhysicalConstants.h"
#include "EventAction.hh"
#include "G4Positron.hh"
#include "G4Step.hh"
#include "G4StepPoint.hh"
#include "G4Track.hh"

SteppingAction::SteppingAction(EventAction* eventAction) : fEventAction(eventAction) {}

void SteppingAction::UserSteppingAction(const G4Step* step)
{
  const G4double deposit = step->GetTotalEnergyDeposit();
  if (deposit > 0.) fEventAction->AddDeposit(deposit);

  const auto* post = step->GetPostStepPoint();
  if (post->GetStepStatus() == fWorldBoundary) {
    G4double energy = post->GetKineticEnergy();
    // Kaçan pozitron, yok olma enerjisini de (2 m_e c^2) beraberinde götürür.
    if (step->GetTrack()->GetDefinition() == G4Positron::Definition()) {
      energy += 2. * CLHEP::electron_mass_c2;
    }
    fEventAction->AddLeakage(energy);
  }
}
