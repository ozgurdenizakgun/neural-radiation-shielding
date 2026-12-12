#include "EventAction.hh"

#include "G4Event.hh"
#include "G4PrimaryParticle.hh"
#include "G4PrimaryVertex.hh"
#include "G4RunManager.hh"
#include "Run.hh"

void EventAction::BeginOfEventAction(const G4Event*)
{
  fDeposited = 0.;
  fLeaked = 0.;
}

void EventAction::EndOfEventAction(const G4Event* event)
{
  G4double primary = 0.;
  for (G4int iv = 0; iv < event->GetNumberOfPrimaryVertex(); ++iv) {
    const auto* vertex = event->GetPrimaryVertex(iv);
    for (G4int ip = 0; ip < vertex->GetNumberOfParticle(); ++ip) {
      primary += vertex->GetPrimary(ip)->GetKineticEnergy();
    }
  }
  auto* run = static_cast<Run*>(G4RunManager::GetRunManager()->GetNonConstCurrentRun());
  run->AddEnergyBalance(primary, fDeposited, fLeaked);
}
