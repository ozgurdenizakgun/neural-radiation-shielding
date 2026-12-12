#ifndef EventAction_hh
#define EventAction_hh

#include "G4UserEventAction.hh"
#include "globals.hh"

/// Olay başına enerji muhasebesi: giren, depolanan ve dünyadan kaçan enerji.
class EventAction : public G4UserEventAction
{
 public:
  EventAction() = default;
  ~EventAction() override = default;

  void BeginOfEventAction(const G4Event* event) override;
  void EndOfEventAction(const G4Event* event) override;

  void AddDeposit(G4double energy) { fDeposited += energy; }
  void AddLeakage(G4double energy) { fLeaked += energy; }

 private:
  G4double fDeposited = 0.;
  G4double fLeaked = 0.;
};

#endif
