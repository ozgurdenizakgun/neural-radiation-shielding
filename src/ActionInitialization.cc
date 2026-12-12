#include "ActionInitialization.hh"

#include "EventAction.hh"
#include "PrimaryGeneratorAction.hh"
#include "RunAction.hh"
#include "SteppingAction.hh"

ActionInitialization::ActionInitialization(const SimulationConfig& config) : fConfig(config) {}

void ActionInitialization::BuildForMaster() const
{
  // Ana iş parçacığı olay işlemez; yalnızca birleştirir ve diske yazar.
  SetUserAction(new RunAction(fConfig));
}

void ActionInitialization::Build() const
{
  SetUserAction(new PrimaryGeneratorAction());
  SetUserAction(new RunAction(fConfig));

  auto* eventAction = new EventAction();
  SetUserAction(eventAction);
  SetUserAction(new SteppingAction(eventAction));
}
