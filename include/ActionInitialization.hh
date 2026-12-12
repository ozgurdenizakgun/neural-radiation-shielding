#ifndef ActionInitialization_hh
#define ActionInitialization_hh

#include "G4VUserActionInitialization.hh"
#include "SimulationConfig.hh"

class ActionInitialization : public G4VUserActionInitialization
{
 public:
  explicit ActionInitialization(const SimulationConfig& config);
  ~ActionInitialization() override = default;

  void BuildForMaster() const override;
  void Build() const override;

 private:
  const SimulationConfig& fConfig;
};

#endif
