#ifndef DetectorMessenger_hh
#define DetectorMessenger_hh

#include "G4UImessenger.hh"
#include "globals.hh"

#include <memory>

class DetectorConstruction;
class G4UIcmdWithADoubleAndUnit;
class G4UIcmdWithAString;
class G4UIcmdWithoutParameter;
class G4UIcommand;
class G4UIdirectory;

/// /shield, /phantom, /grid ve /world komutları. Tümü yalnızca /run/initialize
/// öncesinde geçerlidir: her senaryo ayrı bir süreçte koşar.
class DetectorMessenger : public G4UImessenger
{
 public:
  explicit DetectorMessenger(DetectorConstruction* detector);
  ~DetectorMessenger() override;

  void SetNewValue(G4UIcommand* command, G4String value) override;

 private:
  DetectorConstruction* fDetector;

  std::unique_ptr<G4UIdirectory> fShieldDir;
  std::unique_ptr<G4UIdirectory> fPhantomDir;
  std::unique_ptr<G4UIdirectory> fGridDir;
  std::unique_ptr<G4UIdirectory> fWorldDir;

  std::unique_ptr<G4UIcommand> fAddLayerCmd;
  std::unique_ptr<G4UIcmdWithoutParameter> fClearLayersCmd;
  std::unique_ptr<G4UIcmdWithAString> fPhantomMaterialCmd;
  std::unique_ptr<G4UIcmdWithADoubleAndUnit> fPhantomDepthCmd;
  std::unique_ptr<G4UIcommand> fLateralVoxelsCmd;
  std::unique_ptr<G4UIcommand> fVoxelSizeCmd;
  std::unique_ptr<G4UIcmdWithAString> fSymmetryCmd;
  std::unique_ptr<G4UIcmdWithADoubleAndUnit> fUpstreamCmd;
};

#endif
