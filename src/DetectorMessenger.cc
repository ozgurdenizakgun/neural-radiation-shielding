#include "DetectorMessenger.hh"

#include "CLHEP/Units/SystemOfUnits.h"
#include "DetectorConstruction.hh"
#include "G4UIcmdWithADoubleAndUnit.hh"
#include "G4UIcmdWithAString.hh"
#include "G4UIcmdWithoutParameter.hh"
#include "G4UIcommand.hh"
#include "G4UIdirectory.hh"
#include "G4UIparameter.hh"

#include <sstream>

namespace
{
/// Sahipliği G4UIcommand alır.
G4UIparameter* Parameter(const char* name, char type, G4bool omittable = false,
                         const char* defaultValue = nullptr)
{
  auto* parameter = new G4UIparameter(name, type, omittable);
  if (defaultValue != nullptr) parameter->SetDefaultValue(defaultValue);
  return parameter;
}
}  // namespace

DetectorMessenger::DetectorMessenger(DetectorConstruction* detector) : fDetector(detector)
{
  fShieldDir = std::make_unique<G4UIdirectory>("/shield/");
  fShieldDir->SetGuidance("Multi-layer shield definition (beam order, +z).");
  fPhantomDir = std::make_unique<G4UIdirectory>("/phantom/");
  fPhantomDir->SetGuidance("Voxelised phantom behind the shield.");
  fGridDir = std::make_unique<G4UIdirectory>("/grid/");
  fGridDir->SetGuidance("Scoring grid shared by shield and phantom.");
  fWorldDir = std::make_unique<G4UIdirectory>("/world/");
  fWorldDir->SetGuidance("World volume.");

  fAddLayerCmd = std::make_unique<G4UIcommand>("/shield/addLayer", this);
  fAddLayerCmd->SetGuidance("Append a layer: material thickness unit [density in g/cm3]");
  fAddLayerCmd->SetGuidance("Materials: any NIST name, B4C, PE_B4C_<mass percent>.");
  fAddLayerCmd->SetGuidance("Omit the density (or give -1) for the nominal value.");
  fAddLayerCmd->SetParameter(Parameter("material", 's'));
  auto* thickness = Parameter("thickness", 'd');
  thickness->SetParameterRange("thickness > 0.");
  fAddLayerCmd->SetParameter(thickness);
  auto* unit = Parameter("unit", 's');
  unit->SetParameterCandidates("um mm cm m");
  fAddLayerCmd->SetParameter(unit);
  fAddLayerCmd->SetParameter(Parameter("density_g_cm3", 'd', true, "-1."));

  fClearLayersCmd = std::make_unique<G4UIcmdWithoutParameter>("/shield/clear", this);
  fClearLayersCmd->SetGuidance("Remove all layers.");

  fPhantomMaterialCmd = std::make_unique<G4UIcmdWithAString>("/phantom/material", this);
  fPhantomMaterialCmd->SetGuidance("Phantom material (G4_Galactic removes its backscatter).");
  fPhantomMaterialCmd->SetParameterName("material", false);

  fPhantomDepthCmd = std::make_unique<G4UIcmdWithADoubleAndUnit>("/phantom/depth", this);
  fPhantomDepthCmd->SetGuidance("Phantom depth along z; must be a multiple of dz.");
  fPhantomDepthCmd->SetParameterName("depth", false);
  fPhantomDepthCmd->SetRange("depth > 0.");
  fPhantomDepthCmd->SetUnitCategory("Length");

  fLateralVoxelsCmd = std::make_unique<G4UIcommand>("/grid/lateralVoxels", this);
  fLateralVoxelsCmd->SetGuidance("Number of voxels along x and y: nx ny");
  fLateralVoxelsCmd->SetParameter(Parameter("nx", 'i'));
  fLateralVoxelsCmd->SetParameter(Parameter("ny", 'i'));
  fLateralVoxelsCmd->SetRange("nx > 0 && ny > 0");

  fVoxelSizeCmd = std::make_unique<G4UIcommand>("/grid/voxelSize", this);
  fVoxelSizeCmd->SetGuidance("Voxel edge lengths: dx dy dz unit");
  fVoxelSizeCmd->SetParameter(Parameter("dx", 'd'));
  fVoxelSizeCmd->SetParameter(Parameter("dy", 'd'));
  fVoxelSizeCmd->SetParameter(Parameter("dz", 'd'));
  auto* voxelUnit = Parameter("unit", 's');
  voxelUnit->SetParameterCandidates("um mm cm m");
  fVoxelSizeCmd->SetParameter(voxelUnit);
  fVoxelSizeCmd->SetRange("dx > 0. && dy > 0. && dz > 0.");

  fSymmetryCmd = std::make_unique<G4UIcmdWithAString>("/grid/symmetry", this);
  fSymmetryCmd->SetGuidance("d4: average scores over the 8 symmetric lateral octants.");
  fSymmetryCmd->SetGuidance("Valid only for a D4-symmetric source centred on the z axis.");
  fSymmetryCmd->SetParameterName("symmetry", false);
  fSymmetryCmd->SetCandidates("none d4");

  fUpstreamCmd = std::make_unique<G4UIcmdWithADoubleAndUnit>("/world/upstream", this);
  fUpstreamCmd->SetGuidance("Minimum world extent in front of the shield (contains the source).");
  fUpstreamCmd->SetParameterName("length", false);
  fUpstreamCmd->SetRange("length > 0.");
  fUpstreamCmd->SetUnitCategory("Length");

  G4UIcommand* const commands[] = {fAddLayerCmd.get(),        fClearLayersCmd.get(),
                                   fPhantomMaterialCmd.get(), fPhantomDepthCmd.get(),
                                   fLateralVoxelsCmd.get(),   fVoxelSizeCmd.get(),
                                   fSymmetryCmd.get(),        fUpstreamCmd.get()};
  for (auto* command : commands) {
    command->AvailableForStates(G4State_PreInit);
    command->SetToBeBroadcasted(false);
  }
}

DetectorMessenger::~DetectorMessenger() = default;

void DetectorMessenger::SetNewValue(G4UIcommand* command, G4String value)
{
  std::istringstream in(value);

  if (command == fAddLayerCmd.get()) {
    G4String material;
    G4String unit;
    G4double thickness = 0.;
    G4double density = -1.;
    in >> material >> thickness >> unit >> density;
    fDetector->AddLayer(material, thickness * G4UIcommand::ValueOf(unit),
                        density * CLHEP::g / CLHEP::cm3);
  }
  else if (command == fClearLayersCmd.get()) {
    fDetector->ClearLayers();
  }
  else if (command == fPhantomMaterialCmd.get()) {
    fDetector->SetPhantomMaterial(value);
  }
  else if (command == fPhantomDepthCmd.get()) {
    fDetector->SetPhantomDepth(G4UIcmdWithADoubleAndUnit::GetNewDoubleValue(value));
  }
  else if (command == fLateralVoxelsCmd.get()) {
    G4int nx = 0;
    G4int ny = 0;
    in >> nx >> ny;
    fDetector->SetLateralVoxels(nx, ny);
  }
  else if (command == fVoxelSizeCmd.get()) {
    G4double dx = 0.;
    G4double dy = 0.;
    G4double dz = 0.;
    G4String unit;
    in >> dx >> dy >> dz >> unit;
    const G4double scale = G4UIcommand::ValueOf(unit);
    fDetector->SetVoxelSize(dx * scale, dy * scale, dz * scale);
  }
  else if (command == fSymmetryCmd.get()) {
    fDetector->SetD4Symmetry(value == "d4");
  }
  else if (command == fUpstreamCmd.get()) {
    fDetector->SetUpstreamLength(G4UIcmdWithADoubleAndUnit::GetNewDoubleValue(value));
  }
}
