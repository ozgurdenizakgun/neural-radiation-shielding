#include "MaterialFactory.hh"

#include "CLHEP/Units/PhysicalConstants.h"
#include "CLHEP/Units/SystemOfUnits.h"
#include "G4Element.hh"
#include "G4Exception.hh"
#include "G4IonisParamMat.hh"
#include "G4Material.hh"
#include "G4NistManager.hh"

#include <cmath>
#include <sstream>
#include <string>

namespace
{
constexpr G4double kGramPerCm3 = CLHEP::g / CLHEP::cm3;
const G4String kBoratedPrefix = "PE_B4C_";

void Fail(const char* code, const G4String& message)
{
  G4Exception("MaterialFactory::Get", code, FatalException, message);
}

G4String NameWithDensity(const G4String& base, G4double density)
{
  std::ostringstream out;
  out.precision(6);
  out << base << "_rho" << density / kGramPerCm3;
  return out.str();
}
}  // namespace

G4Material* MaterialFactory::Get(const G4String& requested, G4double density)
{
  const G4String base = (requested == "B4C") ? G4String("G4_BORON_CARBIDE") : requested;
  const G4bool nominal = density <= 0.;
  const G4String name = nominal ? base : NameWithDensity(base, density);

  if (auto* cached = G4Material::GetMaterial(name, false)) return cached;

  if (base.rfind(kBoratedPrefix, 0) == 0) {
    const std::string suffix = base.substr(kBoratedPrefix.size());
    std::istringstream in(suffix);
    G4double percent = 0.;
    if (!(in >> percent) || !in.eof() || percent <= 0. || percent >= 100.) {
      Fail("Material001", "Invalid B4C mass percentage in '" + base + "' (need 0 < x < 100).");
    }
    return BuildBoratedPolyethylene(name, percent / 100., density);
  }

  auto* nist = G4NistManager::Instance();
  if (nominal) {
    auto* material = nist->FindOrBuildMaterial(base);
    if (material == nullptr) Fail("Material002", "Unknown material '" + base + "'.");
    return material;
  }
  if (base == "G4_POLYETHYLENE") return BuildPolyethylene(name, density);
  if (base == "G4_WATER") return BuildWater(name, density);

  if (nist->FindOrBuildMaterial(base) == nullptr) {
    Fail("Material002", "Unknown material '" + base + "'.");
  }
  return nist->BuildMaterialWithNewDensity(name, base, density);
}

G4Element* MaterialFactory::ThermalHydrogen(const G4String& name)
{
  if (auto* existing = G4Element::GetElement(name, false)) return existing;
  return new G4Element(name, "H", 1., 1.00794 * CLHEP::g / CLHEP::mole);
}

G4Material* MaterialFactory::BuildPolyethylene(const G4String& name, G4double density)
{
  auto* carbon = G4NistManager::Instance()->FindOrBuildElement("C");
  auto* material = new G4Material(name, density, 2, kStateSolid);
  material->AddElement(carbon, 1);
  material->AddElement(ThermalHydrogen("TS_H_of_Polyethylene"), 2);
  material->GetIonisation()->SetMeanExcitationEnergy(57.4 * CLHEP::eV);
  return material;
}

G4Material* MaterialFactory::BuildWater(const G4String& name, G4double density)
{
  auto* oxygen = G4NistManager::Instance()->FindOrBuildElement("O");
  auto* material = new G4Material(name, density, 2, kStateLiquid);
  material->AddElement(ThermalHydrogen("TS_H_of_Water"), 2);
  material->AddElement(oxygen, 1);
  material->GetIonisation()->SetMeanExcitationEnergy(78. * CLHEP::eV);
  return material;
}

G4Material* MaterialFactory::BuildBoratedPolyethylene(const G4String& name,
                                                      G4double b4cMassFraction, G4double density)
{
  auto* nist = G4NistManager::Instance();
  auto* b4c = nist->FindOrBuildMaterial("G4_BORON_CARBIDE");
  const G4double peDensity = nist->FindOrBuildMaterial("G4_POLYETHYLENE")->GetDensity();

  // Boşluksuz karışım: özgül hacimler toplanır.
  if (density <= 0.) {
    density = 1. / (b4cMassFraction / b4c->GetDensity() + (1. - b4cMassFraction) / peDensity);
  }

  const G4String matrixName = "PE_matrix";
  auto* matrix = G4Material::GetMaterial(matrixName, false);
  if (matrix == nullptr) matrix = BuildPolyethylene(matrixName, peDensity);

  auto* material = new G4Material(name, density, 2, kStateSolid);
  material->AddMaterial(matrix, 1. - b4cMassFraction);
  material->AddMaterial(b4c, b4cMassFraction);
  return material;
}

G4double MaterialFactory::EffectiveZ(const G4Material* material)
{
  // Z_eff = ( sum_i f_i Z_i^2.94 )^(1/2.94),  f_i: i. elementin elektron kesri
  constexpr G4double kExponent = 2.94;
  const G4double* atomDensity = material->GetVecNbOfAtomsPerVolume();
  G4double electrons = 0.;
  G4double weighted = 0.;
  for (std::size_t i = 0; i < material->GetNumberOfElements(); ++i) {
    const G4double z = material->GetElement(static_cast<G4int>(i))->GetZ();
    electrons += atomDensity[i] * z;
    weighted += atomDensity[i] * z * std::pow(z, kExponent);
  }
  return std::pow(weighted / electrons, 1. / kExponent);
}
