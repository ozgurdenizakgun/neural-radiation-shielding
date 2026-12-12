#include "SliceParameterisation.hh"

#include "G4LogicalVolume.hh"
#include "G4ThreeVector.hh"
#include "G4VPhysicalVolume.hh"

#include <algorithm>
#include <utility>

SliceParameterisation::SliceParameterisation(G4double sliceThickness,
                                             std::vector<G4Material*> sliceMaterials)
  : fThickness(sliceThickness), fSliceMaterials(std::move(sliceMaterials))
{
  for (auto* material : fSliceMaterials) {
    if (std::find(fUniqueMaterials.begin(), fUniqueMaterials.end(), material)
        == fUniqueMaterials.end())
    {
      fUniqueMaterials.push_back(material);
    }
  }
}

G4Material* SliceParameterisation::ComputeMaterial(G4VPhysicalVolume* volume, const G4int slice,
                                                   const G4VTouchable*)
{
  // Navigator hiyerarşiyi kurarken geçersiz bir dilim numarasıyla çağırabilir.
  const auto index = std::clamp<std::size_t>(static_cast<std::size_t>(std::max(slice, 0)), 0,
                                             fSliceMaterials.size() - 1);
  auto* material = fSliceMaterials[index];
  if (volume != nullptr) volume->GetLogicalVolume()->SetMaterial(material);
  return material;
}

G4int SliceParameterisation::GetNumberOfMaterials() const
{
  return static_cast<G4int>(fUniqueMaterials.size());
}

G4Material* SliceParameterisation::GetMaterial(G4int index) const
{
  return fUniqueMaterials.at(static_cast<std::size_t>(index));
}

void SliceParameterisation::ComputeTransformation(const G4int slice,
                                                  G4VPhysicalVolume* volume) const
{
  const auto count = static_cast<G4double>(fSliceMaterials.size());
  const G4double z = (slice + 0.5 - 0.5 * count) * fThickness;
  volume->SetTranslation(G4ThreeVector(0., 0., z));
  volume->SetRotation(nullptr);
}
