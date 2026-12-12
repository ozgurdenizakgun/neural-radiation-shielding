#ifndef SliceParameterisation_hh
#define SliceParameterisation_hh

#include "G4VNestedParameterisation.hh"

#include <vector>

/// z boyunca eşit kalınlıklı dilimler; her dilimin kendi malzemesi vardır.
/// Y ve X yönündeki G4PVReplica'ların içine yerleştirilir.
class SliceParameterisation : public G4VNestedParameterisation
{
 public:
  SliceParameterisation(G4double sliceThickness, std::vector<G4Material*> sliceMaterials);
  ~SliceParameterisation() override = default;

  using G4VNestedParameterisation::ComputeMaterial;
  G4Material* ComputeMaterial(G4VPhysicalVolume* volume, const G4int slice,
                              const G4VTouchable* parentTouch = nullptr) override;

  G4int GetNumberOfMaterials() const override;
  G4Material* GetMaterial(G4int index) const override;

  void ComputeTransformation(const G4int slice, G4VPhysicalVolume* volume) const override;

 private:
  G4double fThickness;
  std::vector<G4Material*> fSliceMaterials;   ///< dilim -> malzeme
  std::vector<G4Material*> fUniqueMaterials;  ///< tekrarsız liste (kesim tabloları için)
};

#endif
