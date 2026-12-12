#ifndef PhysicsList_hh
#define PhysicsList_hh

#include "G4VModularPhysicsList.hh"

/// FTFP_BERT_HP veya QGSP_BERT_HP hadronik modelleri + G4EmStandardPhysics_option4.
///
/// Hazır listelere göre iki ekleme: E < 4 eV için S(alpha,beta) termal saçılma
/// (G4ThermalNeutrons) ve aktivasyon ürünleri için radyoaktif bozunma.
class PhysicsList : public G4VModularPhysicsList
{
 public:
  explicit PhysicsList(const G4String& hadronicModel);
  ~PhysicsList() override = default;

  void SetCuts() override;
};

#endif
