#ifndef MaterialFactory_hh
#define MaterialFactory_hh

#include "G4String.hh"
#include "globals.hh"

class G4Element;
class G4Material;

/// Zırh ve fantom malzemelerini üretir.
///
/// Kabul edilen adlar:
///  - Tüm NIST adları: G4_Pb, G4_W, G4_POLYETHYLENE, G4_CONCRETE, G4_WATER, ...
///  - B4C              : G4_BORON_CARBIDE için kısa ad
///  - PE_B4C_<yüzde>   : kütlece <yüzde> B4C katkılı polietilen (ör. PE_B4C_5)
///
/// Hidrojenli moderatörlerde (PE, PE_B4C, su) hidrojen, E < 4 eV için S(alpha,beta)
/// bağlı saçılma verisini etkinleştiren TS_H_of_* adlarıyla tanımlanır. Geant4 bu
/// veriyi ada göre eşlediğinden, yoğunluğu değiştirilmiş bir NIST kopyası onu
/// sessizce kaybeder; bu sınıfın varlık nedeni budur.
class MaterialFactory
{
 public:
  /// density <= 0 ise malzemenin nominal yoğunluğu kullanılır.
  static G4Material* Get(const G4String& name, G4double density = -1.);

  /// Fotoelektrik ağırlıklı etkin atom numarası (Mayneord, üs 2.94).
  static G4double EffectiveZ(const G4Material* material);

 private:
  static G4Material* BuildPolyethylene(const G4String& name, G4double density);
  static G4Material* BuildWater(const G4String& name, G4double density);
  static G4Material* BuildBoratedPolyethylene(const G4String& name, G4double b4cMassFraction,
                                              G4double density);
  static G4Element* ThermalHydrogen(const G4String& name);
};

#endif
