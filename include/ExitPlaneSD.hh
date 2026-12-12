#ifndef ExitPlaneSD_hh
#define ExitPlaneSD_hh

#include "G4VSensitiveDetector.hh"

/// Zırh çıkış düzlemi: +z yönünde giren foton ve nötronların enerji/açı spektrumu.
/// Fantomdan geri saçılıp zırhta yeniden yansıyan parçacıklar da sayılır; yalın
/// zırh geçirgenliği için /phantom/material G4_Galactic kullanın.
class ExitPlaneSD : public G4VSensitiveDetector
{
 public:
  ExitPlaneSD(const G4String& name, G4bool savePhaseSpace);
  ~ExitPlaneSD() override = default;

  G4bool ProcessHits(G4Step* step, G4TouchableHistory* history) override;

 private:
  G4bool fSavePhaseSpace;
};

#endif
