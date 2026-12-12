#include "PhysicsList.hh"

#include "CLHEP/Units/SystemOfUnits.h"
#include "G4DecayPhysics.hh"
#include "G4EmExtraPhysics.hh"
#include "G4EmStandardPhysics_option4.hh"
#include "G4Exception.hh"
#include "G4HadronElasticPhysicsHP.hh"
#include "G4HadronPhysicsFTFP_BERT_HP.hh"
#include "G4HadronPhysicsQGSP_BERT_HP.hh"
#include "G4IonPhysics.hh"
#include "G4ProductionCuts.hh"
#include "G4RadioactiveDecayPhysics.hh"
#include "G4Region.hh"
#include "G4RegionStore.hh"
#include "G4StoppingPhysics.hh"
#include "G4ThermalNeutrons.hh"

namespace
{
constexpr G4int kVerbose = 0;
constexpr G4double kDefaultCut = 0.7 * CLHEP::mm;
constexpr G4double kPhantomCut = 0.1 * CLHEP::mm;
}  // namespace

PhysicsList::PhysicsList(const G4String& hadronicModel)
{
  SetVerboseLevel(kVerbose);
  defaultCutValue = kDefaultCut;

  // Elektromanyetik: fotoelektrik, Compton, çift oluşumu, Rayleigh, bremsstrahlung
  RegisterPhysics(new G4EmStandardPhysics_option4(kVerbose));
  // Gama-nükleer (fotonötron) etkileşimleri
  RegisterPhysics(new G4EmExtraPhysics(kVerbose));
  RegisterPhysics(new G4DecayPhysics(kVerbose));
  RegisterPhysics(new G4RadioactiveDecayPhysics(kVerbose));

  // Elastik HP (E < 20 MeV), değerlendirilmiş G4NDL tesir kesitleri
  RegisterPhysics(new G4HadronElasticPhysicsHP(kVerbose));
  if (hadronicModel == "FTFP_BERT_HP") {
    RegisterPhysics(new G4HadronPhysicsFTFP_BERT_HP(kVerbose));
  }
  else if (hadronicModel == "QGSP_BERT_HP") {
    RegisterPhysics(new G4HadronPhysicsQGSP_BERT_HP(kVerbose));
  }
  else {
    G4Exception("PhysicsList::PhysicsList", "Physics001", FatalException,
                ("Unknown hadronic model '" + hadronicModel
                 + "'. Use FTFP_BERT_HP or QGSP_BERT_HP.")
                  .c_str());
  }
  RegisterPhysics(new G4StoppingPhysics(kVerbose));
  RegisterPhysics(new G4IonPhysics(kVerbose));

  // Elastik HP'den sonra kaydedilmeli: onun alt enerji sınırını 4 eV'a çeker.
  RegisterPhysics(new G4ThermalNeutrons(kVerbose));
}

void PhysicsList::SetCuts()
{
  SetCutsWithDefault();

  // Fantomda ikincil elektronların menzili voksel boyunun çok altında çözülür.
  if (auto* region = G4RegionStore::GetInstance()->GetRegion("PhantomRegion", false)) {
    auto* cuts = new G4ProductionCuts();
    cuts->SetProductionCut(kPhantomCut);
    region->SetProductionCuts(cuts);
  }
}
