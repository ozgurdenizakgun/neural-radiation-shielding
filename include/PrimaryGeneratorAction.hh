#ifndef PrimaryGeneratorAction_hh
#define PrimaryGeneratorAction_hh

#include "G4VUserPrimaryGeneratorAction.hh"

#include <memory>

class G4Event;
class G4GeneralParticleSource;

/// Kaynak tümüyle /gps komutlarıyla tanımlanır (bkz. macros/sources).
class PrimaryGeneratorAction : public G4VUserPrimaryGeneratorAction
{
 public:
  PrimaryGeneratorAction();
  ~PrimaryGeneratorAction() override;

  void GeneratePrimaries(G4Event* event) override;

 private:
  std::unique_ptr<G4GeneralParticleSource> fSource;
};

#endif
