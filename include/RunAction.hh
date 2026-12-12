#ifndef RunAction_hh
#define RunAction_hh

#include "G4Timer.hh"
#include "G4UserRunAction.hh"
#include "SimulationConfig.hh"

class DetectorConstruction;
class Run;

/// Koşu sonunda iki dosya yazar:
///   <stem>.h5   : voksel tensörleri, geometri ve koşu üstverisi
///   <stem>.root : çıkış düzlemi spektrumları (ve isteğe bağlı faz uzayı TTree'si)
class RunAction : public G4UserRunAction
{
 public:
  explicit RunAction(const SimulationConfig& config);
  ~RunAction() override = default;

  G4Run* GenerateRun() override;
  void BeginOfRunAction(const G4Run* run) override;
  void EndOfRunAction(const G4Run* run) override;

 private:
  void BookAnalysis() const;
  G4String StemForRun(G4int runId) const;
  void WriteVoxelFile(const Run& run, const DetectorConstruction& detector) const;
  void PrintSummary(const Run& run) const;

  const SimulationConfig& fConfig;
  G4Timer fTimer;
};

#endif
