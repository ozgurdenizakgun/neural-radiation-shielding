#ifndef SimulationConfig_hh
#define SimulationConfig_hh

#include "G4String.hh"
#include "globals.hh"

/// Voksel akı kestiricisi.
///  kTrackLength : G4PSCellFlux, sum(L)/V. Akının yansız kestiricisi (varsayılan).
///  kPassage     : G4PSPassageCellFlux. Yalnızca vokseli boydan boya geçen izleri
///                 sayar; voksel içinde doğan ya da soğurulan izleri dışarıda bırakır.
enum class FluxEstimator
{
  kTrackLength,
  kPassage
};

/// Komut satırından gelen, koşu boyunca değişmeyen ayarlar.
struct SimulationConfig
{
  G4String macroFile;
  G4String outputStem = "output";
  G4String hadronicModel = "FTFP_BERT_HP";
  FluxEstimator fluxEstimator = FluxEstimator::kTrackLength;
  G4bool savePhaseSpace = false;
  G4long seed = 12345;
  G4int threads = 0;  ///< 0: tüm çekirdekler
};

#endif
