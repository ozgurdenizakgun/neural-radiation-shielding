#include "ActionInitialization.hh"
#include "DetectorConstruction.hh"
#include "G4MTRunManager.hh"
#include "G4RunManagerFactory.hh"
#include "G4Threading.hh"
#include "G4UImanager.hh"
#include "PhysicsList.hh"
#include "Randomize.hh"
#include "SimulationConfig.hh"

#ifdef SHIELDSIM_WITH_VIS
#  include "G4UIExecutive.hh"
#  include "G4VisExecutive.hh"
#endif

#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace
{
void PrintUsage()
{
  std::cout << "Usage: shieldsim [-m macro] [options]\n"
               "  -m FILE         macro to run; interactive session if omitted\n"
               "  -o STEM         output stem, writes STEM.h5 and STEM.root (default: output)\n"
               "  -t N            worker threads (default: all cores)\n"
               "  -s SEED         random seed (default: 12345)\n"
               "  -p MODEL        FTFP_BERT_HP (default) or QGSP_BERT_HP\n"
               "  --flux TYPE     tracklength (default) or passage\n"
               "  --phase-space   also store every exit plane crossing in a TTree\n"
               "  -h, --help      show this help\n";
}

/// Geçersiz kullanımda std::invalid_argument fırlatır; yardım istenirse false döner.
bool ParseArguments(int argc, char** argv, SimulationConfig& config)
{
  for (int i = 1; i < argc; ++i) {
    const std::string option = argv[i];
    const auto next = [&]() -> std::string {
      if (++i >= argc) throw std::invalid_argument("missing value for " + option);
      return argv[i];
    };
    if (option == "-h" || option == "--help") return false;
    if (option == "-m") {
      config.macroFile = next();
    }
    else if (option == "-o") {
      config.outputStem = next();
    }
    else if (option == "-t") {
      config.threads = std::stoi(next());
      if (config.threads < 1) throw std::invalid_argument("-t needs a positive number");
    }
    else if (option == "-s") {
      config.seed = std::stol(next());
    }
    else if (option == "-p") {
      config.hadronicModel = next();
    }
    else if (option == "--flux") {
      const std::string type = next();
      if (type == "tracklength") {
        config.fluxEstimator = FluxEstimator::kTrackLength;
      }
      else if (type == "passage") {
        config.fluxEstimator = FluxEstimator::kPassage;
      }
      else {
        throw std::invalid_argument("unknown flux estimator " + type);
      }
    }
    else if (option == "--phase-space") {
      config.savePhaseSpace = true;
    }
    else {
      throw std::invalid_argument("unknown option " + option);
    }
  }
  return true;
}
}  // namespace

int main(int argc, char** argv)
{
  SimulationConfig config;
  try {
    if (!ParseArguments(argc, argv, config)) {
      PrintUsage();
      return 0;
    }
  }
  catch (const std::exception& error) {
    std::cerr << "shieldsim: " << error.what() << "\n\n";
    PrintUsage();
    return 2;
  }

  const bool interactive = config.macroFile.empty();
#ifdef SHIELDSIM_WITH_VIS
  std::unique_ptr<G4UIExecutive> ui;
  if (interactive) ui = std::make_unique<G4UIExecutive>(argc, argv);
#else
  if (interactive) {
    std::cerr << "shieldsim: built without UI support, a macro (-m) is required\n";
    return 2;
  }
#endif

  G4Random::setTheSeed(config.seed);

  std::unique_ptr<G4RunManager> runManager(
    G4RunManagerFactory::CreateRunManager(G4RunManagerType::MTOnly));
  runManager->SetNumberOfThreads(config.threads > 0 ? config.threads
                                                    : G4Threading::G4GetNumberOfCores());
  runManager->SetUserInitialization(new DetectorConstruction(config));
  runManager->SetUserInitialization(new PhysicsList(config.hadronicModel));
  runManager->SetUserInitialization(new ActionInitialization(config));

  auto* uiManager = G4UImanager::GetUIpointer();
  int status = 0;

  if (!interactive) {
    // Hatalı makro toplu üretimde fark edilebilsin diye sıfırdan farklı kodla çıkılır.
    status = uiManager->ApplyCommand("/control/execute " + config.macroFile) == 0 ? 0 : 1;
  }
#ifdef SHIELDSIM_WITH_VIS
  else {
    G4VisExecutive visManager;
    visManager.Initialize();
    uiManager->ApplyCommand("/control/execute macros/vis.mac");
    ui->SessionStart();
    ui.reset();
  }
#endif
  return status;
}
