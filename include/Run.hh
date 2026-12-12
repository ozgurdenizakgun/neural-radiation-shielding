#ifndef Run_hh
#define Run_hh

#include "G4Run.hh"
#include "G4String.hh"
#include "globals.hh"

#include <array>
#include <vector>

/// Voksel skorlarını olay başına toplar: S1 = sum(x), S2 = sum(x^2).
/// Birincil parçacık başına ortalama ve standart hata buradan çıkar.
///
/// D4 simetrisi açıkken x, olayın simetrik voksellerdeki (en çok 8) katkılarının
/// ortalamasıdır. Katlama olay içinde yapılır: aynı olayın simetrik voksellere
/// düşen katkıları ilişkilidir ve standart hata ancak böyle doğru çıkar.
class Run : public G4Run
{
 public:
  enum Quantity
  {
    kEdep,
    kDose,
    kFluxGamma,
    kFluxNeutron,
    kNumQuantities
  };

  struct Grid
  {
    std::size_t nx;
    std::size_t ny;
    std::size_t shieldSlices;
    std::size_t phantomSlices;
    G4bool d4Symmetry;
  };

  struct EnergyBalance
  {
    G4double primary = 0.;
    G4double deposited = 0.;  ///< zırh + fantom + hava
    G4double leaked = 0.;
  };

  explicit Run(const Grid& grid);
  ~Run() override = default;

  void RecordEvent(const G4Event* event) override;
  void Merge(const G4Run* other) override;

  void AddEnergyBalance(G4double primary, G4double deposited, G4double leaked);
  const EnergyBalance& GetEnergyBalance() const { return fBalance; }
  const G4String& GetSourceParticle() const { return fSourceParticle; }

  std::size_t GetShieldVoxels() const { return fGrid.shieldSlices * fGrid.nx * fGrid.ny; }
  std::size_t GetVoxels() const
  {
    return (fGrid.shieldSlices + fGrid.phantomSlices) * fGrid.nx * fGrid.ny;
  }

  /// Birincil parçacık başına ortalama (Geant4 iç birimlerinde). Vokseller C sıralı
  /// [D,H,W] dizisindedir; zırh dilimleri önce gelir.
  G4double Mean(Quantity quantity, std::size_t voxel) const;
  /// Ortalamanın standart hatası.
  G4double StandardError(Quantity quantity, std::size_t voxel) const;

  /// Örneklenen kaynak D4 simetrisiyle 5 sigma içinde uyumlu mu?
  G4bool SourceIsD4Symmetric() const;

  static const char* QuantityName(Quantity quantity);

 private:
  struct Tally
  {
    std::vector<G4double> sum;
    std::vector<G4double> sum2;
  };

  /// D4 simetrik bir kaynakta ortalaması sıfır olan büyüklükler:
  /// x, y, x^2-y^2, xy ve aynıları yön kosinüsleri (u, v) için.
  static constexpr std::size_t kMoments = 8;

  void ResolveCollections();
  void RecordSource(const G4Event* event);
  std::size_t Representative(std::size_t voxel) const;

  Grid fGrid;
  std::vector<std::size_t> fOrbit;       ///< yanal indeks -> yörünge temsilcisi
  std::vector<G4double> fMultiplicity;   ///< temsilci -> yörüngedeki voksel sayısı
  std::vector<G4double> fEventValue;     ///< olay içi geçici toplam
  std::vector<std::size_t> fTouched;

  std::array<Tally, kNumQuantities> fTallies;
  std::array<G4int, kNumQuantities> fShieldIds{};
  std::array<G4int, kNumQuantities> fPhantomIds{};
  G4bool fResolved = false;

  EnergyBalance fBalance;
  G4String fSourceParticle;
  std::array<G4double, kMoments> fMomentSum{};
  std::array<G4double, kMoments> fMomentSum2{};
};

#endif
