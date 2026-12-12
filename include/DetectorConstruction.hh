#ifndef DetectorConstruction_hh
#define DetectorConstruction_hh

#include "G4VUserDetectorConstruction.hh"
#include "SimulationConfig.hh"
#include "globals.hh"

#include <memory>
#include <vector>

class DetectorMessenger;
class G4LogicalVolume;
class G4Material;
class G4MultiFunctionalDetector;

/// Çok katmanlı zırh + çıkış düzlemi + vokselli fantom.
///
///   kaynak   | z=0                  zExit |düzlem|
///     *  ->  | katman 1 | katman 2 | ...  |  ||  | fantom             |  -> +z
///
/// Zırh ve fantom aynı voksel ızgarasını (nx, ny, dx, dy, dz) paylaşır; skorlar
/// [D,H,W] = [iz,iy,ix] sırasında, zırh dilimleri önce gelecek şekilde birleşir.
/// Katman kalınlıkları ve fantom derinliği dz'nin tam katı olmalıdır.
class DetectorConstruction : public G4VUserDetectorConstruction
{
 public:
  struct Layer
  {
    G4String material;
    G4double thickness;
    G4double density;  ///< <= 0: nominal
  };

  /// Bir voksel bloğu (zırh veya fantom).
  struct Block
  {
    G4String name;
    G4double zFront = 0.;
    std::vector<G4Material*> slices;  ///< dilim -> malzeme
  };

  explicit DetectorConstruction(const SimulationConfig& config);
  ~DetectorConstruction() override;

  G4VPhysicalVolume* Construct() override;
  void ConstructSDandField() override;

  // --- DetectorMessenger üzerinden, /run/initialize öncesinde çağrılır ---
  void AddLayer(const G4String& material, G4double thickness, G4double density);
  void ClearLayers() { fLayers.clear(); }
  void SetPhantomMaterial(const G4String& material) { fPhantomMaterial = material; }
  void SetPhantomDepth(G4double depth) { fPhantomDepth = depth; }
  void SetLateralVoxels(G4int nx, G4int ny);
  void SetVoxelSize(G4double dx, G4double dy, G4double dz);
  void SetD4Symmetry(G4bool enabled) { fD4Symmetry = enabled; }
  void SetUpstreamLength(G4double length) { fUpstreamLength = length; }

  // --- Geometri bilgisi ---
  G4int GetNx() const { return fNx; }
  G4int GetNy() const { return fNy; }
  G4double GetDx() const { return fDx; }
  G4double GetDy() const { return fDy; }
  G4double GetDz() const { return fDz; }
  G4bool HasD4Symmetry() const { return fD4Symmetry; }
  const Block& GetShield() const { return fShield; }
  const Block& GetPhantom() const { return fPhantom; }

  static const G4String& ShieldDetectorName();
  static const G4String& PhantomDetectorName();
  static const G4String& ExitPlaneName();

 private:
  G4int SliceCount(G4double thickness, const G4String& what) const;
  G4LogicalVolume* BuildBlock(const Block& block, G4LogicalVolume* world);
  void AttachScorers(const G4String& detectorName, G4LogicalVolume* voxel, G4int nz);

  const SimulationConfig& fConfig;
  std::unique_ptr<DetectorMessenger> fMessenger;

  std::vector<Layer> fLayers;
  G4String fPhantomMaterial;
  G4double fPhantomDepth;
  G4int fNx;
  G4int fNy;
  G4double fDx;
  G4double fDy;
  G4double fDz;
  G4double fUpstreamLength;
  G4bool fD4Symmetry = false;

  Block fShield;
  Block fPhantom;
  G4LogicalVolume* fShieldVoxel = nullptr;
  G4LogicalVolume* fPhantomVoxel = nullptr;
  G4LogicalVolume* fExitPlane = nullptr;
};

#endif
