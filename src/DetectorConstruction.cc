#include "DetectorConstruction.hh"

#include "CLHEP/Units/SystemOfUnits.h"
#include "DetectorMessenger.hh"
#include "ExitPlaneSD.hh"
#include "G4Box.hh"
#include "G4Colour.hh"
#include "G4Exception.hh"
#include "G4LogicalVolume.hh"
#include "G4Material.hh"
#include "G4MultiFunctionalDetector.hh"
#include "G4PSCellFlux3D.hh"
#include "G4PSDoseDeposit3D.hh"
#include "G4PSEnergyDeposit3D.hh"
#include "G4PSPassageCellFlux3D.hh"
#include "G4PVParameterised.hh"
#include "G4PVPlacement.hh"
#include "G4PVReplica.hh"
#include "G4Region.hh"
#include "G4SDManager.hh"
#include "G4SDParticleFilter.hh"
#include "G4ThreeVector.hh"
#include "G4VisAttributes.hh"
#include "MaterialFactory.hh"
#include "SliceParameterisation.hh"

#include <cmath>
#include <utility>

namespace
{
constexpr G4double kExitPlaneThickness = 0.1 * CLHEP::mm;
constexpr G4double kWorldMargin = 10. * CLHEP::cm;
constexpr G4double kThicknessTolerance = 1.e-6 * CLHEP::mm;
constexpr G4bool kCheckOverlaps = true;
}  // namespace

const G4String& DetectorConstruction::ShieldDetectorName()
{
  static const G4String name = "ShieldMFD";
  return name;
}

const G4String& DetectorConstruction::PhantomDetectorName()
{
  static const G4String name = "PhantomMFD";
  return name;
}

const G4String& DetectorConstruction::ExitPlaneName()
{
  static const G4String name = "ExitPlaneSD";
  return name;
}

DetectorConstruction::DetectorConstruction(const SimulationConfig& config)
  : fConfig(config),
    fMessenger(std::make_unique<DetectorMessenger>(this)),
    fPhantomMaterial("G4_WATER"),
    fPhantomDepth(20. * CLHEP::cm),
    fNx(16),
    fNy(16),
    fDx(10. * CLHEP::mm),
    fDy(10. * CLHEP::mm),
    fDz(5. * CLHEP::mm),
    fUpstreamLength(50. * CLHEP::cm)
{}

DetectorConstruction::~DetectorConstruction() = default;

void DetectorConstruction::AddLayer(const G4String& material, G4double thickness,
                                    G4double density)
{
  fLayers.push_back({material, thickness, density});
}

void DetectorConstruction::SetLateralVoxels(G4int nx, G4int ny)
{
  fNx = nx;
  fNy = ny;
}

void DetectorConstruction::SetVoxelSize(G4double dx, G4double dy, G4double dz)
{
  fDx = dx;
  fDy = dy;
  fDz = dz;
}

G4int DetectorConstruction::SliceCount(G4double thickness, const G4String& what) const
{
  const auto count = static_cast<G4int>(std::lround(thickness / fDz));
  if (count < 1 || std::abs(count * fDz - thickness) > kThicknessTolerance) {
    G4ExceptionDescription message;
    message << what << ": thickness " << thickness / CLHEP::mm
            << " mm is not a positive multiple of the slice thickness dz = " << fDz / CLHEP::mm
            << " mm. Change the thickness or use /grid/voxelSize.";
    G4Exception("DetectorConstruction::SliceCount", "Geometry001", FatalException, message);
  }
  return count;
}

G4VPhysicalVolume* DetectorConstruction::Construct()
{
  if (fLayers.empty()) {
    G4Exception("DetectorConstruction::Construct", "Geometry002", FatalException,
                "No shield layer defined. Use /shield/addLayer before /run/initialize.");
  }

  if (fD4Symmetry && (fNx != fNy || std::abs(fDx - fDy) > kThicknessTolerance)) {
    G4Exception("DetectorConstruction::Construct", "Geometry003", FatalException,
                "/grid/symmetry d4 needs nx = ny and dx = dy.");
  }

  // --- Dilim -> malzeme haritaları ---
  fShield = Block{"Shield", 0., {}};
  for (const auto& layer : fLayers) {
    auto* material = MaterialFactory::Get(layer.material, layer.density);
    const G4int count = SliceCount(layer.thickness, "Shield layer " + layer.material);
    fShield.slices.insert(fShield.slices.end(), static_cast<std::size_t>(count), material);
  }
  const G4double shieldThickness = static_cast<G4double>(fShield.slices.size()) * fDz;

  fPhantom = Block{"Phantom", shieldThickness + kExitPlaneThickness, {}};
  fPhantom.slices.assign(static_cast<std::size_t>(SliceCount(fPhantomDepth, "Phantom")),
                         MaterialFactory::Get(fPhantomMaterial));

  // --- Dünya: zırh ön yüzü z = 0; kaynak z < 0 bölgesinde ---
  const G4double halfX = 0.5 * fNx * fDx + kWorldMargin;
  const G4double halfY = 0.5 * fNy * fDy + kWorldMargin;
  const G4double downstream = fPhantom.zFront + fPhantomDepth + kWorldMargin;
  const G4double halfZ = std::max(fUpstreamLength, downstream);

  auto* air = MaterialFactory::Get("G4_AIR");
  auto* worldSolid = new G4Box("World", halfX, halfY, halfZ);
  auto* worldLogical = new G4LogicalVolume(worldSolid, air, "World");
  worldLogical->SetVisAttributes(G4VisAttributes::GetInvisible());
  auto* world = new G4PVPlacement(nullptr, G4ThreeVector(), worldLogical, "World", nullptr, false,
                                  0, kCheckOverlaps);

  // --- Vokselli bloklar ---
  fShieldVoxel = BuildBlock(fShield, worldLogical);
  fPhantomVoxel = BuildBlock(fPhantom, worldLogical);

  // --- Çıkış yüzeyi sanal düzlemi ---
  auto* planeSolid =
    new G4Box("ExitPlane", 0.5 * fNx * fDx, 0.5 * fNy * fDy, 0.5 * kExitPlaneThickness);
  fExitPlane = new G4LogicalVolume(planeSolid, air, "ExitPlane");
  fExitPlane->SetVisAttributes(G4VisAttributes(G4Colour::Red()));
  new G4PVPlacement(nullptr,
                    G4ThreeVector(0., 0., shieldThickness + 0.5 * kExitPlaneThickness),
                    fExitPlane, "ExitPlane", worldLogical, false, 0, kCheckOverlaps);

  // --- Özet ---
  G4cout << "\n--- Geometry (shield front face at z = 0) ---\n"
         << "Grid  : " << fNx << " x " << fNy << " x "
         << fShield.slices.size() + fPhantom.slices.size() << " voxels of " << fDx / CLHEP::mm
         << " x " << fDy / CLHEP::mm << " x " << fDz / CLHEP::mm
         << " mm, symmetry: " << (fD4Symmetry ? "D4" : "none") << "\n";
  for (const auto& layer : fLayers) {
    const auto* material = MaterialFactory::Get(layer.material, layer.density);
    G4cout << "Layer : " << material->GetName() << ", " << layer.thickness / CLHEP::mm << " mm, "
           << material->GetDensity() / (CLHEP::g / CLHEP::cm3)
           << " g/cm3, Zeff = " << MaterialFactory::EffectiveZ(material) << "\n";
  }
  G4cout << "Phantom: " << fPhantomMaterial << ", " << fPhantomDepth / CLHEP::mm
         << " mm, front face at z = " << fPhantom.zFront / CLHEP::mm << " mm\n"
         << "World : z in [" << -halfZ / CLHEP::cm << ", " << halfZ / CLHEP::cm << "] cm\n"
         << G4endl;

  return world;
}

G4LogicalVolume* DetectorConstruction::BuildBlock(const Block& block, G4LogicalVolume* world)
{
  const auto nz = static_cast<G4int>(block.slices.size());
  const G4double halfX = 0.5 * fNx * fDx;
  const G4double halfY = 0.5 * fNy * fDy;
  const G4double halfZ = 0.5 * nz * fDz;
  auto* filler = block.slices.front();

  auto* boxSolid = new G4Box(block.name, halfX, halfY, halfZ);
  auto* boxLogical = new G4LogicalVolume(boxSolid, filler, block.name);
  boxLogical->SetVisAttributes(G4VisAttributes(G4Colour::Grey()));
  new G4PVPlacement(nullptr, G4ThreeVector(0., 0., block.zFront + halfZ), boxLogical, block.name,
                    world, false, 0, kCheckOverlaps);

  // Hiyerarşi: blok -> Y satırları -> X sütunları -> Z dilimleri (nested parameterisation)
  const G4String rowName = block.name + "Row";
  auto* rowSolid = new G4Box(rowName, halfX, 0.5 * fDy, halfZ);
  auto* rowLogical = new G4LogicalVolume(rowSolid, filler, rowName);
  rowLogical->SetVisAttributes(G4VisAttributes::GetInvisible());
  new G4PVReplica(rowName, rowLogical, boxLogical, kYAxis, fNy, fDy);

  const G4String columnName = block.name + "Column";
  auto* columnSolid = new G4Box(columnName, 0.5 * fDx, 0.5 * fDy, halfZ);
  auto* columnLogical = new G4LogicalVolume(columnSolid, filler, columnName);
  columnLogical->SetVisAttributes(G4VisAttributes::GetInvisible());
  new G4PVReplica(columnName, columnLogical, rowLogical, kXAxis, fNx, fDx);

  const G4String voxelName = block.name + "Voxel";
  auto* voxelSolid = new G4Box(voxelName, 0.5 * fDx, 0.5 * fDy, 0.5 * fDz);
  auto* voxelLogical = new G4LogicalVolume(voxelSolid, filler, voxelName);
  voxelLogical->SetVisAttributes(G4VisAttributes::GetInvisible());
  new G4PVParameterised(voxelName, voxelLogical, columnLogical, kZAxis, nz,
                        new SliceParameterisation(fDz, block.slices));

  // Üretim kesimleri PhysicsList::SetCuts içinde bölge adına göre atanır.
  auto* region = new G4Region(block.name + "Region");
  boxLogical->SetRegion(region);
  region->AddRootLogicalVolume(boxLogical);

  return voxelLogical;
}

void DetectorConstruction::ConstructSDandField()
{
  AttachScorers(ShieldDetectorName(), fShieldVoxel, static_cast<G4int>(fShield.slices.size()));
  AttachScorers(PhantomDetectorName(), fPhantomVoxel, static_cast<G4int>(fPhantom.slices.size()));

  auto* exitPlane = new ExitPlaneSD(ExitPlaneName(), fConfig.savePhaseSpace);
  G4SDManager::GetSDMpointer()->AddNewDetector(exitPlane);
  SetSensitiveDetector(fExitPlane, exitPlane);
}

void DetectorConstruction::AttachScorers(const G4String& detectorName, G4LogicalVolume* voxel,
                                         G4int nz)
{
  // Dokunulabilir derinlikleri: 0 = Z dilimi, 1 = X sütunu, 2 = Y satırı.
  // (ni,nj,nk) = (nz,ny,nx) -> indeks = iz*ny*nx + iy*nx + ix  (C sırası, [D,H,W]).
  constexpr G4int kDepthZ = 0;
  constexpr G4int kDepthY = 2;
  constexpr G4int kDepthX = 1;

  auto* detector = new G4MultiFunctionalDetector(detectorName);
  G4SDManager::GetSDMpointer()->AddNewDetector(detector);

  detector->RegisterPrimitive(
    new G4PSEnergyDeposit3D("edep", "MeV", nz, fNy, fNx, kDepthZ, kDepthY, kDepthX));
  detector->RegisterPrimitive(
    new G4PSDoseDeposit3D("dose", "Gy", nz, fNy, fNx, kDepthZ, kDepthY, kDepthX));

  const std::pair<G4String, G4String> fluxes[] = {{"flux_gamma", "gamma"},
                                                  {"flux_neutron", "neutron"}};
  for (const auto& [scorerName, particle] : fluxes) {
    G4VPrimitiveScorer* scorer = nullptr;
    if (fConfig.fluxEstimator == FluxEstimator::kPassage) {
      scorer = new G4PSPassageCellFlux3D(scorerName, "percm2", nz, fNy, fNx, kDepthZ, kDepthY,
                                         kDepthX);
    }
    else {
      scorer =
        new G4PSCellFlux3D(scorerName, "percm2", nz, fNy, fNx, kDepthZ, kDepthY, kDepthX);
    }
    scorer->SetFilter(new G4SDParticleFilter(detectorName + "_" + particle, particle));
    detector->RegisterPrimitive(scorer);
  }

  SetSensitiveDetector(voxel, detector);
}
