cmake_minimum_required(VERSION 3.20)
project(ShieldSurrogate VERSION 0.1.0 LANGUAGES C CXX)

# --- Derleme ayarları ---------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(WITH_VIS "Geant4 UI ve görselleştirme sürücüleriyle derle" ON)

# --- Bağımlılıklar ------------------------------------------------------------
if(WITH_VIS)
  find_package(Geant4 11.0 REQUIRED COMPONENTS multithreaded ui_all vis_all)
else()
  find_package(Geant4 11.0 REQUIRED COMPONENTS multithreaded)
endif()
find_package(HDF5 REQUIRED COMPONENTS C)

include(${Geant4_USE_FILE})

# --- Simülasyon çekirdeği (testlerden de bağlanabilsin diye kütüphane) --------
add_library(shieldcore STATIC
  src/ActionInitialization.cc
  src/DetectorConstruction.cc
  src/DetectorMessenger.cc
  src/EventAction.cc
  src/ExitPlaneSD.cc
  src/Hdf5Writer.cc
  src/MaterialFactory.cc
  src/PhysicsList.cc
  src/PrimaryGeneratorAction.cc
  src/Run.cc
  src/RunAction.cc
  src/SliceParameterisation.cc
  src/SteppingAction.cc
)
target_include_directories(shieldcore PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_include_directories(shieldcore SYSTEM PUBLIC ${HDF5_INCLUDE_DIRS})
target_link_libraries(shieldcore PUBLIC ${Geant4_LIBRARIES} ${HDF5_C_LIBRARIES})

add_executable(shieldsim shieldsim.cc)
target_link_libraries(shieldsim PRIVATE shieldcore)
if(WITH_VIS)
  target_compile_definitions(shieldsim PRIVATE SHIELDSIM_WITH_VIS)
endif()

add_executable(xsectable xsectable.cc)
target_link_libraries(xsectable PRIVATE shieldcore)

# --- Makrolar: kaynakta değişen makro bir sonraki derlemede kopyalanır --------
file(GLOB_RECURSE MACRO_FILES CONFIGURE_DEPENDS
     RELATIVE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/macros/*.mac)
foreach(macro IN LISTS MACRO_FILES)
  configure_file(${PROJECT_SOURCE_DIR}/${macro} ${PROJECT_BINARY_DIR}/${macro} COPYONLY)
endforeach()

install(TARGETS shieldsim xsectable RUNTIME DESTINATION bin)
install(DIRECTORY macros DESTINATION share/shieldsim)
