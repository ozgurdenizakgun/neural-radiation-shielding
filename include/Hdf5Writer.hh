#ifndef Hdf5Writer_hh
#define Hdf5Writer_hh

#include "globals.hh"

#include <cstdint>
#include <string>
#include <vector>

/// HDF5 C API üzerinde ince bir sarmalayıcı. Yalnızca ana iş parçacığı kullanır.
/// Herhangi bir HDF5 hatası FatalException üretir: yarım dosya sessizce kalmaz.
class Hdf5Writer
{
 public:
  explicit Hdf5Writer(const std::string& path);
  ~Hdf5Writer();
  Hdf5Writer(const Hdf5Writer&) = delete;
  Hdf5Writer& operator=(const Hdf5Writer&) = delete;

  /// Ara gruplar kendiliğinden oluşturulur; veri gzip ile sıkıştırılır.
  void WriteDataset(const std::string& path, const std::vector<G4float>& data,
                    const std::vector<std::size_t>& shape);
  void WriteStrings(const std::string& path, const std::vector<std::string>& values);
  void WriteAttribute(const std::string& object, const std::string& name, G4double value);
  void WriteAttribute(const std::string& object, const std::string& name,
                      const std::string& value);

 private:
  std::int64_t fFile;
};

#endif
