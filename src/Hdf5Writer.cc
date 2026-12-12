#include "Hdf5Writer.hh"

#include "G4Exception.hh"

#include <hdf5.h>

#include <algorithm>

namespace
{
/// HDF5 çağrılarında negatif dönüş hata demektir.
template <typename T>
T Check(T status, const std::string& what)
{
  if (status < 0) {
    G4Exception("Hdf5Writer", "Output001", FatalException, ("HDF5 failure: " + what).c_str());
  }
  return status;
}

hid_t IntermediateGroups()
{
  const hid_t list = Check(H5Pcreate(H5P_LINK_CREATE), "link property list");
  Check(H5Pset_create_intermediate_group(list, 1), "intermediate groups");
  return list;
}
}  // namespace

Hdf5Writer::Hdf5Writer(const std::string& path)
  : fFile(Check(H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT),
                "create " + path))
{}

Hdf5Writer::~Hdf5Writer()
{
  Check(H5Fclose(fFile), "close file");
}

void Hdf5Writer::WriteDataset(const std::string& path, const std::vector<G4float>& data,
                              const std::vector<std::size_t>& shape)
{
  const std::vector<hsize_t> dims(shape.begin(), shape.end());
  const hid_t space =
    Check(H5Screate_simple(static_cast<int>(dims.size()), dims.data(), nullptr), path);
  const hid_t links = IntermediateGroups();
  const hid_t creation = Check(H5Pcreate(H5P_DATASET_CREATE), path);
  Check(H5Pset_chunk(creation, static_cast<int>(dims.size()), dims.data()), path);
  Check(H5Pset_shuffle(creation), path);
  Check(H5Pset_deflate(creation, 4), path);

  const hid_t dataset = Check(
    H5Dcreate2(fFile, path.c_str(), H5T_IEEE_F32LE, space, links, creation, H5P_DEFAULT), path);
  Check(H5Dwrite(dataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data()), path);

  H5Dclose(dataset);
  H5Pclose(creation);
  H5Pclose(links);
  H5Sclose(space);
}

void Hdf5Writer::WriteStrings(const std::string& path, const std::vector<std::string>& values)
{
  const hid_t type = Check(H5Tcopy(H5T_C_S1), path);
  Check(H5Tset_size(type, H5T_VARIABLE), path);
  Check(H5Tset_cset(type, H5T_CSET_UTF8), path);
  const hsize_t count = values.size();
  const hid_t space = Check(H5Screate_simple(1, &count, nullptr), path);
  const hid_t links = IntermediateGroups();

  std::vector<const char*> pointers(values.size());
  std::transform(values.begin(), values.end(), pointers.begin(),
                 [](const std::string& value) { return value.c_str(); });

  const hid_t dataset =
    Check(H5Dcreate2(fFile, path.c_str(), type, space, links, H5P_DEFAULT, H5P_DEFAULT), path);
  Check(H5Dwrite(dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, pointers.data()), path);

  H5Dclose(dataset);
  H5Pclose(links);
  H5Sclose(space);
  H5Tclose(type);
}

void Hdf5Writer::WriteAttribute(const std::string& object, const std::string& name,
                                G4double value)
{
  const hid_t space = Check(H5Screate(H5S_SCALAR), name);
  const hid_t attribute =
    Check(H5Acreate_by_name(fFile, object.c_str(), name.c_str(), H5T_IEEE_F64LE, space,
                            H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
          name);
  Check(H5Awrite(attribute, H5T_NATIVE_DOUBLE, &value), name);
  H5Aclose(attribute);
  H5Sclose(space);
}

void Hdf5Writer::WriteAttribute(const std::string& object, const std::string& name,
                                const std::string& value)
{
  const hid_t type = Check(H5Tcopy(H5T_C_S1), name);
  Check(H5Tset_size(type, H5T_VARIABLE), name);
  Check(H5Tset_cset(type, H5T_CSET_UTF8), name);
  const hid_t space = Check(H5Screate(H5S_SCALAR), name);
  const hid_t attribute =
    Check(H5Acreate_by_name(fFile, object.c_str(), name.c_str(), type, space, H5P_DEFAULT,
                            H5P_DEFAULT, H5P_DEFAULT),
          name);
  const char* pointer = value.c_str();
  Check(H5Awrite(attribute, type, &pointer), name);
  H5Aclose(attribute);
  H5Sclose(space);
  H5Tclose(type);
}
