/*
 *  This file is part of the Chronus Quantum (ChronusQ) software package
 *
 *  Copyright (C) 2014-2026 Li Research Group (University of Washington)
 *
 *  This program is free software; you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation; either version 2 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 */

#include <aim/aim_export.hpp>
#include <chronusq_config.hpp>
#include "../../src/aim/aim_pair_reconstruction.hpp"

#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

#if defined(CQ_ENABLE_AIM_H5)
#include <hdf5.h>
#endif

namespace {

using namespace ChronusQ::aim;

size_t countTag(const std::string &text, const std::string &tag) {
  size_t count = 0;
  size_t pos = 0;
  while ((pos = text.find(tag, pos)) != std::string::npos) {
    ++count;
    pos += tag.size();
  }
  return count;
}

std::string stateRecord(const std::string &text, int64_t stateId) {
  const std::string marker = "<AIM State ID>\n " + std::to_string(stateId) + "\n</AIM State ID>";
  const size_t value = text.find(marker);
  if (value == std::string::npos) return {};
  const size_t begin = text.rfind("<AIM State Identity Record>", value);
  const size_t end = text.find("</AIM State Identity Record>", value);
  if (begin == std::string::npos || end == std::string::npos) return {};
  return text.substr(begin, end + std::string("</AIM State Identity Record>").size() - begin);
}

std::string tensorRecord(const std::string &text, int64_t recordId) {
  size_t begin = 0;
  while ((begin = text.find("<AIM RDM Tensor Block>", begin)) != std::string::npos) {
    const size_t end = text.find("</AIM RDM Tensor Block>", begin);
    if (end == std::string::npos) return {};
    const size_t length = end + std::string("</AIM RDM Tensor Block>").size() - begin;
    std::string block = text.substr(begin, length);
    const std::string id = "<AIM RDM Record ID>\n " + std::to_string(recordId) +
        "\n</AIM RDM Record ID>";
    if (block.find(id) != std::string::npos) return block;
    begin = end + std::string("</AIM RDM Tensor Block>").size();
  }
  return {};
}

std::vector<double> realArrayValues(const std::string &text, const std::string &tag) {
  const std::string open = "<" + tag + ">\n";
  const size_t begin = text.find(open);
  if (begin == std::string::npos) return {};
  const size_t valuesBegin = begin + open.size();
  const size_t end = text.find("</" + tag + ">", valuesBegin);
  if (end == std::string::npos) return {};

  std::istringstream input(text.substr(valuesBegin, end - valuesBegin));
  std::vector<double> values;
  double value = 0.0;
  while (input >> value) values.push_back(value);
  return values;
}

#if defined(CQ_ENABLE_AIM_H5)
struct H5Handle {
  hid_t id = -1;
  herr_t (*close)(hid_t) = nullptr;

  H5Handle(hid_t handle, herr_t (*closer)(hid_t)) : id(handle), close(closer) {}
  ~H5Handle() { if (id >= 0 && close) close(id); }
  H5Handle(const H5Handle &) = delete;
  H5Handle &operator=(const H5Handle &) = delete;
};

template <typename Value>
bool readH5Scalar(hid_t group, const char *name, hid_t valueType, Value &value) {
  H5Handle dataset(H5Dopen2(group, name, H5P_DEFAULT), H5Dclose);
  return dataset.id >= 0 &&
      H5Dread(dataset.id, valueType, H5S_ALL, H5S_ALL, H5P_DEFAULT, &value) >= 0;
}

bool readH5String(hid_t group, const char *name, std::string &value) {
  H5Handle dataset(H5Dopen2(group, name, H5P_DEFAULT), H5Dclose);
  if (dataset.id < 0) return false;
  H5Handle type(H5Dget_type(dataset.id), H5Tclose);
  if (type.id < 0 || H5Tget_class(type.id) != H5T_STRING) return false;
  const size_t width = H5Tget_size(type.id);
  std::vector<char> buffer(width + 1u, '\0');
  if (H5Dread(dataset.id, type.id, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer.data()) < 0)
    return false;
  value.assign(buffer.data());
  return true;
}

bool readH5I64Attribute(hid_t object, const char *name, int64_t &value) {
  H5Handle attribute(H5Aopen(object, name, H5P_DEFAULT), H5Aclose);
  return attribute.id >= 0 && H5Aread(attribute.id, H5T_NATIVE_INT64, &value) >= 0;
}
#endif

WavefunctionSnapshot makeSparseStateSnapshot() {
  WavefunctionSnapshot snap;
  snap.title = "state catalog test";
  snap.keywords = "test";
  snap.methodName = "CASSCF";
  snap.nAtoms = 1;
  snap.nElectrons = 2;
  snap.nAlpha = 1;
  snap.nBeta = 1;
  snap.multiplicity = 1;
  snap.nuclearNames = {"H"};
  snap.atomicNumbers = {1};
  snap.nuclearCharges = {1.0};
  snap.coordsBohr = {0.0, 0.0, 0.0};
  snap.nMO = 2;
  snap.nExtMO = 2;
  snap.moOcc = {1.0, 1.0};
  snap.moSpin = {"Alpha", "Beta"};
  snap.largePrims.nPrimitives = 2;
  snap.largePrims.centerIndex0 = {0, 0};
  snap.largePrims.lxyz = {0, 0, 0, 0, 0, 0};
  snap.largePrims.exponents = {1.0, 2.0};
  snap.moPrimRe = {0.7, 0.1, 0.2, 0.8};
  snap.extMoPrimRe = snap.moPrimRe;
  snap.nRoots = 3;
  snap.nActive = 2;
  snap.activeIndices0 = {0, 1};
  snap.stateAverage = true;
  snap.saWeights = {0.25, 0.0, 0.75};
  snap.selectedStateId = 1;

  snap.oneRDMs = {
      RDM1Block{0, 0, 0, "CI_UNRELAXED", 2, {1.0, 0.0, 0.0, 1.0}, {}, "spin_summed"},
      RDM1Block{1, 1, 1, "CI_UNRELAXED", 2, {1.0, 0.0, 0.0, 1.0}, {}, "spin_summed"},
  };
  std::vector<double> twoRDM(16, 0.0);
  twoRDM[3] = 1.0;  // source P2[0,0,1,1]
  twoRDM[12] = 1.0; // source P2[1,1,0,0]
  snap.twoRDMs = {RDM2Block{1, 1, 2, "CI_UNRELAXED", "active_space", false, 2,
                            std::move(twoRDM), {}, "spin_summed"}};
  snap.stateIdentities.resize(3);
  for (int64_t stateId = 0; stateId < 3; ++stateId) {
    auto &state = snap.stateIdentities[static_cast<size_t>(stateId)];
    state.stateId = stateId;
    state.method = "CASSCF";
    state.densityKind = "CI_UNRELAXED";
    state.hasNativeRoot = true;
    state.nativeRoot = stateId;
    state.nativeRootIndexBase = 0;
    state.nativeRootResolved = true;
    state.spinSector = "N_alpha=1;N_beta=1";
    state.hasMultiplicity = true;
    state.multiplicity = 1;
    state.hasSpinProjection = true;
    state.spinProjection = 0.0;
    state.hasEnsembleId = true;
    state.ensembleId = 0;
    state.ensembleLabel = "ChronusQ state-averaged ensemble";
    state.hasEnsembleMember = true;
    state.ensembleMember = true;
    state.hasEnsembleWeight = true;
    state.ensembleWeight = snap.saWeights[static_cast<size_t>(stateId)];
    state.solved = true;
    state.converged = stateId != 2;
    state.selected = stateId == snap.selectedStateId;
    state.hasEnergy = stateId != 2;
    state.energyHartree = -1.0 - static_cast<double>(stateId) * 0.1;
    state.dataStatus = "symmetry/irrep unresolved: unavailable from ChronusQ state metadata";
  }
  snap.stateIdentities[0].links = {
      RDMBlockLink{0, 1, 1, "CI_UNRELAXED", "RDM_BLOCK"},
  };
  snap.stateIdentities[1].links = {
      RDMBlockLink{1, 1, 2, "CI_UNRELAXED", "RDM_BLOCK"},
      RDMBlockLink{2, 2, 1, "CI_UNRELAXED", "RDM_BLOCK"},
  };

  snap.rdmBasisRoots = {{"chronusq_electron_primitive_functions", 2}};
  RDMBasisMap orbitalMap;
  orbitalMap.basisId = "chronusq_electron_orbitals";
  orbitalMap.parentBasisId = "chronusq_electron_primitive_functions";
  orbitalMap.stateId = -1;
  orbitalMap.nParentFunctions = 2;
  orbitalMap.nFunctions = 2;
  orbitalMap.coefficientsReal = {0.7, 0.2, 0.1, 0.8};
  snap.rdmBasisMaps.push_back(orbitalMap);
  snap.rdmWfxOrbitalBasisId = "chronusq_electron_orbitals";
  RDMBasisMap activeMap;
  activeMap.basisId = "chronusq_electron_active_orbitals";
  activeMap.parentBasisId = "chronusq_electron_orbitals";
  activeMap.stateId = -1;
  activeMap.nParentFunctions = 2;
  activeMap.nFunctions = 2;
  activeMap.coefficientsReal = {1.0, 0.0, 0.0, 1.0};
  activeMap.activeToParent = {0, 1};
  snap.rdmBasisMaps.push_back(activeMap);
  snap.rdmCoverage = {
      RDMCoverage{0, 1, {"electron"}, "CI_UNRELAXED", "AVAILABLE", "state-specific one-RDM"},
      RDMCoverage{0, 2, {"electron", "electron"}, "CI_UNRELAXED", "NOT_EXPORTED", "no matching active 2-RDM"},
      RDMCoverage{1, 1, {"electron"}, "CI_UNRELAXED", "AVAILABLE", "state-specific one-RDM"},
      RDMCoverage{1, 2, {"electron", "electron"}, "CI_UNRELAXED", "ACTIVE_SPACE_ONLY", "active-space two-RDM"},
      RDMCoverage{2, 1, {"electron"}, "CI_UNRELAXED", "NOT_EXPORTED", "no state-specific one-RDM"},
      RDMCoverage{2, 2, {"electron", "electron"}, "CI_UNRELAXED", "NOT_EXPORTED", "no matching active 2-RDM"},
  };
  return snap;
}

} // namespace

TEST(AIM_EXPORT_STATE_CATALOG, certifies_only_a_matching_full_space_pair) {
  auto snap = makeSparseStateSnapshot();
  ASSERT_EQ(snap.twoRDMs.size(), 1u);
  auto &pair = snap.twoRDMs.front();
  EXPECT_TRUE(canReconstructScalarFullPair(snap, pair));
  EXPECT_FALSE(hasCertifiedSelectedScalarFullPair(snap));

  pair.fullSpaceReconstructionSupported = true;
  snap.fullPairReconstructionSupported = true;
  EXPECT_TRUE(hasCertifiedSelectedScalarFullPair(snap));
  snap.pairUnavailable = true;
  EXPECT_FALSE(hasCertifiedSelectedScalarFullPair(snap));

  auto malformed = pair;
  malformed.re[3] = 0.5;
  EXPECT_FALSE(canReconstructScalarFullPair(snap, malformed));
}

#if defined(CQ_ENABLE_AIM_WFX)
TEST(AIM_EXPORT_STATE_CATALOG, preserves_sparse_root_ids_weights_and_rank_local_links) {
  const std::string wfx = formatWfxString(makeSparseStateSnapshot());
  ASSERT_FALSE(wfx.empty());
  EXPECT_EQ(countTag(wfx, "<AIM State Identity Record>"), 3u);
  EXPECT_EQ(countTag(wfx, "<AIM RDM Tensor Block>"), 3u);
  EXPECT_NE(wfx.find("<AIM RDM State Catalog>"), std::string::npos);
  EXPECT_NE(wfx.find("<AIM RDM Coverage>"), std::string::npos);
  EXPECT_NE(wfx.find("<AIM RDM Source Axis Permutation>\n 0 2 1 3"), std::string::npos);

  const std::string root0 = stateRecord(wfx, 0);
  const std::string root1 = stateRecord(wfx, 1);
  const std::string root2 = stateRecord(wfx, 2);
  ASSERT_FALSE(root0.empty());
  ASSERT_FALSE(root1.empty());
  ASSERT_FALSE(root2.empty());
  EXPECT_NE(root1.find("<AIM Native Root>\n 1\n</AIM Native Root>"), std::string::npos);
  EXPECT_NE(root1.find("<AIM Native Root Index Base>\n 0\n</AIM Native Root Index Base>"), std::string::npos);
  EXPECT_NE(root1.find("<AIM Native Root Resolved>\n 1\n</AIM Native Root Resolved>"), std::string::npos);
  EXPECT_NE(root1.find("<AIM State Energy Hartree>\n -1.10000000000000009e+00"), std::string::npos);
  EXPECT_NE(root1.find("<AIM State Multiplicity>\n 1\n</AIM State Multiplicity>"), std::string::npos);
  EXPECT_NE(root1.find("<AIM State Spin Projection>"), std::string::npos);
  EXPECT_NE(root1.find("<AIM State Converged>\n 1"), std::string::npos);
  EXPECT_NE(root0.find("<AIM State Selected>\n 0"), std::string::npos);
  EXPECT_NE(root1.find("<AIM State Selected>\n 1"), std::string::npos);
  EXPECT_NE(root1.find("<AIM Ensemble Weight>\n 0.00000000000000000e+00"), std::string::npos);
  EXPECT_NE(root1.find("<AIM RDM Rank>\n 2"), std::string::npos);
  EXPECT_NE(root1.find("<AIM RDM Rank>\n 2\n</AIM RDM Rank>\n<AIM Density Kind>\n CI_UNRELAXED\n"
                       "</AIM Density Kind>\n<AIM WFX State Ordinal>\n 1"), std::string::npos);
  EXPECT_NE(root0.find("<AIM WFX State Ordinal>\n 1"), std::string::npos);
  EXPECT_NE(root1.find("<AIM WFX State Ordinal>\n 2"), std::string::npos);
  EXPECT_EQ(root2.find("<AIM WFX State Ordinal>"), std::string::npos);
  EXPECT_EQ(root2.find("<AIM RDM Rank>\n 2"), std::string::npos);
  EXPECT_NE(wfx.find("<AIM RDM Record ID>\n 2\n</AIM RDM Record ID>"), std::string::npos);
  EXPECT_NE(wfx.find("<AIM RDM Rank>\n 2\n</AIM RDM Rank>"), std::string::npos);
  EXPECT_NE(wfx.find("<AIM RDM Basis Scope>\n active_space"), std::string::npos);
  EXPECT_NE(wfx.find("<AIM RDM WFX Orbital Basis ID>\n chronusq_electron_orbitals"), std::string::npos);
  EXPECT_NE(wfx.find("<AIM RDM Spin Component Axis>\n spin_summed"), std::string::npos);
  EXPECT_NE(wfx.find("<AIM RDM Species Axis>\n electron"), std::string::npos);
  EXPECT_NE(wfx.find("<AIM RDM Has Expected Trace>\n 1"), std::string::npos);
  const size_t expectedTraceTag = wfx.find("<AIM RDM Expected Trace>\n");
  ASSERT_NE(expectedTraceTag, std::string::npos);
  EXPECT_NE(wfx.find("2.0000000000000000e+00", expectedTraceTag), std::string::npos);
  EXPECT_NE(wfx.find("<AIM RDM Has Trace>\n 1"), std::string::npos);
  EXPECT_EQ(countTag(wfx, "<AIM RDM Has Expected Trace>\n 0"), 0u);
  const std::string pairTensor = tensorRecord(wfx, 2);
  ASSERT_FALSE(pairTensor.empty());
  const auto pairTrace = realArrayValues(pairTensor, "AIM RDM Trace");
  const auto expectedPairTrace = realArrayValues(pairTensor, "AIM RDM Expected Trace");
  ASSERT_EQ(pairTrace.size(), 2u);
  ASSERT_EQ(expectedPairTrace.size(), 2u);
  EXPECT_DOUBLE_EQ(expectedPairTrace[0], 2.0);
  EXPECT_DOUBLE_EQ(expectedPairTrace[1], 0.0);
  EXPECT_DOUBLE_EQ(pairTrace[0], expectedPairTrace[0]);
  EXPECT_DOUBLE_EQ(pairTrace[1], expectedPairTrace[1]);
  EXPECT_EQ(wfx.find("<AIM RDM WFX Orbital Basis ID>\n chronusq_electron_primitive_functions"), std::string::npos);
  EXPECT_EQ(root1.find("<AIM State Symmetry>"), std::string::npos);
  EXPECT_NE(root1.find("symmetry/irrep unresolved"), std::string::npos);
}
TEST(AIM_EXPORT_STATE_CATALOG, bounds_state_text_to_the_aim_field_capacity_in_wfx) {
  auto snap = makeSparseStateSnapshot();
  ASSERT_FALSE(snap.stateIdentities.empty());
  const int64_t id = snap.stateIdentities.front().stateId;
  const std::string tooLong(300, 'x');
  snap.stateIdentities.front().dataStatus = tooLong;
  snap.stateIdentities.front().label = tooLong;
  snap.stateIdentities.front().spinSector = tooLong;
  const std::string record = stateRecord(formatWfxString(snap), id);
  ASSERT_FALSE(record.empty());
  for (const char *tag : {"AIM State Data Status", "AIM State Label", "AIM State Spin Sector"}) {
    const std::string open = std::string("<") + tag + ">\n ";
    const size_t begin = record.find(open);
    ASSERT_NE(begin, std::string::npos) << tag;
    const size_t value = begin + open.size();
    const size_t end = record.find('\n', value);
    ASSERT_NE(end, std::string::npos) << tag;
    EXPECT_EQ(end - value, kStateTextCap - 1u) << tag;
  }
}

#endif

#if defined(CQ_ENABLE_AIM_H5)
TEST(AIM_EXPORT_STATE_CATALOG, writes_matching_state_and_tensor_links_to_aimh5) {
  const std::string path =
      (std::filesystem::current_path() / "aim_export_state_catalog.aimh5").string();
  std::error_code removeError;
  std::filesystem::remove(path, removeError);
  struct RemoveFile {
    std::string path;
    ~RemoveFile() {
      std::error_code ignored;
      std::filesystem::remove(path, ignored);
    }
  } cleanup{path};

  ASSERT_TRUE(writeH5File(path, makeSparseStateSnapshot()));
  H5Handle file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  ASSERT_GE(file.id, 0);

  H5Handle state(H5Gopen2(file.id,
      "/rdm/state_catalog/state_00000000000000000001", H5P_DEFAULT), H5Gclose);
  ASSERT_GE(state.id, 0);
  int64_t stateId = -1;
  int32_t selected = 0;
  ASSERT_TRUE(readH5Scalar(state.id, "state_id", H5T_NATIVE_INT64, stateId));
  ASSERT_TRUE(readH5Scalar(state.id, "selected", H5T_NATIVE_INT32, selected));
  EXPECT_EQ(stateId, 1);
  EXPECT_EQ(selected, 1);

  H5Handle links(H5Gopen2(state.id, "links", H5P_DEFAULT), H5Gclose);
  ASSERT_GE(links.id, 0);
  int64_t linkCount = -1;
  ASSERT_TRUE(readH5I64Attribute(links.id, "record_count", linkCount));
  EXPECT_EQ(linkCount, 2);
  H5Handle rankTwoLink(H5Gopen2(links.id, "link_00000000000000000001", H5P_DEFAULT), H5Gclose);
  ASSERT_GE(rankTwoLink.id, 0);
  int64_t linkedStateId = -1;
  int64_t linkedRecordId = -1;
  int64_t linkedRank = -1;
  int32_t linkedOrdinal = -1;
  ASSERT_TRUE(readH5Scalar(rankTwoLink.id, "state_id", H5T_NATIVE_INT64, linkedStateId));
  ASSERT_TRUE(readH5Scalar(rankTwoLink.id, "record_id", H5T_NATIVE_INT64, linkedRecordId));
  ASSERT_TRUE(readH5Scalar(rankTwoLink.id, "rank", H5T_NATIVE_INT64, linkedRank));
  ASSERT_TRUE(readH5Scalar(rankTwoLink.id, "wfx_ordinal", H5T_NATIVE_INT32, linkedOrdinal));
  EXPECT_EQ(linkedStateId, 1);
  EXPECT_EQ(linkedRecordId, 2);
  EXPECT_EQ(linkedRank, 2);
  EXPECT_EQ(linkedOrdinal, 1);

  H5Handle rankOneLink(H5Gopen2(links.id, "link_00000000000000000000", H5P_DEFAULT), H5Gclose);
  ASSERT_GE(rankOneLink.id, 0);
  int32_t rankOneOrdinal = -1;
  ASSERT_TRUE(readH5Scalar(rankOneLink.id, "wfx_ordinal", H5T_NATIVE_INT32, rankOneOrdinal));
  EXPECT_EQ(rankOneOrdinal, 2);

  H5Handle tensor(H5Gopen2(file.id,
      "/rdm/tensors/record_00000000000000000002", H5P_DEFAULT), H5Gclose);
  ASSERT_GE(tensor.id, 0);
  int64_t tensorStateId = -1;
  int64_t tensorRank = -1;
  int32_t hasExpectedTrace = 0;
  int32_t traceVerified = 0;
  double traceReal = 0.0, expectedTraceReal = 0.0;
  ASSERT_TRUE(readH5Scalar(tensor.id, "bra_state_id", H5T_NATIVE_INT64, tensorStateId));
  ASSERT_TRUE(readH5Scalar(tensor.id, "rank", H5T_NATIVE_INT64, tensorRank));
  ASSERT_TRUE(readH5Scalar(tensor.id, "has_expected_trace", H5T_NATIVE_INT32, hasExpectedTrace));
  ASSERT_TRUE(readH5Scalar(tensor.id, "trace_verified", H5T_NATIVE_INT32, traceVerified));
  ASSERT_TRUE(readH5Scalar(tensor.id, "trace_real", H5T_NATIVE_DOUBLE, traceReal));
  ASSERT_TRUE(readH5Scalar(tensor.id, "expected_trace_real", H5T_NATIVE_DOUBLE, expectedTraceReal));
  EXPECT_EQ(tensorStateId, 1);
  EXPECT_EQ(tensorRank, 2);
  EXPECT_EQ(hasExpectedTrace, 1);
  EXPECT_EQ(traceVerified, 1);
  EXPECT_DOUBLE_EQ(traceReal, 2.0);
  EXPECT_DOUBLE_EQ(expectedTraceReal, 2.0);

  H5Handle axis(H5Gopen2(tensor.id, "axis_00000000000000000000", H5P_DEFAULT), H5Gclose);
  ASSERT_GE(axis.id, 0);
  std::string basisId;
  ASSERT_TRUE(readH5String(axis.id, "basis_id", basisId));
  EXPECT_EQ(basisId, "chronusq_electron_active_orbitals");
}

TEST(AIM_EXPORT_STATE_CATALOG, bounds_state_text_to_the_aim_field_capacity_in_aimh5) {
  const std::string path =
      (std::filesystem::current_path() / "aim_export_state_text_bound.aimh5").string();
  std::error_code removeError;
  std::filesystem::remove(path, removeError);
  struct RemoveFile {
    std::string path;
    ~RemoveFile() {
      std::error_code ignored;
      std::filesystem::remove(path, ignored);
    }
  } cleanup{path};

  auto snap = makeSparseStateSnapshot();
  ASSERT_FALSE(snap.stateIdentities.empty());
  const int64_t id = snap.stateIdentities.front().stateId;
  snap.stateIdentities.front().dataStatus = std::string(300, 'x');
  snap.stateIdentities.front().label = std::string(300, 'y');
  ASSERT_TRUE(writeH5File(path, snap));
  H5Handle file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  ASSERT_GE(file.id, 0);
  char name[96];
  std::snprintf(name, sizeof(name), "/rdm/state_catalog/state_%020lld", static_cast<long long>(id));
  H5Handle state(H5Gopen2(file.id, name, H5P_DEFAULT), H5Gclose);
  ASSERT_GE(state.id, 0);
  std::string status, label;
  ASSERT_TRUE(readH5String(state.id, "data_status", status));
  ASSERT_TRUE(readH5String(state.id, "label", label));
  EXPECT_EQ(status.size(), kStateTextCap - 1u);
  EXPECT_EQ(label.size(), kStateTextCap - 1u);
}
#endif
