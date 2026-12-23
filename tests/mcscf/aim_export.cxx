/*
 *  This file is part of the Chronus Quantum (ChronusQ) software package
 *
 *  Copyright (C) 2014-2026 Li Research Group (University of Washington)
 *  Copyright (C) 2026 Eric C. Brown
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
#include <dft.hpp>
#include <gauxcutils.hpp>
#include "../../src/aim/aim_native_operator.hpp"
#include "../../src/aim/aim_pair_reconstruction.hpp"
#include "../../src/aim/aim_wfx_natural_orbitals.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <memmanager.hpp>
#include <numeric>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#if defined(CQ_ENABLE_AIM_H5)
#include <hdf5.h>
#endif
#if defined(CQ_ENABLE_AIM_DIRECT)
#include "../../src/aim/aim.h"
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
    state.symmetry = "A";
    state.dataStatus = "no point-group symmetry used: every root is irrep A of C1";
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

TEST(AIM_EXPORT_STATE_CATALOG, scalar_natural_orbitals_reconstruct_the_selected_rdm_at_probes) {
  constexpr size_t nAO = 3;
  constexpr size_t nPrimitive = 4;
  constexpr size_t nReferenceMO = 3;
  constexpr size_t nInactive = 1;
  constexpr size_t nActive = 2;
  const std::vector<dcomplex> referenceAO = {
      1.0, 0.0, 0.0,
      0.0, 1.0, 0.0,
      0.0, 0.0, 1.0,
  };
  const std::vector<dcomplex> referenceOverlap = {
      1.0, 0.0, 0.0,
      0.0, 1.0, 0.0,
      0.0, 0.0, 1.0,
  };
  const std::vector<dcomplex> referencePrimitive = {
      1.0, 0.0, 0.0, 0.0,
      0.0, 1.0, 0.0, 0.0,
      0.0, 0.0, 1.0, 1.0,
  };
  const std::vector<dcomplex> selectedRDM = {
      0.75, dcomplex(3.7e-6, -2.1e-6),
      dcomplex(3.7e-6, 2.1e-6), 0.25,
  };
  ScalarNaturalOrbitals natural;
  ASSERT_TRUE(makeScalarNaturalOrbitals(
      nAO, nPrimitive, nReferenceMO, nInactive, nActive, 1.0,
      referenceAO, referenceOverlap, referencePrimitive, selectedRDM, natural));
  ASSERT_EQ(natural.occupations.size(), nInactive + nActive);
  EXPECT_DOUBLE_EQ(natural.occupations[0], 2.0);
  EXPECT_GT(natural.occupations[1], natural.occupations[2]);
  EXPECT_LE(natural.maxAODensityResidual, 1.0e-10);

  std::vector<dcomplex> nativeAO(nAO * nAO, 0.0);
  std::vector<dcomplex> naturalAO(nAO * nAO, 0.0);
  std::vector<dcomplex> diagonalOnlyAO(nAO * nAO, 0.0);
  for (size_t mu = 0; mu < nAO; ++mu)
    for (size_t nu = 0; nu < nAO; ++nu) {
      for (size_t p = 0; p < nInactive + nActive; ++p)
        for (size_t q = 0; q < nInactive + nActive; ++q) {
          dcomplex densityMO = 0.0;
          dcomplex diagonalDensityMO = 0.0;
          if (p == q && p < nInactive) densityMO = 2.0;
          else if (p >= nInactive && q >= nInactive)
            densityMO = selectedRDM[(p - nInactive) + (q - nInactive) * nActive];
          if (p == q && p < nInactive) diagonalDensityMO = 2.0;
          else if (p == q && p >= nInactive)
            diagonalDensityMO = selectedRDM[(p - nInactive) + (q - nInactive) * nActive];
          nativeAO[mu + nu * nAO] += referenceAO[mu + p * nAO] * densityMO *
              std::conj(referenceAO[nu + q * nAO]);
          diagonalOnlyAO[mu + nu * nAO] += referenceAO[mu + p * nAO] * diagonalDensityMO *
              std::conj(referenceAO[nu + q * nAO]);
        }
      for (size_t k = 0; k < natural.occupations.size(); ++k)
        naturalAO[mu + nu * nAO] += natural.aoCoefficients[mu + k * nAO] *
            natural.occupations[k] * std::conj(natural.aoCoefficients[nu + k * nAO]);
      EXPECT_NEAR(std::abs(nativeAO[mu + nu * nAO] - naturalAO[mu + nu * nAO]), 0.0, 1.0e-10);
    }
  double diagonalOnlyResidual = 0.0;
  for (size_t i = 0; i < nAO * nAO; ++i)
    diagonalOnlyResidual = std::max(diagonalOnlyResidual, std::abs(nativeAO[i] - diagonalOnlyAO[i]));
  EXPECT_GT(diagonalOnlyResidual, 1.0e-6);

  const std::array<dcomplex, nAO> probe = {dcomplex(0.4, 0.1), dcomplex(-0.8, 0.2), 1.1};
  dcomplex nativeDensity = 0.0;
  dcomplex naturalDensity = 0.0;
  for (size_t mu = 0; mu < nAO; ++mu)
    for (size_t nu = 0; nu < nAO; ++nu) {
      nativeDensity += probe[mu] * nativeAO[mu + nu * nAO] * std::conj(probe[nu]);
      naturalDensity += probe[mu] * naturalAO[mu + nu * nAO] * std::conj(probe[nu]);
    }
  EXPECT_NEAR(std::abs(nativeDensity - naturalDensity), 0.0, 1.0e-10);

  const std::vector<dcomplex> degenerateRDM = {0.5, 0.0, 0.0, 0.5};
  ScalarNaturalOrbitals degenerate;
  ASSERT_TRUE(makeScalarNaturalOrbitals(
      nAO, nPrimitive, nReferenceMO, nInactive, nActive, 1.0,
      referenceAO, referenceOverlap, referencePrimitive, degenerateRDM, degenerate));
  EXPECT_DOUBLE_EQ(degenerate.occupations[1], 0.5);
  EXPECT_DOUBLE_EQ(degenerate.occupations[2], 0.5);
  EXPECT_LE(degenerate.maxAODensityResidual, 1.0e-10);

  auto nonHermitianRDM = selectedRDM;
  nonHermitianRDM[1] += 1.0e-4;
  ScalarNaturalOrbitals rejected;
  EXPECT_FALSE(makeScalarNaturalOrbitals(
      nAO, nPrimitive, nReferenceMO, nInactive, nActive, 1.0,
      referenceAO, referenceOverlap, referencePrimitive, nonHermitianRDM, rejected));
}

TEST(AIM_EXPORT_STATE_CATALOG, rohf_triplet_scalar_rdm_produces_fractional_natural_orbitals) {
  constexpr size_t nAO = 7;
  constexpr size_t nPrimitive = 7;
  constexpr size_t nReferenceMO = 7;
  constexpr size_t nActive = 7;
  std::vector<dcomplex> referenceAO(nAO * nReferenceMO, 0.0);
  std::vector<dcomplex> betaReferenceAO(nAO * nReferenceMO, 0.0);
  std::vector<dcomplex> referenceOverlap(nAO * nAO, 0.0);
  std::vector<dcomplex> referencePrimitive(nPrimitive * nReferenceMO, 0.0);
  for (size_t p = 0; p < nReferenceMO; ++p) {
    referenceAO[p + p * nAO] = 1.0;
    betaReferenceAO[p + p * nAO] = 1.0;
    referenceOverlap[p + p * nAO] = 1.0;
    referencePrimitive[p + p * nPrimitive] = 1.0;
  }
  ASSERT_TRUE(haveSharedSpatialReferenceOrbitals(
      nAO, nReferenceMO, referenceAO, betaReferenceAO));

  // A spin-summed pure two-electron triplet 1-RDM: trace 2, pair-degenerate
  // fractional natural occupations below one, and a complex off-diagonal element.
  std::vector<dcomplex> selectedRDM(nActive * nActive, 0.0);
  selectedRDM[0] = 0.50;
  selectedRDM[0 + 2 * nActive] = dcomplex(0.0, 0.30);
  selectedRDM[2 + 0 * nActive] = dcomplex(0.0, -0.30);
  selectedRDM[1 + 1 * nActive] = 0.80;
  selectedRDM[2 + 2 * nActive] = 0.50;
  selectedRDM[3 + 3 * nActive] = 0.20;

  ScalarNaturalOrbitals natural;
  ASSERT_TRUE(makeScalarNaturalOrbitals(
      nAO, nPrimitive, nReferenceMO, 0, nActive, 2.0, referenceAO,
      referenceOverlap, referencePrimitive, selectedRDM, natural));
  ASSERT_EQ(natural.occupations.size(), nActive);
  EXPECT_NEAR(std::accumulate(natural.occupations.begin(), natural.occupations.end(), 0.0),
              2.0, 1.0e-12);
  EXPECT_GT(natural.occupations.front(), 0.0);
  EXPECT_LT(natural.occupations.front(), 1.0);
  EXPECT_LE(natural.maxAODensityResidual, 1.0e-10);

  double maxAODensityDifference = 0.0;
  for (size_t mu = 0; mu < nAO; ++mu)
    for (size_t nu = 0; nu < nAO; ++nu) {
      dcomplex selectedDensity = 0.0;
      dcomplex naturalDensity = 0.0;
      for (size_t p = 0; p < nActive; ++p)
        for (size_t q = 0; q < nActive; ++q)
          selectedDensity += referenceAO[mu + p * nAO] * selectedRDM[p + q * nActive] *
              std::conj(referenceAO[nu + q * nAO]);
      for (size_t k = 0; k < nActive; ++k)
        naturalDensity += natural.aoCoefficients[mu + k * nAO] * natural.occupations[k] *
            std::conj(natural.aoCoefficients[nu + k * nAO]);
      maxAODensityDifference = std::max(maxAODensityDifference,
                                         std::abs(selectedDensity - naturalDensity));
    }
  EXPECT_LE(maxAODensityDifference, 1.0e-10);

  betaReferenceAO[0] = 0.01;
  EXPECT_FALSE(haveSharedSpatialReferenceOrbitals(
      nAO, nReferenceMO, referenceAO, betaReferenceAO));
  std::fill(referenceOverlap.begin(), referenceOverlap.end(), 0.0);
  EXPECT_FALSE(makeScalarNaturalOrbitals(
      nAO, nPrimitive, nReferenceMO, 0, nActive, 2.0, referenceAO,
      referenceOverlap, referencePrimitive, selectedRDM, natural));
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
  EXPECT_NE(root1.find("<AIM State Symmetry>\n A\n</AIM State Symmetry>"), std::string::npos);
  EXPECT_NE(root1.find("irrep A of C1"), std::string::npos);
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

// ---------------------------------------------------------------------------------------
// Native two-electron operator description and native energy manifest
// ---------------------------------------------------------------------------------------

namespace {

using ChronusQ::APPROXIMATION_TYPE_4C;
using ChronusQ::ATOMIC_X2C_TYPE;
using ChronusQ::DKS_TYPE;
using ChronusQ::HamiltonianOptions;
using ChronusQ::SNSO_TYPE;
using ChronusQ::TYPE_4C;
using ChronusQ::X2C_TYPE;

// The options the input parser builds. Like the parser, derive SpinFree: it is true when no
// two-electron term beyond the bare Coulomb one is active.
HamiltonianOptions fourComponentDeck(bool dirac, bool ssss, bool gaunt, bool gauge) {
  HamiltonianOptions h;
  h.DiracCoulomb = dirac;
  h.DiracCoulombSSSS = ssss;
  h.Gaunt = gaunt;
  h.Gauge = gauge;
  h.SpinFree = !(dirac || ssss || gaunt || gauge);
  return h;
}

using Classes = std::array<int32_t, 4>;

void expectExactOperator(const HamiltonianOptions &h, const char *label, const Classes &classes,
                         const char *what) {
  const FourComponentOperator op = describeFourComponentOperator(h);
  EXPECT_EQ(op.label, label) << what;
  ASSERT_TRUE(op.record.present) << what << ": " << op.record.withheldReason;
  EXPECT_EQ(op.record.classes, classes) << what;
  EXPECT_EQ(op.record.smallSmallModel, "NONE") << what;
}

void expectWithheldOperator(const HamiltonianOptions &h, const char *label, const char *what) {
  const FourComponentOperator op = describeFourComponentOperator(h);
  EXPECT_EQ(op.label, label) << what;
  EXPECT_FALSE(op.record.present) << what;
  EXPECT_FALSE(op.record.withheldReason.empty()) << what;
}

std::string between(const std::string &text, const std::string &open, const std::string &close) {
  const size_t begin = text.find(open);
  if (begin == std::string::npos) return {};
  const size_t end = text.find(close, begin + open.size());
  if (end == std::string::npos) return {};
  return text.substr(begin + open.size(), end - begin - open.size());
}

NativeEnergyManifest waterLikeManifest() {
  return makeNativeEnergyManifest(
      "SCF",
      {{"nuclear_repulsion", 9.25}, {"one_electron", -123.5}, {"two_electron", 38.5},
       {"exchange_correlation", 0.0}},
      9.25 - 123.5 + 38.5);
}

} // namespace

TEST(AIM_EXPORT_NATIVE_OPERATOR, describes_the_integral_classes_each_four_component_deck_keeps) {
  expectExactOperator(fourComponentDeck(false, false, false, false), "4C-DC", {1, 0, 0, 0},
                      "bare Coulomb (LL|LL) only, for which ChronusQ sets the derived spin-free flag");
  expectExactOperator(fourComponentDeck(true, false, false, false), "4C-DC", {1, 1, 0, 0},
                      "Dirac-Coulomb without (SS|SS)");
  expectExactOperator(fourComponentDeck(true, true, false, false), "4C-DC", {1, 1, 1, 0},
                      "Dirac-Coulomb with (SS|SS)");
  expectExactOperator(fourComponentDeck(true, true, true, false), "4C-DCG", {1, 1, 1, 1},
                      "Dirac-Coulomb-Gaunt");
  expectExactOperator(fourComponentDeck(true, false, true, false), "4C-DCG", {1, 1, 0, 1},
                      "Dirac-Coulomb-Gaunt without (SS|SS)");
  expectExactOperator(fourComponentDeck(true, true, true, true), "4C-DCB", {1, 1, 1, 1},
                      "Dirac-Coulomb-Breit");
  expectExactOperator(fourComponentDeck(false, true, false, false), "4C-DC", {1, 0, 1, 0},
                      "(SS|SS) without (LL|SS): described as it is");
}

TEST(AIM_EXPORT_NATIVE_OPERATOR, withholds_the_description_of_operators_the_four_flags_cannot_express) {
  expectWithheldOperator(fourComponentDeck(true, true, false, true), "4C-OTHER", "gauge term without Gaunt");

  HamiltonianOptions spinFree = fourComponentDeck(true, true, false, false);
  spinFree.SpinFree = true;
  expectWithheldOperator(spinFree, "4C-OTHER", "spin-free option next to unreduced terms");
  spinFree.BareCoulomb = false;
  expectWithheldOperator(spinFree, "SF-DYALL", "spin-free Dyall form keeps its label");

  HamiltonianOptions noBare = fourComponentDeck(true, true, false, false);
  noBare.BareCoulomb = false;
  expectWithheldOperator(noBare, "4C-OTHER", "no bare (LL|LL) term");

  HamiltonianOptions part = fourComponentDeck(true, true, false, false);
  part.DiracCoulombType = TYPE_4C::SpinFree;
  expectWithheldOperator(part, "4C-OTHER", "spin-free part of (LL|SS)");

  HamiltonianOptions approx = fourComponentDeck(true, true, false, false);
  approx.DiracCoulombApproximationType = APPROXIMATION_TYPE_4C::AtomicMeanField;
  expectWithheldOperator(approx, "4C-OTHER", "atomic-mean-field (LL|SS)");

  HamiltonianOptions ssApprox = fourComponentDeck(true, true, false, false);
  ssApprox.SSSSApproximationType = APPROXIMATION_TYPE_4C::TwoCenter;
  expectWithheldOperator(ssApprox, "4C-OTHER", "two-center (SS|SS)");

  HamiltonianOptions gauntApprox = fourComponentDeck(true, true, true, false);
  gauntApprox.GauntApproximationType = APPROXIMATION_TYPE_4C::ThreeCenter;
  expectWithheldOperator(gauntApprox, "4C-OTHER", "three-center Gaunt");

  HamiltonianOptions scaled = fourComponentDeck(true, true, true, false);
  scaled.GauntScale = 0.5;
  expectWithheldOperator(scaled, "4C-OTHER", "scaled Gaunt");

  HamiltonianOptions gaugeType = fourComponentDeck(true, true, true, true);
  gaugeType.GaugeType = TYPE_4C::SpinDependent;
  expectWithheldOperator(gaugeType, "4C-OTHER", "spin-dependent gauge term");

  HamiltonianOptions oneCenterK = fourComponentDeck(true, true, false, false);
  oneCenterK.oneCenterK = true;
  expectWithheldOperator(oneCenterK, "4C-OTHER", "one-center exchange");

  HamiltonianOptions dks = fourComponentDeck(true, true, true, false);
  dks.dksType = DKS_TYPE::FULL;
  expectWithheldOperator(dks, "4C-DCG", "Kohn-Sham keeps the legacy label and has no class description");
}

// X2CTYPE=SPINFREE on a four-component reference clears OneESpinOrbit and keeps OneEScalarRelativity;
// the parser then resets x2cType to OFF, so only the two one-electron flags show the operator.
static HamiltonianOptions spinFreeOneElectronDeck(bool dirac, bool ssss, bool gaunt, bool gauge) {
  HamiltonianOptions h = fourComponentDeck(dirac, ssss, gaunt, gauge);
  h.OneEScalarRelativity = true;
  h.OneESpinOrbit = false;
  h.x2cType = ChronusQ::X2C_TYPE::OFF;
  return h;
}

TEST(AIM_EXPORT_NATIVE_OPERATOR, labels_the_spin_free_one_electron_operator_and_withholds_its_energy) {
  // The full Dirac one-electron operator, as the parser builds it for a four-component reference.
  HamiltonianOptions dirac = fourComponentDeck(true, true, false, false);
  dirac.OneEScalarRelativity = true;
  dirac.OneESpinOrbit = true;
  EXPECT_FALSE(spinFreeFourComponentOneElectronOperator(dirac));
  EXPECT_TRUE(nonStandardFourComponentOneElectronOperator(dirac).empty());
  expectExactOperator(dirac, "4C-DC", {1, 1, 1, 0}, "full Dirac one-electron operator keeps its class record");

  // A nonrelativistic one-component deck has both flags clear and is not the spin-free Dirac operator.
  HamiltonianOptions oneComponent = fourComponentDeck(false, false, false, false);
  oneComponent.OneEScalarRelativity = false;
  oneComponent.OneESpinOrbit = false;
  EXPECT_FALSE(spinFreeFourComponentOneElectronOperator(oneComponent));

  // Spin-free one-electron operator with the complete two-electron terms: not Dirac-Coulomb.
  HamiltonianOptions fullTwoElectron = spinFreeOneElectronDeck(true, true, false, false);
  EXPECT_TRUE(spinFreeFourComponentOneElectronOperator(fullTwoElectron));
  expectWithheldOperator(fullTwoElectron, "4C-OTHER", "spin-free one-electron operator, full two-electron terms");
  EXPECT_NE(describeFourComponentOperator(fullTwoElectron).record.withheldReason.find(
                "spin-free one-electron operator"), std::string::npos);
  const std::string manifestReason = nonStandardFourComponentOneElectronOperator(fullTwoElectron);
  EXPECT_NE(manifestReason.find("spin-free one-electron operator"), std::string::npos);
  EXPECT_NE(manifestReason.find("X2CTYPE=SPINFREE"), std::string::npos);

  // The U90+ decks: spin-free one-electron operator and spin-free two-electron terms.
  HamiltonianOptions u90 = spinFreeOneElectronDeck(true, true, false, false);
  u90.SpinFree = true;
  u90.DiracCoulombType = TYPE_4C::SpinFree;
  u90.SSSSType = TYPE_4C::SpinFree;
  expectWithheldOperator(u90, "4C-OTHER", "spin-free one- and two-electron terms");
  const std::string reasons = describeFourComponentOperator(u90).record.withheldReason;
  EXPECT_NE(reasons.find("spin-free one-electron operator"), std::string::npos);

  // The spin-free Dyall form keeps its label, and a Kohn-Sham state loses the legacy label only
  // because of the one-electron operator.
  HamiltonianOptions dyall = spinFreeOneElectronDeck(true, true, false, false);
  dyall.SpinFree = true;
  dyall.BareCoulomb = false;
  expectWithheldOperator(dyall, "SF-DYALL", "spin-free Dyall form keeps its label");
  HamiltonianOptions dksSpinFree = spinFreeOneElectronDeck(true, true, true, false);
  dksSpinFree.dksType = DKS_TYPE::FULL;
  expectWithheldOperator(dksSpinFree, "4C-OTHER", "Kohn-Sham state with a spin-free one-electron operator");
  HamiltonianOptions dksFull = fourComponentDeck(true, true, true, false);
  dksFull.dksType = DKS_TYPE::FULL;
  dksFull.OneEScalarRelativity = true;
  dksFull.OneESpinOrbit = true;
  expectWithheldOperator(dksFull, "4C-DCG", "Kohn-Sham state with the full operator keeps the legacy label");

  // The scalar and X2C reasons of nonStandardOneElectronOperator are untouched by the four-component test.
  EXPECT_TRUE(nonStandardOneElectronOperator(u90).empty());
}

TEST(AIM_EXPORT_NATIVE_OPERATOR, builds_the_energy_manifest_only_from_terms_that_add_up) {
  const NativeEnergyManifest m = waterLikeManifest();
  ASSERT_TRUE(m.present) << m.withheldReason;
  EXPECT_EQ(m.state, "SCF");
  EXPECT_EQ(m.identity,
            "total = nuclear_repulsion + one_electron + two_electron + exchange_correlation");
  ASSERT_EQ(m.terms.size(), 5u);
  EXPECT_EQ(m.terms[0].name, "total");
  EXPECT_DOUBLE_EQ(m.terms[0].value, 9.25 - 123.5 + 38.5);
  EXPECT_EQ(m.terms[1].name, "nuclear_repulsion");
  EXPECT_EQ(m.terms[4].name, "exchange_correlation");

  const auto reject = [](const std::string &state, std::vector<NativeEnergyTerm> parts, double total,
                         const char *what) {
    const NativeEnergyManifest r = makeNativeEnergyManifest(state, parts, total);
    EXPECT_FALSE(r.present) << what;
    EXPECT_TRUE(r.terms.empty()) << what;
    EXPECT_FALSE(r.withheldReason.empty()) << what;
  };
  reject("SCF", {{"a", 1.0}, {"b", 2.0}}, 3.1, "terms that do not add up to the total");
  reject("SCF", {{"a", 1.0}, {"b", std::nan("")}}, 3.0, "a term that is not finite");
  reject("SCF", {{"a", 1.0}, {"b", 2.0}}, std::nan(""), "a total that is not finite");
  reject("SCF", {{"a b", 3.0}}, 3.0, "a name with a blank");
  reject("SCF", {{"", 3.0}}, 3.0, "an empty name");
  reject("SCF", {{"total", 3.0}}, 3.0, "a term called total");
  reject("SCF", {{std::string(32, 'n'), 3.0}}, 3.0, "a name that does not fit AIM's 31 bytes");
  reject("SCF", {}, 0.0, "no terms");
  reject("", {{"a", 3.0}}, 3.0, "an empty state label");
  reject("two words", {{"a", 3.0}}, 3.0, "a state label with a blank");
  reject(std::string(32, 's'), {{"a", 3.0}}, 3.0, "a state label that does not fit AIM's 31 bytes");

  std::vector<NativeEnergyTerm> tooMany(32, NativeEnergyTerm{"t", 0.0});
  for (size_t i = 0; i < tooMany.size(); ++i) tooMany[i].name = "t" + std::to_string(i);
  reject("SCF", tooMany, 0.0, "more terms than AIM keeps");

  const NativeEnergyManifest tight = makeNativeEnergyManifest(
      "SCF", {{"a", 1.0}, {"b", 2.0 + 5.0e-11}}, 3.0);
  EXPECT_TRUE(tight.present) << "a 5e-11 hartree discrepancy is below the 1e-10 agreement";
}

#if defined(CQ_ENABLE_AIM_WFX)
TEST(AIM_EXPORT_NATIVE_OPERATOR, writes_the_descriptor_and_manifest_in_the_wfx) {
  auto snap = makeSparseStateSnapshot();
  snap.isSpinor = true;
  snap.isFourComp = true;
  snap.relHamiltonian = "4C-DCG";
  snap.nuclearChargeModel = "GAUSSIAN";
  snap.nativeOperator.present = true;
  snap.nativeOperator.classes = {1, 1, 0, 1};
  snap.nativeEnergy = waterLikeManifest();
  const std::string wfx = formatWfxString(snap);

  EXPECT_EQ(countTag(wfx, "<AIM Two-Electron Integral Classes>"), 1u);
  EXPECT_EQ(between(wfx, "<AIM Two-Electron Integral Classes>\n", "\n</AIM Two-Electron Integral Classes>"),
            " 1 1 0 1");
  EXPECT_EQ(between(wfx, "<AIM Small-Small Model>\n", "\n</AIM Small-Small Model>"), " NONE");

  ASSERT_EQ(countTag(wfx, "<AIM Native Energy Terms>"), 1u);
  const std::string terms = between(wfx, "<AIM Native Energy Terms>\n", "</AIM Native Energy Terms>");
  EXPECT_EQ(terms.rfind(" STATE SCF\n IDENTITY total = nuclear_repulsion + one_electron + two_electron"
                        " + exchange_correlation\n total ", 0), 0u) << terms;
  double sum = 0.0, total = 0.0;
  std::istringstream lines(terms);
  std::string line;
  while (std::getline(lines, line)) {
    std::istringstream fields(line);
    std::string name;
    double value = 0.0;
    if (!(fields >> name) || name == "STATE" || name == "IDENTITY") continue;
    ASSERT_TRUE(static_cast<bool>(fields >> value)) << line;
    if (name == "total") total = value;
    else sum += value;
  }
  EXPECT_NEAR(total, sum, 1.0e-12);
  EXPECT_NEAR(total, -75.75, 1.0e-12);

  // The exported state's energy is the one of the selected state record.
  const auto energy = realArrayValues(wfx, "Energy = T + Vne + Vee + Vnn");
  ASSERT_EQ(energy.size(), 1u);
  EXPECT_DOUBLE_EQ(energy[0], -1.1);

  // The manifest precedes the relativistic block and the operator description follows the label.
  EXPECT_LT(wfx.find("<AIM Native Energy Terms>"), wfx.find("<Relativistic Hamiltonian>"));
  EXPECT_LT(wfx.find("</Relativistic Hamiltonian>"), wfx.find("<AIM Two-Electron Integral Classes>"));
}

TEST(AIM_EXPORT_NATIVE_OPERATOR, spinor_files_carry_both_extended_wfx_version_tags) {
  auto snap = makeSparseStateSnapshot();
  const std::string scalar = formatWfxString(snap);
  EXPECT_NE(scalar.find("<AIM Extended WFX Version>"), std::string::npos);
  EXPECT_EQ(scalar.find("<PGA Extended WFX Version>"), std::string::npos);
  snap.isSpinor = true;
  snap.isFourComp = true;
  const std::string spinor = formatWfxString(snap);
  EXPECT_NE(spinor.find("<AIM Extended WFX Version>\n AIM-WFX-3.0  ChronusQ\n"), std::string::npos)
      << "the basis-shell archive and the state catalog require the AIM tag";
  EXPECT_NE(spinor.find("<PGA Extended WFX Version>\n PGA-WFX-2.0  ChronusQ\n"), std::string::npos);
}

TEST(AIM_EXPORT_NATIVE_OPERATOR, writes_nothing_where_no_description_or_manifest_exists) {
  auto snap = makeSparseStateSnapshot();
  snap.isSpinor = true;
  snap.isFourComp = true;
  snap.relHamiltonian = "4C-OTHER";
  snap.nativeOperator.withheldReason = "partial or approximated (LL|SS)";
  snap.nativeEnergy.withheldReason = "time-dependent frame";
  const std::string wfx = formatWfxString(snap);
  EXPECT_EQ(wfx.find("<AIM Two-Electron Integral Classes>"), std::string::npos);
  EXPECT_EQ(wfx.find("<AIM Small-Small Model>"), std::string::npos);
  EXPECT_EQ(wfx.find("<AIM Native Energy Terms>"), std::string::npos);
  EXPECT_EQ(wfx.find("<AIM Two-Electron Approximation>"), std::string::npos);
  EXPECT_NE(wfx.find("<Relativistic Hamiltonian>\n 4C-OTHER\n"), std::string::npos);
}

TEST(AIM_EXPORT_TWO_ELECTRON_APPROXIMATION, writes_a_runtime_declaration_in_wfx_without_exact_terms) {
  auto snap = makeSparseStateSnapshot();
  snap.twoElectronApproximations.push_back({"", "CD_SPAN_FACTOR_REUSE", "NONE", -1});
  const std::string wfx = formatWfxString(snap);

  ASSERT_EQ(countTag(wfx, "<AIM Two-Electron Approximation>"), 1u);
  EXPECT_EQ(between(wfx, "<AIM Two-Electron Approximation>\n", "\n</AIM Two-Electron Approximation>"),
            " METHOD CD_SPAN_FACTOR_REUSE\n AUXILIARY_BASIS NONE");
  EXPECT_EQ(wfx.find(" ROBUST "), std::string::npos);
  EXPECT_EQ(wfx.find("<AIM Native Energy Terms>"), std::string::npos);
  ASSERT_EQ(realArrayValues(wfx, "Energy = T + Vne + Vee + Vnn").size(), 1u);
}

TEST(AIM_EXPORT_NATIVE_OPERATOR, does_not_call_the_pair_density_of_one_electron_states_unavailable) {
  auto snap = makeSparseStateSnapshot();
  EXPECT_NE(formatWfxString(snap).find("<AIM Pair Density Unavailable>"), std::string::npos)
      << "the three-root snapshot has active-space data without a certified full pair";
  snap.pairNotApplicable = true;
  snap.twoRDMs.clear();
  snap.pairUnavailable = false;
  EXPECT_EQ(formatWfxString(snap).find("<AIM Pair Density Unavailable>"), std::string::npos);
}

TEST(AIM_EXPORT_NATIVE_OPERATOR, writes_no_total_energy_for_multicomponent_or_energyless_states) {
  auto snap = makeSparseStateSnapshot();
  double energy = 0.0;
  EXPECT_TRUE(exportedStateEnergy(snap, energy));
  EXPECT_DOUBLE_EQ(energy, -1.1);

  auto unsolved = snap;
  for (auto &state : unsolved.stateIdentities) state.hasEnergy = false;
  EXPECT_FALSE(exportedStateEnergy(unsolved, energy));
  EXPECT_EQ(formatWfxString(unsolved).find("<Energy = T + Vne + Vee + Vnn>"), std::string::npos);

  auto multicomponent = snap;
  multicomponent.quantumSpecies.resize(1);
  EXPECT_FALSE(exportedStateEnergy(multicomponent, energy));
}

/* The terms of deck 05b (H2O RHF/6-31G(d), dynamic-all Cholesky RI at 1e-4, 88 pivot pair functions): the host solved
 * with approximated integrals, and the manifest describes that energy. An exact re-evaluation of the two-electron
 * term is not among them: the terms add up to the total the SCF reached. */
TEST(AIM_EXPORT_TWO_ELECTRON_APPROXIMATION, a_cholesky_state_exports_its_terms_and_what_defines_its_operator) {
  const NativeEnergyManifest manifest = makeNativeEnergyManifest(
      "SCF",
      {{"nuclear_repulsion", 9.189533769101832}, {"one_electron", -123.05580301772773},
       {"two_electron", 37.856939707575812}, {"exchange_correlation", 0.0}},
      -76.009329541050093);
  ASSERT_TRUE(manifest.present) << manifest.withheldReason;
  double sum = 0.0;
  for (size_t i = 1; i < manifest.terms.size(); ++i) sum += manifest.terms[i].value;
  EXPECT_LE(std::abs(sum - manifest.terms[0].value), 1.0e-10);

  auto snap = makeSparseStateSnapshot();
  snap.nativeEnergy = manifest;
  snap.twoElectronApproximations.push_back({"", "CD_DYNAMIC_ALL", "NONE", -1, "PAIR_PRODUCTS", 88, 1.0e-4});
  const std::string wfx = formatWfxString(snap);
  ASSERT_EQ(countTag(wfx, "<AIM Native Energy Terms>"), 1u);
  EXPECT_EQ(between(wfx, "<AIM Two-Electron Approximation>\n", "</AIM Two-Electron Approximation>"),
            " METHOD CD_DYNAMIC_ALL\n AUXILIARY_BASIS NONE\n AUX_KIND PAIR_PRODUCTS\n AUX_COUNT 88\n"
            " THRESHOLD 1.00000000000000005e-04\n");
  const std::string terms = between(wfx, "<AIM Native Energy Terms>\n", "</AIM Native Energy Terms>");
  EXPECT_NE(terms.find(" two_electron 3.7856939707575812e+01\n"), std::string::npos) << terms;

  // a threshold that was not read, a count of nothing and an empty kind are not written
  snap.twoElectronApproximations = {{"", "DF", "def2-universal-jkfit", 1, "", 0, -1.0}};
  const std::string plain = formatWfxString(snap);
  EXPECT_EQ(between(plain, "<AIM Two-Electron Approximation>\n", "</AIM Two-Electron Approximation>"),
            " METHOD DF\n AUXILIARY_BASIS def2-universal-jkfit\n ROBUST 1\n");
}

/* The X2C one-electron operator is named by what the SCF used: the label of the export says X2C for every variant. */
TEST(AIM_EXPORT_NATIVE_OPERATOR, names_the_x2c_one_electron_operator_the_scf_used) {
  HamiltonianOptions h;
  h.x2cType = X2C_TYPE::ONEE;
  h.OneEScalarRelativity = true;
  h.OneESpinOrbit = true;
  h.SNSO = true;
  h.snsoType = SNSO_TYPE::BOETTGER;
  h.AtomicX2C = true;
  h.AtomicX2CType = {true, true};

  // the deck of 05c: atomic-local decoupling, Boettger screening, finite Gaussian nuclei
  OneElectronOperatorRecord alh = describeX2COneElectronOperator(h, 2, "GAUSSIAN", 137.0359990740);
  ASSERT_TRUE(alh.present) << alh.withheldReason;
  EXPECT_EQ(alh.body,
            "VERSION 1\nKIND X2C_ONE_ELECTRON\nDECOUPLING ALH\nGLOBAL_PICTURE_CHANGE 0\n"
            "SPIN_ORBIT_SCREENING SNSO_BOETTGER\nNUCLEAR_MODEL GAUSSIAN\nC_AU 1.37035999073999989e+02\n"
            "REST_MASS_SUBTRACTED 1\nTWO_ELECTRON_OPERATOR NONRELATIVISTIC_COULOMB\n"
            "TWO_ELECTRON_PICTURE_CHANGE NONE\nOPERATOR_MATCH HOST_DECLARED\nCOMPLETE 1");
  // a declared operator is no reason to withhold the manifest; an undeclared one is, and the others still are
  EXPECT_TRUE(nonStandardOneElectronOperator(h, true).empty());
  EXPECT_FALSE(nonStandardOneElectronOperator(h).empty());
  HamiltonianOptions perturbative = h;
  perturbative.x2cType = X2C_TYPE::OFF;
  perturbative.PerturbativeSpinOrbit = true;
  EXPECT_FALSE(nonStandardOneElectronOperator(perturbative, true).empty());

  // the variants of one label are different operators
  const auto declared = [&](const HamiltonianOptions &o, const char *model = "POINT") {
    return describeX2COneElectronOperator(o, 2, model, 137.035999074);
  };
  const auto has = [](const OneElectronOperatorRecord &r, const std::string &line) {
    return ("\n" + r.body + "\n").find("\n" + line + "\n") != std::string::npos;
  };
  HamiltonianOptions unscreenedGlobal = h;
  unscreenedGlobal.AtomicX2C = false;
  unscreenedGlobal.SNSO = false;
  const OneElectronOperatorRecord global = declared(unscreenedGlobal);
  ASSERT_TRUE(global.present) << global.withheldReason;
  EXPECT_TRUE(has(global, "DECOUPLING FULL"));
  EXPECT_TRUE(has(global, "GLOBAL_PICTURE_CHANGE 1")) << "one global pair of picture-change matrices reproduces it";
  EXPECT_TRUE(has(global, "SPIN_ORBIT_SCREENING NONE"));
  EXPECT_TRUE(has(global, "NUCLEAR_MODEL POINT"));
  HamiltonianOptions screenedGlobal = unscreenedGlobal;
  screenedGlobal.SNSO = true;
  screenedGlobal.snsoType = SNSO_TYPE::DCB;
  const OneElectronOperatorRecord scaled = declared(screenedGlobal);
  ASSERT_TRUE(scaled.present) << scaled.withheldReason;
  EXPECT_TRUE(has(scaled, "DECOUPLING FULL"));
  EXPECT_TRUE(has(scaled, "GLOBAL_PICTURE_CHANGE 0")) << "an SNSO scaling is applied after the decoupling";
  EXPECT_TRUE(has(scaled, "SPIN_ORBIT_SCREENING SNSO_DCB"));
  for (const auto &type : {ATOMIC_X2C_TYPE{true, false}, ATOMIC_X2C_TYPE{false, true}, ATOMIC_X2C_TYPE{false, false}}) {
    HamiltonianOptions atomic = h;
    atomic.AtomicX2CType = type;
    const OneElectronOperatorRecord record = declared(atomic);
    ASSERT_TRUE(record.present) << record.withheldReason;
    EXPECT_TRUE(has(record, "DECOUPLING " + type.toString()));
    EXPECT_TRUE(has(record, "GLOBAL_PICTURE_CHANGE 0"));
  }
  HamiltonianOptions rowDependent = h;
  rowDependent.snsoType = SNSO_TYPE::ROW_DEP_DCB;
  EXPECT_TRUE(has(declared(rowDependent), "SPIN_ORBIT_SCREENING SNSO_ROW_DEP_DCB"));

  // what the declaration cannot state is not declared, with the reason
  const auto withheld = [&](const HamiltonianOptions &o, int nC, const char *model, double c, const char *what) {
    const OneElectronOperatorRecord r = describeX2COneElectronOperator(o, nC, model, c);
    EXPECT_FALSE(r.present) << what;
    EXPECT_TRUE(r.body.empty()) << what;
    EXPECT_FALSE(r.withheldReason.empty()) << what;
  };
  HamiltonianOptions fock = h;
  fock.x2cType = X2C_TYPE::FOCK;
  withheld(fock, 2, "POINT", 137.0, "the mean-field X2C of X2CTYPE=FOCK");
  HamiltonianOptions spinFree = h;
  spinFree.OneESpinOrbit = false;
  withheld(spinFree, 2, "POINT", 137.0, "a spin-free X2C operator has no spin-orbit term to screen or keep");
  withheld(h, 1, "POINT", 137.0, "the X2C operator of a one-component reference");
  HamiltonianOptions meanField = h;
  meanField.AtomicMeanField = true;
  withheld(meanField, 2, "POINT", 137.0, "an atomic mean-field spin-orbit scaling");
  withheld(h, 2, "SMEARED", 137.0, "a nuclear charge model that is neither of the two");
  withheld(h, 2, "POINT", std::nan(""), "a speed of light that is not a number");
  HamiltonianOptions off;
  EXPECT_TRUE(describeX2COneElectronOperator(off, 2, "POINT", 137.0).withheldReason.empty())
      << "no X2C operator, nothing to declare or to explain";
  EXPECT_FALSE(describeX2COneElectronOperator(off, 2, "POINT", 137.0).present);

  // the record is written once at top level, and is absent when nothing is declared
  auto snap = makeSparseStateSnapshot();
  snap.oneElectronOperator = alh;
  const std::string wfx = formatWfxString(snap);
  ASSERT_EQ(countTag(wfx, "<AIM One-Electron Operator>"), 1u);
  EXPECT_EQ(between(wfx, "<AIM One-Electron Operator>\n", "</AIM One-Electron Operator>"), alh.body + "\n");
  snap.oneElectronOperator = OneElectronOperatorRecord{};
  EXPECT_EQ(formatWfxString(snap).find("<AIM One-Electron Operator>"), std::string::npos);
}
#endif

TEST(AIM_EXPORT_TWO_ELECTRON_APPROXIMATION, classifies_only_runtime_integral_facts) {
  auto auxiliaryBasis = std::make_shared<ChronusQ::BasisSet>();
  auxiliaryBasis->basisName = "cc-pVDZ-RIFIT";
  auto df = std::make_shared<ChronusQ::InCoreAuxBasisRIERI<double>>(1, auxiliaryBasis);
  std::shared_ptr<ChronusQ::TwoPInts<double>> dfTPI = df;
  EXPECT_TRUE(usesApproximateTwoElectronIntegrals(dfTPI));
  const auto dfRecord = describeTwoElectronApproximations(dfTPI);
  ASSERT_EQ(dfRecord.size(), 1u);
  EXPECT_TRUE(dfRecord[0].component.empty());
  EXPECT_EQ(dfRecord[0].method, "DF");
  EXPECT_EQ(dfRecord[0].auxiliaryBasis, "cc-pVDZ-RIFIT");
  EXPECT_EQ(dfRecord[0].robust, 1);
  EXPECT_EQ(dfRecord[0].auxiliaryKind, "SHELLS");
  EXPECT_EQ(dfRecord[0].auxiliaryCount, -1) << "no auxiliary function is counted on an object that built none";
  EXPECT_LT(dfRecord[0].threshold, 0.0) << "density fitting has no decomposition threshold";

  auto cd = std::make_shared<ChronusQ::InCoreCholeskyRIERI<double>>(
      1, 1.0e-4, ChronusQ::CHOLESKY_ALG::SPAN_FACTOR_REUSE);
  std::shared_ptr<ChronusQ::TwoPInts<double>> cdTPI = cd;
  EXPECT_TRUE(usesApproximateTwoElectronIntegrals(cdTPI));
  const auto cdRecord = describeTwoElectronApproximations(cdTPI);
  ASSERT_EQ(cdRecord.size(), 1u);
  EXPECT_TRUE(cdRecord[0].component.empty());
  EXPECT_EQ(cdRecord[0].method, "CD_SPAN_FACTOR_REUSE");
  EXPECT_EQ(cdRecord[0].auxiliaryBasis, "NONE");
  EXPECT_EQ(cdRecord[0].robust, -1);
  EXPECT_EQ(cdRecord[0].auxiliaryKind, "PAIR_PRODUCTS");
  EXPECT_DOUBLE_EQ(cdRecord[0].threshold, 1.0e-4) << "the decomposition threshold of the object";
  EXPECT_EQ(cdRecord[0].auxiliaryCount, -1) << "no pivot is counted on an object that decomposed nothing";

  // This exporter-only test does not pass through the normal input path that
  // initializes CQMemManager before constructing in-core integrals.
  ChronusQ::CQMemManager::get().initialize(ChronusQ::CQMemBackendType::OS_DIRECT);
  auto exact = std::make_shared<ChronusQ::InCore4indexTPI<double>>(1);
  std::shared_ptr<ChronusQ::TwoPInts<double>> exactTPI = exact;
  EXPECT_FALSE(usesApproximateTwoElectronIntegrals(exactTPI));
  EXPECT_TRUE(describeTwoElectronApproximations(exactTPI).empty());
}

TEST(AIM_EXPORT_TWO_ELECTRON_APPROXIMATION,
     correlated_withheld_energy_keeps_reference_runtime_provenance) {
  auto cd = std::make_shared<ChronusQ::InCoreCholeskyRIERI<double>>(
      1, 1.0e-4, ChronusQ::CHOLESKY_ALG::SPAN_FACTOR_REUSE);
  std::shared_ptr<ChronusQ::TwoPInts<double>> tpi = cd;
  auto snap = makeSparseStateSnapshot();
  withholdCorrelatedEnergyManifest(
      snap, tpi, "RI/Cholesky two-electron integrals: correlated root terms are withheld");

  ASSERT_EQ(snap.twoElectronApproximations.size(), 1u);
  EXPECT_EQ(snap.twoElectronApproximations[0].method, "CD_SPAN_FACTOR_REUSE");
  EXPECT_EQ(snap.twoElectronApproximations[0].auxiliaryBasis, "NONE");
  EXPECT_EQ(snap.nativeEnergy.withheldReason,
            "RI/Cholesky two-electron integrals: correlated root terms are withheld");

#if defined(CQ_ENABLE_AIM_WFX)
  const std::string wfx = formatWfxString(snap);
  ASSERT_EQ(countTag(wfx, "<AIM Two-Electron Approximation>"), 1u);
  EXPECT_NE(wfx.find(" METHOD CD_SPAN_FACTOR_REUSE\n AUXILIARY_BASIS NONE\n"),
            std::string::npos);
  EXPECT_EQ(wfx.find("<AIM Native Energy Terms>"), std::string::npos);
#endif
}

#if defined(CQ_ENABLE_AIM_H5)
namespace {

bool readH5Doubles(hid_t group, const char *name, std::vector<double> &values) {
  H5Handle dataset(H5Dopen2(group, name, H5P_DEFAULT), H5Dclose);
  if (dataset.id < 0) return false;
  H5Handle space(H5Dget_space(dataset.id), H5Sclose);
  if (space.id < 0) return false;
  const hssize_t count = H5Sget_simple_extent_npoints(space.id);
  if (count < 0) return false;
  values.assign(static_cast<size_t>(count), 0.0);
  return H5Dread(dataset.id, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) >= 0;
}

bool readH5Ints(hid_t group, const char *name, std::vector<int32_t> &values) {
  H5Handle dataset(H5Dopen2(group, name, H5P_DEFAULT), H5Dclose);
  if (dataset.id < 0) return false;
  H5Handle space(H5Dget_space(dataset.id), H5Sclose);
  if (space.id < 0) return false;
  const hssize_t count = H5Sget_simple_extent_npoints(space.id);
  if (count < 0) return false;
  values.assign(static_cast<size_t>(count), 0);
  return H5Dread(dataset.id, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) >= 0;
}

bool readH5Strings(hid_t group, const char *name, std::vector<std::string> &values) {
  H5Handle dataset(H5Dopen2(group, name, H5P_DEFAULT), H5Dclose);
  if (dataset.id < 0) return false;
  H5Handle type(H5Dget_type(dataset.id), H5Tclose);
  H5Handle space(H5Dget_space(dataset.id), H5Sclose);
  if (type.id < 0 || space.id < 0 || H5Tget_class(type.id) != H5T_STRING) return false;
  const size_t width = H5Tget_size(type.id);
  const hssize_t count = H5Sget_simple_extent_npoints(space.id);
  if (count < 0) return false;
  std::vector<char> buffer(width * static_cast<size_t>(count) + 1u, '\0');
  if (H5Dread(dataset.id, type.id, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer.data()) < 0) return false;
  values.clear();
  for (hssize_t i = 0; i < count; ++i)
    values.emplace_back(buffer.data() + static_cast<size_t>(i) * width,
                        strnlen(buffer.data() + static_cast<size_t>(i) * width, width));
  return true;
}

struct RemoveAtExit {
  std::string path;
  ~RemoveAtExit() {
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
  }
};

} // namespace

TEST(AIM_EXPORT_NATIVE_OPERATOR, writes_the_descriptor_and_manifest_to_aimh5) {
  const std::string path =
      (std::filesystem::current_path() / "aim_export_native_operator.aimh5").string();
  std::error_code removeError;
  std::filesystem::remove(path, removeError);
  RemoveAtExit cleanup{path};

  auto snap = makeSparseStateSnapshot();
  snap.isFourComp = true; // scalar stand-in: only the /system description is under test
  snap.relHamiltonian = "4C-DC";
  snap.nativeOperator.present = true;
  snap.nativeOperator.classes = {1, 1, 0, 0};
  snap.nativeEnergy = waterLikeManifest();
  ASSERT_TRUE(writeH5File(path, snap));

  H5Handle file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  ASSERT_GE(file.id, 0);
  H5Handle system(H5Gopen2(file.id, "/system", H5P_DEFAULT), H5Gclose);
  ASSERT_GE(system.id, 0);

  double systemEnergy = 0.0;
  ASSERT_TRUE(readH5Scalar(system.id, "energy_hartree", H5T_NATIVE_DOUBLE, systemEnergy));
  EXPECT_DOUBLE_EQ(systemEnergy, -1.1);

  std::vector<int32_t> classes;
  ASSERT_TRUE(readH5Ints(system.id, "two_electron_integral_classes", classes));
  EXPECT_EQ(classes, (std::vector<int32_t>{1, 1, 0, 0}));
  std::string model;
  ASSERT_TRUE(readH5String(system.id, "small_small_model", model));
  EXPECT_EQ(model, "NONE");

  H5Handle manifest(H5Gopen2(system.id, "native_energy_terms", H5P_DEFAULT), H5Gclose);
  ASSERT_GE(manifest.id, 0);
  std::string state, identity;
  ASSERT_TRUE(readH5String(manifest.id, "state", state));
  ASSERT_TRUE(readH5String(manifest.id, "identity", identity));
  EXPECT_EQ(state, "SCF");
  EXPECT_EQ(identity, "total = nuclear_repulsion + one_electron + two_electron + exchange_correlation");
  std::vector<std::string> names;
  std::vector<double> values;
  ASSERT_TRUE(readH5Strings(manifest.id, "names", names));
  ASSERT_TRUE(readH5Doubles(manifest.id, "values_hartree", values));
  ASSERT_EQ(names.size(), 5u);
  ASSERT_EQ(values.size(), 5u);
  EXPECT_EQ(names[0], "total");
  EXPECT_EQ(names[1], "nuclear_repulsion");
  EXPECT_EQ(names[2], "one_electron");
  EXPECT_EQ(names[3], "two_electron");
  EXPECT_EQ(names[4], "exchange_correlation");
  EXPECT_NEAR(values[0], values[1] + values[2] + values[3] + values[4], 1.0e-12);
  EXPECT_DOUBLE_EQ(values[1], 9.25);
  EXPECT_EQ(H5Lexists(file.id, "/system/two_electron_approximation", H5P_DEFAULT), 0);
}

TEST(AIM_EXPORT_TWO_ELECTRON_APPROXIMATION, writes_matching_runtime_declaration_to_aimh5) {
  const std::string path =
      (std::filesystem::current_path() / "aim_export_two_electron_approximation.aimh5").string();
  std::error_code removeError;
  std::filesystem::remove(path, removeError);
  RemoveAtExit cleanup{path};

  auto snap = makeSparseStateSnapshot();
  snap.twoElectronApproximations.push_back({"", "DF", "cc-pVDZ-RIFIT", 1});
  ASSERT_TRUE(writeH5File(path, snap));

  H5Handle file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  ASSERT_GE(file.id, 0);
  H5Handle system(H5Gopen2(file.id, "/system", H5P_DEFAULT), H5Gclose);
  ASSERT_GE(system.id, 0);
  H5Handle approximation(H5Gopen2(system.id, "two_electron_approximation", H5P_DEFAULT), H5Gclose);
  ASSERT_GE(approximation.id, 0);

  int32_t nRecords = 0;
  ASSERT_TRUE(readH5Scalar(approximation.id, "n_records", H5T_NATIVE_INT32, nRecords));
  EXPECT_EQ(nRecords, 1);
  std::vector<std::string> components, methods, auxiliaryBases;
  std::vector<int32_t> robust;
  ASSERT_TRUE(readH5Strings(approximation.id, "component", components));
  ASSERT_TRUE(readH5Strings(approximation.id, "method", methods));
  ASSERT_TRUE(readH5Strings(approximation.id, "auxiliary_basis", auxiliaryBases));
  ASSERT_TRUE(readH5Ints(approximation.id, "robust", robust));
  ASSERT_EQ(components.size(), 1u);
  ASSERT_EQ(methods.size(), 1u);
  ASSERT_EQ(auxiliaryBases.size(), 1u);
  ASSERT_EQ(robust.size(), 1u);
  EXPECT_TRUE(components[0].empty());
  EXPECT_EQ(methods[0], "DF");
  EXPECT_EQ(auxiliaryBases[0], "cc-pVDZ-RIFIT");
  EXPECT_EQ(robust[0], 1);
  EXPECT_EQ(H5Lexists(system.id, "native_energy_terms", H5P_DEFAULT), 0);
}

TEST(AIM_EXPORT_TWO_ELECTRON_APPROXIMATION, writes_what_defines_a_cholesky_operator_to_aimh5) {
  const std::string path =
      (std::filesystem::current_path() / "aim_export_cholesky_operator.aimh5").string();
  std::error_code removeError;
  std::filesystem::remove(path, removeError);
  RemoveAtExit cleanup{path};

  auto snap = makeSparseStateSnapshot();
  snap.nativeEnergy = makeNativeEnergyManifest(
      "SCF",
      {{"nuclear_repulsion", 9.189533769101832}, {"one_electron", -123.05580301772773},
       {"two_electron", 37.856939707575812}, {"exchange_correlation", 0.0}},
      -76.009329541050093);
  ASSERT_TRUE(snap.nativeEnergy.present) << snap.nativeEnergy.withheldReason;
  snap.twoElectronApproximations.push_back({"", "CD_DYNAMIC_ALL", "NONE", -1, "PAIR_PRODUCTS", 88, 1.0e-4});
  ASSERT_TRUE(writeH5File(path, snap));

  H5Handle file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  ASSERT_GE(file.id, 0);
  H5Handle system(H5Gopen2(file.id, "/system", H5P_DEFAULT), H5Gclose);
  ASSERT_GE(system.id, 0);
  H5Handle approximation(H5Gopen2(system.id, "two_electron_approximation", H5P_DEFAULT), H5Gclose);
  ASSERT_GE(approximation.id, 0);
  std::vector<std::string> methods, kinds;
  std::vector<int32_t> counts, robust;
  std::vector<double> thresholds;
  ASSERT_TRUE(readH5Strings(approximation.id, "method", methods));
  ASSERT_TRUE(readH5Strings(approximation.id, "aux_kind", kinds));
  ASSERT_TRUE(readH5Ints(approximation.id, "aux_count", counts));
  ASSERT_TRUE(readH5Ints(approximation.id, "robust", robust));
  ASSERT_TRUE(readH5Doubles(approximation.id, "threshold", thresholds));
  ASSERT_EQ(methods.size(), 1u);
  EXPECT_EQ(methods[0], "CD_DYNAMIC_ALL");
  EXPECT_EQ(kinds, (std::vector<std::string>{"PAIR_PRODUCTS"}));
  EXPECT_EQ(counts, (std::vector<int32_t>{88}));
  EXPECT_EQ(robust, (std::vector<int32_t>{-1}));
  ASSERT_EQ(thresholds.size(), 1u);
  EXPECT_DOUBLE_EQ(thresholds[0], 1.0e-4);

  // the manifest describes the energy the approximated operator gave
  H5Handle manifest(H5Gopen2(system.id, "native_energy_terms", H5P_DEFAULT), H5Gclose);
  ASSERT_GE(manifest.id, 0);
  std::vector<double> values;
  ASSERT_TRUE(readH5Doubles(manifest.id, "values_hartree", values));
  ASSERT_EQ(values.size(), 5u);
  EXPECT_DOUBLE_EQ(values[0], -76.009329541050093);
  EXPECT_LE(std::abs(values[1] + values[2] + values[3] + values[4] - values[0]), 1.0e-10);

  // a record whose facts are unknown writes none of the three datasets
  std::filesystem::remove(path, removeError);
  snap.twoElectronApproximations = {{"", "DF", "def2-universal-jkfit", 1}};
  ASSERT_TRUE(writeH5File(path, snap));
  H5Handle again(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  ASSERT_GE(again.id, 0);
  EXPECT_EQ(H5Lexists(again.id, "/system/two_electron_approximation/aux_kind", H5P_DEFAULT), 0);
  EXPECT_EQ(H5Lexists(again.id, "/system/two_electron_approximation/threshold", H5P_DEFAULT), 0);
}

TEST(AIM_EXPORT_NATIVE_OPERATOR, writes_the_one_electron_operator_record_to_aimh5) {
  const std::string path =
      (std::filesystem::current_path() / "aim_export_one_electron_operator.aimh5").string();
  std::error_code removeError;
  std::filesystem::remove(path, removeError);
  RemoveAtExit cleanup{path};

  auto snap = makeSparseStateSnapshot();
  snap.oneElectronOperator.present = true;
  snap.oneElectronOperator.body =
      "VERSION 1\nKIND X2C_ONE_ELECTRON\nDECOUPLING FULL\nGLOBAL_PICTURE_CHANGE 1\nSPIN_ORBIT_SCREENING NONE\n"
      "NUCLEAR_MODEL POINT\nC_AU 1.37035999074000000e+02\nREST_MASS_SUBTRACTED 1\n"
      "TWO_ELECTRON_OPERATOR NONRELATIVISTIC_COULOMB\nTWO_ELECTRON_PICTURE_CHANGE NONE\n"
      "OPERATOR_MATCH HOST_DECLARED\nCOMPLETE 1";
  ASSERT_TRUE(writeH5File(path, snap));
  {
    H5Handle file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
    ASSERT_GE(file.id, 0);
    H5Handle system(H5Gopen2(file.id, "/system", H5P_DEFAULT), H5Gclose);
    ASSERT_GE(system.id, 0);
    std::string body;
    ASSERT_TRUE(readH5String(system.id, "one_electron_operator", body));
    EXPECT_EQ(body, snap.oneElectronOperator.body);
  }
  std::filesystem::remove(path, removeError);
  snap.oneElectronOperator = OneElectronOperatorRecord{};
  ASSERT_TRUE(writeH5File(path, snap));
  H5Handle plain(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  ASSERT_GE(plain.id, 0);
  EXPECT_EQ(H5Lexists(plain.id, "/system/one_electron_operator", H5P_DEFAULT), 0);
}

TEST(AIM_EXPORT_TWO_ELECTRON_APPROXIMATION,
     correlated_withheld_energy_keeps_reference_runtime_provenance_in_aimh5) {
  const std::string path = (std::filesystem::current_path() /
      "aim_export_correlated_two_electron_approximation.aimh5").string();
  std::error_code removeError;
  std::filesystem::remove(path, removeError);
  RemoveAtExit cleanup{path};

  auto cd = std::make_shared<ChronusQ::InCoreCholeskyRIERI<double>>(
      1, 1.0e-4, ChronusQ::CHOLESKY_ALG::SPAN_FACTOR_REUSE);
  std::shared_ptr<ChronusQ::TwoPInts<double>> tpi = cd;
  auto snap = makeSparseStateSnapshot();
  withholdCorrelatedEnergyManifest(
      snap, tpi, "RI/Cholesky two-electron integrals: correlated root terms are withheld");
  ASSERT_TRUE(writeH5File(path, snap));

  H5Handle file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  ASSERT_GE(file.id, 0);
  H5Handle system(H5Gopen2(file.id, "/system", H5P_DEFAULT), H5Gclose);
  ASSERT_GE(system.id, 0);
  H5Handle approximation(
      H5Gopen2(system.id, "two_electron_approximation", H5P_DEFAULT), H5Gclose);
  ASSERT_GE(approximation.id, 0);
  std::vector<std::string> methods, auxiliaryBases;
  ASSERT_TRUE(readH5Strings(approximation.id, "method", methods));
  ASSERT_TRUE(readH5Strings(approximation.id, "auxiliary_basis", auxiliaryBases));
  ASSERT_EQ(methods.size(), 1u);
  ASSERT_EQ(auxiliaryBases.size(), 1u);
  EXPECT_EQ(methods[0], "CD_SPAN_FACTOR_REUSE");
  EXPECT_EQ(auxiliaryBases[0], "NONE");
  EXPECT_EQ(H5Lexists(system.id, "native_energy_terms", H5P_DEFAULT), 0);
}

TEST(AIM_EXPORT_NATIVE_OPERATOR, writes_nothing_to_aimh5_where_no_description_or_manifest_exists) {
  const std::string path =
      (std::filesystem::current_path() / "aim_export_native_operator_absent.aimh5").string();
  std::error_code removeError;
  std::filesystem::remove(path, removeError);
  RemoveAtExit cleanup{path};

  auto snap = makeSparseStateSnapshot();
  snap.isFourComp = true;
  snap.relHamiltonian = "4C-OTHER";
  snap.nativeOperator.withheldReason = "partial or approximated (LL|SS)";
  snap.nativeEnergy.withheldReason = "time-dependent frame";
  ASSERT_TRUE(writeH5File(path, snap));

  H5Handle file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  ASSERT_GE(file.id, 0);
  EXPECT_EQ(H5Lexists(file.id, "/system/two_electron_integral_classes", H5P_DEFAULT), 0);
  EXPECT_EQ(H5Lexists(file.id, "/system/small_small_model", H5P_DEFAULT), 0);
  EXPECT_EQ(H5Lexists(file.id, "/system/native_energy_terms", H5P_DEFAULT), 0);
  EXPECT_EQ(H5Lexists(file.id, "/system/two_electron_approximation", H5P_DEFAULT), 0);
}

TEST(AIM_EXPORT_SCF_CONVERGENCE, writes_the_declared_stationary_density_criterion) {
  auto snap = makeSparseStateSnapshot();
  snap.hasScfDensityConvergence = true;
  snap.scfDensityConvergence = 1.0e-7;

#if defined(CQ_ENABLE_AIM_WFX)
  const std::string wfxPath =
      (std::filesystem::current_path() / "aim_export_scf_density_convergence.wfx").string();
  std::error_code wfxRemoveError;
  std::filesystem::remove(wfxPath, wfxRemoveError);
  RemoveAtExit wfxCleanup{wfxPath};
  ASSERT_TRUE(writeWfxFile(wfxPath, snap));
  std::ifstream wfxInput(wfxPath);
  ASSERT_TRUE(wfxInput.good());
  std::ostringstream wfxText;
  wfxText << wfxInput.rdbuf();
  const std::string scfTag = "<AIM SCF Density Convergence>\n ";
  const size_t scfTagPosition = wfxText.str().find(scfTag);
  ASSERT_NE(scfTagPosition, std::string::npos);
  const size_t scfValuePosition = scfTagPosition + scfTag.size();
  EXPECT_NEAR(std::stod(wfxText.str().substr(scfValuePosition)), 1.0e-7, 1.0e-21);
#endif

#if defined(CQ_ENABLE_AIM_H5)
  const std::string h5Path =
      (std::filesystem::current_path() / "aim_export_scf_density_convergence.aimh5").string();
  std::error_code h5RemoveError;
  std::filesystem::remove(h5Path, h5RemoveError);
  RemoveAtExit h5Cleanup{h5Path};
  ASSERT_TRUE(writeH5File(h5Path, snap));
  H5Handle file(H5Fopen(h5Path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  ASSERT_GE(file.id, 0);
  H5Handle system(H5Gopen2(file.id, "/system", H5P_DEFAULT), H5Gclose);
  ASSERT_GE(system.id, 0);
  double scfConvergence = 0.0;
  ASSERT_TRUE(readH5Scalar(system.id, "scf_density_convergence", H5T_NATIVE_DOUBLE, scfConvergence));
  EXPECT_DOUBLE_EQ(scfConvergence, 1.0e-7);
#endif
}

TEST(AIM_EXPORT_SCF_CONVERGENCE, skip_is_not_stationary_even_when_the_driver_returns) {
  EXPECT_FALSE(singleSlaterExportConverged(true, true));
  EXPECT_TRUE(singleSlaterExportConverged(true, false));
  EXPECT_FALSE(singleSlaterExportConverged(false, false));
}

TEST(AIM_EXPORT_SCF_CONVERGENCE, writes_a_skipped_guess_as_nonstationary_without_scf_tolerance) {
  auto snap = makeSparseStateSnapshot();
  ASSERT_GE(snap.selectedStateId, 0);
  ASSERT_LT(snap.selectedStateId, static_cast<int64_t>(snap.stateIdentities.size()));
  auto &selected = snap.stateIdentities[static_cast<size_t>(snap.selectedStateId)];
  selected.solved = true;
  selected.converged = false;
  selected.dataStatus = "SCF skipped; exported density is an initial guess, not a stationary state";
  snap.hasScfDensityConvergence = false;

#if defined(CQ_ENABLE_AIM_WFX)
  const std::string wfxPath =
      (std::filesystem::current_path() / "aim_export_scf_skipped_guess.wfx").string();
  std::error_code wfxRemoveError;
  std::filesystem::remove(wfxPath, wfxRemoveError);
  RemoveAtExit wfxCleanup{wfxPath};
  ASSERT_TRUE(writeWfxFile(wfxPath, snap));
  std::ifstream wfxInput(wfxPath);
  ASSERT_TRUE(wfxInput.good());
  std::ostringstream wfxText;
  wfxText << wfxInput.rdbuf();
  const std::string record = stateRecord(wfxText.str(), snap.selectedStateId);
  ASSERT_FALSE(record.empty());
  EXPECT_NE(record.find("<AIM State Solved>\n 1"), std::string::npos);
  EXPECT_NE(record.find("<AIM State Converged>\n 0"), std::string::npos);
  EXPECT_NE(record.find("SCF skipped; exported density is an initial guess, not a stationary state"),
            std::string::npos);
  EXPECT_EQ(wfxText.str().find("<AIM SCF Density Convergence>"), std::string::npos);
#endif

#if defined(CQ_ENABLE_AIM_H5)
  const std::string h5Path =
      (std::filesystem::current_path() / "aim_export_scf_skipped_guess.aimh5").string();
  std::error_code h5RemoveError;
  std::filesystem::remove(h5Path, h5RemoveError);
  RemoveAtExit h5Cleanup{h5Path};
  ASSERT_TRUE(writeH5File(h5Path, snap));
  H5Handle file(H5Fopen(h5Path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  ASSERT_GE(file.id, 0);
  H5Handle state(H5Gopen2(file.id,
      "/rdm/state_catalog/state_00000000000000000001", H5P_DEFAULT), H5Gclose);
  ASSERT_GE(state.id, 0);
  int32_t solved = 0, converged = 1;
  std::string status;
  ASSERT_TRUE(readH5Scalar(state.id, "solved", H5T_NATIVE_INT32, solved));
  ASSERT_TRUE(readH5Scalar(state.id, "converged", H5T_NATIVE_INT32, converged));
  ASSERT_TRUE(readH5String(state.id, "data_status", status));
  EXPECT_EQ(solved, 1);
  EXPECT_EQ(converged, 0);
  EXPECT_NE(status.find("SCF skipped; exported density is an initial guess, not a stationary state"),
            std::string::npos);
  EXPECT_EQ(H5Lexists(file.id, "/system/scf_density_convergence", H5P_DEFAULT), 0);
#endif
}
#endif

TEST(AIM_EXPORT_SPINOR_PAIR, certifies_valid_4c_and_2c_spinor_active_pairs_and_rejects_malformed) {
  auto makeSpinorSnap = [](int32_t nC, bool isFourComp) {
    WavefunctionSnapshot snap;
    snap.nC = nC;
    snap.isSpinor = true;
    snap.isFourComp = isFourComp;
    snap.relHamiltonian = isFourComp ? "4C-DCB" : "2C-GHF";
    snap.nElectrons = 4;
    snap.nSpinors = 6;
    snap.nActive = 4;
    snap.nFixedInactiveOrbitals = 2;
    snap.activeIndices0 = {2, 3, 4, 5};
    snap.selectedStateId = 0;

    StateIdentityRecord state;
    state.stateId = 0;
    state.method = "CASSCF";
    state.densityKind = "CI_UNRELAXED";
    state.hasNativeRoot = true;
    state.nativeRoot = 0;
    state.nativeRootIndexBase = 0;
    state.nativeRootResolved = true;
    state.symmetry = "A";
    state.spinSector = isFourComp ? "four_component_spinor" : "two_component_spinor";
    state.solved = true;
    state.converged = true;
    state.selected = true;
    state.hasEnergy = true;
    state.energyHartree = -2.5;
    snap.stateIdentities.push_back(state);

    RDM1Block one;
    one.stateIndex0 = 0;
    one.stateId = 0;
    one.recordId = 0;
    one.kind = "CI_UNRELAXED";
    one.spinComponent = "spinor";
    one.dimension = 6;
    one.re.assign(36, 0.0);
    one.im.assign(36, 0.0);
    one.re[0 * 6 + 0] = 1.0;
    one.re[1 * 6 + 1] = 1.0;
    for (size_t p = 2; p < 6; ++p) one.re[p * 6 + p] = 0.5;
    snap.oneRDMs.push_back(std::move(one));

    // Exact 2-electron entangled spinor state (|2,3> + exp(i*pi/3)|4,5>)/sqrt(2).
    const double pi = std::acos(-1.0);
    const double c = 0.5 * std::cos(pi / 3.0);
    const double s = 0.5 * std::sin(pi / 3.0);
    RDM2Block pair;
    pair.stateIndex0 = 0;
    pair.stateId = 0;
    pair.recordId = 1;
    pair.kind = "CI_UNRELAXED";
    pair.basisScope = "active_space";
    pair.spinComponent = "spinor";
    pair.nActive = 4;
    pair.re.assign(256, 0.0);
    pair.im.assign(256, 0.0);
    auto set = [&pair](size_t p, size_t q, size_t r, size_t t, double re, double im) {
      const size_t idx = (((p * 4u + q) * 4u + r) * 4u) + t;
      pair.re[idx] = re;
      pair.im[idx] = im;
    };
    set(0, 0, 1, 1, 0.5, 0.0); set(1, 1, 0, 0, 0.5, 0.0);
    set(0, 1, 1, 0, -0.5, 0.0); set(1, 0, 0, 1, -0.5, 0.0);
    set(2, 2, 3, 3, 0.5, 0.0); set(3, 3, 2, 2, 0.5, 0.0);
    set(2, 3, 3, 2, -0.5, 0.0); set(3, 2, 2, 3, -0.5, 0.0);
    set(0, 2, 1, 3, c, s); set(1, 3, 0, 2, c, s);
    set(0, 3, 1, 2, -c, -s); set(1, 2, 0, 3, -c, -s);
    set(2, 0, 3, 1, c, -s); set(3, 1, 2, 0, c, -s);
    set(3, 0, 2, 1, -c, s); set(2, 1, 3, 0, -c, s);
    snap.twoRDMs.push_back(std::move(pair));

    snap.rdmBasisRoots.push_back({"chronusq_electron_spinors", 6});
    RDMBasisMap activeMap;
    activeMap.basisId = "chronusq_electron_active_orbitals";
    activeMap.parentBasisId = "chronusq_electron_spinors";
    activeMap.stateId = -1;
    activeMap.nParentFunctions = 6;
    activeMap.nFunctions = 4;
    activeMap.coefficientsReal.assign(24, 0.0);
    for (size_t a = 0; a < 4; ++a) {
      const int32_t parent = snap.activeIndices0[a];
      activeMap.coefficientsReal[static_cast<size_t>(parent) * 4u + a] = 1.0;
      activeMap.activeToParent.push_back(static_cast<uint64_t>(parent));
    }
    snap.rdmBasisMaps.push_back(std::move(activeMap));
    return snap;
  };

  for (const auto &[nC, is4c] : std::vector<std::pair<int32_t, bool>>{{4, true}, {2, false}}) {
    auto snap = makeSpinorSnap(nC, is4c);
    ASSERT_TRUE(canReconstructSpinorFullPair(snap, snap.twoRDMs[0]));
    snap.twoRDMs[0].fullSpaceReconstructionSupported = true;
    snap.fullPairReconstructionSupported = true;
    EXPECT_TRUE(hasCertifiedFullPair(snap, snap.twoRDMs[0]));
    EXPECT_TRUE(hasCertifiedSelectedFullPair(snap));
    EXPECT_FALSE(hasCertifiedScalarFullPair(snap, snap.twoRDMs[0]));

    auto badHerm = snap;
    const size_t idx = (((2u * 4u + 0u) * 4u + 3u) * 4u) + 1u;
    badHerm.twoRDMs[0].im[idx] = -badHerm.twoRDMs[0].im[idx];
    EXPECT_FALSE(canReconstructSpinorFullPair(badHerm, badHerm.twoRDMs[0]));

    auto badInact = snap;
    badInact.nFixedInactiveOrbitals = -1;
    EXPECT_FALSE(canReconstructSpinorFullPair(badInact, badInact.twoRDMs[0]));

    auto badConv = snap;
    badConv.stateIdentities[0].converged = false;
    EXPECT_FALSE(canReconstructSpinorFullPair(badConv, badConv.twoRDMs[0]));

    auto badSpinComp = snap;
    badSpinComp.twoRDMs[0].spinComponent = "spin_summed";
    EXPECT_FALSE(canReconstructSpinorFullPair(badSpinComp, badSpinComp.twoRDMs[0]));

    auto badRoot = snap;
    badRoot.rdmBasisRoots.clear();
    EXPECT_FALSE(canReconstructSpinorFullPair(badRoot, badRoot.twoRDMs[0]));
  }
}

TEST(AIM_EXPORT_NATIVE_OPERATOR, correlated_4c_dcb_emits_metadata_and_dc_dcg_omit) {
  auto makeCorrelated4cSnap = [](const std::string &ham, std::array<int32_t, 4> classes) {
    WavefunctionSnapshot snap;
    snap.nC = 4;
    snap.isSpinor = true;
    snap.isFourComp = true;
    snap.relHamiltonian = ham;
    snap.speedOfLightAU = 137.035999074;
    snap.nElectrons = 4;
    snap.nSpinors = 4;
    snap.selectedStateId = 0;
    snap.nativeOperator.present = true;
    snap.nativeOperator.classes = classes;
    snap.nativeOperator.smallSmallModel = "NONE";
    snap.nativeEnergy = waterLikeManifest();
    snap.nativeEnergy.state = "CI_UNRELAXED_ROOT_0";

    StateIdentityRecord state;
    state.stateId = 0;
    state.method = "CASSCF";
    state.densityKind = "CI_UNRELAXED";
    state.hasNativeRoot = true;
    state.nativeRoot = 0;
    state.nativeRootIndexBase = 0;
    state.nativeRootResolved = true;
    state.symmetry = "A";
    state.spinSector = "four_component_spinor";
    state.solved = true;
    state.converged = true;
    state.selected = true;
    state.hasEnergy = true;
    state.energyHartree = 9.25 - 123.5 + 38.5;
    state.links.push_back({0, 1u, 1, "CI_UNRELAXED", "RDM_BLOCK"});
    snap.stateIdentities.push_back(std::move(state));
    return snap;
  };

  auto dcb = makeCorrelated4cSnap("4C-DCB", {1, 1, 1, 1});
  attachNative4cOperatorMetadata(dcb);
  ASSERT_FALSE(dcb.native4cOperatorMetadata.empty());
  EXPECT_NE(dcb.native4cOperatorMetadata.find("OPERATOR 4C-DCB\n"), std::string::npos);
  EXPECT_NE(dcb.native4cOperatorMetadata.find("DENSITY_KIND CI_UNRELAXED\n"), std::string::npos);
  EXPECT_NE(dcb.native4cOperatorMetadata.find("NATIVE_ROOT 0\n"), std::string::npos);
  EXPECT_NE(dcb.native4cOperatorMetadata.find("ROOT_INDEX_BASE 0\n"), std::string::npos);
  EXPECT_NE(dcb.native4cOperatorMetadata.find("OPERATOR_MATCH EXACT\n"), std::string::npos);
  EXPECT_NE(dcb.native4cOperatorMetadata.find("COMPLETE 1\n"), std::string::npos);

  auto dc = makeCorrelated4cSnap("4C-DC", {1, 1, 1, 0});
  attachNative4cOperatorMetadata(dc);
  EXPECT_TRUE(dc.native4cOperatorMetadata.empty());

  auto dcg = makeCorrelated4cSnap("4C-DCG", {1, 1, 1, 1});
  attachNative4cOperatorMetadata(dcg);
  EXPECT_TRUE(dcg.native4cOperatorMetadata.empty());
}

#if defined(CQ_ENABLE_AIM_DIRECT) && defined(CQ_ENABLE_AIM_WFX) && defined(CQ_ENABLE_AIM_H5)
TEST(AIM_EXPORT_SPINOR_PAIR, direct_4c_auto_populate_and_1e_neoss_direct_mc_succeed) {
  const double pi = std::acos(-1.0);
  // 1-atom 4c spinor with one normalized 1s large component (alpha=1.0) and one px/py/pz small component.
  const double alpha = 1.0;
  const double normS = std::pow(2.0 * alpha / pi, 0.75);
  const double cLight = 137.035999074;
  // WFX spinor coefficients multiply unnormalized x*exp(-alpha*r^2) whose squared norm is
  // 1/(4*alpha*normS^2); kinetic balance gives smallScale = (alpha / cLight) * normS.
  const double smallScale = (alpha / cLight) * normS;
  const double rawNorm2 = 1.0 + 3.0 * alpha / (4.0 * cLight * cLight);
  const double invNorm = 1.0 / std::sqrt(rawNorm2);

  WavefunctionSnapshot s4;
  s4.nAtoms = 1;
  s4.nC = 4;
  s4.isSpinor = true;
  s4.isFourComp = true;
  s4.relHamiltonian = "4C-DCB";
  s4.speedOfLightAU = cLight;
  s4.nElectrons = 1;
  s4.nAlpha = 1;
  s4.nBeta = 0;
  s4.nuclearCharges = {1.0};
  s4.coordsBohr = {0.0, 0.0, 0.0};
  s4.nuclearNames = {"H1"};
  s4.atomicNumbers = {1};
  s4.nuclearChargeModel = "POINT";
  s4.largePrims.nPrimitives = 1;
  s4.largePrims.centerIndex0 = {0};
  s4.largePrims.lxyz = {0, 0, 0};
  s4.largePrims.keithType = {1};
  s4.largePrims.exponents = {alpha};
  s4.smallPrims.nPrimitives = 3;
  s4.smallPrims.centerIndex0 = {0, 0, 0};
  s4.smallPrims.lxyz = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  s4.smallPrims.keithType = {2, 3, 4};
  s4.smallPrims.exponents = {alpha, alpha, alpha};
  s4.smallBasisProvenance = "RKB_UNCONTRACTED";
  s4.nSpinors = 2;
  s4.nKramersPairs = 1;
  s4.pairIndex0 = {0, 0};
  s4.kramersPartner = {1, -1};
  s4.spinorEnergies = {-0.5, -0.5};
  s4.spinorOcc = {1.0, 0.0};
  s4.shellClass = {0, 0};
  s4.largeAlphaBetaReIm.assign(2u * 1u * 4u, 0.0);
  s4.smallAlphaBetaReIm.assign(2u * 3u * 4u, 0.0);
  // Spinor 0: L_alpha = normS * invNorm; S_alpha_z = i * smallScale * invNorm; S_beta = i * smallScale * invNorm * (x + i y)
  s4.largeAlphaBetaReIm[0] = normS * invNorm;
  s4.largeAlphaBetaReIm[4] = 0.0;
  s4.largeAlphaBetaReIm[6] = normS * invNorm;
  // px (k=0), py (k=1), pz (k=2)
  s4.smallAlphaBetaReIm[0 * 4 + 3] = smallScale * invNorm;  // S_beta_im for x
  s4.smallAlphaBetaReIm[1 * 4 + 2] = -smallScale * invNorm; // S_beta_re for y (i*i = -1)
  s4.smallAlphaBetaReIm[2 * 4 + 1] = smallScale * invNorm;  // S_alpha_im for z
  s4.smallAlphaBetaReIm[12 + 0 * 4 + 1] = smallScale * invNorm;
  s4.smallAlphaBetaReIm[12 + 1 * 4 + 0] = smallScale * invNorm;
  s4.smallAlphaBetaReIm[12 + 2 * 4 + 3] = -smallScale * invNorm;

  RDM1Block r1;
  r1.stateIndex0 = 0;
  r1.stateId = 0;
  r1.recordId = 0;
  r1.kind = "SCF";
  r1.spinComponent = "spinor";
  r1.dimension = 2;
  r1.re = {1.0, 0.0, 0.0, 0.0};
  r1.im = {0.0, 0.0, 0.0, 0.0};
  s4.oneRDMs.push_back(r1);
  s4.selectedStateId = 0;
  StateIdentityRecord st4;
  st4.stateId = 0;
  st4.method = "4C-HF";
  st4.densityKind = "SCF";
  st4.symmetry = "UNKNOWN";
  st4.spinSector = "four_component_spinor";
  st4.solved = true;
  st4.converged = true;
  st4.selected = true;
  st4.links.push_back({0, 1u, 1, "SCF", "RDM_BLOCK"});
  s4.stateIdentities.push_back(st4);
  s4.rdmBasisRoots.push_back({"chronusq_electron_spinors", 2});

  const std::string base = (std::filesystem::current_path() / "aim_export_direct_4c_test").string();
  const std::string inH5 = base + ".aimh5";
  const std::string outH5 = base + "_aim.aimh5";
  const std::string outWfx = base + "_aim.wfx";
  RemoveAtExit c1{inH5}, c2{outH5}, c3{outWfx};
  ASSERT_TRUE(writeH5File(inH5, s4));
  // Default populateInts=-1 must select 0 for dirac_4c instead of returning AIM_ERR_UNSUPPORTED.
  EXPECT_TRUE(runDirectAimAnalysis(inH5, outH5, outWfx, 0));
  EXPECT_TRUE(std::filesystem::exists(outH5));
  EXPECT_TRUE(std::filesystem::exists(outWfx));

  // 1-electron NEOSS state: aim_wfn_set_1e_exact_cumulant leaves xc_tier = AIM_XC_NONE (0)
  // with pair_unavailable = 0. Also attach the exact 1x1 cross-species e-a 2-RDM.
  WavefunctionSnapshot smc;
  smc.nAtoms = 1;
  smc.nC = 1;
  smc.nElectrons = 1;
  smc.nAlpha = 1;
  smc.nBeta = 0;
  smc.nMO = 1;
  smc.nuclearCharges = {1.0};
  smc.coordsBohr = {0.0, 0.0, 0.0};
  smc.nuclearNames = {"H1"};
  smc.atomicNumbers = {1};
  smc.nuclearChargeModel = "POINT";
  smc.largePrims.nPrimitives = 1;
  smc.largePrims.centerIndex0 = {0};
  smc.largePrims.lxyz = {0, 0, 0};
  smc.largePrims.keithType = {1};
  smc.largePrims.exponents = {alpha};
  smc.moOcc = {1.0};
  smc.moSpin = {"Alpha"};
  smc.moPrimRe = {normS};
  smc.mcCoordinateFrame = "body_frame";
  smc.mcRdmNorm = "PARTICLE_COUNTING";
  smc.selectedStateId = 0;
  StateIdentityRecord stMc;
  stMc.stateId = 0;
  stMc.method = "NEO-HF";
  stMc.densityKind = "PRIMARY_ORBITALS";
  stMc.symmetry = "UNKNOWN";
  stMc.spinSector = "N_alpha=1;N_beta=0";
  stMc.solved = true;
  stMc.converged = true;
  stMc.selected = true;
  stMc.links.push_back({-1, 1u, 1, "PRIMARY_ORBITALS", "PRIMARY_ORBITALS"});
  smc.stateIdentities.push_back(stMc);
  smc.rdmBasisRoots.push_back({"chronusq_electron_orbitals", 1});

  WavefunctionSnapshot::QuantumSpeciesExport qp;
  qp.stateId = 0;
  qp.symbol = "H";
  qp.massMe = 1836.15267343;
  qp.charge = 1.0;
  qp.spin = 0.5;
  qp.statistics = "FERMION";
  qp.nParticles = 1.0;
  qp.prims.nPrimitives = 1;
  qp.prims.centerIndex0 = {0};
  qp.prims.lxyz = {0, 0, 0};
  qp.prims.keithType = {1};
  qp.prims.exponents = {4.0};
  qp.primCentersBohr = {0.0, 0.0, 0.0};
  qp.nOrb = 1;
  qp.orbOcc = {1.0};
  qp.orbCoeffs = {std::pow(2.0 * 4.0 / pi, 0.75)};
  qp.hasEa2RDM = true;
  qp.eaNEOrb = 1;
  qp.eaNSpOrb = 1;
  qp.gammaEa = {1.0};
  smc.quantumSpecies.push_back(std::move(qp));

  const std::string mcWfx = (std::filesystem::current_path() / "aim_export_direct_mc_1e.wfx").string();
  const std::string mcH5 = (std::filesystem::current_path() / "aim_export_direct_mc_1e.aimh5").string();
  RemoveAtExit c4{mcWfx}, c5{mcH5};
  ASSERT_TRUE(writeWfxFile(mcWfx, smc));
  ASSERT_TRUE(writeH5File(mcH5, smc));
  DirectMcReport report;
  EXPECT_TRUE(runDirectMcAimAnalysis(smc, 1, &report, mcWfx));
  EXPECT_GE(report.nBasins, 1);
  EXPECT_EQ(report.nSpecies, 2);
  EXPECT_NEAR(report.sumGammaN, 1.0 + 1.0 / 1836.15267343, 5.0e-3);
}

TEST(AIM_EXPORT_SPINOR_PAIR, td_frames_emit_full_frame_marker_and_load_in_aim) {
  WavefunctionSnapshot td;
  td.basisExportValid = true;
  td.isTDFrame = true;
  td.hasExtFieldFrame = true;
  td.timeStepIndex = 0;
  td.timeAU = 0.0;
  td.nAtoms = 1;
  td.nC = 1;
  td.nElectrons = 2;
  td.nAlpha = 1;
  td.nBeta = 1;
  td.nMO = 1;
  td.nuclearCharges = {2.0};
  td.coordsBohr = {0.0, 0.0, 0.0};
  td.nuclearNames = {"He1"};
  td.atomicNumbers = {2};
  td.nuclearChargeModel = "POINT";
  const double alpha = 1.0;
  const double pi = 3.14159265358979323846;
  td.largePrims.nPrimitives = 1;
  td.largePrims.centerIndex0 = {0};
  td.largePrims.lxyz = {0, 0, 0};
  td.largePrims.keithType = {1};
  td.largePrims.exponents = {alpha};
  td.moOcc = {2.0};
  td.moSpin = {"Alpha and Beta"};
  td.moPrimRe = {std::pow(2.0 * alpha / pi, 0.75)};
  td.selectedStateId = 0;
  StateIdentityRecord st;
  st.stateId = 0;
  st.method = "C-RHF";
  st.densityKind = "TD";
  st.symmetry = "UNKNOWN";
  st.spinSector = "closed_shell";
  st.solved = true;
  st.converged = false;
  st.selected = true;
  st.links.push_back({-1, 1u, 1, "PRIMARY_ORBITALS", "PRIMARY_ORBITALS"});
  td.stateIdentities.push_back(st);
  td.rdmBasisRoots.push_back({"chronusq_electron_orbitals", 1});

  const std::string tdWfx =
      (std::filesystem::current_path() / "aim_export_td_full_frame.wfx").string();
  std::error_code ignored;
  std::filesystem::remove(tdWfx, ignored);
  RemoveAtExit cleanup{tdWfx};
  ASSERT_TRUE(writeWfxFile(tdWfx, td));

  auto td2 = td;
  td2.timeStepIndex = 1;
  td2.timeAU = 0.05;
  ASSERT_TRUE(appendTdWfxFrame(tdWfx, td2));

  int32_t stCount = AIM_OK;
  EXPECT_EQ(aim_wfx_frame_count(tdWfx.c_str(), &stCount), 2);
  EXPECT_EQ(stCount, AIM_OK);

  int32_t st0 = AIM_OK, st1 = AIM_OK, stFile = AIM_OK, fmt = 0, perm = 0;
  double orthoErr = 0.0;
  aim_wfx_frame_meta m0{}, m1{};
  aim_wfn *w0 = aim_wfx_load_frame(tdWfx.c_str(), 0, &m0, &st0);
  aim_wfn *w1 = aim_wfx_load_frame(tdWfx.c_str(), 1, &m1, &st1);
  aim_wfn *wf = aim_wfn_load_file(tdWfx.c_str(), &fmt, &orthoErr, &perm, &stFile);
  EXPECT_NE(w0, nullptr);
  EXPECT_EQ(st0, AIM_OK);
  EXPECT_NE(w1, nullptr);
  EXPECT_EQ(st1, AIM_OK);
  EXPECT_NE(wf, nullptr);
  EXPECT_EQ(stFile, AIM_OK);
  if (w0) aim_wfn_destroy(w0);
  if (w1) aim_wfn_destroy(w1);
  if (wf) aim_wfn_destroy(wf);
}

TEST(AIM_EXPORT_SPINOR_PAIR,
     unrestricted_complex_td_natural_orbitals_reconstruct_density_and_load_in_aim) {
  constexpr size_t nAO = 3;
  const double alpha = 1.0;
  const double pi = std::acos(-1.0);
  const double normS = std::pow(2.0 * alpha / pi, 0.75);
  const std::array<std::array<double, 3>, nAO> centers = {{
      {{0.0, 0.0, -1.0}},
      {{0.0, 0.0, 1.0}},
      {{0.0, 0.0, 0.0}},
  }};

  std::vector<dcomplex> overlapAO(nAO * nAO, 0.0);
  for (size_t i = 0; i < nAO; ++i) {
    for (size_t j = 0; j < nAO; ++j) {
      const double dx = centers[i][0] - centers[j][0];
      const double dy = centers[i][1] - centers[j][1];
      const double dz = centers[i][2] - centers[j][2];
      overlapAO[i + j * nAO] = std::exp(-0.5 * alpha * (dx * dx + dy * dy + dz * dz));
    }
  }

  std::vector<dcomplex> sMat = overlapAO;
  std::vector<double> sEig(nAO, 0.0);
  ASSERT_EQ(ChronusQ::HermitianEigen('V', 'U', static_cast<int>(nAO), sMat.data(),
                                     static_cast<int>(nAO), sEig.data()), 0);
  std::vector<dcomplex> sInvHalf(nAO * nAO, 0.0);
  for (size_t k = 0; k < nAO; ++k) {
    const double inv = 1.0 / std::sqrt(sEig[k]);
    for (size_t i = 0; i < nAO; ++i)
      for (size_t j = 0; j < nAO; ++j)
        sInvHalf[i + j * nAO] += inv * sMat[i + k * nAO] * std::conj(sMat[j + k * nAO]);
  }

  // Orthonormal complex vectors (u_a0, u_a1) for N_alpha = 2 and u_b0 for N_beta = 1.
  const double invSqrt2 = 1.0 / std::sqrt(2.0);
  const double invSqrt3 = 1.0 / std::sqrt(3.0);
  const std::vector<dcomplex> uAlpha = {
      dcomplex(invSqrt2, 0.0), dcomplex(0.0, invSqrt2), dcomplex(0.0, 0.0),
      dcomplex(0.0, invSqrt3), dcomplex(invSqrt3, 0.0), dcomplex(invSqrt3, 0.0),
  };
  const std::vector<dcomplex> uBeta = {
      dcomplex(invSqrt3, 0.0), dcomplex(0.0, -invSqrt3), dcomplex(invSqrt3, 0.0),
  };
  auto toAODensity = [&](const std::vector<dcomplex> &u, size_t nOcc) {
    std::vector<dcomplex> cAO(nAO * nOcc, 0.0);
    for (size_t m = 0; m < nOcc; ++m)
      for (size_t mu = 0; mu < nAO; ++mu)
        for (size_t k = 0; k < nAO; ++k)
          cAO[mu + m * nAO] += sInvHalf[mu + k * nAO] * u[k + m * nAO];
    std::vector<dcomplex> pAO(nAO * nAO, 0.0);
    for (size_t mu = 0; mu < nAO; ++mu)
      for (size_t nu = 0; nu < nAO; ++nu)
        for (size_t m = 0; m < nOcc; ++m)
          pAO[mu + nu * nAO] += cAO[mu + m * nAO] * std::conj(cAO[nu + m * nAO]);
    return pAO;
  };
  const std::vector<dcomplex> pAlpha = toAODensity(uAlpha, 2u);
  const std::vector<dcomplex> pBeta = toAODensity(uBeta, 1u);

  std::vector<double> occA, occB;
  std::vector<dcomplex> cNOa, cNOb;
  ASSERT_TRUE(makeUnrestrictedTDChannelNaturalOrbitals(
      nAO, 2.0, overlapAO, pAlpha, occA, cNOa));
  ASSERT_TRUE(makeUnrestrictedTDChannelNaturalOrbitals(
      nAO, 1.0, overlapAO, pBeta, occB, cNOb));
  EXPECT_EQ(occA.size(), 2u);
  EXPECT_EQ(occB.size(), 1u);
  EXPECT_NEAR(std::accumulate(occA.begin(), occA.end(), 0.0), 2.0, 1.0e-10);
  EXPECT_NEAR(std::accumulate(occB.begin(), occB.end(), 0.0), 1.0, 1.0e-10);

  WavefunctionSnapshot td;
  td.basisExportValid = true;
  td.isTDFrame = true;
  td.hasExtFieldFrame = true;
  td.isComplex = true;
  td.pairUnavailable = true;
  td.timeStepIndex = 0;
  td.timeAU = 0.0;
  td.nAtoms = static_cast<int32_t>(nAO);
  td.nC = 1;
  td.nElectrons = 3;
  td.nAlpha = 2;
  td.nBeta = 1;
  td.multiplicity = 2;
  td.nMO = static_cast<int32_t>(occA.size() + occB.size());
  td.nuclearCharges = {1.0, 1.0, 1.0};
  td.coordsBohr = {0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0};
  td.nuclearNames = {"H1", "H2", "H3"};
  td.atomicNumbers = {1, 1, 1};
  td.nuclearChargeModel = "POINT";
  td.largePrims.nPrimitives = static_cast<int32_t>(nAO);
  td.largePrims.centerIndex0 = {0, 1, 2};
  td.largePrims.lxyz = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  td.largePrims.keithType = {1, 1, 1};
  td.largePrims.exponents = {alpha, alpha, alpha};
  td.moOcc.reserve(static_cast<size_t>(td.nMO));
  td.moSpin.reserve(static_cast<size_t>(td.nMO));
  td.moPrimRe.assign(static_cast<size_t>(td.nMO) * nAO, 0.0);
  td.moPrimIm.assign(static_cast<size_t>(td.nMO) * nAO, 0.0);
  double maxImag = 0.0;
  auto appendChan = [&](size_t off, const std::vector<double> &occ,
                        const std::vector<dcomplex> &cNO, const std::string &spin) {
    for (size_t m = 0; m < occ.size(); ++m) {
      td.moOcc.push_back(occ[m]);
      td.moSpin.push_back(spin);
      for (size_t p = 0; p < nAO; ++p) {
        const dcomplex val = cNO[p + m * nAO] * normS;
        td.moPrimRe[(off + m) * nAO + p] = std::real(val);
        td.moPrimIm[(off + m) * nAO + p] = std::imag(val);
        maxImag = std::max(maxImag, std::abs(std::imag(val)));
      }
    }
  };
  appendChan(0u, occA, cNOa, "Alpha");
  appendChan(occA.size(), occB, cNOb, "Beta");
  EXPECT_GT(maxImag, 1.0e-3);

  td.selectedStateId = 0;
  StateIdentityRecord st;
  st.stateId = 0;
  st.method = "C-UHF";
  st.densityKind = "TD";
  st.symmetry = "UNKNOWN";
  st.spinSector = "open_shell_unrestricted";
  st.solved = true;
  st.converged = false;
  st.selected = true;
  st.links.push_back({-1, 1u, 1, "PRIMARY_ORBITALS", "PRIMARY_ORBITALS"});
  td.stateIdentities.push_back(st);
  td.rdmBasisRoots.push_back({"chronusq_electron_orbitals", static_cast<int32_t>(nAO)});

  const std::string base =
      (std::filesystem::current_path() / "aim_export_unrestricted_td_no").string();
  const std::string tdWfx = base + ".wfx";
  const std::string tdH5 = base + ".aimh5";
  std::error_code ignored;
  std::filesystem::remove(tdWfx, ignored);
  std::filesystem::remove(tdH5, ignored);
  RemoveAtExit cleanupWfx{tdWfx}, cleanupH5{tdH5};
  ASSERT_TRUE(writeWfxFile(tdWfx, td));
  auto td2 = td;
  td2.timeStepIndex = 1;
  td2.timeAU = 0.05;
  ASSERT_TRUE(appendTdWfxFrame(tdWfx, td2));
  ASSERT_TRUE(writeH5File(tdH5, td));

  int32_t stCount = AIM_OK;
  EXPECT_EQ(aim_wfx_frame_count(tdWfx.c_str(), &stCount), 2);
  EXPECT_EQ(stCount, AIM_OK);

  int32_t st0 = AIM_OK, st1 = AIM_OK, stFile = AIM_OK, stH5 = AIM_OK, fmt = 0, perm = 0;
  double orthoErr = 0.0;
  aim_wfx_frame_meta m0{}, m1{};
  aim_wfn *w0 = aim_wfx_load_frame(tdWfx.c_str(), 0, &m0, &st0);
  aim_wfn *w1 = aim_wfx_load_frame(tdWfx.c_str(), 1, &m1, &st1);
  aim_wfn *wf = aim_wfn_load_file(tdWfx.c_str(), &fmt, &orthoErr, &perm, &stFile);
  aim_wfn *wh = aim_wfn_load_file(tdH5.c_str(), &fmt, &orthoErr, &perm, &stH5);
  EXPECT_NE(w0, nullptr);
  EXPECT_EQ(st0, AIM_OK);
  EXPECT_NE(w1, nullptr);
  EXPECT_EQ(st1, AIM_OK);
  EXPECT_NE(wf, nullptr);
  EXPECT_EQ(stFile, AIM_OK);
  EXPECT_NE(wh, nullptr);
  EXPECT_EQ(stH5, AIM_OK);
  if (w0) { EXPECT_NEAR(aim_wfn_nelec(w0), 3.0, 1.0e-8); aim_wfn_destroy(w0); }
  if (w1) { EXPECT_NEAR(aim_wfn_nelec(w1), 3.0, 1.0e-8); aim_wfn_destroy(w1); }
  if (wf) { EXPECT_NEAR(aim_wfn_nelec(wf), 3.0, 1.0e-8); aim_wfn_destroy(wf); }
  if (wh) { EXPECT_NEAR(aim_wfn_nelec(wh), 3.0, 1.0e-8); aim_wfn_destroy(wh); }
}

/* A restricted frame of a real-time run: its density is complex Hermitian and, kept by a unitary propagation, that of
 * a determinant. Its natural orbitals are complex with the occupations 2 and 0, and they are what a frame is exported
 * as (the orbitals of the initial state with the diagonal of the density in them are not the density of the frame). */
TEST(AIM_EXPORT_SPINOR_PAIR, closed_shell_complex_td_natural_orbitals_load_as_a_determinant_in_aim) {
  constexpr size_t nAO = 3;
  const double alpha = 1.0;
  const double pi = std::acos(-1.0);
  const double normS = std::pow(2.0 * alpha / pi, 0.75);
  const std::array<std::array<double, 3>, nAO> centers = {{
      {{0.0, 0.0, -1.0}}, {{0.0, 0.0, 1.0}}, {{0.0, 0.0, 0.0}},
  }};
  std::vector<dcomplex> overlapAO(nAO * nAO, 0.0);
  for (size_t i = 0; i < nAO; ++i)
    for (size_t j = 0; j < nAO; ++j) {
      const double dx = centers[i][0] - centers[j][0], dy = centers[i][1] - centers[j][1],
                   dz = centers[i][2] - centers[j][2];
      overlapAO[i + j * nAO] = std::exp(-0.5 * alpha * (dx * dx + dy * dy + dz * dz));
    }
  std::vector<dcomplex> sMat = overlapAO;
  std::vector<double> sEig(nAO, 0.0);
  ASSERT_EQ(ChronusQ::HermitianEigen('V', 'U', static_cast<int>(nAO), sMat.data(),
                                     static_cast<int>(nAO), sEig.data()), 0);
  std::vector<dcomplex> sInvHalf(nAO * nAO, 0.0);
  for (size_t k = 0; k < nAO; ++k) {
    const double inv = 1.0 / std::sqrt(sEig[k]);
    for (size_t i = 0; i < nAO; ++i)
      for (size_t j = 0; j < nAO; ++j)
        sInvHalf[i + j * nAO] += inv * sMat[i + k * nAO] * std::conj(sMat[j + k * nAO]);
  }
  // two orthonormal complex vectors, each holding two electrons: the density P = 2 sum_i c_i c_i^H of a determinant
  const double invSqrt2 = 1.0 / std::sqrt(2.0), invSqrt3 = 1.0 / std::sqrt(3.0);
  const std::vector<dcomplex> u = {
      dcomplex(invSqrt2, 0.0), dcomplex(0.0, invSqrt2), dcomplex(0.0, 0.0),
      dcomplex(0.0, invSqrt3), dcomplex(invSqrt3, 0.0), dcomplex(invSqrt3, 0.0),
  };
  std::vector<dcomplex> cAO(nAO * 2u, 0.0), pAO(nAO * nAO, 0.0);
  for (size_t m = 0; m < 2u; ++m)
    for (size_t mu = 0; mu < nAO; ++mu)
      for (size_t k = 0; k < nAO; ++k) cAO[mu + m * nAO] += sInvHalf[mu + k * nAO] * u[k + m * nAO];
  for (size_t mu = 0; mu < nAO; ++mu)
    for (size_t nu = 0; nu < nAO; ++nu)
      for (size_t m = 0; m < 2u; ++m) pAO[mu + nu * nAO] += 2.0 * cAO[mu + m * nAO] * std::conj(cAO[nu + m * nAO]);

  DensityNaturalOrbitals<dcomplex> no;
  std::string why;
  ASSERT_TRUE(makeDensityNaturalOrbitals<dcomplex>(nAO, overlapAO, pAO, 2.0, no, &why)) << why;
  EXPECT_NEAR(no.occupations[0], 2.0, 1.0e-12);
  EXPECT_NEAR(no.occupations[1], 2.0, 1.0e-12);
  EXPECT_NEAR(no.occupations[2], 0.0, 1.0e-12);
  EXPECT_NEAR(no.trace, 4.0, 1.0e-12);
  EXPECT_LT(no.maxDensityResidual, 1.0e-12);

  WavefunctionSnapshot td;
  td.basisExportValid = true;
  td.isTDFrame = true;
  td.hasExtFieldFrame = true;
  td.isComplex = true;
  td.timeStepIndex = 3;
  td.timeAU = 0.15;
  td.nAtoms = static_cast<int32_t>(nAO);
  td.nC = 1;
  td.netCharge = -1;
  td.nElectrons = 4;
  td.nAlpha = 2;
  td.nBeta = 2;
  td.multiplicity = 1;
  td.nMO = 2;
  td.nuclearCharges = {1.0, 1.0, 1.0};
  td.coordsBohr = {0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0};
  td.nuclearNames = {"H1", "H2", "H3"};
  td.atomicNumbers = {1, 1, 1};
  td.nuclearChargeModel = "POINT";
  td.largePrims.nPrimitives = static_cast<int32_t>(nAO);
  td.largePrims.centerIndex0 = {0, 1, 2};
  td.largePrims.lxyz = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  td.largePrims.keithType = {1, 1, 1};
  td.largePrims.exponents = {alpha, alpha, alpha};
  td.moOcc = {no.occupations[0], no.occupations[1]};
  td.moSpin = {"Alpha and Beta", "Alpha and Beta"};
  td.moPrimRe.assign(2u * nAO, 0.0);
  td.moPrimIm.assign(2u * nAO, 0.0);
  double maxImag = 0.0;
  for (size_t m = 0; m < 2u; ++m)
    for (size_t p = 0; p < nAO; ++p) {
      const dcomplex value = no.coefficients[p + m * nAO] * normS;
      td.moPrimRe[m * nAO + p] = std::real(value);
      td.moPrimIm[m * nAO + p] = std::imag(value);
      maxImag = std::max(maxImag, std::abs(std::imag(value)));
    }
  EXPECT_GT(maxImag, 1.0e-3) << "the imaginary part of the density is in the orbitals";
  td.selectedStateId = 0;
  StateIdentityRecord st;
  st.stateId = 0;
  st.method = "C-RHF";
  st.densityKind = "TD";
  st.symmetry = "UNKNOWN";
  st.spinSector = "closed_shell";
  st.solved = true;
  st.converged = false;
  st.selected = true;
  st.links.push_back({-1, 1u, 1, "PRIMARY_ORBITALS", "PRIMARY_ORBITALS"});
  td.stateIdentities.push_back(st);
  td.rdmBasisRoots.push_back({"chronusq_electron_orbitals", static_cast<int32_t>(nAO)});

  const std::string tdWfx =
      (std::filesystem::current_path() / "aim_export_restricted_td_no.wfx").string();
  std::error_code ignored;
  std::filesystem::remove(tdWfx, ignored);
  RemoveAtExit cleanup{tdWfx};
  ASSERT_TRUE(writeWfxFile(tdWfx, td));
  int32_t status = AIM_OK;
  aim_wfx_frame_meta meta{};
  aim_wfn *w = aim_wfx_load_frame(tdWfx.c_str(), 0, &meta, &status);
  ASSERT_NE(w, nullptr) << "status " << status << ": " << aim_last_error_detail();
  EXPECT_EQ(status, AIM_OK);
  EXPECT_NEAR(aim_wfn_nelec(w), 4.0, 1.0e-8);
  char reason[64] = "";
  EXPECT_EQ(aim_wfn_pair_density_unavailable(w, reason, sizeof(reason)), 0)
      << "occupations 2 and 0: a determinant, with the pair density it has (" << reason << ")";
  EXPECT_EQ(meta.time_step_index, 3);
  EXPECT_NEAR(meta.time_au, 0.15, 1.0e-12);
  aim_wfn_destroy(w);
}
#endif

// ---------------------------------------------------------------------------------------
// Natural orbitals of a density that was read (SCF/ALG=SKIP with SCF/GUESS=READDEN)
// ---------------------------------------------------------------------------------------

namespace {

// A fixed, well conditioned, symmetric positive-definite metric and an M-orthonormal basis built from it.
template <typename ScalarT>
struct DensityFixture {
  size_t n = 5;
  std::vector<ScalarT> metric;
  std::vector<ScalarT> orthonormal;  // columns, C^H M C = 1

  explicit DensityFixture(bool complexValues) : metric(25), orthonormal(25) {
    for (size_t j = 0; j < n; ++j)
      for (size_t i = 0; i < n; ++i) {
        const double distance = static_cast<double>(i > j ? i - j : j - i);
        const double value = i == j ? 1.0 : 0.35 / (1.0 + distance);
        ScalarT x = ScalarT(value);
        if constexpr (std::is_same_v<ScalarT, dcomplex>) {
          if (complexValues && i != j)
            x = dcomplex(value, (i < j ? 1.0 : -1.0) * 0.08 / (1.0 + distance));
        }
        metric[i + j * n] = x;
      }
    // Gram-Schmidt of the unit vectors in the metric, from a deterministic, non-diagonal start.
    for (size_t k = 0; k < n; ++k) {
      std::vector<ScalarT> v(n, ScalarT(0.0));
      for (size_t i = 0; i < n; ++i)
        v[i] = ScalarT(((i + 2u * k) % n == 0 ? 1.0 : 0.0) + 0.15 * static_cast<double>((i + 1u) * (k + 2u) % 7u));
      for (size_t m = 0; m < k; ++m) {
        ScalarT overlap = ScalarT(0.0);
        for (size_t a = 0; a < n; ++a)
          for (size_t b = 0; b < n; ++b)
            overlap += naturalOrbitalConj(orthonormal[a + m * n]) * metric[a + b * n] * v[b];
        for (size_t a = 0; a < n; ++a) v[a] -= overlap * orthonormal[a + m * n];
      }
      double norm2 = 0.0;
      for (size_t a = 0; a < n; ++a)
        for (size_t b = 0; b < n; ++b)
          norm2 += std::real(naturalOrbitalConj(v[a]) * metric[a + b * n] * v[b]);
      for (size_t a = 0; a < n; ++a) orthonormal[a + k * n] = v[a] / std::sqrt(norm2);
    }
  }

  std::vector<ScalarT> density(const std::vector<double> &occupations) const {
    std::vector<ScalarT> d(n * n, ScalarT(0.0));
    for (size_t k = 0; k < occupations.size(); ++k)
      for (size_t j = 0; j < n; ++j)
        for (size_t i = 0; i < n; ++i)
          d[i + j * n] += occupations[k] * orthonormal[i + k * n] * naturalOrbitalConj(orthonormal[j + k * n]);
    return d;
  }
};

template <typename ScalarT>
void expectDensityNaturalOrbitals(bool complexValues) {
  const DensityFixture<ScalarT> fixture(complexValues);
  const size_t n = fixture.n;

  // An idempotent closed-shell density (a converged determinant), the READDEN restart case.
  {
    const auto density = fixture.density({2.0, 2.0, 0.0, 0.0, 0.0});
    DensityNaturalOrbitals<ScalarT> no;
    std::string why;
    ASSERT_TRUE(makeDensityNaturalOrbitals<ScalarT>(n, fixture.metric, density, 2.0, no, &why)) << why;
    ASSERT_EQ(no.occupations.size(), n);
    EXPECT_NEAR(no.occupations[0], 2.0, 1.0e-12);
    EXPECT_NEAR(no.occupations[1], 2.0, 1.0e-12);
    for (size_t k = 2; k < n; ++k) EXPECT_NEAR(no.occupations[k], 0.0, 1.0e-12);
    EXPECT_NEAR(no.trace, 4.0, 1.0e-12);
    EXPECT_LT(no.maxOrthonormalityDefect, 1.0e-12);
    EXPECT_LT(no.maxDensityResidual, 1.0e-12);
  }

  // A fractional density (a read density that is not idempotent): the eigenvalues are the
  // occupations, in descending order, and the trace is whatever the density holds.
  {
    const std::vector<double> occupations = {1.75, 0.94, 0.31, 0.0125, 0.0};
    const auto density = fixture.density(occupations);
    DensityNaturalOrbitals<ScalarT> no;
    std::string why;
    ASSERT_TRUE(makeDensityNaturalOrbitals<ScalarT>(n, fixture.metric, density, 2.0, no, &why)) << why;
    for (size_t k = 0; k < n; ++k) EXPECT_NEAR(no.occupations[k], occupations[k], 1.0e-11) << k;
    EXPECT_NEAR(no.trace, std::accumulate(occupations.begin(), occupations.end(), 0.0), 1.0e-11);
    // C diag(n) C^H reproduces the density exactly: the natural orbitals carry the whole of it.
    for (size_t j = 0; j < n; ++j)
      for (size_t i = 0; i < n; ++i) {
        ScalarT rebuilt = ScalarT(0.0);
        for (size_t k = 0; k < n; ++k)
          rebuilt += no.coefficients[i + k * n] * no.occupations[k] * naturalOrbitalConj(no.coefficients[j + k * n]);
        EXPECT_NEAR(std::abs(rebuilt - density[i + j * n]), 0.0, 1.0e-11);
      }
  }

  // A density that does not hold the molecule's electrons is reported with its own trace, never scaled.
  {
    const auto density = fixture.density({0.9987, 0.9987, 0.0, 0.0, 0.0});
    DensityNaturalOrbitals<ScalarT> no;
    ASSERT_TRUE(makeDensityNaturalOrbitals<ScalarT>(n, fixture.metric, density, 1.0, no));
    EXPECT_NEAR(no.trace, 2.0 * 0.9987, 1.0e-12);
  }

  // Refusals: an occupation above the range, a density that is not Hermitian, and a metric that is not positive.
  {
    DensityNaturalOrbitals<ScalarT> no;
    std::string why;
    EXPECT_FALSE(makeDensityNaturalOrbitals<ScalarT>(n, fixture.metric, fixture.density({1.5, 0.5, 0.0, 0.0, 0.0}), 1.0, no, &why));
    EXPECT_NE(why.find("range"), std::string::npos) << why;

    auto skewed = fixture.density({1.0, 1.0, 0.0, 0.0, 0.0});
    skewed[1] += ScalarT(0.01);
    EXPECT_FALSE(makeDensityNaturalOrbitals<ScalarT>(n, fixture.metric, skewed, 1.0, no, &why));
    EXPECT_NE(why.find("Hermitian"), std::string::npos) << why;

    auto indefinite = fixture.metric;
    indefinite[0] = ScalarT(-1.0);
    EXPECT_FALSE(makeDensityNaturalOrbitals<ScalarT>(n, indefinite, fixture.density({1.0, 0.0, 0.0, 0.0, 0.0}), 1.0, no, &why));
    EXPECT_NE(why.find("positive"), std::string::npos) << why;

    EXPECT_FALSE(makeDensityNaturalOrbitals<ScalarT>(n, fixture.metric, std::vector<ScalarT>(3), 1.0, no, &why));
  }
}

} // namespace

TEST(AIM_EXPORT_DENSITY_ONLY, natural_orbitals_of_a_read_real_density_carry_the_density_exactly) {
  expectDensityNaturalOrbitals<double>(false);
}

TEST(AIM_EXPORT_DENSITY_ONLY, natural_orbitals_of_a_read_complex_density_carry_the_density_exactly) {
  expectDensityNaturalOrbitals<dcomplex>(true);
}

// ---------------------------------------------------------------------------------------
// Exchange-correlation functional definition of a Kohn-Sham state
// (<AIM Exchange-Correlation Functional Definition>, /system/xc_definition)
// ---------------------------------------------------------------------------------------
#if defined(CQ_ENABLE_AIM_WFX) && defined(CQ_ENABLE_AIM_H5)
namespace {

// A B3LYP whose libxc mixture was changed after construction (the exchange weight 0.72 -> 0.70): a fresh
// libxc handle, which the expansion reads, holds the defaults, so the definition cannot reproduce this object.
struct TunedB3LYP : public ChronusQ::B3LYP {
  void tune() {
    double ext[3] = {0.20, 0.70, 0.81};
    xc_func_set_ext_params(&functional_, ext);
  }
};

XCFunctionalDefinition b3lypLikeDefinition() {
  XCFunctionalDefinition d;
  d.present = true;
  d.name = "B3LYP";
  d.evaluator = "libxc 7.0.0";
  d.spinForm = "collinear";
  d.exactExchange = {0.2, 0.0, 0.0};
  d.exchangeInTwoElectron = 1;
  d.quadrature = "in-house Becke-partitioned grid, 99 radial x 302 angular points per atom";
  d.components = {{1, 0.08, "XC_LDA_X"}, {106, 0.72, "XC_GGA_X_B88"},
                  {8, 0.19, "XC_LDA_C_VWN_RPA"}, {131, 0.81, "XC_GGA_C_LYP"}};
  return d;
}

double parseReal(const std::string &text) { return std::strtod(text.c_str(), nullptr); }

XCDefinitionSource inHouse(const std::vector<std::shared_ptr<ChronusQ::DFTFunctional>> &list,
                           const std::string &shortName) {
  XCDefinitionSource source;
  source.functionals = &list;
  source.shortName = shortName;
  source.nRad = 99;
  source.nAng = 302;
  source.epsilon = 1.0e-12;
  return source;
}

XCFunctionalDefinition describeGauXC(const std::string &name, ExchCXX::Backend backend, ExchCXX::Spin spin,
                                     ExchCXX::HybCoeffs hyb, const std::string &custom = {}) {
  ChronusQ::GauXCUtils g;
  g.xcDescribed = true;
  g.xcFunctionalName = name;
  g.xcBackend = backend;
  g.xcSpin = spin;
  g.hybridCoefficients = hyb;
  g.xHFX = hyb.alpha;
  g.xcCustomKernels = custom;
  g.xcQuadrature = "GauXC UltraFineGrid, 99 radial x 590 angular points per atom";
  XCDefinitionSource source;
  source.useGauXC = true;
  source.gauxc = &g;
  return buildXCFunctionalDefinition(source);
}

} // namespace

TEST(AIM_EXPORT_XC_DEFINITION, writes_the_record_to_wfx_and_aimh5_with_the_same_numbers) {
  const std::string path = (std::filesystem::current_path() / "aim_export_xc_definition.aimh5").string();
  std::error_code removeError;
  std::filesystem::remove(path, removeError);
  RemoveAtExit cleanup{path};

  auto snap = makeSparseStateSnapshot();
  snap.isKSDFT = true;
  snap.pairUnavailable = true;
  snap.nativeEnergy = waterLikeManifest();
  snap.xcDefinition = b3lypLikeDefinition();
  const std::string wfx = formatWfxString(snap);
  const std::string open = "<AIM Exchange-Correlation Functional Definition>\n";
  const std::string close = "</AIM Exchange-Correlation Functional Definition>";
  ASSERT_EQ(countTag(wfx, "<AIM Exchange-Correlation Functional Definition>"), 1u);
  const std::string body = between(wfx, open, close);
  ASSERT_FALSE(body.empty());
  EXPECT_EQ(body.rfind(" VERSION 1\n NAME B3LYP\n EVALUATOR libxc 7.0.0\n SPIN_FORM collinear\n", 0), 0u) << body;
  EXPECT_NE(body.find(" EXCHANGE_IN_TWO_ELECTRON 1\n QUADRATURE in-house Becke-partitioned grid"), std::string::npos);
  const auto real17 = [](double value) {
    char text[64];
    std::snprintf(text, sizeof(text), "%.17e", value);
    return std::string(text);
  };
  EXPECT_NE(body.find(" COMPONENT 106 " + real17(0.72) + " XC_GGA_X_B88\n"), std::string::npos) << body;
  EXPECT_NE(body.find(" COMPONENT 131 " + real17(0.81) + " XC_GGA_C_LYP\n"), std::string::npos) << body;
  EXPECT_NE(body.find(" EXACT_EXCHANGE " + real17(0.2) + " " + real17(0.0) + " " + real17(0.0) + "\n"),
            std::string::npos) << body;
  // the block follows the energy manifest, which it is compared with
  EXPECT_LT(wfx.find("</AIM Native Energy Terms>"), wfx.find(open));
  // the pair density stays declared unavailable
  EXPECT_NE(wfx.find("<AIM Pair Density Unavailable>"), std::string::npos);

  ASSERT_TRUE(writeH5File(path, snap));
  H5Handle file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  ASSERT_GE(file.id, 0);
  H5Handle group(H5Gopen2(file.id, "/system/xc_definition", H5P_DEFAULT), H5Gclose);
  ASSERT_GE(group.id, 0);
  int32_t version = 0, inTwoElectron = 0;
  ASSERT_TRUE(readH5Scalar(group.id, "version", H5T_NATIVE_INT32, version));
  ASSERT_TRUE(readH5Scalar(group.id, "exchange_in_two_electron", H5T_NATIVE_INT32, inTwoElectron));
  EXPECT_EQ(version, 1);
  EXPECT_EQ(inTwoElectron, 1);
  std::string name, evaluator, spinForm, quadrature;
  ASSERT_TRUE(readH5String(group.id, "name", name));
  ASSERT_TRUE(readH5String(group.id, "evaluator", evaluator));
  ASSERT_TRUE(readH5String(group.id, "spin_form", spinForm));
  ASSERT_TRUE(readH5String(group.id, "quadrature", quadrature));
  EXPECT_EQ(name, "B3LYP");
  EXPECT_EQ(evaluator, "libxc 7.0.0");
  EXPECT_EQ(spinForm, "collinear");
  EXPECT_EQ(quadrature, snap.xcDefinition.quadrature);
  std::vector<double> exactExchange, coefficients;
  std::vector<int32_t> numbers;
  std::vector<std::string> names;
  ASSERT_TRUE(readH5Doubles(group.id, "exact_exchange", exactExchange));
  ASSERT_TRUE(readH5Doubles(group.id, "component_coefficient", coefficients));
  ASSERT_TRUE(readH5Ints(group.id, "component_libxc_id", numbers));
  ASSERT_TRUE(readH5Strings(group.id, "component_name", names));
  EXPECT_EQ(exactExchange, (std::vector<double>{0.2, 0.0, 0.0}));
  EXPECT_EQ(numbers, (std::vector<int32_t>{1, 106, 8, 131}));
  EXPECT_EQ(names, (std::vector<std::string>{"XC_LDA_X", "XC_GGA_X_B88", "XC_LDA_C_VWN_RPA", "XC_GGA_C_LYP"}));
  ASSERT_EQ(coefficients.size(), 4u);
  // the WFX text and the AIM-H5 dataset hold the same doubles, to the last bit
  std::istringstream lines(body);
  std::string line;
  size_t k = 0;
  while (std::getline(lines, line)) {
    if (line.rfind(" COMPONENT ", 0) != 0) continue;
    std::istringstream fields(line.substr(11));
    int number = 0;
    std::string value, componentName;
    fields >> number >> value >> componentName;
    ASSERT_LT(k, coefficients.size());
    EXPECT_EQ(number, numbers[k]);
    EXPECT_EQ(parseReal(value), coefficients[k]) << line;
    EXPECT_EQ(componentName, names[k]);
    ++k;
  }
  EXPECT_EQ(k, 4u);
}

TEST(AIM_EXPORT_XC_DEFINITION, writes_nothing_while_the_definition_is_withheld) {
  const std::string path = (std::filesystem::current_path() / "aim_export_xc_definition_withheld.aimh5").string();
  std::error_code removeError;
  std::filesystem::remove(path, removeError);
  RemoveAtExit cleanup{path};

  auto snap = makeSparseStateSnapshot();
  snap.isKSDFT = true;
  snap.pairUnavailable = true;
  snap.xcDefinition = b3lypLikeDefinition();
  snap.xcDefinition.present = false;
  snap.xcDefinition.withheldReason = "the expanded definition differs from the evaluated functionals";
  EXPECT_EQ(formatWfxString(snap).find("Exchange-Correlation Functional Definition"), std::string::npos);
  ASSERT_TRUE(writeH5File(path, snap));
  H5Handle file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  ASSERT_GE(file.id, 0);
  EXPECT_EQ(H5Lexists(file.id, "/system/xc_definition", H5P_DEFAULT), 0);
}

TEST(AIM_EXPORT_XC_DEFINITION, writes_the_record_where_the_native_energy_manifest_is_withheld) {
  const std::string path = (std::filesystem::current_path() / "aim_export_xc_definition_no_manifest.aimh5").string();
  std::error_code removeError;
  std::filesystem::remove(path, removeError);
  RemoveAtExit cleanup{path};

  // an X2C state: two-component, so noncollinear; its manifest is withheld because the one-electron operator
  // is not T + V_ne, and the record is written all the same
  auto snap = makeSparseStateSnapshot();
  snap.isKSDFT = true;
  snap.pairUnavailable = true;
  snap.nativeEnergy.withheldReason = "X2C one-electron operator: not a kinetic plus nuclear-attraction operator";
  snap.xcDefinition = b3lypLikeDefinition();
  snap.xcDefinition.spinForm = "noncollinear";
  const std::string wfx = formatWfxString(snap);
  EXPECT_EQ(wfx.find("<AIM Native Energy Terms>"), std::string::npos);
  ASSERT_EQ(countTag(wfx, "<AIM Exchange-Correlation Functional Definition>"), 1u);
  const std::string body = between(wfx, "<AIM Exchange-Correlation Functional Definition>\n",
                                   "</AIM Exchange-Correlation Functional Definition>");
  EXPECT_NE(body.find(" SPIN_FORM noncollinear\n"), std::string::npos) << body;
  EXPECT_NE(body.find(" COMPONENT 131 "), std::string::npos) << body;

  ASSERT_TRUE(writeH5File(path, snap));
  H5Handle file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  ASSERT_GE(file.id, 0);
  EXPECT_EQ(H5Lexists(file.id, "/system/native_energy_terms", H5P_DEFAULT), 0);
  H5Handle group(H5Gopen2(file.id, "/system/xc_definition", H5P_DEFAULT), H5Gclose);
  ASSERT_GE(group.id, 0);
  std::string spinForm;
  ASSERT_TRUE(readH5String(group.id, "spin_form", spinForm));
  EXPECT_EQ(spinForm, "noncollinear");
}

TEST(AIM_EXPORT_XC_DEFINITION, withholds_the_record_of_a_collinear_state_with_a_non_standard_operator) {
  using ChronusQ::HamiltonianOptions;
  using ChronusQ::X2C_TYPE;
  HamiltonianOptions standard;
  EXPECT_TRUE(nonStandardOneElectronOperator(standard).empty());
  EXPECT_TRUE(xcDefinitionOperatorWithholdReason(true, nonStandardOneElectronOperator(standard)).empty());
  EXPECT_TRUE(xcDefinitionOperatorWithholdReason(false, nonStandardOneElectronOperator(standard)).empty());

  // spin-free X2C and the perturbative corrections: no file record declares the operator of a collinear state,
  // so it gets no functional record; a noncollinear state declares it by <Relativistic Hamiltonian> and keeps it
  HamiltonianOptions x2c;
  x2c.x2cType = X2C_TYPE::ONEE;
  HamiltonianOptions scalar;
  scalar.PerturbativeScalarRelativity = true;
  HamiltonianOptions spinOrbit;
  spinOrbit.PerturbativeSpinOrbit = true;
  for (const HamiltonianOptions *h : {&x2c, &scalar, &spinOrbit}) {
    const std::string nonStandard = nonStandardOneElectronOperator(*h);
    ASSERT_FALSE(nonStandard.empty());
    EXPECT_EQ(xcDefinitionOperatorWithholdReason(true, nonStandard),
              "non-standard one-electron operator not declared in the file");
    EXPECT_TRUE(xcDefinitionOperatorWithholdReason(false, nonStandard).empty());
  }
}

TEST(AIM_EXPORT_XC_DEFINITION, in_house_functionals_expand_into_their_libxc_leaves) {
  using namespace ChronusQ;
  {
    std::vector<std::shared_ptr<DFTFunctional>> list{std::make_shared<B3LYP>()};
    const auto d = buildXCFunctionalDefinition(inHouse(list, "RB3LYP"));
    ASSERT_TRUE(d.present) << d.withheldReason;
    EXPECT_EQ(d.name, "B3LYP");
    EXPECT_EQ(d.spinForm, "collinear");
    EXPECT_EQ(d.evaluator.rfind("libxc ", 0), 0u) << d.evaluator;
    EXPECT_EQ(d.exchangeInTwoElectron, 1);
    EXPECT_EQ(d.exactExchange[0], list.back()->xHFX);
    EXPECT_NEAR(d.exactExchange[0], 0.2, 1.0e-15);
    EXPECT_EQ(d.exactExchange[1], 0.0);
    EXPECT_EQ(d.exactExchange[2], 0.0);
    ASSERT_EQ(d.components.size(), 4u);
    const int32_t numbers[4] = {1, 106, 8, 131};
    const double coefficients[4] = {0.08, 0.72, 0.19, 0.81};
    const char *names[4] = {"XC_LDA_X", "XC_GGA_X_B88", "XC_LDA_C_VWN_RPA", "XC_GGA_C_LYP"};
    for (size_t i = 0; i < 4; ++i) {
      EXPECT_EQ(d.components[i].libxcNumber, numbers[i]);
      EXPECT_NEAR(d.components[i].coefficient, coefficients[i], 1.0e-14);
      EXPECT_EQ(d.components[i].name, names[i]);
    }
  }
  {
    // LSDA of the in-house engine: Slater exchange and VWN with the RPA parameters
    std::vector<std::shared_ptr<DFTFunctional>> list{std::make_shared<SlaterExchange>(), std::make_shared<VWNV>()};
    const auto d = buildXCFunctionalDefinition(inHouse(list, "ULSDA"));
    ASSERT_TRUE(d.present) << d.withheldReason;
    EXPECT_EQ(d.name, "LSDA");
    EXPECT_EQ(d.exactExchange[0], 0.0);
    ASSERT_EQ(d.components.size(), 2u);
    EXPECT_EQ(d.components[0].libxcNumber, 1);
    EXPECT_EQ(d.components[1].libxcNumber, 8);
    EXPECT_EQ(d.components[0].coefficient, 1.0);
    EXPECT_EQ(d.components[1].coefficient, 1.0);
  }
  {
    // the true VWN fit V of the SVWN5 keyword is another functional than the RPA one
    std::vector<std::shared_ptr<DFTFunctional>> list{std::make_shared<SlaterExchange>(), std::make_shared<VWNV_G>()};
    const auto d = buildXCFunctionalDefinition(inHouse(list, "RSVWN5"));
    ASSERT_TRUE(d.present) << d.withheldReason;
    ASSERT_EQ(d.components.size(), 2u);
    EXPECT_EQ(d.components[1].libxcNumber, 7);
  }
  {
    // the exchange fraction is that of the last functional, as KohnSham::formFock takes it
    std::vector<std::shared_ptr<DFTFunctional>> list{std::make_shared<PBE0>()};
    const auto d = buildXCFunctionalDefinition(inHouse(list, "RPBE0"));
    ASSERT_TRUE(d.present) << d.withheldReason;
    EXPECT_NEAR(d.exactExchange[0], 0.25, 1.0e-15);
    ASSERT_EQ(d.components.size(), 2u);
    EXPECT_EQ(d.components[0].libxcNumber, 101);
    EXPECT_NEAR(d.components[0].coefficient, 0.75, 1.0e-15);
    EXPECT_EQ(d.components[1].libxcNumber, 130);
  }
  {
    // the noncollinear flag follows the caller: a generalized or two-component state
    std::vector<std::shared_ptr<DFTFunctional>> list{std::make_shared<BEightyEight>(), std::make_shared<LYP>()};
    XCDefinitionSource source = inHouse(list, "GBLYP");
    source.collinear = false;
    const auto d = buildXCFunctionalDefinition(source);
    ASSERT_TRUE(d.present) << d.withheldReason;
    EXPECT_EQ(d.spinForm, "noncollinear");
    EXPECT_EQ(d.name, "BLYP");
  }
}

TEST(AIM_EXPORT_XC_DEFINITION, refuses_a_functional_the_expansion_cannot_reproduce) {
  using namespace ChronusQ;
  auto tuned = std::make_shared<TunedB3LYP>();
  tuned->tune();
  std::vector<std::shared_ptr<DFTFunctional>> list{tuned};
  const auto d = buildXCFunctionalDefinition(inHouse(list, "RB3LYP"));
  EXPECT_FALSE(d.present);
  EXPECT_NE(d.withheldReason.find("differs from the evaluated functionals"), std::string::npos) << d.withheldReason;
  EXPECT_TRUE(d.components.empty());

  std::vector<std::shared_ptr<DFTFunctional>> none;
  const auto empty = buildXCFunctionalDefinition(inHouse(none, "RB3LYP"));
  EXPECT_FALSE(empty.present);
  EXPECT_FALSE(empty.withheldReason.empty());
}

TEST(AIM_EXPORT_XC_DEFINITION, gauxc_table_is_checked_against_the_exchcxx_functional) {
  using ExchCXX::Backend;
  using ExchCXX::HybCoeffs;
  using ExchCXX::Spin;
  {
    const auto d = describeGauXC("B3LYP", Backend::libxc, Spin::Unpolarized, HybCoeffs{0.2, 0.0, 0.0});
    ASSERT_TRUE(d.present) << d.withheldReason;
    EXPECT_EQ(d.name, "B3LYP");
    EXPECT_EQ(d.evaluator.rfind("exchcxx-libxc ", 0), 0u) << d.evaluator;
    EXPECT_EQ(d.exactExchange[0], 0.2);
    ASSERT_EQ(d.components.size(), 4u);
    const int32_t numbers[4] = {1, 106, 8, 131};
    for (size_t i = 0; i < 4; ++i) EXPECT_EQ(d.components[i].libxcNumber, numbers[i]);
    EXPECT_EQ(d.components[2].name, "XC_LDA_C_VWN_RPA");
  }
  {
    // the exact-exchange coefficient of the integrator must be the one of the table
    const auto d = describeGauXC("B3LYP", Backend::libxc, Spin::Unpolarized, HybCoeffs{0.25, 0.0, 0.0});
    EXPECT_FALSE(d.present);
    EXPECT_NE(d.withheldReason.find("exact-exchange coefficients"), std::string::npos) << d.withheldReason;
  }
  {
    // ExchCXX LDA is Slater exchange alone; SVWN5 is Slater with the RPA-parameter VWN (Kernel::VWN5)
    const auto lda = describeGauXC("LDA", Backend::libxc, Spin::Unpolarized, HybCoeffs{0.0, 0.0, 0.0});
    ASSERT_TRUE(lda.present) << lda.withheldReason;
    ASSERT_EQ(lda.components.size(), 1u);
    EXPECT_EQ(lda.components[0].libxcNumber, 1);
    const auto svwn = describeGauXC("SVWN5", Backend::libxc, Spin::Unpolarized, HybCoeffs{0.0, 0.0, 0.0});
    ASSERT_TRUE(svwn.present) << svwn.withheldReason;
    ASSERT_EQ(svwn.components.size(), 2u);
    EXPECT_EQ(svwn.components[1].libxcNumber, 8);
  }
  {
    const auto d = describeGauXC("PBE0", Backend::libxc, Spin::Polarized, HybCoeffs{0.25, 0.0, 0.0});
    ASSERT_TRUE(d.present) << d.withheldReason;
    ASSERT_EQ(d.components.size(), 2u);
    EXPECT_EQ(d.components[0].libxcNumber, 101);
    EXPECT_EQ(d.components[0].coefficient, 0.75);
    EXPECT_EQ(d.components[1].libxcNumber, 130);
  }
  {
    // a custom functional is the kernel list of the input
    const auto d = describeGauXC("CUSTOM", Backend::libxc, Spin::Unpolarized, HybCoeffs{0.2, 0.0, 0.0},
                                 "SLATEREXCHANGE 0.08\nB88 0.72\nVWN5 0.19\nLYP 0.81\n");
    ASSERT_TRUE(d.present) << d.withheldReason;
    ASSERT_EQ(d.components.size(), 4u);
    EXPECT_EQ(d.components[1].libxcNumber, 106);
    EXPECT_EQ(d.components[1].coefficient, 0.72);
    const auto bad = describeGauXC("CUSTOM", Backend::libxc, Spin::Unpolarized, HybCoeffs{0.2, 0.0, 0.0},
                                   "NOSUCHKERNEL 1.0\n");
    EXPECT_FALSE(bad.present);
    EXPECT_FALSE(bad.withheldReason.empty());
  }
  {
    const auto d = describeGauXC("NOSUCHFUNCTIONAL", Backend::libxc, Spin::Unpolarized, HybCoeffs{0.0, 0.0, 0.0});
    EXPECT_FALSE(d.present);
    EXPECT_NE(d.withheldReason.find("no entry in the export table"), std::string::npos) << d.withheldReason;
  }
}

TEST(AIM_EXPORT_XC_DEFINITION, range_separated_builtin_kernels_keep_their_name_and_the_real_triple) {
  using ExchCXX::Backend;
  using ExchCXX::HybCoeffs;
  using ExchCXX::Spin;
  {
    const auto d = describeGauXC("CAMB3LYP", Backend::builtin, Spin::Unpolarized, HybCoeffs{0.65, -0.46, 0.33});
    ASSERT_TRUE(d.present) << d.withheldReason;
    EXPECT_EQ(d.evaluator, "exchcxx-builtin");
    EXPECT_EQ(d.exactExchange[0], 0.65);
    EXPECT_EQ(d.exactExchange[1], -0.46);
    EXPECT_EQ(d.exactExchange[2], 0.33);
    ASSERT_EQ(d.components.size(), 4u);
    EXPECT_EQ(d.components[1].libxcNumber, 0);       // ITYH_X_033 has no libxc number
    EXPECT_EQ(d.components[1].name, "ITYH_X_033");
    EXPECT_EQ(d.components[1].coefficient, 0.46);
    EXPECT_EQ(d.components[2].libxcNumber, 7);       // the builtin VWN kernel is the libxc VWN fit V
    EXPECT_EQ(d.components[2].name, "XC_LDA_C_VWN");
  }
  {
    const auto d = describeGauXC("HSE06", Backend::builtin, Spin::Unpolarized, HybCoeffs{0.0, 0.25, 0.11});
    ASSERT_TRUE(d.present) << d.withheldReason;
    ASSERT_EQ(d.components.size(), 3u);
    EXPECT_EQ(d.components[1].libxcNumber, 0);
    EXPECT_EQ(d.components[1].name, "HSE06_wPBEh_X");
    EXPECT_EQ(d.components[1].coefficient, -0.25);
    EXPECT_EQ(d.exactExchange[1], 0.25);
    EXPECT_EQ(d.exactExchange[2], 0.11);
  }
  {
    // the libxc backend of ExchCXX has no kernel for CAM-B3LYP: the exception is caught and the record withheld
    const auto d = describeGauXC("CAMB3LYP", Backend::libxc, Spin::Unpolarized, HybCoeffs{0.65, -0.46, 0.33});
    EXPECT_FALSE(d.present);
    EXPECT_FALSE(d.withheldReason.empty());
  }
}
#endif
