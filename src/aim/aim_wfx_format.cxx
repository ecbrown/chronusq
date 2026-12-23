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
 *
 *  You should have received a copy of the GNU General Public License along
 *  with this program; if not, write to the Free Software Foundation, Inc.,
 *  51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 *  Contact the Developers:
 *    E-Mail: xsli@uw.edu
 *
 */

#include <aim/aim_export.hpp>
#include "aim_pair_reconstruction.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace ChronusQ {
namespace aim {

namespace {

/* Free text between tags: the five predefined entities, as the AIM decoder reads them. A raw '<' or '&' in a reason or a
 * label would end the tag early or open an entity, and AIM refuses the whole archive of the file for it. */
std::string xmlText(const std::string &text) {
  std::string out;
  out.reserve(text.size() + 8u);
  for (const char c : text) {
    switch (c) {
      case '&': out += "&amp;"; break;
      case '<': out += "&lt;"; break;
      case '>': out += "&gt;"; break;
      case '"': out += "&quot;"; break;
      case '\'': out += "&apos;"; break;
      case '\n': case '\r': case '\t': out += ' '; break;
      default: out += c; break;
    }
  }
  return out;
}

bool hasRealExtendedMOCoefficients(const WavefunctionSnapshot &snap) {
  if (snap.nExtMO <= 0 || snap.largePrims.nPrimitives <= 0) return false;
  const size_t nExtMO = static_cast<size_t>(snap.nExtMO);
  const size_t nPrimitives = static_cast<size_t>(snap.largePrims.nPrimitives);
  if (nExtMO > std::numeric_limits<size_t>::max() / nPrimitives ||
      snap.extMoPrimRe.size() != nExtMO * nPrimitives) return false;
  return (snap.extMoPrimIm.empty() || snap.extMoPrimIm.size() == snap.extMoPrimRe.size()) &&
      (snap.extMoPrimIm.empty() ||
      std::all_of(snap.extMoPrimIm.begin(), snap.extMoPrimIm.end(),
                  [](double coefficient) { return coefficient == 0.0; }));
}

/* a coupled-cluster pair density (kinds of CONVENTIONS.md 4.9), stored over every orbital of the state */
bool hasCoupledClusterPair(const WavefunctionSnapshot &snap) {
  return std::any_of(snap.twoRDMs.begin(), snap.twoRDMs.end(),
                     [](const RDM2Block &block) { return isCoupledClusterKind(block.kind); });
}

/* the spin-free scalar image of a two-component state: legacy blocks next to the spinor blocks of the state */
bool hasSpinFreeImage(const WavefunctionSnapshot &snap) {
  return snap.isSpinor &&
      std::any_of(snap.oneRDMs.begin(), snap.oneRDMs.end(),
                  [](const RDM1Block &block) { return isSpinFreeImage(block.spinComponent); }) &&
      std::any_of(snap.twoRDMs.begin(), snap.twoRDMs.end(),
                  [](const RDM2Block &block) { return isSpinFreeImage(block.spinComponent); });
}

template <typename RDMBlockType>
bool hasRealRdmBlocks(const std::vector<RDMBlockType> &blocks) {
  return std::all_of(blocks.begin(), blocks.end(), [](const RDMBlockType &block) {
    return block.im.empty() ||
        std::all_of(block.im.begin(), block.im.end(),
                    [](double value) { return std::isfinite(value) && value == 0.0; });
  });
}

void writeRealArray(std::ostringstream &os, const char *tag, const std::vector<double> &arr, size_t perLine = 5) {
  os << "<" << tag << ">\n" << std::setprecision(16) << std::scientific;
  for (size_t i = 0; i < arr.size(); ++i) {
    os << " " << std::setw(23) << arr[i];
    if ((i + 1) % perLine == 0 || i + 1 == arr.size()) os << "\n";
  }
  os << "</" << tag << ">\n";
}

void writeIntArray(std::ostringstream &os, const char *tag, const std::vector<int32_t> &arr, int32_t shift, size_t perLine = 10) {
  os << "<" << tag << ">\n";
  for (size_t i = 0; i < arr.size(); ++i) {
    os << " " << (arr[i] + shift);
    if ((i + 1) % perLine == 0 || i + 1 == arr.size()) os << "\n";
  }
  os << "</" << tag << ">\n";
}

void writeContractedShellArchive(
    std::ostringstream &os, const ContractedShellArchive &basis, const char *prefix) {
  if (basis.nShells <= 0) return;
  const std::string countTag = std::string(prefix) + " Record Count";
  const std::string recordsTag = std::string(prefix) + " Records";
  const std::string offsetsTag = std::string(prefix) + " Primitive Offsets";
  const std::string exponentsTag = std::string(prefix) + " Primitive Exponents";
  const std::string coefficientsTag = std::string(prefix) + " Contraction Coefficients";
  os << "<" << countTag << ">\n " << basis.nShells << "\n</" << countTag
     << ">\n<" << recordsTag << ">\n";
  for (int32_t i = 0; i < basis.nShells; ++i) {
    const int32_t p0 = basis.primitiveOffsets[static_cast<size_t>(i)];
    const int32_t p1 = basis.primitiveOffsets[static_cast<size_t>(i) + 1u];
    os << " " << (basis.centerIndex0[static_cast<size_t>(i)] + 1)
       << " " << basis.angularMomentum[static_cast<size_t>(i)]
       << " " << basis.isCartesian[static_cast<size_t>(i)]
       << " " << basis.groupIndex[static_cast<size_t>(i)]
       << " " << basis.coefficientsAreNormalized[static_cast<size_t>(i)]
       << " " << (p1 - p0) << "\n";
  }
  os << "</" << recordsTag << ">\n";
  writeIntArray(os, offsetsTag.c_str(), basis.primitiveOffsets, 0, 8);
  writeRealArray(os, exponentsTag.c_str(), basis.exponents, 5);
  writeRealArray(os, coefficientsTag.c_str(), basis.contractionCoefficients, 5);
}

void writeStateIdentityRecords(std::ostringstream &os, const WavefunctionSnapshot &snap) {
  if (snap.stateIdentities.empty()) return;
  os << "<AIM RDM State Catalog>\n";
  if (!snap.rdmWfxOrbitalBasisId.empty())
    os << "<AIM RDM WFX Orbital Basis ID>\n " << snap.rdmWfxOrbitalBasisId
       << "\n</AIM RDM WFX Orbital Basis ID>\n";
  for (const auto &record : snap.stateIdentities) {
    os << "<AIM State Identity Record>\n"
       << "<AIM State ID>\n " << record.stateId << "\n</AIM State ID>\n";
    if (!record.producer.empty())
      os << "<AIM Producer>\n " << boundedStateText(record.producer) << "\n</AIM Producer>\n";
    if (!record.method.empty())
      os << "<AIM Method>\n " << boundedStateText(record.method) << "\n</AIM Method>\n";
    os << "<AIM State Solved>\n " << (record.solved ? 1 : 0) << "\n</AIM State Solved>\n"
       << "<AIM State Converged>\n " << (record.converged ? 1 : 0) << "\n</AIM State Converged>\n"
       << "<AIM State Selected>\n " << (record.selected ? 1 : 0) << "\n</AIM State Selected>\n"
       << "<AIM Has Native Root>\n " << (record.hasNativeRoot ? 1 : 0) << "\n</AIM Has Native Root>\n";
    if (record.hasNativeRoot) {
      os << "<AIM Native Root>\n " << record.nativeRoot << "\n</AIM Native Root>\n"
         << "<AIM Native Root Index Base>\n " << record.nativeRootIndexBase
         << "\n</AIM Native Root Index Base>\n"
         << "<AIM Native Root Resolved>\n " << (record.nativeRootResolved ? 1 : 0)
         << "\n</AIM Native Root Resolved>\n";
    }
    if (!record.symmetry.empty())
      os << "<AIM State Symmetry>\n " << boundedStateText(record.symmetry) << "\n</AIM State Symmetry>\n";
    if (!record.spinSector.empty())
      os << "<AIM State Spin Sector>\n " << boundedStateText(record.spinSector) << "\n</AIM State Spin Sector>\n";
    os << "<AIM Has State Multiplicity>\n " << (record.hasMultiplicity ? 1 : 0)
       << "\n</AIM Has State Multiplicity>\n";
    if (record.hasMultiplicity)
      os << "<AIM State Multiplicity>\n " << record.multiplicity << "\n</AIM State Multiplicity>\n";
    os << "<AIM Has State Spin Projection>\n " << (record.hasSpinProjection ? 1 : 0)
       << "\n</AIM Has State Spin Projection>\n";
    if (record.hasSpinProjection)
      os << "<AIM State Spin Projection>\n " << std::setprecision(17) << std::scientific
         << record.spinProjection << "\n</AIM State Spin Projection>\n";
    if (!record.label.empty())
      os << "<AIM State Label>\n " << xmlText(boundedStateText(record.label)) << "\n</AIM State Label>\n";
    os << "<AIM Has State Energy>\n " << (record.hasEnergy ? 1 : 0)
       << "\n</AIM Has State Energy>\n";
    if (record.hasEnergy)
      os << "<AIM State Energy Hartree>\n " << std::setprecision(17) << std::scientific
         << record.energyHartree << "\n</AIM State Energy Hartree>\n";
    os << "<AIM Has Ensemble ID>\n " << (record.hasEnsembleId ? 1 : 0)
       << "\n</AIM Has Ensemble ID>\n";
    if (record.hasEnsembleId)
      os << "<AIM Ensemble ID>\n " << record.ensembleId << "\n</AIM Ensemble ID>\n";
    if (!record.ensembleLabel.empty())
      os << "<AIM Ensemble Label>\n " << xmlText(boundedStateText(record.ensembleLabel)) << "\n</AIM Ensemble Label>\n";
    os << "<AIM Has Ensemble Member>\n " << (record.hasEnsembleMember ? 1 : 0)
       << "\n</AIM Has Ensemble Member>\n";
    if (record.hasEnsembleMember)
      os << "<AIM Ensemble Member>\n " << (record.ensembleMember ? 1 : 0)
         << "\n</AIM Ensemble Member>\n";
    os << "<AIM Has Ensemble Weight>\n " << (record.hasEnsembleWeight ? 1 : 0)
       << "\n</AIM Has Ensemble Weight>\n";
    if (record.hasEnsembleWeight)
      os << "<AIM Ensemble Weight>\n " << std::setprecision(17) << std::scientific
         << record.ensembleWeight << "\n</AIM Ensemble Weight>\n";
    if (!record.dataStatus.empty())
      os << "<AIM State Data Status>\n " << xmlText(boundedStateText(record.dataStatus)) << "\n</AIM State Data Status>\n";
    for (const auto &link : record.links) {
      os << "<AIM RDM Block Link>\n"
         << "<AIM RDM Record ID>\n " << link.recordId << "\n</AIM RDM Record ID>\n"
         << "<AIM RDM Rank>\n " << link.rank << "\n</AIM RDM Rank>\n"
         << "<AIM Density Kind>\n " << link.densityKind << "\n</AIM Density Kind>\n"
         << "<AIM WFX State Ordinal>\n " << link.wfxOrdinal
         << "\n</AIM WFX State Ordinal>\n"
         << "<AIM RDM Storage>\n " << link.storage << "\n</AIM RDM Storage>\n"
         << "</AIM RDM Block Link>\n";
    }
    os << "</AIM State Identity Record>\n";
  }
  os << "</AIM RDM State Catalog>\n";

  if (snap.nRoots > 1 || snap.stateAverage || !snap.saWeights.empty()) {
    const bool weightsMapped = snap.stateAverage &&
        snap.saWeights.size() == static_cast<size_t>(snap.nRoots);
    os << "<State Ensemble Metadata>\n"
       << "<state_average>\n " << (snap.stateAverage ? 1 : 0)
       << "\n</state_average>\n"
       << "<n_roots>\n " << snap.nRoots << "\n</n_roots>\n"
       << "<n_sa_weights>\n " << snap.saWeights.size() << "\n</n_sa_weights>\n"
       << "<weights_state_mapping_resolved>\n "
       << (weightsMapped ? 1 : 0) << "\n</weights_state_mapping_resolved>\n";
    if (weightsMapped) {
      os << "<state_ids>\n";
      for (int32_t root0 = 0; root0 < snap.nRoots; ++root0) os << " " << root0;
      os << "\n</state_ids>\n";
    }
    writeRealArray(os, "sa_weights", snap.saWeights, 5);
    os << "</State Ensemble Metadata>\n";
  }
}

void writeRdmArchive(std::ostringstream &os, const WavefunctionSnapshot &snap) {
  if (snap.rdmBasisRoots.empty() && snap.rdmBasisMaps.empty() &&
      snap.oneRDMs.empty() && snap.twoRDMs.empty() && snap.rdmCoverage.empty()) return;
  if (!snap.rdmBasisRoots.empty() || !snap.rdmBasisMaps.empty()) {
    os << "<AIM RDM Basis Maps>\n";
    for (const auto &root : snap.rdmBasisRoots) {
      os << "<AIM RDM Basis Root>\n"
         << "<AIM RDM Basis ID>\n " << root.basisId << "\n</AIM RDM Basis ID>\n"
         << "<AIM RDM Basis Function Count>\n " << root.nFunctions
         << "\n</AIM RDM Basis Function Count>\n"
         << "</AIM RDM Basis Root>\n";
    }
    for (const auto &map : snap.rdmBasisMaps) {
      os << "<AIM RDM Basis Map>\n"
         << "<AIM RDM Basis ID>\n " << map.basisId << "\n</AIM RDM Basis ID>\n"
         << "<AIM RDM Parent Basis ID>\n " << map.parentBasisId
         << "\n</AIM RDM Parent Basis ID>\n"
         << "<AIM State ID>\n " << map.stateId << "\n</AIM State ID>\n"
         << "<AIM RDM Parent Function Count>\n " << map.nParentFunctions
         << "\n</AIM RDM Parent Function Count>\n"
         << "<AIM RDM Function Count>\n " << map.nFunctions
         << "\n</AIM RDM Function Count>\n";
      writeRealArray(os, "AIM RDM Coefficients Real", map.coefficientsReal, 5);
      if (!map.activeToParent.empty()) {
        os << "<AIM Active-to-Parent Map>\n";
        for (size_t i = 0; i < map.activeToParent.size(); ++i) {
          os << " " << map.activeToParent[i];
          if ((i + 1u) % 10u == 0u || i + 1u == map.activeToParent.size()) os << "\n";
        }
        os << "</AIM Active-to-Parent Map>\n";
      }
      os << "</AIM RDM Basis Map>\n";
    }
    os << "</AIM RDM Basis Maps>\n";
  }

  if (!snap.oneRDMs.empty() || !snap.twoRDMs.empty()) {
    os << "<AIM RDM Tensor Blocks>\n";
    auto writeCommon = [&os](int64_t recordId, int64_t stateId, uint64_t rank,
                             const std::string &kind, const std::string &basisScope,
                             const std::string &spinComponent,
                             const std::string &label, const std::vector<std::string> &basisIds,
                             const std::vector<uint64_t> &dimensions,
                             const std::vector<double> &realValues,
                             const std::vector<double> &imagValues,
                             const std::vector<uint64_t> *sourcePermutation,
                             bool hasTrace, double traceReal, double traceImag,
                             bool hasExpectedTrace, double expectedTraceReal,
                             double expectedTraceImag, bool traceVerified) {
      const size_t axes = static_cast<size_t>(rank) * 2u;
      os << "<AIM RDM Tensor Block>\n"
         << "<AIM RDM Record ID>\n " << recordId << "\n</AIM RDM Record ID>\n"
         << "<AIM Bra State ID>\n " << stateId << "\n</AIM Bra State ID>\n"
         << "<AIM Ket State ID>\n " << stateId << "\n</AIM Ket State ID>\n"
         << "<AIM RDM Rank>\n " << rank << "\n</AIM RDM Rank>\n";
      for (size_t axis = 0; axis < axes; ++axis) {
        os << "<AIM RDM Species Axis>\n electron\n</AIM RDM Species Axis>\n"
           << "<AIM RDM Basis Axis>\n " << basisIds[axis]
           << "\n</AIM RDM Basis Axis>\n";
        if (!spinComponent.empty())
          os << "<AIM RDM Spin Component Axis>\n " << spinComponent
             << "\n</AIM RDM Spin Component Axis>\n";
        os << "<AIM RDM Axis Dimension>\n " << dimensions[axis]
           << "\n</AIM RDM Axis Dimension>\n";
      }
      os << "<AIM RDM Density Kind>\n " << kind << "\n</AIM RDM Density Kind>\n"
         << "<AIM RDM Normalization>\n PARTICLE_COUNTING\n</AIM RDM Normalization>\n"
         << "<AIM RDM Basis Scope>\n " << basisScope << "\n</AIM RDM Basis Scope>\n"
         << "<AIM RDM Representation>\n " << (imagValues.empty() ? "REAL" : "COMPLEX")
         << "\n</AIM RDM Representation>\n"
         << "<AIM RDM Index Convention>\n aim.rdm.normal_ordered.v1\n</AIM RDM Index Convention>\n";
      if (sourcePermutation) {
        os << "<AIM RDM Source Index Convention>\n chronusq.chemist_p2.p_q_r_s\n</AIM RDM Source Index Convention>\n"
           << "<AIM RDM Source Axis Permutation>\n";
        for (size_t i = 0; i < sourcePermutation->size(); ++i) {
          os << " " << sourcePermutation->at(i);
          if ((i + 1u) % 10u == 0u || i + 1u == sourcePermutation->size()) os << "\n";
        }
        os << "</AIM RDM Source Axis Permutation>\n";
      }
      os << "<AIM RDM Metric Convention>\n orthonormal_delta\n</AIM RDM Metric Convention>\n"
         << "<AIM RDM Label>\n " << xmlText(label) << "\n</AIM RDM Label>\n"
         << "<AIM RDM Has Trace>\n " << (hasTrace ? 1 : 0)
         << "\n</AIM RDM Has Trace>\n";
      if (hasTrace)
        writeRealArray(os, "AIM RDM Trace", {traceReal, traceImag}, 2);
      os << "<AIM RDM Has Expected Trace>\n " << (hasExpectedTrace ? 1 : 0)
         << "\n</AIM RDM Has Expected Trace>\n";
      if (hasExpectedTrace)
        writeRealArray(os, "AIM RDM Expected Trace",
                       {expectedTraceReal, expectedTraceImag}, 2);
      os << "<AIM RDM Trace Tolerance>\n 1.00000000000000000e-08\n</AIM RDM Trace Tolerance>\n"
         << "<AIM RDM Trace Verified>\n " << (traceVerified ? 1 : 0)
         << "\n</AIM RDM Trace Verified>\n";
      writeRealArray(os, "AIM RDM Real Values", realValues, 5);
      if (!imagValues.empty()) writeRealArray(os, "AIM RDM Imag Values", imagValues, 5);
      os << "</AIM RDM Tensor Block>\n";
    };
    for (const auto &block : snap.oneRDMs) {
      if (isSpinFreeImage(block.spinComponent)) continue;  // legacy blocks only
      const std::string basisId = snap.isSpinor
          ? "chronusq_electron_spinors" : "chronusq_electron_orbitals";
      const std::vector<std::string> basisIds = {basisId, basisId};
      const std::vector<uint64_t> dimensions = {static_cast<uint64_t>(block.dimension),
                                                static_cast<uint64_t>(block.dimension)};
      double traceReal = 0.0, traceImag = 0.0;
      for (int32_t diagonal = 0; diagonal < block.dimension; ++diagonal) {
        const size_t index = static_cast<size_t>(diagonal) * block.dimension + diagonal;
        traceReal += block.re[index];
        if (!block.im.empty()) traceImag += block.im[index];
      }
      const double expectedTraceReal = static_cast<double>(snap.nElectrons);
      const bool traceVerified = std::isfinite(traceReal) && std::isfinite(traceImag) &&
          std::abs(traceReal - expectedTraceReal) <=
              1.0e-8 * (1.0 + std::abs(expectedTraceReal)) &&
          std::abs(traceImag) <= 1.0e-8;
      writeCommon(block.recordId, block.stateId, 1u, block.kind, "full_space", block.spinComponent,
                  "ChronusQ state-specific 1-RDM", basisIds, dimensions,
                  block.re, block.im, nullptr, true, traceReal, traceImag, true,
                  expectedTraceReal, 0.0, traceVerified);
    }
    for (const auto &block : snap.twoRDMs) {
      if (isSpinFreeImage(block.spinComponent)) continue;  // legacy blocks only
      const bool fullSpace = block.basisScope == "full_space";
      const bool rawPair = isRawPairKind(block.kind);
      const bool ccPair = rawPair || isCoupledClusterKind(block.kind);
      const std::string basisId = fullSpace
          ? (snap.isSpinor ? "chronusq_electron_spinors" : "chronusq_electron_orbitals")
          : "chronusq_electron_active_orbitals";
      const std::vector<std::string> basisIds(4u, basisId);
      const std::vector<uint64_t> dimensions(4u, static_cast<uint64_t>(block.nActive));
      std::vector<double> realValues(block.re.size()), imagValues(block.im.size());
      const size_t n = static_cast<size_t>(block.nActive);
      std::vector<uint64_t> permutation = {0u, 2u, 1u, 3u};
      for (size_t p = 0; p < n; ++p)
        for (size_t q = 0; q < n; ++q)
          for (size_t r = 0; r < n; ++r)
            for (size_t s = 0; s < n; ++s) {
              const size_t source = (((p * n + q) * n + r) * n) + s;
              const size_t canonical = (((p * n + r) * n + q) * n) + s;
              if (canonical < realValues.size() && source < block.re.size())
                realValues[canonical] = block.re[source];
              if (canonical < imagValues.size() && source < block.im.size())
                imagValues[canonical] = block.im[source];
            }
      double traceReal = 0.0, traceImag = 0.0;
      for (size_t p = 0; p < n; ++p)
        for (size_t r = 0; r < n; ++r) {
          /* Canonical axes are [p,r,q,s]. Contract (0,2) and (1,3),
           * corresponding to source chemist-order P2[p,p,r,r]. */
          const size_t traceIndex = (((p * n + r) * n + p) * n) + r;
          if (traceIndex < realValues.size()) traceReal += realValues[traceIndex];
          if (traceIndex < imagValues.size()) traceImag += imagValues[traceIndex];
        }
      bool hasExpectedTrace = false;
      double expectedTraceReal = 0.0;
      const auto oneRDM = std::find_if(snap.oneRDMs.begin(), snap.oneRDMs.end(),
          [&block](const RDM1Block &candidate) {
            return candidate.stateId == block.stateId && candidate.kind == block.kind;
          });
      if (fullSpace && ccPair) {
        // the density of a coupled-cluster state, Hermitian part or raw: the particle-counting trace is N(N-1)
        const double electrons = static_cast<double>(snap.nElectrons);
        expectedTraceReal = electrons * (electrons - 1.0);
        hasExpectedTrace = std::isfinite(expectedTraceReal);
      } else if (fullSpace && block.kind == "HF_DETERMINANT" && oneRDM != snap.oneRDMs.end() &&
          oneRDM->dimension == block.nActive && oneRDM->dimension == snap.nExtMO &&
          oneRDM->kind == "HF_DETERMINANT" && oneRDM->re.size() == n * n) {
        const double electrons = static_cast<double>(snap.nElectrons);
        expectedTraceReal = electrons * (electrons - 1.0);
        hasExpectedTrace = std::isfinite(expectedTraceReal);
      } else if (!fullSpace && oneRDM != snap.oneRDMs.end() && oneRDM->dimension > 0 &&
          snap.activeIndices0.size() == n &&
          oneRDM->re.size() == static_cast<size_t>(oneRDM->dimension) * oneRDM->dimension) {
        double activeElectrons = 0.0;
        bool validActiveMap = true;
        for (size_t a = 0; a < n; ++a) {
          const int32_t orbital = snap.activeIndices0[a];
          if (orbital < 0 || orbital >= oneRDM->dimension) {
            validActiveMap = false;
            break;
          }
          activeElectrons += oneRDM->re[static_cast<size_t>(orbital) * oneRDM->dimension + orbital];
        }
        if (validActiveMap && std::isfinite(activeElectrons)) {
          expectedTraceReal = activeElectrons * (activeElectrons - 1.0);
          hasExpectedTrace = std::isfinite(expectedTraceReal);
        }
      }
      const bool traceVerified = hasExpectedTrace && std::isfinite(traceReal) &&
          std::isfinite(traceImag) &&
          std::abs(traceReal - expectedTraceReal) <= 1.0e-8 * (1.0 + std::abs(expectedTraceReal)) &&
          std::abs(traceImag) <= 1.0e-8;
      writeCommon(block.recordId, block.stateId, 2u, block.kind, block.basisScope, block.spinComponent,
                  ccPair ? (rawPair ? "ChronusQ unrelaxed coupled-cluster pair density, raw (not Hermitian; not used by AIM)"
                                    : "ChronusQ unrelaxed coupled-cluster pair density, Hermitian part (the density AIM uses)")
                         : fullSpace ? "ChronusQ RHF determinant-factorized full-space 2-RDM"
                                     : "ChronusQ state-specific active 2-RDM",
                  basisIds, dimensions,
                  realValues, imagValues, &permutation, true, traceReal, traceImag,
                  hasExpectedTrace, expectedTraceReal, 0.0, traceVerified);
    }
    os << "</AIM RDM Tensor Blocks>\n";
  }
  if (!snap.rdmCoverage.empty()) {
    os << "<AIM RDM Coverage>\n";
    for (const auto &coverage : snap.rdmCoverage) {
      os << "<AIM RDM Coverage Record>\n"
         << "<AIM State ID>\n " << coverage.stateId << "\n</AIM State ID>\n"
         << "<AIM RDM Rank>\n " << coverage.rank << "\n</AIM RDM Rank>\n";
      for (const auto &species : coverage.speciesByLeg)
        os << "<AIM RDM Species Leg>\n " << species << "\n</AIM RDM Species Leg>\n";
      os << "<AIM Density Kind>\n " << coverage.densityKind << "\n</AIM Density Kind>\n"
         << "<AIM RDM Coverage Status>\n " << coverage.status
         << "\n</AIM RDM Coverage Status>\n"
         << "<AIM RDM Coverage Reason>\n " << xmlText(coverage.reason)
         << "\n</AIM RDM Coverage Reason>\n"
         << "</AIM RDM Coverage Record>\n";
    }
    os << "</AIM RDM Coverage>\n";
  }
}

void emitEMBlocks(std::ostringstream &os, const WavefunctionSnapshot &snap) {
  if (!snap.hasExtFieldFrame) return;
  os << "<External Electromagnetic Fields>\n" << std::setprecision(16) << std::scientific
     << " " << snap.eFieldAU[0] << " " << snap.eFieldAU[1] << " " << snap.eFieldAU[2] << "\n"
     << " " << snap.bFieldAU[0] << " " << snap.bFieldAU[1] << " " << snap.bFieldAU[2] << "\n"
     << "</External Electromagnetic Fields>\n";
  if (snap.hasGaugeOrigin) {
    os << "<Field Gauge Origin>\n " << snap.gaugeOriginBohr[0] << " "
       << snap.gaugeOriginBohr[1] << " " << snap.gaugeOriginBohr[2]
       << "\n</Field Gauge Origin>\n";
  }
  if (snap.londonGIAO)
    os << "<London GIAO Flag>\n 1\n</London GIAO Flag>\n";
  if (!snap.nuclearVelocitiesAU.empty())
    writeRealArray(os, "Nuclear Velocities AU", snap.nuclearVelocitiesAU, 3);
}

/* <AIM Native Energy Terms>: the host's decomposition of the total energy of the exported state. */
void writeNativeEnergyTerms(std::ostringstream &os, const WavefunctionSnapshot &snap) {
  const NativeEnergyManifest &m = snap.nativeEnergy;
  if (!m.present || m.terms.empty()) return;
  os << "<AIM Native Energy Terms>\n STATE " << m.state << "\n IDENTITY " << m.identity << "\n";
  for (const auto &term : m.terms) {
    char value[64];
    std::snprintf(value, sizeof(value), "%.16e", term.value);
    os << " " << term.name << " " << value << "\n";
  }
  os << "</AIM Native Energy Terms>\n";
}

/* <AIM Exchange-Correlation Functional Definition>: the functional that produced the exchange-correlation
 * energy of a Kohn-Sham state (the leaf libxc functionals, the exact-exchange operator and the energy-term
 * convention). Written only for a state whose definition was derived from the evaluated objects and checked
 * against them (aim_xc_definition.cxx). */
void writeXCFunctionalDefinition(std::ostringstream &os, const WavefunctionSnapshot &snap) {
  const XCFunctionalDefinition &d = snap.xcDefinition;
  if (!d.present || d.components.empty()) return;
  auto real = [](double value) {
    char text[64];
    std::snprintf(text, sizeof(text), "%.17e", value);
    return std::string(text);
  };
  os << "<AIM Exchange-Correlation Functional Definition>\n VERSION " << d.version << "\n";
  if (!d.name.empty()) os << " NAME " << d.name << "\n";
  os << " EVALUATOR " << d.evaluator << "\n"
     << " SPIN_FORM " << d.spinForm << "\n"
     << " EXACT_EXCHANGE " << real(d.exactExchange[0]) << " " << real(d.exactExchange[1]) << " "
     << real(d.exactExchange[2]) << "\n"
     << " EXCHANGE_IN_TWO_ELECTRON " << d.exchangeInTwoElectron << "\n";
  if (!d.quadrature.empty()) os << " QUADRATURE " << d.quadrature << "\n";
  for (const auto &component : d.components)
    os << " COMPONENT " << component.libxcNumber << " " << real(component.coefficient) << " "
       << component.name << "\n";
  os << "</AIM Exchange-Correlation Functional Definition>\n";
}

bool isSingleLineApproximationText(const std::string &value, size_t capacity) {
  return !value.empty() && value.size() < capacity &&
         value.find_first_of("\r\n") == std::string::npos;
}

void writeTwoElectronApproximations(std::ostringstream &os, const WavefunctionSnapshot &snap) {
  for (const auto &record : snap.twoElectronApproximations) {
    os << "<AIM Two-Electron Approximation>\n";
    if (isSingleLineApproximationText(record.component, 16u))
      os << " COMPONENT " << record.component << "\n";
    if (isSingleLineApproximationText(record.method, 32u))
      os << " METHOD " << record.method << "\n";
    if (isSingleLineApproximationText(record.auxiliaryBasis, 96u))
      os << " AUXILIARY_BASIS " << record.auxiliaryBasis << "\n";
    if (record.robust == 0 || record.robust == 1)
      os << " ROBUST " << record.robust << "\n";
    if (isSingleLineApproximationText(record.auxiliaryKind, 32u))
      os << " AUX_KIND " << record.auxiliaryKind << "\n";
    if (record.auxiliaryCount > 0)
      os << " AUX_COUNT " << record.auxiliaryCount << "\n";
    if (std::isfinite(record.threshold) && record.threshold > 0.0) {
      char value[64];
      std::snprintf(value, sizeof(value), "%.17e", record.threshold);
      os << " THRESHOLD " << value << "\n";
    }
    os << "</AIM Two-Electron Approximation>\n";
  }
}

/* <AIM One-Electron Operator>: the one-electron operator of the SCF when it is not T + V_ne. */
void writeOneElectronOperator(std::ostringstream &os, const WavefunctionSnapshot &snap) {
  if (!snap.oneElectronOperator.present || snap.oneElectronOperator.body.empty()) return;
  os << "<AIM One-Electron Operator>\n" << snap.oneElectronOperator.body << "\n</AIM One-Electron Operator>\n";
}

void writeNative4cOperatorMetadata(std::ostringstream &os, const WavefunctionSnapshot &snap) {
  if (snap.native4cOperatorMetadata.empty()) return;
  os << "<AIM Native 4C Operator Metadata>\n"
     << snap.native4cOperatorMetadata
     << "</AIM Native 4C Operator Metadata>\n";
}

/* <AIM Two-Electron Integral Classes> (LL SL SS Gaunt) and <AIM Small-Small Model> of a
 * four-component SCF, written inside the relativistic block. */
void writeNativeOperator(std::ostringstream &os, const WavefunctionSnapshot &snap) {
  const NativeOperatorRecord &op = snap.nativeOperator;
  if (!op.present) return;
  os << "<AIM Two-Electron Integral Classes>\n " << op.classes[0] << " " << op.classes[1] << " "
     << op.classes[2] << " " << op.classes[3] << "\n</AIM Two-Electron Integral Classes>\n"
     << "<AIM Small-Small Model>\n " << op.smallSmallModel << "\n</AIM Small-Small Model>\n";
}

std::string formatSingleWfxBody(const WavefunctionSnapshot &snap) {
  const bool pairDataExpected = !snap.pairNotApplicable && (snap.nActive > 0 || !snap.twoRDMs.empty());
  const bool selectedScalarPairCertified = snap.nC == 1 &&
      hasCertifiedSelectedScalarFullPair(snap);
  const bool fullPairReconstructionSupported = snap.nC == 1
      ? selectedScalarPairCertified
      : (!snap.pairUnavailable && snap.fullPairReconstructionSupported);
  const bool pairUnavailable = snap.pairUnavailable ||
      (snap.nC == 1 && pairDataExpected && !selectedScalarPairCertified);
  std::ostringstream os;
  // The contracted-shell archive, the state catalog and the other AIM records require the AIM
  // version tag; spinor files carry the PGA tag in addition, as other spinor hosts write both.
  os << "<AIM Extended WFX Version>\n AIM-WFX-3.0  ChronusQ\n</AIM Extended WFX Version>\n";
  if (snap.isSpinor)
    os << "<PGA Extended WFX Version>\n PGA-WFX-2.0  ChronusQ\n</PGA Extended WFX Version>\n";
  os << "<Title>\n " << snap.title << "\n</Title>\n";
  os << "<Keywords>\n " << snap.keywords << "\n</Keywords>\n";
  os << "<Number of Nuclei>\n " << snap.nAtoms << "\n</Number of Nuclei>\n";
  os << "<Number of Primitives>\n " << snap.largePrims.nPrimitives << "\n</Number of Primitives>\n";
  if (!snap.isSpinor || snap.nMO > 0) {
    os << "<Number of Occupied Molecular Orbitals>\n " << snap.nMO << "\n</Number of Occupied Molecular Orbitals>\n";
  }
  os << "<Number of Perturbations>\n " << (snap.hasExtFieldFrame ? 1 : 0) << "\n</Number of Perturbations>\n";
  os << "<Net Charge>\n " << snap.netCharge << "\n</Net Charge>\n";
  os << "<Spin Multiplicity>\n " << snap.multiplicity << "\n</Spin Multiplicity>\n";
  os << "<Number of Electrons>\n " << snap.nElectrons << "\n</Number of Electrons>\n";
  if (!snap.isSpinor) {
    os << "<Number of Alpha Electrons>\n " << snap.nAlpha << "\n</Number of Alpha Electrons>\n";
    os << "<Number of Beta Electrons>\n " << snap.nBeta << "\n</Number of Beta Electrons>\n";
  }
  os << "<Electronic Spin Multiplicity>\n " << snap.multiplicity << "\n</Electronic Spin Multiplicity>\n";
  if (double energy = 0.0; exportedStateEnergy(snap, energy))
    os << "<Energy = T + Vne + Vee + Vnn>\n " << std::setprecision(17) << std::scientific << energy
       << "\n</Energy = T + Vne + Vee + Vnn>\n";

  os << "<Nuclear Names>\n";
  for (int32_t a = 0; a < snap.nAtoms; ++a) os << " " << snap.nuclearNames[a] << "\n";
  os << "</Nuclear Names>\n";
  writeIntArray(os, "Atomic Numbers", snap.atomicNumbers, 0, 10);
  writeRealArray(os, "Nuclear Charges", snap.nuclearCharges, 5);
  writeRealArray(os, "Nuclear Cartesian Coordinates", snap.coordsBohr, 3);

  writeIntArray(os, "Primitive Centers", snap.largePrims.centerIndex0, 1, 10);
  writeIntArray(os, "Primitive Types", snap.largePrims.keithType, 0, 10);
  writeRealArray(os, "Primitive Exponents", snap.largePrims.exponents, 5);
  int32_t maxL = 0;
  for (size_t i = 0; i < snap.largePrims.lxyz.size(); i += 3)
    maxL = std::max(maxL, snap.largePrims.lxyz[i] + snap.largePrims.lxyz[i + 1] + snap.largePrims.lxyz[i + 2]);
  if (maxL >= 5)
    writeIntArray(os, "Primitive Exponents Lx Ly Lz", snap.largePrims.lxyz, 0, 9);
  writeContractedShellArchive(os, snap.largeShells,
                              snap.isSpinor ? "AIM Large Basis Shell" : "AIM Basis Shell");

  if (snap.nMO > 0) {
    writeRealArray(os, "Molecular Orbital Occupation Numbers", snap.moOcc, 5);
    os << "<Molecular Orbital Spin Types>\n";
    for (const auto &sp : snap.moSpin) os << " " << sp << "\n";
    os << "</Molecular Orbital Spin Types>\n";
    if (!snap.moEnergies.empty()) writeRealArray(os, "Molecular Orbital Energies", snap.moEnergies, 5);

    auto emitMOCoeffs = [&](const char *outerTag, int32_t count, const std::vector<double> &coeffs) {
      const int32_t nP = snap.largePrims.nPrimitives;
      os << "<" << outerTag << ">\n" << std::setprecision(16) << std::scientific;
      for (int32_t m = 0; m < count; ++m) {
        os << "<MO Number>\n " << (m + 1) << "\n</MO Number>\n";
        for (int32_t p = 0; p < nP; ++p) {
          os << " " << std::setw(23) << coeffs[static_cast<size_t>(m) * nP + p];
          if ((p + 1) % 5 == 0 || p + 1 == nP) os << "\n";
        }
      }
      os << "</" << outerTag << ">\n";
    };
    emitMOCoeffs("Molecular Orbital Primitive Coefficients", snap.nMO, snap.moPrimRe);
    if (!snap.moPrimIm.empty())
      emitMOCoeffs("Molecular Orbital Primitive Coefficients Imag", snap.nMO, snap.moPrimIm);

    /* A scalar file writes its density blocks as the legacy scalar sections. A two-component file that carries the spin-free
     * image of its state (<AIM Spin-Free Image>) writes the image there, real and spin summed, next to its spinor blocks. */
    const bool imageFile = hasSpinFreeImage(snap);
    auto scalarOne = [&snap](const RDM1Block &blk) { return snap.isSpinor ? isSpinFreeImage(blk.spinComponent) : true; };
    auto scalarTwo = [&snap](const RDM2Block &blk) {
      return snap.isSpinor ? isSpinFreeImage(blk.spinComponent) : !isRawPairKind(blk.kind);
    };
    const bool hasExtendedMOArchive = (!snap.isSpinor || imageFile) &&
        (!snap.oneRDMs.empty() || !snap.twoRDMs.empty()) &&
        hasRealExtendedMOCoefficients(snap);
    if (hasExtendedMOArchive) {
      os << "<Extended MO Count>\n " << snap.nExtMO << "\n</Extended MO Count>\n";
      emitMOCoeffs("Extended MO Primitive Coefficients", snap.nExtMO, snap.extMoPrimRe);
    }
    const bool scalarOnes = std::any_of(snap.oneRDMs.begin(), snap.oneRDMs.end(), scalarOne);
    if (hasExtendedMOArchive && scalarOnes && hasRealRdmBlocks(snap.oneRDMs)) {
      os << "<State Specific 1-RDMs>\n";
      size_t ordinal = 0;
      for (const auto &blk : snap.oneRDMs) {
        if (!scalarOne(blk)) continue;
        os << "<RDM Block>\n " << (++ordinal) << " " << blk.kind << "\n";
        os << std::setprecision(16) << std::scientific;
        for (size_t i = 0; i < blk.re.size(); ++i) {
          os << " " << std::setw(23) << blk.re[i];
          if ((i + 1) % 5 == 0 || i + 1 == blk.re.size()) os << "\n";
        }
        os << "</RDM Block>\n";
      }
      os << "</State Specific 1-RDMs>\n";
    }
    if (imageFile && hasExtendedMOArchive) {
      /* the declaration: this file's scalar blocks are the exact spin-free image of its spinor state */
      const auto image = std::find_if(snap.oneRDMs.begin(), snap.oneRDMs.end(),
          [](const RDM1Block &blk) { return isSpinFreeImage(blk.spinComponent); });
      os << "<AIM Spin-Free Image>\n " << image->kind << " 1\n</AIM Spin-Free Image>\n";
    }
    const bool imageTwoBlocks = imageFile && hasExtendedMOArchive;
    const int32_t scalarActive = imageTwoBlocks
        ? std::find_if(snap.twoRDMs.begin(), snap.twoRDMs.end(),
              [](const RDM2Block &blk) { return isSpinFreeImage(blk.spinComponent); })->nActive
        : snap.nActive;
    if ((!snap.isSpinor || imageTwoBlocks) &&
        std::any_of(snap.twoRDMs.begin(), snap.twoRDMs.end(), scalarTwo) && scalarActive > 0 &&
        hasRealRdmBlocks(snap.twoRDMs)) {
      os << "<Active 2-RDMs>\n " << scalarActive << "\n";
      if (imageTwoBlocks) {
        for (int32_t k = 1; k <= scalarActive; ++k) os << " " << k;
      } else {
        for (int32_t idx0 : snap.activeIndices0) os << " " << (idx0 + 1);
      }
      os << "\n";
      size_t imageOrdinal = 0;
      for (size_t position = 0; position < snap.twoRDMs.size(); ++position) {
        const auto &blk = snap.twoRDMs[position];
        if (!scalarTwo(blk)) continue;  // the raw and the spinor blocks are not legacy scalar blocks
        os << "<2RDM Block>\n " << (imageTwoBlocks ? ++imageOrdinal : pairWfxOrdinal(snap, blk, position)) << "\n";
        os << std::setprecision(16) << std::scientific;
        for (size_t i = 0; i < blk.re.size(); ++i) {
          os << " " << std::setw(23) << blk.re[i];
          if ((i + 1) % 5 == 0 || i + 1 == blk.re.size()) os << "\n";
        }
        os << "</2RDM Block>\n";
      }
      os << "</Active 2-RDMs>\n";
      if (!snap.isSpinor) os << "<AIM Active 2-RDM Provenance>\n"
         << "<basis_scope>\n " << (hasCoupledClusterPair(snap) ? "full_space" : "active_space") << "\n</basis_scope>\n"
         << "<full_space_reconstruction_supported>\n "
         << (fullPairReconstructionSupported ? 1 : 0)
         << "\n</full_space_reconstruction_supported>\n"
         << "<reconstruction>\n "
         << (fullPairReconstructionSupported
                 ? (hasCoupledClusterPair(snap)
                        ? "full-space coupled-cluster pair: Hermitian part of the unrelaxed density, trace, partial trace and symmetries verified against the matching 1-RDM"
                        : "fixed inactive determinant plus matching active 1-RDM and contracted active 2-RDM verified")
                 : "not established; active-space tensor only")
         << "\n</reconstruction>\n</AIM Active 2-RDM Provenance>\n";
    }
  }
  writeNativeEnergyTerms(os, snap);
  writeXCFunctionalDefinition(os, snap);
  writeTwoElectronApproximations(os, snap);
  if (snap.hasScfDensityConvergence && std::isfinite(snap.scfDensityConvergence) &&
      snap.scfDensityConvergence > 0.0) {
    char value[64];
    std::snprintf(value, sizeof(value), "%.17e", snap.scfDensityConvergence);
    os << "<AIM SCF Density Convergence>\n " << value << "\n</AIM SCF Density Convergence>\n";
  }
  writeNative4cOperatorMetadata(os, snap);
  writeOneElectronOperator(os, snap);
  if (snap.isSpinor) {
    os << "<Relativistic 4c and X2C Spinor Blocks>\n</Relativistic 4c and X2C Spinor Blocks>\n";
    os << "<Relativistic Hamiltonian>\n " << snap.relHamiltonian << "\n</Relativistic Hamiltonian>\n";
    writeNativeOperator(os, snap);
    os << "<Speed of Light au>\n " << std::setprecision(16) << std::scientific
       << snap.speedOfLightAU << "\n</Speed of Light au>\n";
    os << "<Nuclear Charge Distribution>\n " << snap.nuclearChargeModel << "\n</Nuclear Charge Distribution>\n";
    if (!snap.nuclearGaussianExp.empty())
      writeRealArray(os, "Nuclear Gaussian Exponents", snap.nuclearGaussianExp, 5);

    const int32_t nPrimL = snap.largePrims.nPrimitives;
    const int32_t nPrimS = snap.smallPrims.nPrimitives;
    os << "<Small Component Primitive Count>\n " << nPrimS << "\n</Small Component Primitive Count>\n";
    if (nPrimS > 0) {
      writeIntArray(os, "Small Component Primitive Centers", snap.smallPrims.centerIndex0, 1, 10);
      writeIntArray(os, "Small Component Primitive Types", snap.smallPrims.keithType, 0, 10);
      writeRealArray(os, "Small Component Primitive Exponents", snap.smallPrims.exponents, 5);
      int32_t maxLS = 0;
      for (size_t i = 0; i < snap.smallPrims.lxyz.size(); i += 3)
        maxLS = std::max(maxLS, snap.smallPrims.lxyz[i] + snap.smallPrims.lxyz[i + 1] + snap.smallPrims.lxyz[i + 2]);
      if (maxLS >= 5)
        writeIntArray(os, "Small Component Primitive Exponents Lx Ly Lz", snap.smallPrims.lxyz, 0, 9);
      if (!snap.smallBasisProvenance.empty())
        os << "<AIM Small Basis Provenance>\n " << snap.smallBasisProvenance
           << "\n</AIM Small Basis Provenance>\n";
    }

    os << "<Kramers Spinor Count>\n " << snap.nSpinors << "\n</Kramers Spinor Count>\n";
    os << "<Kramers Pair Spinor Count>\n " << snap.nKramersPairs << "\n</Kramers Pair Spinor Count>\n";
    os << "<Quaternion Kramers Spinor Basis>\n" << std::setprecision(16) << std::scientific;
    for (int32_t s = 0; s < snap.nSpinors; ++s) {
      os << "<Spinor Number>\n " << (s + 1) << "\n</Spinor Number>\n";
      os << " " << (snap.pairIndex0[s] + 1) << " " << snap.kramersPartner[s] << " "
         << snap.spinorEnergies[s] << " " << snap.spinorOcc[s] << " " << snap.shellClass[s] << "\n";
      os << "<Large Spinor AlphaRe AlphaIm BetaRe BetaIm>\n";
      const double *lp = &snap.largeAlphaBetaReIm[static_cast<size_t>(s) * nPrimL * 4];
      for (int32_t ip = 0; ip < nPrimL; ++ip)
        os << " " << lp[4 * ip + 0] << " " << lp[4 * ip + 1] << " "
           << lp[4 * ip + 2] << " " << lp[4 * ip + 3] << "\n";
      os << "</Large Spinor AlphaRe AlphaIm BetaRe BetaIm>\n";
      if (nPrimS > 0 && !snap.smallAlphaBetaReIm.empty()) {
        os << "<Small Spinor AlphaRe AlphaIm BetaRe BetaIm>\n";
        const double *sp = &snap.smallAlphaBetaReIm[static_cast<size_t>(s) * nPrimS * 4];
        for (int32_t ip = 0; ip < nPrimS; ++ip)
          os << " " << sp[4 * ip + 0] << " " << sp[4 * ip + 1] << " "
             << sp[4 * ip + 2] << " " << sp[4 * ip + 3] << "\n";
        os << "</Small Spinor AlphaRe AlphaIm BetaRe BetaIm>\n";
      }
    }
    os << "</Quaternion Kramers Spinor Basis>\n";

    if (!snap.oneRDMs.empty()) {
      os << "<Kramers State Specific Spinor 1-RDMs>\n";
      for (size_t ordinal = 0; ordinal < snap.oneRDMs.size(); ++ordinal) {
        const auto &blk = snap.oneRDMs[ordinal];
        if (isSpinFreeImage(blk.spinComponent)) continue;  // legacy scalar blocks
        os << "<KRDM Block>\n " << (ordinal + 1u) << " " << blk.kind << " " << blk.dimension << "\n";
        writeRealArray(os, "Real Part", blk.re, 5);
        writeRealArray(os, "Imag Part", blk.im, 5);
        os << "</KRDM Block>\n";
      }
      os << "</Kramers State Specific Spinor 1-RDMs>\n";
    }
    if (!snap.twoRDMs.empty() && snap.nActive > 0) {
      os << "<Kramers State Specific Active 2-RDMs>\n " << snap.nRoots << " "
         << snap.nActive << " " << snap.nSpinors << "\n";
      os << "<Active Spinor Map>\n";
      for (int32_t idx0 : snap.activeIndices0) os << " " << (idx0 + 1);
      os << "\n</Active Spinor Map>\n";
      for (size_t position = 0; position < snap.twoRDMs.size(); ++position) {
        const auto &blk = snap.twoRDMs[position];
        if (isRawPairKind(blk.kind) || isSpinFreeImage(blk.spinComponent)) continue;  // archive record only / scalar image
        os << "<K2RDM Block>\n " << pairWfxOrdinal(snap, blk, position) << " " << blk.kind << " " << blk.nActive << "\n";
        writeRealArray(os, "Real Part", blk.re, 5);
        writeRealArray(os, "Imag Part", blk.im, 5);
        os << "</K2RDM Block>\n";
      }
      os << "</Kramers State Specific Active 2-RDMs>\n";
      os << "<AIM Active 2-RDM Provenance>\n"
         << "<basis_scope>\n " << (hasCoupledClusterPair(snap) ? "full_space" : "active_space") << "\n</basis_scope>\n"
         << "<full_space_reconstruction_supported>\n "
         << (fullPairReconstructionSupported ? 1 : 0)
         << "\n</full_space_reconstruction_supported>\n"
         << "<reconstruction>\n "
         << (fullPairReconstructionSupported
                 ? (hasCoupledClusterPair(snap)
                        ? "full-space coupled-cluster pair: Hermitian part of the unrelaxed density, trace, partial trace and symmetries verified against the matching 1-RDM"
                        : "fixed inactive determinant plus matching active 1-RDM and contracted active 2-RDM verified")
                 : "not established; active-space tensor only")
         << "\n</reconstruction>\n</AIM Active 2-RDM Provenance>\n";
    }
  }

  if (!snap.gasSpaces.empty()) {
    os << "<GAS Subspace Specification>\n " << snap.gasSpaces.size() << "\n";
    for (const auto &g : snap.gasSpaces)
      os << " " << g.nOrbitals << " " << g.minElec << " " << g.maxElec << "\n";
    os << "</GAS Subspace Specification>\n";
  }

  if (pairUnavailable) {
    os << "<AIM Pair Density Unavailable>\n AIM PAIR_DENSITY UNAVAILABLE\n</AIM Pair Density Unavailable>\n";
    if (snap.isKSDFT)
      os << "<AIM XC Tier>\n KS_SCF_UNAVAILABLE\n</AIM XC Tier>\n";
  }

  writeStateIdentityRecords(os, snap);
  writeRdmArchive(os, snap);

  if (!snap.quantumSpecies.empty()) {
    os << "<Non-BO Quantum Species>\n";
    os << "<Number of Quantum Species>\n " << snap.quantumSpecies.size() << "\n</Number of Quantum Species>\n";
    os << "<Coordinate Frame>\n " << snap.mcCoordinateFrame << "\n</Coordinate Frame>\n";
    os << "<RDM Normalization>\n " << snap.mcRdmNorm << "\n</RDM Normalization>\n";
    for (const auto &sp : snap.quantumSpecies) {
      os << "<Quantum Species>\n";
      if (sp.stateId >= 0)
        os << "<AIM Species State ID>\n " << sp.stateId << "\n</AIM Species State ID>\n";
      os << "<Species Symbol>\n " << sp.symbol << "\n</Species Symbol>\n";
      os << std::setprecision(16) << std::scientific;
      os << "<Species Mass Me>\n " << sp.massMe << "\n</Species Mass Me>\n";
      os << "<Species Charge>\n " << sp.charge << "\n</Species Charge>\n";
      os << "<Species Spin>\n " << sp.spin << "\n</Species Spin>\n";
      os << "<Species Statistics>\n " << sp.statistics << "\n</Species Statistics>\n";
      os << "<Species Particle Count>\n " << sp.nParticles << "\n</Species Particle Count>\n";
      os << "<Species Number of Primitives>\n " << sp.prims.nPrimitives << "\n</Species Number of Primitives>\n";
      writeRealArray(os, "Species Primitive Centers", sp.primCentersBohr, 3);
      writeIntArray(os, "Species Primitive Types", sp.prims.keithType, 0, 10);
      writeRealArray(os, "Species Primitive Exponents", sp.prims.exponents, 5);
      writeIntArray(os, "Species Primitive Exponents Lx Ly Lz", sp.prims.lxyz, 0, 9);
      if (sp.nOrb > 0) {
        os << "<Species Natural Orbitals Count>\n " << sp.nOrb << "\n</Species Natural Orbitals Count>\n";
        writeRealArray(os, "Species Natural Orbital Occupations", sp.orbOcc, 5);
        writeRealArray(os, "Species Natural Orbital Coefficients", sp.orbCoeffs, 5);
      } else if (!sp.primRDM1.empty()) {
        writeRealArray(os, "Species Primitive 1-RDM", sp.primRDM1, 5);
      }
      if (sp.hasEa2RDM && sp.eaNEOrb > 0 && sp.eaNSpOrb > 0 && !sp.gammaEa.empty()) {
        os << "<Species Electron-Nucleus Pair 2-RDM>\n "
           << sp.eaNEOrb << " " << sp.eaNSpOrb << "\n"
           << std::setprecision(16) << std::scientific;
        for (size_t i = 0; i < sp.gammaEa.size(); ++i) {
          os << " " << std::setw(23) << sp.gammaEa[i];
          if ((i + 1) % 5 == 0 || i + 1 == sp.gammaEa.size()) os << "\n";
        }
        os << "</Species Electron-Nucleus Pair 2-RDM>\n";
      }
      os << "</Quantum Species>\n";
    }
    os << "</Non-BO Quantum Species>\n";
  }

  emitEMBlocks(os, snap);
  os << "<End of WFX File>\n";
  return os.str();
}

std::string stripTrailingEndOfWfx(std::string body) {
  static const std::string kEnd = "<End of WFX File>\n";
  if (body.size() >= kEnd.size() &&
      body.compare(body.size() - kEnd.size(), kEnd.size(), kEnd) == 0) {
    body.resize(body.size() - kEnd.size());
  }
  return body;
}

} // namespace

bool exportedStateEnergy(const WavefunctionSnapshot &snap, double &energyHartree) {
  if (!snap.quantumSpecies.empty()) return false;
  for (const auto &state : snap.stateIdentities) {
    if (!state.selected || !state.hasEnergy || !std::isfinite(state.energyHartree)) continue;
    energyHartree = state.energyHartree;
    return true;
  }
  return false;
}

int32_t lxyzToKeithType(int32_t lx, int32_t ly, int32_t lz) {
  static const int32_t tab35[35][3] = {
    {0,0,0},
    {1,0,0}, {0,1,0}, {0,0,1},
    {2,0,0}, {0,2,0}, {0,0,2}, {1,1,0}, {1,0,1}, {0,1,1},
    {3,0,0}, {0,3,0}, {0,0,3}, {2,1,0}, {2,0,1}, {0,2,1}, {1,2,0}, {1,0,2}, {0,1,2}, {1,1,1},
    {4,0,0}, {0,4,0}, {0,0,4}, {3,1,0}, {3,0,1}, {1,3,0}, {0,3,1}, {1,0,3}, {0,1,3},
    {2,2,0}, {2,0,2}, {0,2,2}, {2,1,1}, {1,2,1}, {1,1,2}
  };
  if (lx < 0 || ly < 0 || lz < 0) return -1;
  int32_t L = lx + ly + lz;
  if (L <= 4) {
    for (int32_t t = 0; t < 35; ++t) {
      if (tab35[t][0] == lx && tab35[t][1] == ly && tab35[t][2] == lz) return t + 1;
    }
    return -1;
  }
  if (L == 5) return 36 + (lx * (13 - lx)) / 2 + ly;
  if (L == 6) return 57 + (lx * (15 - lx)) / 2 + ly;
  return 1 + (L * (L + 1) * (L + 2)) / 6 + (lx * (2 * L + 3 - lx)) / 2 + ly;
}

std::string formatWfxString(const WavefunctionSnapshot &snap) {
  if (!snap.basisExportValid) return {};
  if (!snap.isTDFrame) return formatSingleWfxBody(snap);
  std::ostringstream os;
  os << "<Time-Dependent Wavefunction Frames>\n"
     << "<Number of Frames>\n 1\n</Number of Frames>\n"
     << "<Frame>\n"
     << "<AIM Full Frame>\n 1\n</AIM Full Frame>\n"
     << "<Time Step Index>\n " << snap.timeStepIndex << "\n</Time Step Index>\n"
     << "<Time Units>\n AU\n</Time Units>\n"
     << "<Time>\n " << std::setprecision(16) << std::scientific << snap.timeAU << "\n</Time>\n"
     << stripTrailingEndOfWfx(formatSingleWfxBody(snap))
     << "</Frame>\n"
     << "</Time-Dependent Wavefunction Frames>\n"
     << "<End of WFX File>\n";
  return os.str();
}

bool writeWfxFile(const std::string &path, const WavefunctionSnapshot &snap) {
  if (!snap.basisExportValid ||
      (snap.hasScfDensityConvergence &&
       (!std::isfinite(snap.scfDensityConvergence) || !(snap.scfDensityConvergence > 0.0)))) return false;
  std::error_code ec;
  auto parent = std::filesystem::path(path).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent, ec);
  std::ofstream out(path);
  if (!out) return false;
  out << formatWfxString(snap);
  return static_cast<bool>(out);
}

bool appendTdWfxFrame(const std::string &path, const WavefunctionSnapshot &snap) {
  if (!snap.basisExportValid) return false;
  std::ifstream in(path);
  if (!in) {
    WavefunctionSnapshot td = snap;
    td.isTDFrame = true;
    return writeWfxFile(path, td);
  }
  std::ostringstream buf;
  buf << in.rdbuf();
  std::string content = buf.str();
  in.close();

  const std::string closeTag = "</Time-Dependent Wavefunction Frames>";
  size_t pos = content.rfind(closeTag);
  if (pos == std::string::npos) {
    WavefunctionSnapshot td = snap;
    td.isTDFrame = true;
    return writeWfxFile(path, td);
  }

  const std::string numOpen = "<Number of Frames>";
  const std::string numClose = "</Number of Frames>";
  size_t no = content.find(numOpen);
  size_t nc = (no != std::string::npos) ? content.find(numClose, no) : std::string::npos;
  int count = 0;
  if (no != std::string::npos && nc != std::string::npos) {
    count = std::atoi(content.substr(no + numOpen.size(), nc - no - numOpen.size()).c_str());
    std::string repl = numOpen + "\n " + std::to_string(count + 1) + "\n";
    content.replace(no, nc - no, repl);
    pos = content.rfind(closeTag);
  }

  std::ostringstream frame;
  frame << "<Frame>\n"
        << "<AIM Full Frame>\n 1\n</AIM Full Frame>\n"
        << "<Time Step Index>\n " << snap.timeStepIndex << "\n</Time Step Index>\n"
        << "<Time Units>\n AU\n</Time Units>\n"
        << "<Time>\n " << std::setprecision(16) << std::scientific << snap.timeAU << "\n</Time>\n"
        << stripTrailingEndOfWfx(formatSingleWfxBody(snap))
        << "</Frame>\n";
  content.insert(pos, frame.str());

  std::ofstream out(path, std::ios::trunc);
  if (!out) return false;
  out << content;
  return static_cast<bool>(out);
}

} // namespace aim
} // namespace ChronusQ
