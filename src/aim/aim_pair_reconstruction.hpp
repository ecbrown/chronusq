/*
 *  This file is part of the Chronus Quantum (ChronusQ) software package
 *
 *  Copyright (C) 2014-2026 Li Research Group (University of Washington)
 *  Copyright (C) 2026 Eric Brown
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
 */
#pragma once

#include <aim/aim_export.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace ChronusQ::aim {

inline bool pairReconstructionClose(double actual, double expected) {
  return std::isfinite(actual) && std::isfinite(expected) &&
      std::abs(actual - expected) <= 1.0e-6 * std::max(1.0, std::abs(expected));
}

inline bool hasSelectedSolvedHFDeterminant(const WavefunctionSnapshot &snap) {
  if (snap.nC != 1 || snap.isSpinor || snap.isFourComp || snap.isKSDFT ||
      !snap.isClosedShell || snap.selectedStateId < 0 || snap.nElectrons <= 0 ||
      snap.nElectrons % 2 != 0 || snap.nAlpha != snap.nBeta ||
      snap.nAlpha != snap.nElectrons / 2 || snap.nMO != snap.nAlpha ||
      snap.nExtMO <= 0 || snap.nMO > snap.nExtMO ||
      snap.moOcc.size() != static_cast<size_t>(snap.nMO))
    return false;
  const auto state = std::find_if(
      snap.stateIdentities.begin(), snap.stateIdentities.end(),
      [&snap](const StateIdentityRecord &entry) {
        return entry.stateId == snap.selectedStateId && entry.selected &&
            entry.solved && entry.converged &&
            entry.densityKind == "HF_DETERMINANT";
      });
  if (state == snap.stateIdentities.end()) return false;
  for (size_t p = 0; p < snap.moOcc.size(); ++p)
    if (!pairReconstructionClose(snap.moOcc[p], 2.0)) return false;
  return true;
}

inline bool hasCertifiedHFDeterminantOneRDM(
    const WavefunctionSnapshot &snap, const RDM1Block &one) {
  if (!hasSelectedSolvedHFDeterminant(snap) ||
      one.stateId != snap.selectedStateId || one.kind != "HF_DETERMINANT" ||
      (one.spinComponent != "spin_summed" && !one.spinComponent.empty()) ||
      one.dimension != snap.nExtMO || one.dimension <= 0)
    return false;

  const size_t dim = static_cast<size_t>(one.dimension);
  if (dim > std::numeric_limits<size_t>::max() / dim) return false;
  const size_t n2 = dim * dim;
  if (one.re.size() != n2 || (!one.im.empty() && one.im.size() != n2)) return false;
  for (size_t i = 0; i < n2; ++i)
    if (!std::isfinite(one.re[i]) || (!one.im.empty() &&
        (!std::isfinite(one.im[i]) || std::abs(one.im[i]) > 1.0e-8)))
      return false;

  double trace = 0.0;
  for (size_t p = 0; p < dim; ++p) {
    for (size_t q = 0; q < dim; ++q) {
      const double expected = p == q && p < static_cast<size_t>(snap.nAlpha) ? 2.0 : 0.0;
      if (!pairReconstructionClose(one.re[p * dim + q], expected) ||
          !pairReconstructionClose(one.re[p * dim + q], one.re[q * dim + p]))
        return false;
      trace += one.re[p * dim + q] * static_cast<double>(p == q);
    }
  }
  if (!pairReconstructionClose(trace, static_cast<double>(snap.nElectrons))) return false;

  for (size_t p = 0; p < dim; ++p)
    for (size_t q = 0; q < dim; ++q) {
      double square = 0.0;
      for (size_t r = 0; r < dim; ++r)
        square += one.re[p * dim + r] * one.re[r * dim + q];
      if (!pairReconstructionClose(square, 2.0 * one.re[p * dim + q])) return false;
    }

  const size_t nPrim = static_cast<size_t>(snap.largePrims.nPrimitives);
  if (nPrim == 0u || dim > std::numeric_limits<size_t>::max() / nPrim ||
      snap.extMoPrimRe.size() != dim * nPrim || snap.rdmWfxOrbitalBasisId !=
          "chronusq_electron_orbitals")
    return false;
  for (double value : snap.extMoPrimRe)
    if (!std::isfinite(value)) return false;
  const auto orbitalMap = std::find_if(
      snap.rdmBasisMaps.begin(), snap.rdmBasisMaps.end(),
      [&snap, dim, nPrim](const RDMBasisMap &map) {
        return map.basisId == snap.rdmWfxOrbitalBasisId &&
            map.parentBasisId == "chronusq_electron_primitive_functions" &&
            (map.stateId == -1 || map.stateId == snap.selectedStateId) &&
            map.nParentFunctions == nPrim && map.nFunctions == dim &&
            map.coefficientsReal.size() == nPrim * dim;
      });
  if (orbitalMap == snap.rdmBasisMaps.end()) return false;
  const auto primitiveRoot = std::find_if(
      snap.rdmBasisRoots.begin(), snap.rdmBasisRoots.end(),
      [orbitalMap, nPrim](const RDMBasisRoot &root) {
        return root.basisId == orbitalMap->parentBasisId && root.nFunctions == nPrim;
      });
  if (primitiveRoot == snap.rdmBasisRoots.end()) return false;
  for (size_t primitive = 0; primitive < nPrim; ++primitive)
    for (size_t mo = 0; mo < dim; ++mo)
      if (!pairReconstructionClose(
              orbitalMap->coefficientsReal[primitive * dim + mo],
              snap.extMoPrimRe[mo * nPrim + primitive]))
        return false;
  return true;
}

inline bool canReconstructFullHFDeterminantPair(
    const WavefunctionSnapshot &snap, const RDM2Block &pair) {
  if (pair.basisScope != "full_space" || pair.kind != "HF_DETERMINANT" ||
      pair.stateId != snap.selectedStateId || pair.nActive != snap.nExtMO ||
      pair.nActive <= 0 ||
      (pair.spinComponent != "spin_summed" && !pair.spinComponent.empty()))
    return false;
  const auto one = std::find_if(
      snap.oneRDMs.begin(), snap.oneRDMs.end(),
      [&pair](const RDM1Block &entry) {
        return entry.stateId == pair.stateId && entry.kind == pair.kind;
      });
  if (one == snap.oneRDMs.end() || !hasCertifiedHFDeterminantOneRDM(snap, *one)) return false;

  const size_t n = static_cast<size_t>(pair.nActive);
  if (n > std::numeric_limits<size_t>::max() / n) return false;
  const size_t n2 = n * n;
  if (n2 > std::numeric_limits<size_t>::max() / n2) return false;
  const size_t n4 = n2 * n2;
  if (pair.re.size() != n4 || (!pair.im.empty() && pair.im.size() != n4)) return false;
  for (size_t i = 0; i < n4; ++i)
    if (!std::isfinite(pair.re[i]) || (!pair.im.empty() &&
        (!std::isfinite(pair.im[i]) || std::abs(pair.im[i]) > 1.0e-8)))
      return false;

  double trace = 0.0;
  for (size_t p = 0; p < n; ++p)
    for (size_t r = 0; r < n; ++r)
      trace += pair.re[(((p * n + p) * n + r) * n) + r];
  const double electrons = static_cast<double>(snap.nElectrons);
  if (!pairReconstructionClose(trace, electrons * (electrons - 1.0))) return false;

  for (size_t p = 0; p < n; ++p)
    for (size_t q = 0; q < n; ++q) {
      double contraction = 0.0;
      for (size_t r = 0; r < n; ++r)
        contraction += pair.re[(((p * n + q) * n + r) * n) + r];
      const double expected = (electrons - 1.0) * one->re[p * n + q];
      if (!pairReconstructionClose(contraction, expected)) return false;
    }

  for (size_t p = 0; p < n; ++p)
    for (size_t q = 0; q < n; ++q)
      for (size_t r = 0; r < n; ++r)
        for (size_t s = 0; s < n; ++s) {
          const double value = pair.re[(((p * n + q) * n + r) * n) + s];
          const double factorized = one->re[p * n + q] * one->re[r * n + s] -
              0.5 * one->re[p * n + s] * one->re[r * n + q];
          const double pairExchange = pair.re[(((r * n + s) * n + p) * n) + q];
          const double hermitian = pair.re[(((q * n + p) * n + s) * n) + r];
          if (!pairReconstructionClose(value, factorized) ||
              !pairReconstructionClose(value, pairExchange) ||
              !pairReconstructionClose(value, hermitian))
            return false;
        }
  return true;
}

/*
 * A scalar active tensor is a full-space pair density only when the host's
 * fixed inactive determinant, solved state identity, active map, retained MO map,
 * one-RDM and active-pair contraction all agree. The bridge and both writers
 * use this same predicate; an active tensor that fails any check remains
 * archived as active-space-only data.
 */
inline bool canReconstructScalarFullPair(
    const WavefunctionSnapshot &snap, const RDM2Block &pair) {
  if (snap.nC != 1 || snap.isSpinor || snap.isFourComp || snap.isKSDFT ||
      pair.kind != "CI_UNRELAXED" || pair.basisScope != "active_space" ||
      (pair.spinComponent != "spin_summed" && !pair.spinComponent.empty()) ||
      pair.stateId < 0 || pair.nActive <= 0 || snap.nActive != pair.nActive ||
      snap.nMO <= 0 || snap.nExtMO <= 0 || snap.nMO > snap.nExtMO ||
      snap.moOcc.size() != static_cast<size_t>(snap.nMO) ||
      snap.activeIndices0.size() != static_cast<size_t>(pair.nActive) ||
      snap.largePrims.nPrimitives <= 0 || snap.extMoPrimRe.empty())
    return false;

  const auto state = std::find_if(
      snap.stateIdentities.begin(), snap.stateIdentities.end(),
      [&pair](const StateIdentityRecord &entry) {
        return entry.stateId == pair.stateId && entry.solved &&
            entry.densityKind == pair.kind;
      });
  if (state == snap.stateIdentities.end()) return false;

  const auto one = std::find_if(
      snap.oneRDMs.begin(), snap.oneRDMs.end(),
      [&pair](const RDM1Block &entry) {
        return entry.stateId == pair.stateId && entry.kind == pair.kind &&
            (entry.spinComponent == "spin_summed" || entry.spinComponent.empty());
      });
  if (one == snap.oneRDMs.end() || one->dimension != snap.nExtMO) return false;

  const size_t dim = static_cast<size_t>(one->dimension);
  const size_t n = static_cast<size_t>(pair.nActive);
  const size_t nPrim = static_cast<size_t>(snap.largePrims.nPrimitives);
  if (dim == 0 || n == 0 || dim > std::numeric_limits<size_t>::max() / dim ||
      n > std::numeric_limits<size_t>::max() / n ||
      dim > std::numeric_limits<size_t>::max() / n)
    return false;
  const size_t dim2 = dim * dim;
  const size_t n2 = n * n;
  if (n2 > std::numeric_limits<size_t>::max() / n2 ||
      dim > std::numeric_limits<size_t>::max() / nPrim ||
      nPrim > std::numeric_limits<size_t>::max() / dim)
    return false;
  const size_t n4 = n2 * n2;
  if (one->re.size() != dim2 || (!one->im.empty() && one->im.size() != dim2) ||
      pair.re.size() != n4 || (!pair.im.empty() && pair.im.size() != n4) ||
      snap.extMoPrimRe.size() != dim * nPrim ||
      (!snap.extMoPrimIm.empty() && snap.extMoPrimIm.size() != dim * nPrim))
    return false;

  for (double value : one->re)
    if (!std::isfinite(value)) return false;
  for (double value : one->im)
    if (!std::isfinite(value) || std::abs(value) > 1.0e-13) return false;
  for (double value : pair.re)
    if (!std::isfinite(value)) return false;
  for (double value : pair.im)
    if (!std::isfinite(value) || std::abs(value) > 1.0e-13) return false;
  for (double value : snap.extMoPrimRe)
    if (!std::isfinite(value)) return false;
  for (double value : snap.extMoPrimIm)
    if (!std::isfinite(value) || std::abs(value) > 1.0e-13) return false;

  const std::string &orbitalBasisId = snap.rdmWfxOrbitalBasisId;
  if (orbitalBasisId.empty()) return false;
  const auto orbitalMap = std::find_if(
      snap.rdmBasisMaps.begin(), snap.rdmBasisMaps.end(),
      [&orbitalBasisId, &dim, &nPrim, &pair](const RDMBasisMap &map) {
        return map.basisId == orbitalBasisId &&
            (map.stateId == -1 || map.stateId == pair.stateId) &&
            map.nParentFunctions == nPrim && map.nFunctions == dim &&
            map.coefficientsReal.size() == nPrim * dim;
      });
  if (orbitalMap == snap.rdmBasisMaps.end()) return false;
  const auto primitiveRoot = std::find_if(
      snap.rdmBasisRoots.begin(), snap.rdmBasisRoots.end(),
      [&orbitalMap, &nPrim](const RDMBasisRoot &root) {
        return root.basisId == orbitalMap->parentBasisId && root.nFunctions == nPrim;
      });
  if (primitiveRoot == snap.rdmBasisRoots.end()) return false;
  for (size_t primitive = 0; primitive < nPrim; ++primitive)
    for (size_t mo = 0; mo < dim; ++mo) {
      const double mapped = orbitalMap->coefficientsReal[primitive * dim + mo];
      const double retained = snap.extMoPrimRe[mo * nPrim + primitive];
      if (!pairReconstructionClose(mapped, retained)) return false;
    }

  const std::string activeBasisId = "chronusq_electron_active_orbitals";
  const auto activeMap = std::find_if(
      snap.rdmBasisMaps.begin(), snap.rdmBasisMaps.end(),
      [&activeBasisId, &orbitalBasisId, &dim, &n, &pair](const RDMBasisMap &map) {
        return map.basisId == activeBasisId && map.parentBasisId == orbitalBasisId &&
            (map.stateId == -1 || map.stateId == pair.stateId) &&
            map.nParentFunctions == dim && map.nFunctions == n &&
            map.coefficientsReal.size() == dim * n &&
            map.activeToParent.size() == n;
      });
  if (activeMap == snap.rdmBasisMaps.end()) return false;

  std::vector<uint8_t> active(dim, 0u);
  for (size_t a = 0; a < n; ++a) {
    const int32_t parent = snap.activeIndices0[a];
    if (parent < 0 || parent >= snap.nMO || activeMap->activeToParent[a] != static_cast<uint64_t>(parent) ||
        active[static_cast<size_t>(parent)] != 0u)
      return false;
    active[static_cast<size_t>(parent)] = 1u;
  }
  for (size_t parent = 0; parent < dim; ++parent)
    for (size_t a = 0; a < n; ++a) {
      const double expected =
          parent == static_cast<size_t>(snap.activeIndices0[a]) ? 1.0 : 0.0;
      if (!pairReconstructionClose(
              activeMap->coefficientsReal[parent * n + a], expected))
        return false;
    }

  double activeElectrons = 0.0;
  size_t nInactiveOccupied = 0;
  for (size_t p = 0; p < dim; ++p) {
    for (size_t q = 0; q < dim; ++q) {
      const double value = one->re[p * dim + q];
      if (!pairReconstructionClose(value, one->re[q * dim + p])) return false;
      if (active[p] == 0u || active[q] == 0u) {
        double expected = 0.0;
        if (p == q && p < static_cast<size_t>(snap.nMO)) {
          const double occupation = snap.moOcc[p];
          if (!std::isfinite(occupation) ||
              !(pairReconstructionClose(occupation, 0.0) ||
                pairReconstructionClose(occupation, 2.0)))
            return false;
          if (snap.nFixedInactiveOrbitals >= 0 &&
              !pairReconstructionClose(occupation, 2.0))
            return false;
          if (pairReconstructionClose(occupation, 2.0)) ++nInactiveOccupied;
          expected = occupation;
        }
        if (!pairReconstructionClose(value, expected)) return false;
      }
    }
    if (active[p] != 0u) activeElectrons += one->re[p * dim + p];
  }
  const double expectedTotal = static_cast<double>(snap.nElectrons);
  double inactiveElectrons = 0.0;
  for (size_t p = 0; p < static_cast<size_t>(snap.nMO); ++p)
    if (active[p] == 0u) inactiveElectrons += snap.moOcc[p];
  if (!std::isfinite(activeElectrons) || !std::isfinite(inactiveElectrons) ||
      (snap.nFixedInactiveOrbitals >= 0 &&
       (nInactiveOccupied != static_cast<size_t>(snap.nFixedInactiveOrbitals) ||
        static_cast<size_t>(snap.nMO) != n +
            static_cast<size_t>(snap.nFixedInactiveOrbitals))) ||
      (snap.nFixedInactiveOrbitals < 0 &&
       (nInactiveOccupied > 0 || static_cast<size_t>(snap.nMO) != n)) ||
      !pairReconstructionClose(activeElectrons + inactiveElectrons, expectedTotal))
    return false;

  double pairTrace = 0.0;
  for (size_t p = 0; p < n; ++p)
    for (size_t r = 0; r < n; ++r) {
      const size_t index = (((p * n + p) * n + r) * n) + r;
      pairTrace += pair.re[index];
    }
  const double expectedPairTrace = activeElectrons * (activeElectrons - 1.0);
  if (!pairReconstructionClose(pairTrace, expectedPairTrace)) return false;

  for (size_t p = 0; p < n; ++p)
    for (size_t q = 0; q < n; ++q) {
      double contraction = 0.0;
      for (size_t r = 0; r < n; ++r)
        contraction += pair.re[(((p * n + q) * n + r) * n) + r];
      const size_t gp = static_cast<size_t>(snap.activeIndices0[p]);
      const size_t gq = static_cast<size_t>(snap.activeIndices0[q]);
      const double expected = (activeElectrons - 1.0) * one->re[gp * dim + gq];
      if (!pairReconstructionClose(contraction, expected)) return false;
    }

  for (size_t p = 0; p < n; ++p)
    for (size_t q = 0; q < n; ++q)
      for (size_t r = 0; r < n; ++r)
        for (size_t s = 0; s < n; ++s) {
          const double value = pair.re[(((p * n + q) * n + r) * n) + s];
          const double pairExchange = pair.re[(((r * n + s) * n + p) * n) + q];
          const double hermitian = pair.re[(((q * n + p) * n + s) * n) + r];
          if (!pairReconstructionClose(value, pairExchange) ||
              !pairReconstructionClose(value, hermitian))
            return false;
        }

  return true;
}

inline bool pairReconstructionCloseComplex(
    double actualRe, double actualIm, double expectedRe, double expectedIm) {
  if (!std::isfinite(actualRe) || !std::isfinite(actualIm) ||
      !std::isfinite(expectedRe) || !std::isfinite(expectedIm))
    return false;
  const double scale = std::max(1.0, std::hypot(expectedRe, expectedIm));
  return std::hypot(actualRe - expectedRe, actualIm - expectedIm) <= 1.0e-6 * scale;
}

inline bool canReconstructSpinorFullPair(
    const WavefunctionSnapshot &snap, const RDM2Block &pair) {
  if ((snap.nC != 2 && snap.nC != 4) || !snap.isSpinor || snap.isKSDFT ||
      pair.kind != "CI_UNRELAXED" || pair.basisScope != "active_space" ||
      pair.spinComponent != "spinor" || pair.stateId < 0 || pair.nActive <= 0 ||
      snap.nActive != pair.nActive || snap.nSpinors <= 0 ||
      snap.nFixedInactiveOrbitals < 0 ||
      snap.activeIndices0.size() != static_cast<size_t>(pair.nActive))
    return false;

  const auto state = std::find_if(
      snap.stateIdentities.begin(), snap.stateIdentities.end(),
      [&pair](const StateIdentityRecord &entry) {
        return entry.stateId == pair.stateId && entry.solved &&
            entry.converged && entry.densityKind == pair.kind;
      });
  if (state == snap.stateIdentities.end()) return false;

  const auto one = std::find_if(
      snap.oneRDMs.begin(), snap.oneRDMs.end(),
      [&pair](const RDM1Block &entry) {
        return entry.stateId == pair.stateId && entry.kind == pair.kind &&
            entry.spinComponent == "spinor";
      });
  if (one == snap.oneRDMs.end() || one->dimension != snap.nSpinors) return false;

  const size_t dim = static_cast<size_t>(one->dimension);
  const size_t n = static_cast<size_t>(pair.nActive);
  if (dim == 0u || n == 0u || n > dim ||
      dim > std::numeric_limits<size_t>::max() / dim ||
      n > std::numeric_limits<size_t>::max() / n ||
      dim > std::numeric_limits<size_t>::max() / n)
    return false;
  const size_t dim2 = dim * dim;
  const size_t n2 = n * n;
  if (n2 > std::numeric_limits<size_t>::max() / n2) return false;
  const size_t n4 = n2 * n2;
  if (one->re.size() != dim2 || (!one->im.empty() && one->im.size() != dim2) ||
      pair.re.size() != n4 || (!pair.im.empty() && pair.im.size() != n4))
    return false;

  for (double value : one->re)
    if (!std::isfinite(value)) return false;
  for (double value : one->im)
    if (!std::isfinite(value)) return false;
  for (double value : pair.re)
    if (!std::isfinite(value)) return false;
  for (double value : pair.im)
    if (!std::isfinite(value)) return false;

  const std::string spinorBasisId = "chronusq_electron_spinors";
  const std::string activeBasisId = "chronusq_electron_active_orbitals";
  const auto spinorRoot = std::find_if(
      snap.rdmBasisRoots.begin(), snap.rdmBasisRoots.end(),
      [&spinorBasisId, dim](const RDMBasisRoot &root) {
        return root.basisId == spinorBasisId && root.nFunctions == dim;
      });
  if (spinorRoot == snap.rdmBasisRoots.end()) return false;
  const auto activeMap = std::find_if(
      snap.rdmBasisMaps.begin(), snap.rdmBasisMaps.end(),
      [&activeBasisId, &spinorBasisId, dim, n, &pair](const RDMBasisMap &map) {
        return map.basisId == activeBasisId && map.parentBasisId == spinorBasisId &&
            (map.stateId == -1 || map.stateId == pair.stateId) &&
            map.nParentFunctions == dim && map.nFunctions == n &&
            map.coefficientsReal.size() == dim * n &&
            map.activeToParent.size() == n;
      });
  if (activeMap == snap.rdmBasisMaps.end()) return false;

  std::vector<uint8_t> active(dim, 0u);
  for (size_t a = 0; a < n; ++a) {
    const int32_t parent = snap.activeIndices0[a];
    if (parent < 0 || static_cast<size_t>(parent) >= dim ||
        activeMap->activeToParent[a] != static_cast<uint64_t>(parent) ||
        active[static_cast<size_t>(parent)] != 0u)
      return false;
    active[static_cast<size_t>(parent)] = 1u;
  }
  for (size_t parent = 0; parent < dim; ++parent)
    for (size_t a = 0; a < n; ++a) {
      const double expected =
          parent == static_cast<size_t>(snap.activeIndices0[a]) ? 1.0 : 0.0;
      if (!pairReconstructionClose(
              activeMap->coefficientsReal[parent * n + a], expected))
        return false;
    }

  const size_t nInactive = static_cast<size_t>(snap.nFixedInactiveOrbitals);
  if (nInactive > dim || n > dim - nInactive) return false;
  for (size_t i = 0; i < nInactive; ++i)
    if (active[i] != 0u) return false;

  auto oneIm = [&one](size_t idx) -> double {
    return one->im.empty() ? 0.0 : one->im[idx];
  };
  auto pairIm = [&pair](size_t idx) -> double {
    return pair.im.empty() ? 0.0 : pair.im[idx];
  };

  double activeElectronsRe = 0.0;
  double activeElectronsIm = 0.0;
  size_t nInactiveOccupied = 0u;
  for (size_t p = 0; p < dim; ++p) {
    for (size_t q = 0; q < dim; ++q) {
      const size_t pq = p * dim + q;
      const size_t qp = q * dim + p;
      if (!pairReconstructionCloseComplex(
              one->re[pq], oneIm(pq), one->re[qp], -oneIm(qp)))
        return false;
      if (active[p] == 0u || active[q] == 0u) {
        const double expected = (p == q && p < nInactive) ? 1.0 : 0.0;
        if (!pairReconstructionCloseComplex(one->re[pq], oneIm(pq), expected, 0.0))
          return false;
      }
    }
    if (p < nInactive) ++nInactiveOccupied;
    if (active[p] != 0u) {
      const size_t pp = p * dim + p;
      activeElectronsRe += one->re[pp];
      activeElectronsIm += oneIm(pp);
    }
  }
  if (nInactiveOccupied != nInactive || !std::isfinite(activeElectronsRe) ||
      std::abs(activeElectronsIm) > 1.0e-6 ||
      !pairReconstructionClose(activeElectronsRe + static_cast<double>(nInactive),
                               static_cast<double>(snap.nElectrons)))
    return false;

  double pairTraceRe = 0.0;
  double pairTraceIm = 0.0;
  for (size_t p = 0; p < n; ++p)
    for (size_t r = 0; r < n; ++r) {
      const size_t idx = (((p * n + p) * n + r) * n) + r;
      pairTraceRe += pair.re[idx];
      pairTraceIm += pairIm(idx);
    }
  const double expectedPairTrace = activeElectronsRe * (activeElectronsRe - 1.0);
  if (!pairReconstructionCloseComplex(pairTraceRe, pairTraceIm, expectedPairTrace, 0.0))
    return false;

  for (size_t p = 0; p < n; ++p)
    for (size_t q = 0; q < n; ++q) {
      double contrRe = 0.0;
      double contrIm = 0.0;
      for (size_t r = 0; r < n; ++r) {
        const size_t idx = (((p * n + q) * n + r) * n) + r;
        contrRe += pair.re[idx];
        contrIm += pairIm(idx);
      }
      const size_t gp = static_cast<size_t>(snap.activeIndices0[p]);
      const size_t gq = static_cast<size_t>(snap.activeIndices0[q]);
      const size_t gpq = gp * dim + gq;
      const double expectedRe = (activeElectronsRe - 1.0) * one->re[gpq];
      const double expectedIm = (activeElectronsRe - 1.0) * oneIm(gpq);
      if (!pairReconstructionCloseComplex(contrRe, contrIm, expectedRe, expectedIm))
        return false;
    }

  for (size_t p = 0; p < n; ++p)
    for (size_t q = 0; q < n; ++q)
      for (size_t r = 0; r < n; ++r)
        for (size_t s = 0; s < n; ++s) {
          const size_t pqrs = (((p * n + q) * n + r) * n) + s;
          const size_t rspq = (((r * n + s) * n + p) * n) + q;
          const size_t qpsr = (((q * n + p) * n + s) * n) + r;
          if (!pairReconstructionCloseComplex(
                  pair.re[pqrs], pairIm(pqrs), pair.re[rspq], pairIm(rspq)) ||
              !pairReconstructionCloseComplex(
                  pair.re[pqrs], pairIm(pqrs), pair.re[qpsr], -pairIm(qpsr)))
            return false;
        }
  return true;
}

/* The coupled-cluster density kinds (CONVENTIONS.md 4.9) and the kinds of their raw, unsymmetrised pair densities. */
inline bool isCoupledClusterKind(const std::string &kind) {
  return kind == "CC_LAMBDA_UNRELAXED" || kind == "EOM_CC_UNRELAXED";
}

/* The spin-free scalar image of a two-component state is a legacy-block-only companion of the spinor blocks of the same
 * state (written as <State Specific 1-RDMs>, <Active 2-RDMs> and declared by <AIM Spin-Free Image>): no archive record, no
 * catalog link, no coverage entry, no dataset of the AIM-H5 file belongs to it. */
inline bool isSpinFreeImage(const std::string &spinComponent) { return spinComponent == "spin_free_image"; }

inline bool isRawPairKind(const std::string &kind) {
  static const std::string suffix = "_RAW";
  return kind.size() > suffix.size() &&
      kind.compare(kind.size() - suffix.size(), suffix.size(), suffix) == 0;
}

/* The ordinal a pair block carries in the file. The legacy <2RDM Block> and <K2RDM Block> sequences are matched to the
 * state by the ordinal of its one-particle density block, so that a coupled-cluster pair, written for the selected
 * state only, takes the ordinal of that state's one-particle block of the same kind. Every other pair block counts. */
inline int32_t pairWfxOrdinal(const WavefunctionSnapshot &snap, const RDM2Block &block, size_t position) {
  if (isCoupledClusterKind(block.kind))
    for (size_t i = 0; i < snap.oneRDMs.size(); ++i)
      if (snap.oneRDMs[i].stateId == block.stateId && snap.oneRDMs[i].kind == block.kind &&
          !isSpinFreeImage(snap.oneRDMs[i].spinComponent))
        return static_cast<int32_t>(i + 1u);
  return static_cast<int32_t>(position + 1u);
}

/* The pair density of a coupled-cluster state: the Hermitian part of the unrelaxed density over every orbital of the
 * state (the whole space is "active": there is no inactive determinant to reconstruct). It is certified when the state
 * is solved, its one-particle density of the same kind is stored with the same dimension, and the stored tensor has the
 * trace N(N-1), the partial trace (N-1) times that one-particle density, and the symmetries of an expectation value
 * (exchange of the two particles; Hermiticity, which the Hermitian part has exactly). The check says nothing of
 * N-representability, which a coupled-cluster density does not have. */
inline bool canUseCoupledClusterPair(const WavefunctionSnapshot &snap, const RDM2Block &pair) {
  if (!isCoupledClusterKind(pair.kind) || pair.basisScope != "full_space" || pair.stateId < 0 || pair.nActive <= 0 ||
      isSpinFreeImage(pair.spinComponent) || snap.isKSDFT || snap.isFourComp ||
      (snap.isSpinor ? pair.spinComponent != "spinor"
                     : (pair.spinComponent != "spin_summed" && !pair.spinComponent.empty())))
    return false;
  const auto state = std::find_if(
      snap.stateIdentities.begin(), snap.stateIdentities.end(),
      [&pair](const StateIdentityRecord &entry) {
        return entry.stateId == pair.stateId && entry.solved && entry.densityKind == pair.kind;
      });
  if (state == snap.stateIdentities.end()) return false;
  const auto one = std::find_if(
      snap.oneRDMs.begin(), snap.oneRDMs.end(),
      [&pair](const RDM1Block &entry) {
        return entry.stateId == pair.stateId && entry.kind == pair.kind && !isSpinFreeImage(entry.spinComponent);
      });
  if (one == snap.oneRDMs.end() || one->dimension != pair.nActive || snap.nActive != pair.nActive ||
      snap.activeIndices0.size() != static_cast<size_t>(pair.nActive) || snap.nFixedInactiveOrbitals != 0)
    return false;
  const size_t n = static_cast<size_t>(pair.nActive);
  if (n > std::numeric_limits<size_t>::max() / n || n * n > std::numeric_limits<size_t>::max() / (n * n)) return false;
  const size_t n2 = n * n, n4 = n2 * n2;
  if (one->re.size() != n2 || pair.re.size() != n4 || (!one->im.empty() && one->im.size() != n2) ||
      (!pair.im.empty() && pair.im.size() != n4) || (snap.isSpinor && (pair.im.empty() || one->im.empty())))
    return false;
  for (double x : pair.re) if (!std::isfinite(x)) return false;
  for (double x : pair.im) if (!std::isfinite(x)) return false;
  auto oneRe = [&](size_t i) { return one->re[i]; };
  auto oneIm = [&](size_t i) { return one->im.empty() ? 0.0 : one->im[i]; };
  auto pairRe = [&](size_t i) { return pair.re[i]; };
  auto pairIm = [&](size_t i) { return pair.im.empty() ? 0.0 : pair.im[i]; };
  const double electrons = static_cast<double>(snap.nElectrons);
  double trRe = 0.0, trIm = 0.0, nTrace = 0.0;
  for (size_t p = 0; p < n; ++p) {
    nTrace += oneRe(p * n + p);
    for (size_t r = 0; r < n; ++r) {
      trRe += pairRe(((p * n + p) * n + r) * n + r);
      trIm += pairIm(((p * n + p) * n + r) * n + r);
    }
  }
  if (!pairReconstructionClose(nTrace, electrons) ||
      !pairReconstructionClose(trRe, electrons * (electrons - 1.0)) || std::abs(trIm) > 1.0e-6) return false;
  for (size_t p = 0; p < n; ++p)
    for (size_t q = 0; q < n; ++q) {
      double cRe = 0.0, cIm = 0.0;
      for (size_t r = 0; r < n; ++r) {
        cRe += pairRe(((p * n + q) * n + r) * n + r);
        cIm += pairIm(((p * n + q) * n + r) * n + r);
      }
      const double scale = std::max(1.0, std::hypot((electrons - 1.0) * oneRe(p * n + q),
                                                    (electrons - 1.0) * oneIm(p * n + q)));
      if (std::hypot(cRe - (electrons - 1.0) * oneRe(p * n + q), cIm - (electrons - 1.0) * oneIm(p * n + q)) >
          1.0e-6 * scale) return false;
    }
  for (size_t p = 0; p < n; ++p)
    for (size_t q = 0; q < n; ++q)
      for (size_t r = 0; r < n; ++r)
        for (size_t t = 0; t < n; ++t) {
          const size_t pqrs = ((p * n + q) * n + r) * n + t, rspq = ((r * n + t) * n + p) * n + q,
                       qpsr = ((q * n + p) * n + t) * n + r;
          if (!pairReconstructionCloseComplex(pairRe(pqrs), pairIm(pqrs), pairRe(rspq), pairIm(rspq)) ||
              !pairReconstructionCloseComplex(pairRe(pqrs), pairIm(pqrs), pairRe(qpsr), -pairIm(qpsr)))
            return false;
        }
  return true;
}

inline bool hasCertifiedScalarFullPair(
    const WavefunctionSnapshot &snap, const RDM2Block &pair) {
  if (!pair.fullSpaceReconstructionSupported) return false;
  if (isCoupledClusterKind(pair.kind)) return canUseCoupledClusterPair(snap, pair);
  if (pair.kind == "HF_DETERMINANT" && pair.basisScope == "full_space")
    return canReconstructFullHFDeterminantPair(snap, pair);
  return canReconstructScalarFullPair(snap, pair);
}

inline bool hasCertifiedFullPair(
    const WavefunctionSnapshot &snap, const RDM2Block &pair) {
  if (!pair.fullSpaceReconstructionSupported) return false;
  if (isCoupledClusterKind(pair.kind)) return canUseCoupledClusterPair(snap, pair);
  if (snap.isSpinor) return canReconstructSpinorFullPair(snap, pair);
  return hasCertifiedScalarFullPair(snap, pair);
}

inline bool hasCertifiedSelectedScalarFullPair(const WavefunctionSnapshot &snap) {
  if (snap.pairUnavailable || !snap.fullPairReconstructionSupported ||
      snap.selectedStateId < 0)
    return false;
  const auto selected = std::find_if(
      snap.stateIdentities.begin(), snap.stateIdentities.end(),
      [&snap](const StateIdentityRecord &entry) {
        return entry.stateId == snap.selectedStateId && entry.selected && entry.solved;
      });
  if (selected == snap.stateIdentities.end()) return false;
  const auto pair = std::find_if(
      snap.twoRDMs.begin(), snap.twoRDMs.end(),
      [&snap](const RDM2Block &entry) {
        return entry.stateId == snap.selectedStateId && !isSpinFreeImage(entry.spinComponent) &&
            (entry.kind == "CI_UNRELAXED" || isCoupledClusterKind(entry.kind) ||
             (entry.kind == "HF_DETERMINANT" && entry.basisScope == "full_space"));
      });
  return pair != snap.twoRDMs.end() && hasCertifiedScalarFullPair(snap, *pair);
}

inline bool hasCertifiedSelectedFullPair(const WavefunctionSnapshot &snap) {
  if (snap.pairUnavailable || !snap.fullPairReconstructionSupported ||
      snap.selectedStateId < 0)
    return false;
  const auto selected = std::find_if(
      snap.stateIdentities.begin(), snap.stateIdentities.end(),
      [&snap](const StateIdentityRecord &entry) {
        return entry.stateId == snap.selectedStateId && entry.selected && entry.solved;
      });
  if (selected == snap.stateIdentities.end()) return false;
  const auto pair = std::find_if(
      snap.twoRDMs.begin(), snap.twoRDMs.end(),
      [&snap](const RDM2Block &entry) {
        return entry.stateId == snap.selectedStateId && !isSpinFreeImage(entry.spinComponent) &&
            (entry.kind == "CI_UNRELAXED" || isCoupledClusterKind(entry.kind) ||
             (entry.kind == "HF_DETERMINANT" && entry.basisScope == "full_space"));
      });
  return pair != snap.twoRDMs.end() && hasCertifiedFullPair(snap, *pair);
}

} // namespace ChronusQ::aim
