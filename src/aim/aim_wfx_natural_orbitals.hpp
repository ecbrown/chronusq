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

#include <cqlinalg/blas3.hpp>
#include <cqlinalg/eig.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace ChronusQ::aim {

struct ScalarNaturalOrbitals {
  std::vector<double> occupations;
  // Column-major matrices: AO/primitive row, orbital column.
  std::vector<dcomplex> aoCoefficients;
  std::vector<dcomplex> primitiveCoefficients;
  // Column-major unitary rotation U (nActive x nActive) from active reference MOs
  // to natural orbitals ordered by descending occupation.
  std::vector<dcomplex> activeRotation;
  double maxAODensityResidual = 0.0;
};

/* ROHF uses one spatial MO set for both spin channels.  A scalar spatial 1-RDM
 * can only be attached to that reference when the two exported MO blocks are
 * in fact the same basis.  UHF orbitals that merely have compatible dimensions
 * are not interchangeable. */
inline bool haveSharedSpatialReferenceOrbitals(
    size_t nAO, size_t nMO, const std::vector<dcomplex> &alphaCoefficients,
    const std::vector<dcomplex> &betaCoefficients) {
  constexpr double sharedBasisTolerance = 1.0e-12;
  if (nAO == 0u || nMO == 0u || nAO > std::numeric_limits<size_t>::max() / nMO ||
      alphaCoefficients.size() != nAO * nMO || betaCoefficients.size() != nAO * nMO)
    return false;
  double scale = 1.0;
  double maxDifference = 0.0;
  for (size_t i = 0; i < alphaCoefficients.size(); ++i) {
    const dcomplex alpha = alphaCoefficients[i];
    const dcomplex beta = betaCoefficients[i];
    if (!std::isfinite(std::real(alpha)) || !std::isfinite(std::imag(alpha)) ||
        !std::isfinite(std::real(beta)) || !std::isfinite(std::imag(beta)))
      return false;
    scale = std::max({scale, std::abs(alpha), std::abs(beta)});
    maxDifference = std::max(maxDifference, std::abs(alpha - beta));
  }
  return maxDifference <= sharedBasisTolerance * scale;
}

/* Diagonalize one selected scalar active-space 1-RDM and form the matching
 * natural-orbital representation.  The native 1-RDM and MO coefficients are
 * in the reference basis; only the standard WFX/HDF5 MO payload is rotated.
 * A full AO density-matrix comparison guards the conversion.  Equality of
 * those matrices also guarantees equality of the density at every probe. */
inline bool makeScalarNaturalOrbitals(
    size_t nAO, size_t nPrimitive, size_t nReferenceMO,
    size_t nInactive, size_t nActive, double expectedActiveElectrons,
    const std::vector<dcomplex> &referenceAOCoefficients,
    const std::vector<dcomplex> &referenceAOOverlap,
    const std::vector<dcomplex> &referencePrimitiveCoefficients,
    const std::vector<dcomplex> &activeOneRDM,
    ScalarNaturalOrbitals &result,
    double inactiveOccupation = 2.0,
    double maxOccupation = 2.0) {
  constexpr double consistencyTolerance = 1.0e-10;
  constexpr double rdmHermiticityTolerance = 1.0e-10;
  constexpr double occupationTolerance = 1.0e-8;
  result = ScalarNaturalOrbitals{};
  if (nAO == 0u || nPrimitive == 0u || nReferenceMO == 0u || nActive == 0u ||
      nInactive > nReferenceMO || nActive > nReferenceMO - nInactive ||
      nInactive > std::numeric_limits<size_t>::max() - nActive ||
      nAO > std::numeric_limits<size_t>::max() / nReferenceMO ||
      nAO > std::numeric_limits<size_t>::max() / nAO ||
      nPrimitive > std::numeric_limits<size_t>::max() / nReferenceMO ||
      nActive > std::numeric_limits<size_t>::max() / nActive ||
      nActive > static_cast<size_t>(std::numeric_limits<int>::max()) ||
      referenceAOCoefficients.size() != nAO * nReferenceMO ||
      referenceAOOverlap.size() != nAO * nAO ||
      referencePrimitiveCoefficients.size() != nPrimitive * nReferenceMO ||
      activeOneRDM.size() != nActive * nActive ||
      !std::isfinite(expectedActiveElectrons)) return false;

  const size_t nOrbitals = nInactive + nActive;
  if (nAO > std::numeric_limits<size_t>::max() / nOrbitals ||
      nPrimitive > std::numeric_limits<size_t>::max() / nOrbitals ||
      nOrbitals > std::numeric_limits<size_t>::max() / nOrbitals) return false;
  auto finiteComplex = [](dcomplex value) {
    return std::isfinite(std::real(value)) && std::isfinite(std::imag(value));
  };
  for (dcomplex value : referenceAOCoefficients)
    if (!finiteComplex(value)) return false;
  for (dcomplex value : referencePrimitiveCoefficients)
    if (!finiteComplex(value)) return false;

  /* The selected RDM is expressed in orthonormal reference MOs.  Certify that
   * basis with the AO overlap carried by the source calculation before using
   * it to construct the primary WFX orbitals. */
  double overlapScale = 1.0;
  double overlapHermiticityDefect = 0.0;
  for (size_t mu = 0; mu < nAO; ++mu)
    for (size_t nu = 0; nu < nAO; ++nu) {
      const dcomplex value = referenceAOOverlap[mu + nu * nAO];
      const dcomplex transpose = std::conj(referenceAOOverlap[nu + mu * nAO]);
      if (!finiteComplex(value)) return false;
      overlapScale = std::max(overlapScale, std::abs(value));
      overlapHermiticityDefect = std::max(overlapHermiticityDefect,
                                           std::abs(value - transpose));
    }
  if (overlapHermiticityDefect > 1.0e-10 * overlapScale) return false;
  std::vector<dcomplex> overlapTimesCoefficients(nAO * nReferenceMO, 0.0);
  std::vector<dcomplex> referenceGram(nReferenceMO * nReferenceMO, 0.0);
  blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans,
             nAO, nReferenceMO, nAO, dcomplex(1.0, 0.0), referenceAOOverlap.data(), nAO,
             referenceAOCoefficients.data(), nAO, dcomplex(0.0, 0.0),
             overlapTimesCoefficients.data(), nAO);
  blas::gemm(blas::Layout::ColMajor, blas::Op::ConjTrans, blas::Op::NoTrans,
             nReferenceMO, nReferenceMO, nAO, dcomplex(1.0, 0.0),
             referenceAOCoefficients.data(), nAO, overlapTimesCoefficients.data(), nAO,
             dcomplex(0.0, 0.0), referenceGram.data(), nReferenceMO);
  double metricOrthonormalityDefect = 0.0;
  for (size_t p = 0; p < nReferenceMO; ++p)
    for (size_t q = 0; q < nReferenceMO; ++q)
      metricOrthonormalityDefect = std::max(metricOrthonormalityDefect,
          std::abs(referenceGram[p + q * nReferenceMO] -
                   dcomplex(p == q ? 1.0 : 0.0, 0.0)));
  if (metricOrthonormalityDefect > 1.0e-8) return false;

  double trace = 0.0;
  double rdmScale = 1.0;
  for (size_t p = 0; p < nActive; ++p) {
    for (size_t q = 0; q < nActive; ++q) {
      const dcomplex value = activeOneRDM[p + q * nActive];
      const dcomplex transpose = std::conj(activeOneRDM[q + p * nActive]);
      if (!finiteComplex(value) || !finiteComplex(transpose)) return false;
      rdmScale = std::max(rdmScale, std::abs(value));
      if (std::abs(value - transpose) > rdmHermiticityTolerance * rdmScale) return false;
    }
    trace += std::real(activeOneRDM[p + p * nActive]);
    if (std::abs(std::imag(activeOneRDM[p + p * nActive])) > rdmHermiticityTolerance * rdmScale)
      return false;
  }
  if (std::abs(trace - expectedActiveElectrons) >
      rdmHermiticityTolerance * (1.0 + std::abs(expectedActiveElectrons))) return false;

  std::vector<dcomplex> eigenvectors = activeOneRDM;
  std::vector<double> eigenvalues(nActive, 0.0);
  if (HermitianEigen('V', 'U', static_cast<int>(nActive), eigenvectors.data(),
                     static_cast<int>(nActive), eigenvalues.data()) != 0) return false;

  double eigenTrace = 0.0;
  for (double &occupation : eigenvalues) {
    if (!std::isfinite(occupation) || occupation < -occupationTolerance ||
        occupation > maxOccupation + occupationTolerance) return false;
    occupation = std::clamp(occupation, 0.0, maxOccupation);
    eigenTrace += occupation;
  }
  if (std::abs(eigenTrace - expectedActiveElectrons) >
      rdmHermiticityTolerance * (1.0 + std::abs(expectedActiveElectrons))) return false;

  double maxRDMResidual = 0.0;
  double maxEigenvectorResidual = 0.0;
  for (size_t p = 0; p < nActive; ++p)
    for (size_t q = 0; q < nActive; ++q) {
      dcomplex reconstructed = 0.0;
      dcomplex overlap = 0.0;
      for (size_t k = 0; k < nActive; ++k) {
        reconstructed += eigenvectors[p + k * nActive] * eigenvalues[k] *
            std::conj(eigenvectors[q + k * nActive]);
        overlap += std::conj(eigenvectors[k + p * nActive]) * eigenvectors[k + q * nActive];
      }
      maxRDMResidual = std::max(maxRDMResidual,
          std::abs(reconstructed - activeOneRDM[p + q * nActive]));
      maxEigenvectorResidual = std::max(maxEigenvectorResidual,
          std::abs(overlap - dcomplex(p == q ? 1.0 : 0.0, 0.0)));
    }
  if (maxRDMResidual > consistencyTolerance * rdmScale ||
      maxEigenvectorResidual > consistencyTolerance) return false;

  std::vector<dcomplex> referenceUsed(nAO * nOrbitals, 0.0);
  std::vector<dcomplex> noAO(nAO * nOrbitals, 0.0);
  std::vector<dcomplex> noPrimitive(nPrimitive * nOrbitals, 0.0);
  std::vector<dcomplex> nativeMO(nOrbitals * nOrbitals, 0.0);
  std::vector<dcomplex> naturalMO(nOrbitals * nOrbitals, 0.0);
  std::vector<double> occupations(nOrbitals, 0.0);

  for (size_t m = 0; m < nInactive; ++m) {
    occupations[m] = inactiveOccupation;
    nativeMO[m + m * nOrbitals] = inactiveOccupation;
    naturalMO[m + m * nOrbitals] = inactiveOccupation;
    for (size_t mu = 0; mu < nAO; ++mu) {
      const dcomplex coefficient = referenceAOCoefficients[mu + m * nAO];
      noAO[mu + m * nAO] = coefficient;
    }
    for (size_t primitive = 0; primitive < nPrimitive; ++primitive) {
      const dcomplex coefficient = referencePrimitiveCoefficients[primitive + m * nPrimitive];
      noPrimitive[primitive + m * nPrimitive] = coefficient;
    }
  }
  for (size_t p = 0; p < nActive; ++p)
    for (size_t q = 0; q < nActive; ++q)
      nativeMO[nInactive + p + (nInactive + q) * nOrbitals] = activeOneRDM[p + q * nActive];

  std::vector<dcomplex> activeRotation(nActive * nActive, 0.0);
  for (size_t descending = 0; descending < nActive; ++descending) {
    const size_t eigColumn = nActive - 1u - descending;
    const size_t outputColumn = nInactive + descending;
    const double occupation = eigenvalues[eigColumn];
    occupations[outputColumn] = occupation;
    naturalMO[outputColumn + outputColumn * nOrbitals] = occupation;
    for (size_t p = 0; p < nActive; ++p) {
      const dcomplex rotation = eigenvectors[p + eigColumn * nActive];
      activeRotation[p + descending * nActive] = rotation;
      for (size_t mu = 0; mu < nAO; ++mu) {
        const dcomplex coefficient = referenceAOCoefficients[mu + (nInactive + p) * nAO];
        noAO[mu + outputColumn * nAO] += coefficient * rotation;
      }
      for (size_t primitive = 0; primitive < nPrimitive; ++primitive) {
        const dcomplex coefficient = referencePrimitiveCoefficients[
            primitive + (nInactive + p) * nPrimitive];
        noPrimitive[primitive + outputColumn * nPrimitive] += coefficient * rotation;
      }
    }
  }
  for (size_t m = 0; m < nOrbitals; ++m)
    for (size_t mu = 0; mu < nAO; ++mu)
      referenceUsed[mu + m * nAO] = referenceAOCoefficients[mu + m * nAO];

  auto makeAODensity = [nAO, nOrbitals](const std::vector<dcomplex> &coefficients,
                                        const std::vector<dcomplex> &densityMO,
                                        std::vector<dcomplex> &densityAO) {
    std::vector<dcomplex> temporary(nAO * nOrbitals, 0.0);
    densityAO.assign(nAO * nAO, 0.0);
    blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans,
               nAO, nOrbitals, nOrbitals, dcomplex(1.0, 0.0), coefficients.data(), nAO,
               densityMO.data(), nOrbitals, dcomplex(0.0, 0.0), temporary.data(), nAO);
    blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::ConjTrans,
               nAO, nAO, nOrbitals, dcomplex(1.0, 0.0), temporary.data(), nAO,
               coefficients.data(), nAO, dcomplex(0.0, 0.0), densityAO.data(), nAO);
  };
  std::vector<dcomplex> nativeAODensity, naturalAODensity;
  makeAODensity(referenceUsed, nativeMO, nativeAODensity);
  makeAODensity(noAO, naturalMO, naturalAODensity);
  double maxDensity = 0.0;
  double maxResidual = 0.0;
  for (size_t i = 0; i < nAO * nAO; ++i) {
    if (!finiteComplex(nativeAODensity[i]) || !finiteComplex(naturalAODensity[i])) return false;
    maxDensity = std::max(maxDensity, std::abs(nativeAODensity[i]));
    maxResidual = std::max(maxResidual, std::abs(nativeAODensity[i] - naturalAODensity[i]));
  }
  if (maxResidual > consistencyTolerance * (1.0 + maxDensity)) return false;

  result.occupations = std::move(occupations);
  result.aoCoefficients = std::move(noAO);
  result.primitiveCoefficients = std::move(noPrimitive);
  result.activeRotation = std::move(activeRotation);
  result.maxAODensityResidual = maxResidual;
  return true;
}

/* Diagonalize one spin channel (alpha or beta) of a time-dependent unrestricted
 * AO density matrix P^sigma in the metric S:
 *   M_sigma = S^{1/2} P^sigma S^{1/2},  C_sigma = S^{-1/2} V_sigma,
 * returning only orbitals with occupation > 1e-12 in descending order and
 * verifying Pauli bounds [0, 1], spin-channel trace, and full AO density
 * reconstruction. */
inline bool makeUnrestrictedTDChannelNaturalOrbitals(
    size_t nAO, double expectedSpinElectrons,
    const std::vector<dcomplex> &overlapAO,
    const std::vector<dcomplex> &spinDensityAO,
    std::vector<double> &occupationsOut,
    std::vector<dcomplex> &aoCoeffsOut) {
  constexpr double occBoundTolerance = 1.0e-7;
  constexpr double occPruneThreshold = 1.0e-12;
  constexpr double traceTolerance = 1.0e-6;
  constexpr double densityTolerance = 1.0e-8;
  occupationsOut.clear();
  aoCoeffsOut.clear();
  if (nAO == 0u || nAO > std::numeric_limits<size_t>::max() / nAO ||
      nAO > static_cast<size_t>(std::numeric_limits<int>::max()) ||
      overlapAO.size() != nAO * nAO || spinDensityAO.size() != nAO * nAO ||
      !std::isfinite(expectedSpinElectrons) || expectedSpinElectrons < 0.0)
    return false;

  auto finiteComplex = [](dcomplex value) {
    return std::isfinite(std::real(value)) && std::isfinite(std::imag(value));
  };
  std::vector<dcomplex> sMat(nAO * nAO, 0.0);
  std::vector<dcomplex> pMat(nAO * nAO, 0.0);
  for (size_t mu = 0; mu < nAO; ++mu) {
    for (size_t nu = 0; nu < nAO; ++nu) {
      const dcomplex sIJ = overlapAO[mu + nu * nAO];
      const dcomplex sJI = overlapAO[nu + mu * nAO];
      const dcomplex pIJ = spinDensityAO[mu + nu * nAO];
      const dcomplex pJI = spinDensityAO[nu + mu * nAO];
      if (!finiteComplex(sIJ) || !finiteComplex(sJI) ||
          !finiteComplex(pIJ) || !finiteComplex(pJI))
        return false;
      sMat[mu + nu * nAO] = 0.5 * (sIJ + std::conj(sJI));
      pMat[mu + nu * nAO] = 0.5 * (pIJ + std::conj(pJI));
    }
  }

  std::vector<double> sEig(nAO, 0.0);
  if (HermitianEigen('V', 'U', static_cast<int>(nAO), sMat.data(),
                     static_cast<int>(nAO), sEig.data()) != 0)
    return false;
  if (!std::isfinite(sEig.front()) || !std::isfinite(sEig.back()) ||
      sEig.back() <= 0.0)
    return false;
  const double sCutoff = std::numeric_limits<double>::epsilon() *
      static_cast<double>(nAO) * sEig.back();
  if (!(sEig.front() > sCutoff))
    return false;

  std::vector<dcomplex> sHalf(nAO * nAO, 0.0);
  std::vector<dcomplex> sInvHalf(nAO * nAO, 0.0);
  for (size_t k = 0; k < nAO; ++k) {
    const double sq = std::sqrt(sEig[k]);
    const double inv = 1.0 / sq;
    for (size_t i = 0; i < nAO; ++i) {
      const dcomplex vi = sMat[i + k * nAO];
      for (size_t j = 0; j < nAO; ++j) {
        const dcomplex vjConj = std::conj(sMat[j + k * nAO]);
        sHalf[i + j * nAO] += sq * vi * vjConj;
        sInvHalf[i + j * nAO] += inv * vi * vjConj;
      }
    }
  }

  std::vector<dcomplex> mTmp(nAO * nAO, 0.0);
  std::vector<dcomplex> mOrth(nAO * nAO, 0.0);
  blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans,
             nAO, nAO, nAO, dcomplex(1.0, 0.0), sHalf.data(), nAO,
             pMat.data(), nAO, dcomplex(0.0, 0.0), mTmp.data(), nAO);
  blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans,
             nAO, nAO, nAO, dcomplex(1.0, 0.0), mTmp.data(), nAO,
             sHalf.data(), nAO, dcomplex(0.0, 0.0), mOrth.data(), nAO);

  std::vector<double> mEig(nAO, 0.0);
  if (HermitianEigen('V', 'U', static_cast<int>(nAO), mOrth.data(),
                     static_cast<int>(nAO), mEig.data()) != 0)
    return false;

  std::vector<dcomplex> cFull(nAO * nAO, 0.0);
  blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans,
             nAO, nAO, nAO, dcomplex(1.0, 0.0), sInvHalf.data(), nAO,
             mOrth.data(), nAO, dcomplex(0.0, 0.0), cFull.data(), nAO);

  double sumClamped = 0.0;
  for (double &occ : mEig) {
    if (!std::isfinite(occ) || occ < -occBoundTolerance ||
        occ > 1.0 + occBoundTolerance)
      return false;
    occ = std::clamp(occ, 0.0, 1.0);
    sumClamped += occ;
  }
  if (std::abs(sumClamped - expectedSpinElectrons) >
      traceTolerance * std::max(1.0, expectedSpinElectrons))
    return false;

  std::vector<double> occKept;
  std::vector<dcomplex> cKept;
  for (size_t idx = 0; idx < nAO; ++idx) {
    const size_t k = nAO - 1u - idx;
    const double occ = mEig[k];
    if (occ <= occPruneThreshold) continue;
    occKept.push_back(occ);
    cKept.insert(cKept.end(), cFull.begin() + static_cast<std::ptrdiff_t>(k * nAO),
                 cFull.begin() + static_cast<std::ptrdiff_t>((k + 1u) * nAO));
  }

  double maxP = 0.0;
  double maxResidual = 0.0;
  const size_t nKeep = occKept.size();
  for (size_t mu = 0; mu < nAO; ++mu) {
    for (size_t nu = 0; nu < nAO; ++nu) {
      dcomplex reconstructed(0.0, 0.0);
      for (size_t m = 0; m < nKeep; ++m)
        reconstructed += cKept[mu + m * nAO] * occKept[m] *
            std::conj(cKept[nu + m * nAO]);
      const dcomplex target = pMat[mu + nu * nAO];
      if (!finiteComplex(reconstructed)) return false;
      maxP = std::max(maxP, std::abs(target));
      maxResidual = std::max(maxResidual, std::abs(reconstructed - target));
    }
  }
  if (maxResidual > densityTolerance * std::max(1.0, maxP))
    return false;

  occupationsOut = std::move(occKept);
  aoCoeffsOut = std::move(cKept);
  return true;
}

/* Conjugate of a real or a complex coefficient, so that one routine serves a real density (kept in
 * real arithmetic, with real orbitals) and a complex one. */
inline double naturalOrbitalConj(double x) { return x; }
inline dcomplex naturalOrbitalConj(dcomplex x) { return std::conj(x); }

/* Every eigenpair of one Hermitian density matrix D in the metric M of its basis: the natural orbitals
 * C (columns, M-orthonormal) and their occupations n, with D = C diag(n) C^H, in descending order of
 * occupation. Nothing is dropped: the caller picks the occupied part. */
template <typename ScalarT>
struct DensityNaturalOrbitals {
  std::vector<double> occupations;       // n entries, descending, clamped to [0, maxOccupation]
  std::vector<ScalarT> coefficients;     // n x n, column-major; column k belongs to occupations[k]
  double trace = 0.0;                    // sum of the occupations: the electrons the density holds
  double minEigenvalue = 0.0;            // the extreme eigenvalues before clamping
  double maxEigenvalue = 0.0;
  double maxDensityResidual = 0.0;       // max |C diag(eigenvalue) C^H - D|
  double maxOrthonormalityDefect = 0.0;  // max |C^H M C - 1|
};

/* Natural orbitals of the density D (n x n, column-major) in the metric M (n x n, positive definite):
 *   M = V s V^H,  X = M^{1/2},  X D X = U w U^H,  C = M^{-1/2} U.
 * The routine is for a density that is read, not one that was solved for, so it states its
 * findings instead of repairing them: a density or metric that is not Hermitian, an eigenvalue
 * outside [0, maxOccupation] by more than 1e-7, a decomposition that does not reproduce D, or
 * orbitals that are not M-orthonormal make it return false with the reason in `why`. Eigenvalues
 * inside that margin are clamped to the range (an occupation moves by at most 1e-7). The trace is
 * returned for the caller to compare with the electron count of the molecule; occupations are
 * never scaled to a target. */
template <typename ScalarT>
bool makeDensityNaturalOrbitals(
    size_t n, const std::vector<ScalarT> &metric, const std::vector<ScalarT> &density,
    double maxOccupation, DensityNaturalOrbitals<ScalarT> &out, std::string *why = nullptr) {
  constexpr double hermiticityTolerance = 1.0e-9;
  constexpr double occupationBoundTolerance = 1.0e-7;
  constexpr double reconstructionTolerance = 1.0e-8;
  constexpr double orthonormalityTolerance = 1.0e-8;
  out = DensityNaturalOrbitals<ScalarT>{};
  auto fail = [&why](const char *reason) {
    if (why) *why = reason;
    return false;
  };
  if (n == 0u || n > static_cast<size_t>(std::numeric_limits<int>::max()) ||
      n > std::numeric_limits<size_t>::max() / n || metric.size() != n * n ||
      density.size() != n * n || !(maxOccupation > 0.0) || !std::isfinite(maxOccupation))
    return fail("the metric and density do not have matching square dimensions");

  std::vector<ScalarT> metricHermitian(n * n), pMat(n * n);
  double sScale = 1.0, pScale = 1.0, sDefect = 0.0, pDefect = 0.0;
  for (size_t j = 0; j < n; ++j)
    for (size_t i = 0; i < n; ++i) {
      const ScalarT s = metric[i + j * n], sT = naturalOrbitalConj(metric[j + i * n]);
      const ScalarT p = density[i + j * n], pT = naturalOrbitalConj(density[j + i * n]);
      if (!std::isfinite(std::abs(s)) || !std::isfinite(std::abs(p)))
        return fail("the metric or the density holds a value that is not finite");
      sScale = std::max(sScale, static_cast<double>(std::abs(s)));
      pScale = std::max(pScale, static_cast<double>(std::abs(p)));
      sDefect = std::max(sDefect, static_cast<double>(std::abs(s - sT)));
      pDefect = std::max(pDefect, static_cast<double>(std::abs(p - pT)));
      metricHermitian[i + j * n] = ScalarT(0.5) * (s + sT);
      pMat[i + j * n] = ScalarT(0.5) * (p + pT);
    }
  if (sDefect > hermiticityTolerance * sScale) return fail("the metric is not Hermitian");
  if (pDefect > hermiticityTolerance * pScale) return fail("the density is not Hermitian");

  std::vector<ScalarT> sVec = metricHermitian;
  std::vector<double> sEig(n, 0.0);
  if (HermitianEigen('V', 'U', static_cast<int>(n), sVec.data(), static_cast<int>(n), sEig.data()) != 0)
    return fail("the metric could not be diagonalized");
  if (!std::isfinite(sEig.front()) || !std::isfinite(sEig.back()) || !(sEig.back() > 0.0) ||
      !(sEig.front() > std::numeric_limits<double>::epsilon() * static_cast<double>(n) * sEig.back()))
    return fail("the metric is not positive definite");

  std::vector<ScalarT> sHalf(n * n, ScalarT(0.0)), sInvHalf(n * n, ScalarT(0.0));
  for (size_t k = 0; k < n; ++k) {
    const double sq = std::sqrt(sEig[k]);
    const double inv = 1.0 / sq;
    for (size_t j = 0; j < n; ++j) {
      const ScalarT vjConj = naturalOrbitalConj(sVec[j + k * n]);
      for (size_t i = 0; i < n; ++i) {
        const ScalarT term = sVec[i + k * n] * vjConj;
        sHalf[i + j * n] += sq * term;
        sInvHalf[i + j * n] += inv * term;
      }
    }
  }

  std::vector<ScalarT> tmp(n * n, ScalarT(0.0)), orthDensity(n * n, ScalarT(0.0));
  blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans, n, n, n, ScalarT(1.0),
             sHalf.data(), n, pMat.data(), n, ScalarT(0.0), tmp.data(), n);
  blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans, n, n, n, ScalarT(1.0),
             tmp.data(), n, sHalf.data(), n, ScalarT(0.0), orthDensity.data(), n);
  std::vector<ScalarT> u = orthDensity;
  std::vector<double> w(n, 0.0);
  if (HermitianEigen('V', 'U', static_cast<int>(n), u.data(), static_cast<int>(n), w.data()) != 0)
    return fail("the density could not be diagonalized");
  if (!std::isfinite(w.front()) || !std::isfinite(w.back()))
    return fail("an occupation is not finite");

  /* The decomposition must reproduce the density it came from (in the orthonormal basis). */
  double orthScale = 1.0, residual = 0.0;
  for (const ScalarT &x : orthDensity) orthScale = std::max(orthScale, static_cast<double>(std::abs(x)));
  for (size_t j = 0; j < n; ++j)
    for (size_t i = 0; i < n; ++i) {
      ScalarT rebuilt = ScalarT(0.0);
      for (size_t k = 0; k < n; ++k) rebuilt += u[i + k * n] * w[k] * naturalOrbitalConj(u[j + k * n]);
      residual = std::max(residual, static_cast<double>(std::abs(rebuilt - orthDensity[i + j * n])));
    }
  if (!(residual <= reconstructionTolerance * orthScale))
    return fail("the eigenvectors do not reproduce the density");

  out.minEigenvalue = w.front();
  out.maxEigenvalue = w.back();
  if (out.minEigenvalue < -occupationBoundTolerance ||
      out.maxEigenvalue > maxOccupation + occupationBoundTolerance)
    return fail("an occupation lies outside the range [0, maximum occupation]");

  std::vector<ScalarT> cAscending(n * n, ScalarT(0.0));
  blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans, n, n, n, ScalarT(1.0),
             sInvHalf.data(), n, u.data(), n, ScalarT(0.0), cAscending.data(), n);

  out.occupations.assign(n, 0.0);
  out.coefficients.assign(n * n, ScalarT(0.0));
  std::vector<double> eigenvalueDescending(n, 0.0);
  for (size_t descending = 0; descending < n; ++descending) {
    const size_t k = n - 1u - descending;
    eigenvalueDescending[descending] = w[k];
    out.occupations[descending] = std::clamp(w[k], 0.0, maxOccupation);
    out.trace += out.occupations[descending];
    std::copy(cAscending.begin() + static_cast<std::ptrdiff_t>(k * n),
              cAscending.begin() + static_cast<std::ptrdiff_t>((k + 1u) * n),
              out.coefficients.begin() + static_cast<std::ptrdiff_t>(descending * n));
  }

  /* C^H M C = 1, and C diag(eigenvalue) C^H = D in the original basis: the proofs that these
   * are the natural orbitals of the density and not merely some unitary frame. */
  std::vector<ScalarT> mc(n * n, ScalarT(0.0)), gram(n * n, ScalarT(0.0));
  blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans, n, n, n, ScalarT(1.0),
             metricHermitian.data(), n, out.coefficients.data(), n, ScalarT(0.0), mc.data(), n);
  blas::gemm(blas::Layout::ColMajor, blas::Op::ConjTrans, blas::Op::NoTrans, n, n, n, ScalarT(1.0),
             out.coefficients.data(), n, mc.data(), n, ScalarT(0.0), gram.data(), n);
  for (size_t j = 0; j < n; ++j)
    for (size_t i = 0; i < n; ++i)
      out.maxOrthonormalityDefect = std::max(out.maxOrthonormalityDefect,
          static_cast<double>(std::abs(gram[i + j * n] - ScalarT(i == j ? 1.0 : 0.0))));
  if (!(out.maxOrthonormalityDefect <= orthonormalityTolerance))
    return fail("the orbitals are not orthonormal in the metric");

  std::vector<ScalarT> weighted(n * n, ScalarT(0.0)), rebuiltAO(n * n, ScalarT(0.0));
  for (size_t k = 0; k < n; ++k)
    for (size_t i = 0; i < n; ++i)
      weighted[i + k * n] = out.coefficients[i + k * n] * eigenvalueDescending[k];
  blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::ConjTrans, n, n, n, ScalarT(1.0),
             weighted.data(), n, out.coefficients.data(), n, ScalarT(0.0), rebuiltAO.data(), n);
  for (size_t j = 0; j < n; ++j)
    for (size_t i = 0; i < n; ++i)
      out.maxDensityResidual = std::max(out.maxDensityResidual,
          static_cast<double>(std::abs(rebuiltAO[i + j * n] - pMat[i + j * n])));
  if (!(out.maxDensityResidual <= reconstructionTolerance * pScale))
    return fail("the natural orbitals do not reproduce the density");
  return true;
}

} // namespace ChronusQ::aim
