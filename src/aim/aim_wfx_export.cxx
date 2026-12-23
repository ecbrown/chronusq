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
#include <aim/aim_cc_pair.hpp>
#include <chronusq_config.hpp>
#include "aim_native_operator.hpp"
#include "aim_pair_reconstruction.hpp"
#include "aim_wfx_natural_orbitals.hpp"

#include <singleslater.hpp>
#include <singleslater/hartreefock.hpp>
#include <singleslater/kohnsham.hpp>
#include <singleslater/multiparticless.hpp>
#include <fockbuilder.hpp>
#include <mcwavefunction.hpp>
#include <posthartreefock.hpp>
#include <configinteraction.hpp>
#include <basisset/basisset_def.hpp>
#include <fields.hpp>
#include <physcon.hpp>
#include <cqlinalg/blas3.hpp>
#include <cqlinalg/eig.hpp>

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <tuple>
#include <vector>

namespace ChronusQ {
namespace aim {

namespace {

std::string elementSymbolFromZ(int32_t Z) {
  static const char *syms[] = {
    "X",  "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne",
    "Na", "Mg", "Al", "Si", "P",  "S",  "Cl", "Ar", "K",  "Ca", "Sc",
    "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc",
    "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I",  "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
    "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",  "Re", "Os",
    "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr",
    "Ra", "Ac", "Th", "Pa", "U",  "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt",
    "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"
  };
  if (Z >= 0 && Z < static_cast<int32_t>(sizeof(syms) / sizeof(syms[0])))
    return syms[Z];
  return "X";
}

void clearIfZero(std::vector<double> &v) {
  for (double x : v) {
    if (x != 0.0) return;
  }
  v.clear();
}

enum class ScalarNaturalOrbitalExportStatus { valid, invalid };

template <typename MatsT, typename IntsT>
ScalarNaturalOrbitalExportStatus populateScalarNaturalOrbitalPayload(
    WavefunctionSnapshot &snap,
    const SingleSlater<MatsT, IntsT> &ss,
    int32_t nInactive, int32_t nActive, int32_t nReferenceMO,
    const cqmatrix::Matrix<MatsT> &activeOneRDM,
    std::vector<dcomplex> *activeRotationOut = nullptr) {
  if (activeRotationOut) activeRotationOut->clear();
  const bool isROHF = std::dynamic_pointer_cast<ROFock<MatsT, IntsT>>(ss.fockBuilder) != nullptr;
  if (ss.nC != 1 || (!ss.iCS && !isROHF) || nInactive < 0 || nActive <= 0 || nReferenceMO <= 0 ||
      nInactive > nReferenceMO || nActive > nReferenceMO - nInactive ||
      activeOneRDM.dimension() != static_cast<size_t>(nActive))
    return ScalarNaturalOrbitalExportStatus::invalid;
  const size_t nAO = ss.mo[0].dimension();
  const size_t nPrim = static_cast<size_t>(snap.largePrims.nPrimitives);
  const size_t nMO = static_cast<size_t>(nReferenceMO);
  if (nAO == 0u || nPrim == 0u || nMO > nAO || !ss.aoints_ || !ss.aoints_->overlap ||
      ss.mo[0].dimension() != nAO ||
      nAO > std::numeric_limits<size_t>::max() / nMO ||
      nAO > std::numeric_limits<size_t>::max() / nAO ||
      nPrim > std::numeric_limits<size_t>::max() / nMO || snap.nExtMO != nReferenceMO ||
      snap.extMoPrimRe.size() != nPrim * nMO ||
      (!snap.extMoPrimIm.empty() && snap.extMoPrimIm.size() != nPrim * nMO))
    return ScalarNaturalOrbitalExportStatus::invalid;
  const auto &sourceOverlap = ss.aoints_->overlap->matrix();
  if (sourceOverlap.dimension() != nAO)
    return ScalarNaturalOrbitalExportStatus::invalid;

  std::vector<dcomplex> referenceAO(nAO * nMO), referenceOverlap(nAO * nAO);
  std::vector<dcomplex> referencePrimitive(nPrim * nMO);
  std::vector<dcomplex> activeRDM(static_cast<size_t>(nActive) * static_cast<size_t>(nActive));
  for (size_t m = 0; m < nMO; ++m)
    for (size_t mu = 0; mu < nAO; ++mu)
      referenceAO[mu + m * nAO] = ss.mo[0](mu, m);
  for (size_t nu = 0; nu < nAO; ++nu)
    for (size_t mu = 0; mu < nAO; ++mu)
      referenceOverlap[mu + nu * nAO] = sourceOverlap(mu, nu);
  if (isROHF) {
    if (ss.mo[1].dimension() != nAO)
      return ScalarNaturalOrbitalExportStatus::invalid;
    std::vector<dcomplex> betaReferenceAO(nAO * nMO);
    for (size_t m = 0; m < nMO; ++m)
      for (size_t mu = 0; mu < nAO; ++mu)
        betaReferenceAO[mu + m * nAO] = ss.mo[1](mu, m);
    if (!haveSharedSpatialReferenceOrbitals(nAO, nMO, referenceAO, betaReferenceAO))
      return ScalarNaturalOrbitalExportStatus::invalid;
  }
  for (size_t i = 0; i < nPrim * nMO; ++i) {
    const double imaginary = snap.extMoPrimIm.empty() ? 0.0 : snap.extMoPrimIm[i];
    referencePrimitive[i] = dcomplex(snap.extMoPrimRe[i], imaginary);
  }
  const size_t nActiveSize = static_cast<size_t>(nActive);
  for (size_t p = 0; p < nActiveSize; ++p)
    for (size_t q = 0; q < nActiveSize; ++q)
      activeRDM[p + q * nActiveSize] = activeOneRDM(p, q);

  const double expectedActiveElectrons = snap.nElectrons - 2.0 * static_cast<double>(nInactive);
  ScalarNaturalOrbitals naturalOrbitals;
  if (!makeScalarNaturalOrbitals(nAO, nPrim, nMO, static_cast<size_t>(nInactive),
                                 nActiveSize, expectedActiveElectrons, referenceAO,
                                 referenceOverlap, referencePrimitive, activeRDM,
                                 naturalOrbitals))
    return ScalarNaturalOrbitalExportStatus::invalid;

  snap.nMO = nInactive + nActive;
  snap.moOcc = std::move(naturalOrbitals.occupations);
  snap.moEnergies.clear();
  // These are spatial natural orbitals from the exact spin-summed 1-RDM.  The
  // standard WFX label identifies a shared spatial basis; separate alpha/beta
  // RDMs and pair data are left to their native export paths and are not inferred.
  snap.moSpin.assign(static_cast<size_t>(snap.nMO), "Alpha and Beta");
  snap.moPrimRe.assign(static_cast<size_t>(snap.nMO) * nPrim, 0.0);
  if (snap.isComplex)
    snap.moPrimIm.assign(static_cast<size_t>(snap.nMO) * nPrim, 0.0);
  else
    snap.moPrimIm.clear();
  for (int32_t m = 0; m < snap.nMO; ++m)
    for (size_t primitive = 0; primitive < nPrim; ++primitive) {
      const dcomplex coefficient = naturalOrbitals.primitiveCoefficients[
          primitive + static_cast<size_t>(m) * nPrim];
      snap.moPrimRe[static_cast<size_t>(m) * nPrim + primitive] = std::real(coefficient);
      if (snap.isComplex)
        snap.moPrimIm[static_cast<size_t>(m) * nPrim + primitive] = std::imag(coefficient);
    }
  clearIfZero(snap.moPrimIm);
  if (activeRotationOut) *activeRotationOut = std::move(naturalOrbitals.activeRotation);
  return ScalarNaturalOrbitalExportStatus::valid;
}

bool diagonalizeOneRdmLikeAim(
    int32_t n, const double *aSym, std::vector<double> &occDesc, std::vector<double> &uRev) {
  occDesc.clear();
  uRev.clear();
  if (n <= 0 || n > 128 || !aSym) return false;
  const size_t ns = static_cast<size_t>(n);
  const size_t nn = ns * ns;
  auto midpoint = [](double a, double b) {
    if (std::fabs(a) <= DBL_MAX / 2.0 && std::fabs(b) <= DBL_MAX / 2.0) return (a + b) * 0.5;
    return a * 0.5 + b * 0.5;
  };
  std::vector<double> d(ns, 0.0);
  std::vector<double> Z(nn, 0.0);

  if (n <= 4) {
    double a[16] = {0.0}, v[16] = {0.0};
    double peak = 0.0;
    int scaleExp = 0;
    for (int32_t i = 0; i < n; ++i) {
      for (int32_t j = 0; j < n; ++j) {
        const size_t ij = static_cast<size_t>(i) * ns + static_cast<size_t>(j);
        a[ij] = midpoint(aSym[ij], aSym[static_cast<size_t>(j) * ns + static_cast<size_t>(i)]);
        if (!std::isfinite(a[ij])) return false;
        peak = std::fmax(peak, std::fabs(a[ij]));
        v[ij] = (i == j) ? 1.0 : 0.0;
      }
    }
    if (peak > std::sqrt(DBL_MAX) || (peak > 0.0 && peak < std::sqrt(DBL_MIN))) {
      std::frexp(peak, &scaleExp);
      for (int32_t i = 0; i < n * n; ++i) a[i] = std::ldexp(a[i], -scaleExp);
      peak = std::ldexp(peak, -scaleExp);
    }
    if (n > 1) {
      const double tol = 2.0 * DBL_EPSILON * peak;
      bool converged = false;
      for (int iter = 0; iter < 80; ++iter) {
        int32_t p = 0, q = 1;
        double off = 0.0;
        for (int32_t i = 0; i < n; ++i) {
          for (int32_t j = i + 1; j < n; ++j) {
            const double x = std::fabs(a[static_cast<size_t>(i) * ns + static_cast<size_t>(j)]);
            if (x > off) { off = x; p = i; q = j; }
          }
        }
        if (off <= tol || off == 0.0) { converged = true; break; }
        const size_t pp = static_cast<size_t>(p) * ns + static_cast<size_t>(p);
        const size_t qq = static_cast<size_t>(q) * ns + static_cast<size_t>(q);
        const size_t pq = static_cast<size_t>(p) * ns + static_cast<size_t>(q);
        const double app = a[pp], aqq = a[qq], apq = a[pq];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0) ? 1.0 / (tau + std::hypot(1.0, tau))
                                      : -1.0 / (-tau + std::hypot(1.0, tau));
        const double c = 1.0 / std::hypot(1.0, t), s = t * c;
        a[pp] = app - t * apq;
        a[qq] = aqq + t * apq;
        a[pq] = a[static_cast<size_t>(q) * ns + static_cast<size_t>(p)] = 0.0;
        for (int32_t r = 0; r < n; ++r) {
          if (r != p && r != q) {
            const size_t rp = static_cast<size_t>(r) * ns + static_cast<size_t>(p);
            const size_t rq = static_cast<size_t>(r) * ns + static_cast<size_t>(q);
            const double arp = a[rp], arq = a[rq];
            a[rp] = a[static_cast<size_t>(p) * ns + static_cast<size_t>(r)] = c * arp - s * arq;
            a[rq] = a[static_cast<size_t>(q) * ns + static_cast<size_t>(r)] = s * arp + c * arq;
          }
          const size_t rp = static_cast<size_t>(r) * ns + static_cast<size_t>(p);
          const size_t rq = static_cast<size_t>(r) * ns + static_cast<size_t>(q);
          const double vrp = v[rp], vrq = v[rq];
          v[rp] = c * vrp - s * vrq;
          v[rq] = s * vrp + c * vrq;
        }
      }
      if (!converged) return false;
    }
    for (int32_t i = 0; i < n; ++i) {
      d[static_cast<size_t>(i)] = std::ldexp(a[static_cast<size_t>(i) * ns + static_cast<size_t>(i)], scaleExp);
      if (!std::isfinite(d[static_cast<size_t>(i)])) return false;
    }
    for (int32_t i = 0; i < n - 1; ++i) {
      int32_t k = i;
      for (int32_t j = i + 1; j < n; ++j)
        if (d[static_cast<size_t>(j)] < d[static_cast<size_t>(k)]) k = j;
      if (k != i) {
        std::swap(d[static_cast<size_t>(i)], d[static_cast<size_t>(k)]);
        for (int32_t r = 0; r < n; ++r)
          std::swap(v[static_cast<size_t>(r) * ns + static_cast<size_t>(i)],
                    v[static_cast<size_t>(r) * ns + static_cast<size_t>(k)]);
      }
    }
    std::copy_n(v, nn, Z.begin());
  } else {
    std::vector<double> e(ns + 1u, 0.0);
    double peak = 0.0;
    for (int32_t i = 0; i < n; ++i) {
      for (int32_t j = 0; j < n; ++j) {
        const size_t ij = static_cast<size_t>(i) * ns + static_cast<size_t>(j);
        Z[ij] = midpoint(aSym[ij], aSym[static_cast<size_t>(j) * ns + static_cast<size_t>(i)]);
        if (!std::isfinite(Z[ij])) return false;
        peak = std::fmax(peak, std::fabs(Z[ij]));
      }
    }
    int scaleExp = 0;
    if (peak > std::sqrt(DBL_MAX) || (peak > 0.0 && peak < std::sqrt(DBL_MIN))) {
      std::frexp(peak, &scaleExp);
      for (size_t k = 0; k < nn; ++k) Z[k] = std::ldexp(Z[k], -scaleExp);
    }
    for (int32_t i = n - 1; i >= 1; --i) {
      const int32_t l = i - 1;
      double h = 0.0, scale = 0.0;
      if (l > 0) {
        for (int32_t k = 0; k <= l; ++k) scale += std::fabs(Z[static_cast<size_t>(i) * ns + static_cast<size_t>(k)]);
        if (scale == 0.0) {
          e[static_cast<size_t>(i)] = Z[static_cast<size_t>(i) * ns + static_cast<size_t>(l)];
        } else {
          for (int32_t k = 0; k <= l; ++k) {
            Z[static_cast<size_t>(i) * ns + static_cast<size_t>(k)] /= scale;
            const double val = Z[static_cast<size_t>(i) * ns + static_cast<size_t>(k)];
            h += val * val;
          }
          const double f0 = Z[static_cast<size_t>(i) * ns + static_cast<size_t>(l)];
          const double g0 = (f0 >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
          e[static_cast<size_t>(i)] = scale * g0;
          h -= f0 * g0;
          Z[static_cast<size_t>(i) * ns + static_cast<size_t>(l)] = f0 - g0;
          double f = 0.0;
          for (int32_t j = 0; j <= l; ++j) {
            Z[static_cast<size_t>(j) * ns + static_cast<size_t>(i)] =
                Z[static_cast<size_t>(i) * ns + static_cast<size_t>(j)] / h;
            double g = 0.0;
            for (int32_t k = 0; k <= j; ++k)
              g += Z[static_cast<size_t>(j) * ns + static_cast<size_t>(k)] *
                   Z[static_cast<size_t>(i) * ns + static_cast<size_t>(k)];
            for (int32_t k = j + 1; k <= l; ++k)
              g += Z[static_cast<size_t>(k) * ns + static_cast<size_t>(j)] *
                   Z[static_cast<size_t>(i) * ns + static_cast<size_t>(k)];
            e[static_cast<size_t>(j)] = g / h;
            f += e[static_cast<size_t>(j)] * Z[static_cast<size_t>(i) * ns + static_cast<size_t>(j)];
          }
          const double hh = f / (h + h);
          for (int32_t j = 0; j <= l; ++j) {
            const double fj = Z[static_cast<size_t>(i) * ns + static_cast<size_t>(j)];
            const double gj = e[static_cast<size_t>(j)] - hh * fj;
            e[static_cast<size_t>(j)] = gj;
            for (int32_t k = 0; k <= j; ++k)
              Z[static_cast<size_t>(j) * ns + static_cast<size_t>(k)] -=
                  (fj * e[static_cast<size_t>(k)] + gj * Z[static_cast<size_t>(i) * ns + static_cast<size_t>(k)]);
          }
        }
      } else {
        e[static_cast<size_t>(i)] = Z[static_cast<size_t>(i) * ns + static_cast<size_t>(l)];
      }
      d[static_cast<size_t>(i)] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for (int32_t i = 0; i < n; ++i) {
      const int32_t l = i - 1;
      if (d[static_cast<size_t>(i)] != 0.0) {
        for (int32_t j = 0; j <= l; ++j) {
          double g = 0.0;
          for (int32_t k = 0; k <= l; ++k)
            g += Z[static_cast<size_t>(i) * ns + static_cast<size_t>(k)] *
                 Z[static_cast<size_t>(k) * ns + static_cast<size_t>(j)];
          for (int32_t k = 0; k <= l; ++k)
            Z[static_cast<size_t>(k) * ns + static_cast<size_t>(j)] -=
                g * Z[static_cast<size_t>(k) * ns + static_cast<size_t>(i)];
        }
      }
      d[static_cast<size_t>(i)] = Z[static_cast<size_t>(i) * ns + static_cast<size_t>(i)];
      Z[static_cast<size_t>(i) * ns + static_cast<size_t>(i)] = 1.0;
      for (int32_t j = 0; j <= l; ++j) {
        Z[static_cast<size_t>(j) * ns + static_cast<size_t>(i)] = 0.0;
        Z[static_cast<size_t>(i) * ns + static_cast<size_t>(j)] = 0.0;
      }
    }
    for (int32_t i = 1; i < n; ++i) e[static_cast<size_t>(i - 1)] = e[static_cast<size_t>(i)];
    e[ns - 1u] = 0.0;
    for (int32_t l = 0; l < n; ++l) {
      int32_t iter = 0;
      int32_t m = l;
      do {
        for (m = l; m < n - 1; ++m) {
          const double dd = std::fabs(d[static_cast<size_t>(m)]) + std::fabs(d[static_cast<size_t>(m + 1)]);
          if (std::fabs(e[static_cast<size_t>(m)]) <= 1.0e-15 * dd) break;
        }
        if (m != l) {
          if (++iter > 120) return false;
          double g = (d[static_cast<size_t>(l + 1)] - d[static_cast<size_t>(l)]) /
                     (2.0 * e[static_cast<size_t>(l)]);
          double r = std::hypot(g, 1.0);
          g = d[static_cast<size_t>(m)] - d[static_cast<size_t>(l)] +
              e[static_cast<size_t>(l)] / (g + ((g >= 0.0) ? std::fabs(r) : -std::fabs(r)));
          double s = 1.0, c = 1.0, p = 0.0;
          int32_t i = m - 1;
          for (; i >= l; --i) {
            const double f = s * e[static_cast<size_t>(i)];
            const double b = c * e[static_cast<size_t>(i)];
            r = std::hypot(f, g);
            e[static_cast<size_t>(i + 1)] = r;
            if (r == 0.0) {
              d[static_cast<size_t>(i + 1)] -= p;
              e[static_cast<size_t>(m)] = 0.0;
              break;
            }
            s = f / r;
            c = g / r;
            g = d[static_cast<size_t>(i + 1)] - p;
            r = (d[static_cast<size_t>(i)] - g) * s + 2.0 * c * b;
            p = s * r;
            d[static_cast<size_t>(i + 1)] = g + p;
            g = c * r - b;
            for (int32_t k = 0; k < n; ++k) {
              const double fz = Z[static_cast<size_t>(k) * ns + static_cast<size_t>(i + 1)];
              Z[static_cast<size_t>(k) * ns + static_cast<size_t>(i + 1)] =
                  s * Z[static_cast<size_t>(k) * ns + static_cast<size_t>(i)] + c * fz;
              Z[static_cast<size_t>(k) * ns + static_cast<size_t>(i)] =
                  c * Z[static_cast<size_t>(k) * ns + static_cast<size_t>(i)] - s * fz;
            }
          }
          if (r == 0.0 && i >= l) continue;
          d[static_cast<size_t>(l)] -= p;
          e[static_cast<size_t>(l)] = g;
          e[static_cast<size_t>(m)] = 0.0;
        }
      } while (m != l);
    }
    for (int32_t i = 0; i < n - 1; ++i) {
      int32_t k = i;
      double p = d[static_cast<size_t>(i)];
      for (int32_t j = i + 1; j < n; ++j) {
        if (d[static_cast<size_t>(j)] < p) { k = j; p = d[static_cast<size_t>(j)]; }
      }
      if (k != i) {
        d[static_cast<size_t>(k)] = d[static_cast<size_t>(i)];
        d[static_cast<size_t>(i)] = p;
        for (int32_t r = 0; r < n; ++r)
          std::swap(Z[static_cast<size_t>(r) * ns + static_cast<size_t>(i)],
                    Z[static_cast<size_t>(r) * ns + static_cast<size_t>(k)]);
      }
    }
    for (int32_t i = 0; i < n; ++i) {
      if (scaleExp != 0) d[static_cast<size_t>(i)] = std::ldexp(d[static_cast<size_t>(i)], scaleExp);
      if (!std::isfinite(d[static_cast<size_t>(i)])) return false;
    }
  }

  double maxAbsEv = 0.0;
  for (int32_t j = 0; j < n; ++j) maxAbsEv = std::max(maxAbsEv, std::abs(d[static_cast<size_t>(j)]));
  const double zeroThr = 1.0e-14 * std::max(1.0, maxAbsEv);
  occDesc.assign(ns, 0.0);
  uRev.assign(nn, 0.0);
  for (int32_t j = 0; j < n; ++j) {
    const int32_t src = n - 1 - j;
    const double ev = d[static_cast<size_t>(src)];
    occDesc[static_cast<size_t>(j)] = (std::abs(ev) <= zeroThr) ? 0.0 : ev;
    for (int32_t p = 0; p < n; ++p)
      uRev[static_cast<size_t>(j) * ns + static_cast<size_t>(p)] =
          Z[static_cast<size_t>(p) * ns + static_cast<size_t>(src)];
  }
  return true;
}

std::string stateSpinSector(const WavefunctionSnapshot &snap) {
  if (snap.isFourComp) return "four_component_spinor";
  if (snap.isSpinor) return "two_component_spinor";
  return "N_alpha=" + std::to_string(snap.nAlpha) + ";N_beta=" + std::to_string(snap.nBeta);
}

/* Longest state-identity text AIM accepts (kStateTextCap includes the terminator). */
constexpr size_t kStateTextMax = kStateTextCap - 1u;

void boundStateText(std::string &text) {
  if (text.size() > kStateTextMax) text.resize(kStateTextMax);
}

/* Append a note to a state's free-text status, never past kStateTextMax bytes: a longer text makes
 * AIM reject the file. When a note does not fit, the status ends with an explicit omission marker. */
void appendDataStatus(StateIdentityRecord &record, const std::string &status) {
  if (status.empty()) return;
  const std::string omitted = "additional state details omitted";
  if (record.dataStatus.find(omitted) != std::string::npos) return;
  if (record.dataStatus.size() > kStateTextMax) {
    record.dataStatus = omitted;
    return;
  }
  const size_t separatorLength = record.dataStatus.empty() ? 0u : 2u;
  if (record.dataStatus.size() + separatorLength <= kStateTextMax &&
      status.size() <= kStateTextMax - record.dataStatus.size() - separatorLength) {
    if (separatorLength != 0u) record.dataStatus += "; ";
    record.dataStatus += status;
    return;
  }
  if (record.dataStatus.empty() ||
      record.dataStatus.size() + 2u + omitted.size() > kStateTextMax) {
    record.dataStatus = omitted;
  } else {
    record.dataStatus += "; " + omitted;
  }
}

void prioritizeDataStatus(StateIdentityRecord &record, const std::string &status) {
  if (status.empty() || record.dataStatus.find(status) != std::string::npos) return;
  const std::string previous = record.dataStatus;
  record.dataStatus.clear();
  appendDataStatus(record, status);
  if (previous.empty()) return;
  if (record.dataStatus.size() + 2u + previous.size() <= kStateTextMax) {
    record.dataStatus += "; " + previous;
    return;
  }

  const std::string omitted = "additional state details omitted";
  const std::string omissionWithSeparator = "; " + omitted;
  const bool previousHadOmission = previous == omitted ||
      (previous.size() >= omissionWithSeparator.size() &&
       previous.compare(previous.size() - omissionWithSeparator.size(), omissionWithSeparator.size(),
                        omissionWithSeparator) == 0);
  std::string previousDetails = previous;
  if (previous == omitted)
    previousDetails.clear();
  else if (previousHadOmission)
    previousDetails.resize(previous.size() - omissionWithSeparator.size());

  /* Keep complete earlier notes that fit, then record the omission explicitly. */
  const size_t previousBudget = kStateTextMax - record.dataStatus.size() - 4u - omitted.size();
  size_t previousLength = previousDetails.size();
  if (previousLength > previousBudget) {
    const size_t separator = previousDetails.rfind("; ", previousBudget);
    previousLength = separator == std::string::npos ? 0u : separator;
  }
  if (previousLength != 0u) record.dataStatus += "; " + previousDetails.substr(0, previousLength);
  record.dataStatus += omissionWithSeparator;
}

std::string correlatedDensityKind(const ExportMetadata &meta) {
  if (meta.densityKind.empty() || meta.densityKind == "MCSCF") return "CI_UNRELAXED";
  return meta.densityKind;
}

bool validateStateOneRDM(
    const RDM1Block &block, double expectedTotalElectrons,
    double expectedActiveElectrons, const std::vector<int32_t> &activeIndices0,
    double &activeElectrons) {
  activeElectrons = 0.0;
  if (block.dimension <= 0 || !std::isfinite(expectedTotalElectrons) ||
      !std::isfinite(expectedActiveElectrons) ||
      activeIndices0.empty()) return false;
  const size_t dim = static_cast<size_t>(block.dimension);
  if (dim > std::numeric_limits<size_t>::max() / dim) return false;
  const size_t n2 = dim * dim;
  if (block.re.size() != n2 || (!block.im.empty() && block.im.size() != n2)) return false;
  double total = 0.0, totalImag = 0.0;
  for (size_t i = 0; i < n2; ++i) {
    if (!std::isfinite(block.re[i]) || (!block.im.empty() && !std::isfinite(block.im[i]))) return false;
  }
  for (size_t i = 0; i < dim; ++i) {
    total += block.re[i * dim + i];
    if (!block.im.empty()) totalImag += block.im[i * dim + i];
  }
  for (int32_t orbital : activeIndices0) {
    if (orbital < 0 || static_cast<size_t>(orbital) >= dim) return false;
    activeElectrons += block.re[static_cast<size_t>(orbital) * dim + static_cast<size_t>(orbital)];
  }
  const double tolTotal = 1.0e-6 * (1.0 + std::abs(expectedTotalElectrons));
  const double tolActive = 1.0e-6 * (1.0 + std::abs(expectedActiveElectrons));
  return std::isfinite(total) && std::isfinite(totalImag) && std::isfinite(activeElectrons) &&
      std::abs(total - expectedTotalElectrons) <= tolTotal && std::abs(totalImag) <= 1.0e-8 &&
      std::abs(activeElectrons - expectedActiveElectrons) <= tolActive;
}

bool validateStateTwoRDM(RDM2Block &block, double activeElectrons) {
  if (block.nActive <= 0 || !std::isfinite(activeElectrons)) return false;
  const size_t n = static_cast<size_t>(block.nActive);
  if (n > std::numeric_limits<size_t>::max() / n) return false;
  const size_t n2 = n * n;
  if (n2 > std::numeric_limits<size_t>::max() / n2) return false;
  const size_t n4 = n2 * n2;
  if (block.re.size() != n4 || (!block.im.empty() && block.im.size() != n4)) return false;
  for (size_t i = 0; i < n4; ++i) {
    if (!std::isfinite(block.re[i]) || (!block.im.empty() && !std::isfinite(block.im[i]))) return false;
  }
  double trace = 0.0, traceImag = 0.0;
  for (size_t p = 0; p < n; ++p)
    for (size_t r = 0; r < n; ++r) {
      const size_t index = (((p * n + p) * n + r) * n) + r;
      trace += block.re[index];
      if (!block.im.empty()) traceImag += block.im[index];
    }
  const double expected = activeElectrons * (activeElectrons - 1.0);
  const double tolerance = 1.0e-6 * (1.0 + std::abs(expected));
  if (!std::isfinite(trace) || !std::isfinite(traceImag) || !std::isfinite(expected) ||
      std::abs(traceImag) > 1.0e-8) return false;
  if (std::abs(trace - expected) <= tolerance) return true;
  if (std::abs(2.0 * trace - expected) <= tolerance) {
    for (double &value : block.re) value *= 2.0;
    for (double &value : block.im) value *= 2.0;
    return true;
  }
  return false;
}

void appendStateIdentity(WavefunctionSnapshot &snap, StateIdentityRecord record) {
  if (record.stateId < 0) return;
  // AIM identifies a resolved native root by its symmetry sector and refuses a resolved root without
  // one; a root whose sector is not labelled is reported as unresolved.
  if (record.hasNativeRoot && record.nativeRootResolved && record.symmetry.empty()) {
    record.nativeRootResolved = false;
    appendDataStatus(record, "native root unresolved: no symmetry label");
  }
  boundStateText(record.producer);
  boundStateText(record.method);
  boundStateText(record.symmetry);
  boundStateText(record.spinSector);
  boundStateText(record.label);
  boundStateText(record.ensembleLabel);
  boundStateText(record.dataStatus);
  const auto existing = std::find_if(
      snap.stateIdentities.begin(), snap.stateIdentities.end(),
      [&record](const StateIdentityRecord &candidate) {
        return candidate.stateId == record.stateId;
      });
  if (existing != snap.stateIdentities.end()) {
    *existing = std::move(record);
    return;
  }
  snap.stateIdentities.push_back(std::move(record));
}

StateIdentityRecord makeCorrelatedStateIdentity(
    const WavefunctionSnapshot &snap, int64_t stateId, int32_t nativeRoot,
    const std::string &method, const std::string &densityKind,
    bool hasEnergy, double energyHartree,
    bool hasWeight, double weight, bool stateAverage, int64_t selectedRoot,
    bool hasRDM, bool calculationCompleted, bool calculationConverged,
    const std::vector<double> *sSquared,
    const std::vector<cart_t> *spinExpect) {
  StateIdentityRecord record;
  record.stateId = stateId;
  record.method = method.empty() ? snap.methodName : method;
  record.densityKind = densityKind;
  record.hasNativeRoot = nativeRoot >= 0;
  record.nativeRoot = nativeRoot;
  record.nativeRootIndexBase = 0;
  /* ChronusQ diagonalizes the CI Hamiltonian over the whole determinant space without point-group
   * adaptation, so a root ordinal counts the roots of one sector: the totally symmetric irrep A of C1.
   * AIM requires that sector label to treat a native root as resolved. */
  record.nativeRootResolved = record.hasNativeRoot;
  if (record.hasNativeRoot) record.symmetry = "A";
  record.spinSector = stateSpinSector(snap);
  record.label = "ChronusQ root " + std::to_string(nativeRoot);
  record.hasEnergy = calculationCompleted && hasEnergy && std::isfinite(energyHartree);
  record.energyHartree = record.hasEnergy ? energyHartree : 0.0;
  record.solved = calculationCompleted && (record.hasEnergy || hasRDM);
  record.converged = record.solved && calculationConverged;
  record.selected = nativeRoot == selectedRoot;
  record.hasEnsembleId = stateAverage;
  record.ensembleId = stateAverage ? 0 : -1;
  record.ensembleLabel = stateAverage ? "ChronusQ state-averaged ensemble" : "";
  record.hasEnsembleMember = stateAverage;
  record.ensembleMember = record.hasEnsembleMember;
  record.hasEnsembleWeight = stateAverage && hasWeight && std::isfinite(weight) && weight >= 0.0;
  record.ensembleWeight = record.hasEnsembleWeight ? weight : 0.0;
  appendDataStatus(record, "no point-group symmetry used: every root is irrep A of C1");
  if (!record.hasEnergy) appendDataStatus(record, "state energy unavailable");
  if (stateAverage && !hasWeight) appendDataStatus(record, "state-average weight unavailable");
  else if (stateAverage && hasWeight && !record.hasEnsembleWeight)
    appendDataStatus(record, "invalid state-average weight omitted");
  if (!calculationCompleted)
    appendDataStatus(record, "source calculation completion was not asserted; state remains unresolved");
  else if (record.solved && !record.converged)
    appendDataStatus(record, "ChronusQ convergence status was not supplied to the AIM exporter");

  if (!snap.isSpinor && sSquared && static_cast<size_t>(nativeRoot) < sSquared->size()) {
    const double s2 = sSquared->at(static_cast<size_t>(nativeRoot));
    if (std::isfinite(s2) && s2 >= -1.0e-12) {
      const double s = 0.5 * (std::sqrt(std::max(0.0, 1.0 + 4.0 * s2)) - 1.0);
      const double twiceS = std::round(2.0 * s);
      const double mult = twiceS + 1.0;
      const double s2Check = 0.25 * twiceS * (twiceS + 2.0);
      if (mult >= 1.0 && mult <= static_cast<double>(std::numeric_limits<int32_t>::max()) &&
          std::abs(s2 - s2Check) <= 1.0e-6 * (1.0 + std::abs(s2))) {
        record.hasMultiplicity = true;
        record.multiplicity = static_cast<int32_t>(mult);
        record.spinSector += "; multiplicity=" + std::to_string(record.multiplicity);
      }
    }
  }
  if (!snap.isSpinor && spinExpect && static_cast<size_t>(nativeRoot) < spinExpect->size()) {
    const double ms = spinExpect->at(static_cast<size_t>(nativeRoot))[2];
    if (std::isfinite(ms)) {
      record.hasSpinProjection = true;
      record.spinProjection = ms;
      record.spinSector += "; spin_projection_z=" + std::to_string(ms);
    }
  }
  if (!snap.isSpinor && !record.hasMultiplicity)
    appendDataStatus(record, "spin multiplicity unresolved: no usable ChronusQ state S-squared value");
  if (!snap.isSpinor && !record.hasSpinProjection)
    appendDataStatus(record, "spin projection unresolved: no usable ChronusQ state spin expectation value");
  return record;
}

/* What a state records when SCF/ALG=SKIP kept the density it was given. */
constexpr const char *kSkippedScfDataStatus =
    "SCF skipped; exported density is an initial guess, not a stationary state";

void appendPrimaryStateIdentity(WavefunctionSnapshot &snap, const ExportMetadata &meta,
                                double energyHartree) {
  StateIdentityRecord record;
  record.stateId = 0;
  record.method = meta.methodName.empty() ? snap.methodName : meta.methodName;
  record.densityKind = meta.densityKind.empty() ? (meta.isTDFrame ? "TD" : "SCF") : meta.densityKind;
  record.spinSector = stateSpinSector(snap);
  record.label = meta.densityKind.empty() ? (meta.isTDFrame ? "ChronusQ TD state" : "ChronusQ primary state")
                                         : "ChronusQ " + meta.densityKind + " state";
  record.hasMultiplicity = snap.multiplicity > 0 && !snap.isSpinor;
  record.multiplicity = record.hasMultiplicity ? snap.multiplicity : 0;
  if (record.hasMultiplicity)
    record.spinSector += "; multiplicity=" + std::to_string(record.multiplicity);
  if (!snap.isSpinor && snap.nAlpha >= 0 && snap.nBeta >= 0) {
    record.hasSpinProjection = true;
    record.spinProjection = 0.5 * static_cast<double>(snap.nAlpha - snap.nBeta);
  }
  record.solved = meta.sourceCalculationCompleted;
  record.converged = record.solved && meta.sourceCalculationConverged;
  record.selected = meta.selectedRoot == 0;
  record.hasEnergy = meta.sourceCalculationCompleted && std::isfinite(energyHartree);
  record.energyHartree = record.hasEnergy ? energyHartree : 0.0;
  if (!meta.sourceCalculationCompleted)
    appendDataStatus(record, "source calculation completion was not asserted; state remains unresolved");
  if (!record.hasEnergy) appendDataStatus(record, "state energy unavailable");
  if (meta.sourceCalculationSkipped) {
    record.dataStatus = kSkippedScfDataStatus;
  } else if (record.solved && !record.converged) {
    appendDataStatus(record, "source calculation convergence was not established");
  }
  record.symmetry = "UNKNOWN";
  if (!meta.sourceCalculationSkipped) {
    appendDataStatus(record, "point-group adaptation is not used; irrep label is unavailable from ChronusQ");
    appendDataStatus(record, "ChronusQ primary single-Slater state has no separate native root index");
    if (!record.hasMultiplicity)
      appendDataStatus(record, "spin multiplicity unresolved: no scalar-spin state metadata");
    if (!record.hasSpinProjection)
      appendDataStatus(record, "spin projection unresolved: no scalar-spin state metadata");
  }
  snap.selectedStateId = record.selected ? 0 : -1;
  appendStateIdentity(snap, std::move(record));
}

int32_t effectiveRootCount(size_t reported, const std::vector<double> *energies,
                           const std::vector<double> &weights,
                           const std::vector<double> &sSquared,
                           const std::vector<cart_t> &spinExpect,
                           const std::vector<RDM1Block> &oneRDMs,
                           const std::vector<RDM2Block> &twoRDMs,
                           bool &valid) {
  size_t count = std::max<size_t>(reported, 1u);
  if (energies) count = std::max(count, energies->size());
  count = std::max(count, weights.size());
  count = std::max(count, sSquared.size());
  count = std::max(count, spinExpect.size());
  for (const auto &block : oneRDMs)
    if (block.stateIndex0 >= 0) count = std::max(count, static_cast<size_t>(block.stateIndex0) + 1u);
  for (const auto &block : twoRDMs)
    if (block.stateIndex0 >= 0) count = std::max(count, static_cast<size_t>(block.stateIndex0) + 1u);
  if (count > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    valid = false;
    return 0;
  }
  return static_cast<int32_t>(count);
}

void rebuildCorrelatedStateCatalog(
    WavefunctionSnapshot &snap, const ExportMetadata &meta, const std::string &densityKind,
    size_t reportedRoots, const std::vector<double> *energies,
    const std::vector<double> &weights, bool stateAverage,
    const std::vector<double> &sSquared, const std::vector<cart_t> &spinExpect) {
  bool valid = true;
  snap.nRoots = effectiveRootCount(reportedRoots, energies, weights, sSquared, spinExpect,
                                   snap.oneRDMs, snap.twoRDMs, valid);
  if (!valid) {
    snap.basisExportValid = false;
    snap.stateIdentities.clear();
    return;
  }
  snap.stateAverage = stateAverage;
  snap.saWeights = weights;
  snap.stateIdentities.clear();
  snap.selectedStateId = meta.selectedRoot >= 0 && meta.selectedRoot < snap.nRoots
      ? meta.selectedRoot : -1;
  const bool weightsMapToRoots = stateAverage &&
      weights.size() == static_cast<size_t>(snap.nRoots);
  for (int32_t root0 = 0; root0 < snap.nRoots; ++root0) {
    const size_t root = static_cast<size_t>(root0);
    const auto one = std::find_if(snap.oneRDMs.begin(), snap.oneRDMs.end(),
        [root0](const RDM1Block &block) { return block.stateIndex0 == root0; });
    const auto two = std::find_if(snap.twoRDMs.begin(), snap.twoRDMs.end(),
        [root0](const RDM2Block &block) { return block.stateIndex0 == root0; });
    const bool hasRDM = one != snap.oneRDMs.end() || two != snap.twoRDMs.end();
    const bool hasEnergy = meta.sourceCalculationCompleted && energies &&
        root < energies->size() && std::isfinite(energies->at(root));
    const bool hasWeight = weightsMapToRoots && root < weights.size();
    StateIdentityRecord record = makeCorrelatedStateIdentity(
        snap, root0, root0, meta.methodName, densityKind,
        hasEnergy, hasEnergy ? energies->at(root) : 0.0,
        hasWeight, hasWeight ? weights[root] : 0.0, stateAverage,
        meta.selectedRoot, hasRDM, meta.sourceCalculationCompleted,
        meta.sourceCalculationConverged, &sSquared, &spinExpect);
    if (stateAverage && !weightsMapToRoots)
      appendDataStatus(record, "state-average weight-to-root mapping unresolved; per-root weight omitted");
    if (!hasRDM) appendDataStatus(record, "no state-specific 1-RDM or active 2-RDM exported");
    else if (one == snap.oneRDMs.end()) appendDataStatus(record, "state-specific 1-RDM unavailable");
    else if (two == snap.twoRDMs.end()) appendDataStatus(record, "matching active 2-RDM unavailable");
    appendStateIdentity(snap, std::move(record));
  }
  if (snap.selectedStateId < 0)
    for (auto &state : snap.stateIdentities) state.selected = false;
}

/* The coverage the producer stated itself for (state, rank), if any. */
const RDMCoverage *findPresetCoverage(const WavefunctionSnapshot &snap, int64_t stateId, uint64_t rank) {
  const auto it = std::find_if(snap.presetCoverage.begin(), snap.presetCoverage.end(),
      [stateId, rank](const RDMCoverage &entry) { return entry.stateId == stateId && entry.rank == rank; });
  return it == snap.presetCoverage.end() ? nullptr : &*it;
}

void finalizeStateRdmLinks(WavefunctionSnapshot &snap) {
  snap.pairNotApplicable = snap.nElectrons == 1 && !snap.isKSDFT && snap.quantumSpecies.empty();
  if (snap.pairNotApplicable) snap.twoRDMs.clear();
  const bool explicitPairUnavailable = snap.pairUnavailable;
  snap.rdmBasisRoots.clear();
  snap.rdmBasisMaps.clear();
  snap.rdmCoverage.clear();
  snap.rdmWfxOrbitalBasisId.clear();
  for (auto &state : snap.stateIdentities) state.links.clear();

  const int32_t nFunctions = snap.isSpinor ? snap.nSpinors
      : (snap.nExtMO > 0 ? snap.nExtMO : snap.nMO);
  const std::string orbitalBasisId = snap.isSpinor
      ? "chronusq_electron_spinors" : "chronusq_electron_orbitals";
  const std::string activeBasisId = "chronusq_electron_active_orbitals";
  bool orbitalMapValid = false;
  const size_t nParent = snap.largePrims.nPrimitives > 0
      ? static_cast<size_t>(snap.largePrims.nPrimitives) : 0u;
  const bool finiteExtendedOrbitals = std::all_of(
      snap.extMoPrimRe.begin(), snap.extMoPrimRe.end(),
      [](double coefficient) { return std::isfinite(coefficient); });
  const bool realExtendedOrbitals =
      (snap.extMoPrimIm.empty() || snap.extMoPrimIm.size() == snap.extMoPrimRe.size()) &&
      (snap.extMoPrimIm.empty() ||
      std::all_of(snap.extMoPrimIm.begin(), snap.extMoPrimIm.end(),
                  [](double coefficient) { return std::isfinite(coefficient) && coefficient == 0.0; }));
  const bool mapExtentValid = nParent > 0u && nFunctions > 0 &&
      static_cast<size_t>(nFunctions) <= std::numeric_limits<size_t>::max() / nParent &&
      snap.extMoPrimRe.size() == static_cast<size_t>(nFunctions) * nParent;
  if (!snap.isSpinor && !snap.oneRDMs.empty() && finiteExtendedOrbitals &&
      realExtendedOrbitals && mapExtentValid) {
    RDMBasisMap orbitalMap;
    orbitalMap.basisId = orbitalBasisId;
    orbitalMap.parentBasisId = "chronusq_electron_primitive_functions";
    orbitalMap.stateId = -1;
    orbitalMap.nParentFunctions = static_cast<uint64_t>(nParent);
    orbitalMap.nFunctions = static_cast<uint64_t>(nFunctions);
    orbitalMap.coefficientsReal.resize(nParent * static_cast<size_t>(nFunctions));
    for (size_t mo = 0; mo < static_cast<size_t>(nFunctions); ++mo)
      for (size_t primitive = 0; primitive < nParent; ++primitive)
        orbitalMap.coefficientsReal[primitive * static_cast<size_t>(nFunctions) + mo] =
            snap.extMoPrimRe[mo * nParent + primitive];
    snap.rdmBasisRoots.push_back({orbitalMap.parentBasisId, static_cast<uint64_t>(nParent)});
    snap.rdmBasisMaps.push_back(std::move(orbitalMap));
    snap.rdmWfxOrbitalBasisId = orbitalBasisId;
    orbitalMapValid = true;
  }
  if (!orbitalMapValid && nFunctions > 0)
    snap.rdmBasisRoots.push_back({orbitalBasisId, static_cast<uint64_t>(nFunctions)});
  const bool hasActiveTensor = !snap.twoRDMs.empty() && snap.nActive > 0;

  bool activeMapValid = nFunctions > 0 && snap.nActive > 0 &&
      snap.activeIndices0.size() == static_cast<size_t>(snap.nActive) &&
      static_cast<size_t>(nFunctions) <= std::numeric_limits<size_t>::max() / snap.activeIndices0.size();
  if (activeMapValid) {
    RDMBasisMap map;
    map.basisId = activeBasisId;
    map.parentBasisId = orbitalBasisId;
    map.nParentFunctions = static_cast<uint64_t>(nFunctions);
    map.nFunctions = static_cast<uint64_t>(snap.nActive);
    map.coefficientsReal.assign(static_cast<size_t>(nFunctions) * snap.activeIndices0.size(), 0.0);
    map.activeToParent.reserve(snap.activeIndices0.size());
    for (size_t j = 0; j < snap.activeIndices0.size(); ++j) {
      const int32_t parent = snap.activeIndices0[j];
      if (parent < 0 || parent >= nFunctions) {
        activeMapValid = false;
        break;
      }
      map.coefficientsReal[static_cast<size_t>(parent) * snap.activeIndices0.size() + j] = 1.0;
      map.activeToParent.push_back(static_cast<uint64_t>(parent));
    }
    if (activeMapValid) snap.rdmBasisMaps.push_back(std::move(map));
  }
  if (hasActiveTensor && !activeMapValid)
    snap.rdmBasisRoots.push_back({activeBasisId, static_cast<uint64_t>(snap.nActive)});

  for (auto it = snap.oneRDMs.begin(); it != snap.oneRDMs.end();) {
    if (it->kind != "HF_DETERMINANT" ||
        hasCertifiedHFDeterminantOneRDM(snap, *it)) {
      ++it;
      continue;
    }
    if (snap.rhfDeterminant1RdmUnavailableReason.empty())
      snap.rhfDeterminant1RdmUnavailableReason =
          "the full-space RHF determinant 1-RDM failed state, occupation, trace, Hermiticity, idempotency, or orbital-map checks";
    it = snap.oneRDMs.erase(it);
  }
  for (auto it = snap.twoRDMs.begin(); it != snap.twoRDMs.end();) {
    if (it->kind != "HF_DETERMINANT" ||
        canReconstructFullHFDeterminantPair(snap, *it)) {
      ++it;
      continue;
    }
    if (snap.rhfDeterminant2RdmUnavailableReason.empty())
      snap.rhfDeterminant2RdmUnavailableReason =
          "the full-space RHF determinant 2-RDM failed factorization, trace, contraction, symmetry, or orbital-map checks";
    it = snap.twoRDMs.erase(it);
  }

  int64_t nextRecordId = 0;
  for (size_t i = 0; i < snap.oneRDMs.size(); ++i) {
    auto &block = snap.oneRDMs[i];
    if (isSpinFreeImage(block.spinComponent)) continue;  // legacy blocks only
    block.recordId = nextRecordId++;
    RDMBlockLink link;
    link.recordId = block.recordId;
    link.rank = 1;
    link.wfxOrdinal = static_cast<int32_t>(i + 1u);
    link.densityKind = block.kind;
    const auto state = std::find_if(snap.stateIdentities.begin(), snap.stateIdentities.end(),
        [&block](const StateIdentityRecord &entry) { return entry.stateId == block.stateId; });
    if (state != snap.stateIdentities.end()) {
      state->links.push_back(link);
      double traceReal = 0.0, traceImag = 0.0;
      bool finiteTrace = true;
      for (int32_t diagonal = 0; diagonal < block.dimension; ++diagonal) {
        const size_t index = static_cast<size_t>(diagonal) * block.dimension + diagonal;
        if (index >= block.re.size() || (!block.im.empty() && index >= block.im.size())) {
          finiteTrace = false;
          break;
        }
        traceReal += block.re[index];
        if (!block.im.empty()) traceImag += block.im[index];
      }
      const double expected = static_cast<double>(snap.nElectrons);
      if (!finiteTrace || !std::isfinite(traceReal) || !std::isfinite(traceImag) ||
          std::abs(traceReal - expected) > 1.0e-8 * (1.0 + std::abs(expected)) ||
          std::abs(traceImag) > 1.0e-8)
        appendDataStatus(*state, "state-specific 1-RDM trace does not match the expected electron count");
    }
    RDMCoverage coverage;
    coverage.stateId = block.stateId;
    coverage.rank = 1;
    coverage.speciesByLeg = {"electron"};
    coverage.densityKind = block.kind;
    coverage.status = "AVAILABLE";
    coverage.reason = block.kind == "HF_DETERMINANT"
        ? "native restricted-HF one-RDM passed full-basis, spin, occupation, trace, Hermiticity, idempotency, and orbital-map checks"
        : "state-specific one-RDM exported by ChronusQ";
    if (const RDMCoverage *preset = findPresetCoverage(snap, block.stateId, 1u))
      if (!preset->reason.empty()) coverage.reason = preset->reason;
    snap.rdmCoverage.push_back(std::move(coverage));
  }
  for (size_t i = 0; i < snap.twoRDMs.size(); ++i) {
    auto &block = snap.twoRDMs[i];
    if (isSpinFreeImage(block.spinComponent)) {
      block.fullSpaceReconstructionSupported = false;  // legacy blocks only
      continue;
    }
    if (isRawPairKind(block.kind)) {
      /* the raw (unsymmetrised) pair density of a coupled-cluster state is an archive record only: no link, no coverage,
       * and the legacy blocks do not carry it */
      block.fullSpaceReconstructionSupported = false;
      block.recordId = nextRecordId++;
      continue;
    }
    const bool ccPair = isCoupledClusterKind(block.kind);
    const bool determinantFullPair = block.kind == "HF_DETERMINANT" &&
        block.basisScope == "full_space";
    block.fullSpaceReconstructionSupported = !explicitPairUnavailable &&
        (ccPair ? canUseCoupledClusterPair(snap, block)
                : snap.isSpinor ? canReconstructSpinorFullPair(snap, block)
                                : (determinantFullPair ? canReconstructFullHFDeterminantPair(snap, block)
                                                       : canReconstructScalarFullPair(snap, block)));
    block.recordId = nextRecordId++;
    RDMBlockLink link;
    link.recordId = block.recordId;
    link.rank = 2;
    link.wfxOrdinal = pairWfxOrdinal(snap, block, i);
    link.densityKind = block.kind;
    const auto state = std::find_if(snap.stateIdentities.begin(), snap.stateIdentities.end(),
        [&block](const StateIdentityRecord &entry) { return entry.stateId == block.stateId; });
    if (state != snap.stateIdentities.end()) {
      state->links.push_back(link);
      if (!block.fullSpaceReconstructionSupported)
        appendDataStatus(*state,
            "active 2-RDM retained as active-space-only because exact full-space reconstruction was not certified");
    }
    RDMCoverage coverage;
    coverage.stateId = block.stateId;
    coverage.rank = 2;
    coverage.speciesByLeg = {"electron", "electron"};
    coverage.densityKind = block.kind;
    const RDMCoverage *ccPreset = ccPair ? findPresetCoverage(snap, block.stateId, 2u) : nullptr;
    // The coverage status describes the stored tensor: ACTIVE_SPACE_ONLY for an active-space block,
    // AVAILABLE for a full-space one. Whether the full-space pair can be rebuilt from an active
    // block is a separate property, carried by the reason and by the active 2-RDM provenance.
    coverage.status = block.basisScope == "active_space"
        ? "ACTIVE_SPACE_ONLY"
        : (block.fullSpaceReconstructionSupported ? "AVAILABLE" : "APPROXIMATE");
    coverage.reason = block.fullSpaceReconstructionSupported
        ? (determinantFullPair
            ? "the complete rank-2 tensor was exactly factorized from the verified solved RHF determinant; its full-space trace, matching 1-RDM contraction, symmetries, and orbital map passed"
            : (snap.isSpinor
                ? "active-space spinor 2-RDM; the fixed inactive determinant, spinor basis map, matching Hermitian 1-RDM, and active-pair trace/contraction verify the full-space pair"
                : "active-space 2-RDM; the fixed inactive determinant, retained MO map, matching unrelaxed 1-RDM, and active-pair trace/contraction verify the full-space pair"))
        : (activeMapValid
            ? "ChronusQ supplied a 2-RDM, but full-space reconstruction did not pass the exactness checks"
            : "ChronusQ active-space 2-RDM basis could not be mapped to the exported orbital basis");
    if (ccPreset && !ccPreset->reason.empty()) {
      coverage.reason = ccPreset->reason;
      if (!block.fullSpaceReconstructionSupported)
        coverage.reason = "cc_pair_export_check_failed: the stored pair density failed the checks of the exporter "
                          "(trace, partial trace, symmetry, one-particle density); " + coverage.reason;
    }
    snap.rdmCoverage.push_back(std::move(coverage));
  }

  for (auto &state : snap.stateIdentities) {
    const bool hasSupportedOne = std::any_of(state.links.begin(), state.links.end(),
        [](const RDMBlockLink &link) {
          return link.rank == 1u && link.storage == "RDM_BLOCK" &&
              (link.densityKind == "CI_UNRELAXED" || link.densityKind == "ZVEC_RELAXED" ||
               link.densityKind == "CC_LAMBDA_UNRELAXED" || link.densityKind == "EOM_CC_UNRELAXED");
        });
    if (state.selected && !hasSupportedOne) {
      state.links.push_back({-1, 1u, 1, "PRIMARY_ORBITALS", "PRIMARY_ORBITALS"});
      if (state.primaryPayloadIsStateDensity)
        appendDataStatus(state, "primary orbitals: natural orbitals of this state's Hermitian 1-RDM");
      else if (state.hasNativeRoot)
        appendDataStatus(state, "selected root lacks an AIM-selectable state-specific 1-RDM; the primary orbital payload is the reference state");
    }
  }

  if (!snap.oneRDMs.empty() && snap.rdmWfxOrbitalBasisId.empty()) {
    for (const auto &block : snap.oneRDMs) {
      const auto state = std::find_if(snap.stateIdentities.begin(), snap.stateIdentities.end(),
          [&block](const StateIdentityRecord &entry) { return entry.stateId == block.stateId; });
      if (state != snap.stateIdentities.end() && !state->primaryPayloadIsStateDensity)
        appendDataStatus(*state,
            "WFX orbital-basis binding unresolved; generic 1-RDM remains archived but cannot supply an exact selected WFX density");
    }
  }

  for (const auto &state : snap.stateIdentities) {
    const bool hasOne = std::any_of(snap.oneRDMs.begin(), snap.oneRDMs.end(),
        [&state](const RDM1Block &block) { return block.stateId == state.stateId; });
    const bool hasTwo = std::any_of(snap.twoRDMs.begin(), snap.twoRDMs.end(),
        [&state](const RDM2Block &block) { return block.stateId == state.stateId; });
    if (!hasOne) {
      if (const RDMCoverage *preset = findPresetCoverage(snap, state.stateId, 1u))
        snap.rdmCoverage.push_back({state.stateId, 1, {"electron"}, state.densityKind,
                                    preset->status, preset->reason});
      else
        snap.rdmCoverage.push_back({state.stateId, 1, {"electron"}, state.densityKind, "NOT_EXPORTED",
            !snap.rhfDeterminant1RdmUnavailableReason.empty()
                ? snap.rhfDeterminant1RdmUnavailableReason
                : "ChronusQ did not provide a state-specific one-RDM for this root"});
    }
    if (!hasTwo && snap.pairNotApplicable)
      snap.rdmCoverage.push_back({state.stateId, 2, {"electron", "electron"}, state.densityKind, "NOT_APPLICABLE",
          "one-electron system: there is no electron pair density"});
    else if (!hasTwo) {
      if (const RDMCoverage *preset = findPresetCoverage(snap, state.stateId, 2u))
        snap.rdmCoverage.push_back({state.stateId, 2, {"electron", "electron"}, state.densityKind,
                                    preset->status, preset->reason});
      else
        snap.rdmCoverage.push_back({state.stateId, 2, {"electron", "electron"}, state.densityKind, "NOT_EXPORTED",
            !snap.rhfDeterminant2RdmUnavailableReason.empty()
                ? snap.rhfDeterminant2RdmUnavailableReason
                : "ChronusQ did not provide a matching state-specific 2-RDM for this root"});
    }
  }

  const auto selectedPair = std::find_if(
      snap.twoRDMs.begin(), snap.twoRDMs.end(),
      [&snap](const RDM2Block &block) {
        return block.stateId == snap.selectedStateId && !isSpinFreeImage(block.spinComponent) &&
            (block.kind == "CI_UNRELAXED" || isCoupledClusterKind(block.kind) ||
             (block.kind == "HF_DETERMINANT" && block.basisScope == "full_space"));
      });
  const auto selectedState = std::find_if(
      snap.stateIdentities.begin(), snap.stateIdentities.end(),
      [&snap](const StateIdentityRecord &state) {
        return state.stateId == snap.selectedStateId && state.selected && state.solved;
      });
  snap.fullPairReconstructionSupported = selectedState != snap.stateIdentities.end() &&
      selectedPair != snap.twoRDMs.end() &&
      selectedPair->fullSpaceReconstructionSupported;
  if (!snap.pairNotApplicable &&
      (snap.nActive > 0 || !snap.twoRDMs.empty() ||
       (selectedState != snap.stateIdentities.end() &&
        selectedState->densityKind == "HF_DETERMINANT")))
    snap.pairUnavailable = explicitPairUnavailable ||
        !snap.fullPairReconstructionSupported;
}

struct AOPrimMapEntry {
  int32_t aoIdx = 0;
  int32_t primIdx = 0;
  double weight = 0.0;
};

struct UnfoldedBasisData {
  bool valid = true;
  UnrolledPrimitives largePrims;
  std::vector<double> largePrimCentersBohr;
  std::vector<AOPrimMapEntry> aoToLarge;
  ContractedShellArchive largeShells;
  UnrolledPrimitives smallPrims;
  // Derivative coefficients from each large primitive (origPrim -> smallPrim) for x, y, z derivatives
  struct DerivTerm {
    int32_t largeIdx = 0;
    int32_t smallIdx = 0;
    int axis = 0; // 0=dx, 1=dy, 2=dz
    double coeff = 0.0;
  };
  std::vector<DerivTerm> rkbDerivs;
};

int32_t findNearestAtom(const Molecule &mol, const std::array<double, 3> &origin) {
  int32_t best = 0;
  double bestD2 = 1e300;
  for (size_t a = 0; a < mol.atoms.size(); ++a) {
    double dx = origin[0] - mol.atoms[a].coord[0];
    double dy = origin[1] - mol.atoms[a].coord[1];
    double dz = origin[2] - mol.atoms[a].coord[2];
    double d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < bestD2) {
      bestD2 = d2;
      best = static_cast<int32_t>(a);
    }
  }
  return best;
}

using PrimKey = std::tuple<int32_t, int32_t, int32_t, int32_t, std::uint64_t>;

PrimKey makePrimKey(int32_t atom0, int32_t lx, int32_t ly, int32_t lz, double alpha) {
  static_assert(sizeof(std::uint64_t) == sizeof(double), "Gaussian exponent key requires 64-bit double storage");
  std::uint64_t alphaBits = 0;
  std::memcpy(&alphaBits, &alpha, sizeof(alphaBits));
  return std::make_tuple(atom0, lx, ly, lz, alphaBits);
}

int32_t getOrAddPrim(
    UnrolledPrimitives &out,
    std::map<PrimKey, int32_t> &dedup,
    int32_t atom0, int32_t lx, int32_t ly, int32_t lz, double alpha,
    std::vector<double> *centersBohr = nullptr,
    const std::array<double, 3> *origin = nullptr) {
  PrimKey key = makePrimKey(atom0, lx, ly, lz, alpha);
  auto it = dedup.find(key);
  if (it != dedup.end()) return it->second;
  if (out.nPrimitives == std::numeric_limits<int32_t>::max()) return -1;
  int32_t idx = out.nPrimitives++;
  out.centerIndex0.push_back(atom0);
  out.lxyz.push_back(lx);
  out.lxyz.push_back(ly);
  out.lxyz.push_back(lz);
  out.keithType.push_back(lxyzToKeithType(lx, ly, lz));
  out.exponents.push_back(alpha);
  if (centersBohr && origin) {
    centersBohr->push_back((*origin)[0]);
    centersBohr->push_back((*origin)[1]);
    centersBohr->push_back((*origin)[2]);
  }
  dedup.emplace(key, idx);
  return idx;
}

UnfoldedBasisData unfoldBasis(const Molecule &mol, const BasisSet &basis, bool buildSmallRKB) {
  UnfoldedBasisData data;
  std::map<PrimKey, int32_t> largeDedup;
  std::map<PrimKey, int32_t> smallDedup;

  if (car2sph_matrix.empty()) pop_car2sph_matrix();
  if (!basis.shells.empty() && mol.atoms.empty()) {
    data.valid = false;
    return data;
  }

  int32_t aoOffset = 0;
  data.largeShells.primitiveOffsets.push_back(0);
  for (size_t shellIdx = 0; shellIdx < basis.shells.size(); ++shellIdx) {
    const auto &sh = basis.shells[shellIdx];
    const int32_t atom0 = findNearestAtom(mol, sh.O);
    if (atom0 < 0 || shellIdx > static_cast<size_t>(std::numeric_limits<int32_t>::max()) || sh.contr.empty() ||
        sh.alpha.empty() || sh.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max() - aoOffset)) {
      data.valid = false;
      return data;
    }
    const auto &atomOrigin = mol.atoms[static_cast<size_t>(atom0)].coord;
    double centerError2 = 0.0;
    for (int axis = 0; axis < 3; ++axis) {
      const double delta = sh.O[axis] - atomOrigin[axis];
      centerError2 += delta * delta;
    }
    if (!std::isfinite(centerError2) || centerError2 > 1e-20) {
      data.valid = false;
      return data;
    }

    int32_t shellAOOffset = 0;
    for (const auto &contraction : sh.contr) {
      const int L = contraction.l;
      if (L < 0 || L > 20) { data.valid = false; return data; }
      const bool isPure = (L >= 2 && contraction.pure);
      if (isPure && static_cast<size_t>(L) >= car2sph_matrix.size()) {
        data.valid = false;
        return data;
      }
      const int nCart = ((L + 1) * (L + 2)) / 2;
      const int nAOContraction = static_cast<int>(contraction.size());
      if (contraction.coeff.size() != sh.alpha.size() ||
          nAOContraction <= 0 || nAOContraction > std::numeric_limits<int32_t>::max() - shellAOOffset ||
          sh.alpha.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max()) -
                                data.largeShells.exponents.size() ||
          (isPure && car2sph_matrix[L].size() < static_cast<size_t>(nAOContraction) * nCart)) {
        data.valid = false;
        return data;
      }

      data.largeShells.centerIndex0.push_back(atom0);
      data.largeShells.angularMomentum.push_back(L);
      data.largeShells.isCartesian.push_back(contraction.pure ? 0 : 1);
      data.largeShells.groupIndex.push_back(static_cast<int32_t>(shellIdx));
      // Libint2::Shell embeds primitive radial normalization in contr.coeff
      // during construction. AIM's contracted-shell evaluator applies that
      // factor when this flag is 1, so zero prevents applying it twice.
      data.largeShells.coefficientsAreNormalized.push_back(0);
      for (size_t k = 0; k < sh.alpha.size(); ++k) {
        data.largeShells.exponents.push_back(sh.alpha[k]);
        data.largeShells.contractionCoefficients.push_back(contraction.coeff[k]);
      }
      data.largeShells.primitiveOffsets.push_back(
          static_cast<int32_t>(data.largeShells.exponents.size()));

      std::vector<std::array<int32_t, 3>> cartLxyz(nCart);
      for (int i = 0, idx = 0; i <= L; ++i) {
        int lx = L - i;
        for (int j = 0; j <= i; ++j, ++idx) {
          int ly = i - j;
          int lz = j;
          cartLxyz[idx] = {lx, ly, lz};
        }
      }

      for (size_t k = 0; k < sh.alpha.size(); ++k) {
        const double alpha = sh.alpha[k];
        const double c_k = contraction.coeff[k];
        if (c_k == 0.0) continue;

        if (!isPure) {
          for (int ic = 0; ic < nCart; ++ic) {
            int32_t pIdx = getOrAddPrim(
                data.largePrims, largeDedup, atom0,
                cartLxyz[ic][0], cartLxyz[ic][1], cartLxyz[ic][2], alpha,
                &data.largePrimCentersBohr, &sh.O);
            if (pIdx < 0) { data.valid = false; return data; }
            data.aoToLarge.push_back({aoOffset + shellAOOffset + ic, pIdx, c_k});
          }
        } else {
          for (int ic = 0; ic < nCart; ++ic) {
            int32_t pIdx = getOrAddPrim(
                data.largePrims, largeDedup, atom0,
                cartLxyz[ic][0], cartLxyz[ic][1], cartLxyz[ic][2], alpha,
                &data.largePrimCentersBohr, &sh.O);
            if (pIdx < 0) { data.valid = false; return data; }
            for (int isp = 0; isp < nAOContraction; ++isp) {
              double c2s = car2sph_matrix[L][isp * nCart + ic];
              if (std::abs(c2s) > 1e-16)
                data.aoToLarge.push_back({aoOffset + shellAOOffset + isp, pIdx, c_k * c2s});
            }
          }
        }
      }
      shellAOOffset += nAOContraction;
    }
    if (shellAOOffset != static_cast<int32_t>(sh.size())) { data.valid = false; return data; }
    aoOffset += shellAOOffset;
  }

  data.largeShells.nShells = static_cast<int32_t>(data.largeShells.centerIndex0.size());
  data.largeShells.nPrimitives = static_cast<int32_t>(data.largeShells.exponents.size());

  if (buildSmallRKB) {
    for (int32_t lp = 0; lp < data.largePrims.nPrimitives; ++lp) {
      const int32_t atom0 = data.largePrims.centerIndex0[lp];
      const int32_t lx = data.largePrims.lxyz[3 * lp + 0];
      const int32_t ly = data.largePrims.lxyz[3 * lp + 1];
      const int32_t lz = data.largePrims.lxyz[3 * lp + 2];
      const double alpha = data.largePrims.exponents[lp];

      auto addAxisDeriv = [&](int axis, int32_t lval, int32_t dlx, int32_t dly, int32_t dlz) {
        if (!data.valid) return;
        if (lval > 0) {
          int32_t sm = getOrAddPrim(data.smallPrims, smallDedup, atom0, lx - dlx, ly - dly, lz - dlz, alpha);
          if (sm < 0) { data.valid = false; return; }
          data.rkbDerivs.push_back({lp, sm, axis, static_cast<double>(lval)});
        }
        int32_t sp = getOrAddPrim(data.smallPrims, smallDedup, atom0, lx + dlx, ly + dly, lz + dlz, alpha);
        if (sp < 0) { data.valid = false; return; }
        data.rkbDerivs.push_back({lp, sp, axis, -2.0 * alpha});
      };

      addAxisDeriv(0, lx, 1, 0, 0);
      addAxisDeriv(1, ly, 0, 1, 0);
      addAxisDeriv(2, lz, 0, 0, 1);
    }
  }

  return data;
}

template <typename MatsT>
inline double reVal(const MatsT &x) { return std::real(x); }

template <typename MatsT>
inline double imVal(const MatsT &x) {
  if constexpr (std::is_same_v<MatsT, dcomplex>) return std::imag(x);
  else return 0.0;
}

/* Complex conjugate that keeps the scalar type: std::conj of a double is a complex number. */
template <typename MatsT>
inline MatsT conjVal(const MatsT &x) {
  if constexpr (std::is_same_v<MatsT, dcomplex>) return std::conj(x);
  else return x;
}

void fillGeometryAndFields(
    WavefunctionSnapshot &snap,
    WaveFunctionBase &wf,
    const EMPerturbation &pert,
    bool finiteWidthNuc,
    const ExportMetadata &meta) {
  Molecule &mol = wf.molecule();
  snap.nAtoms = static_cast<int32_t>(mol.nAtoms);
  snap.netCharge = mol.charge;
  snap.multiplicity = static_cast<int32_t>(mol.multip);
  snap.nElectrons = static_cast<int32_t>(mol.nTotalE);
  snap.nAlpha = static_cast<int32_t>(wf.nOA);
  snap.nBeta  = static_cast<int32_t>(wf.nOB);
  snap.nC     = static_cast<int32_t>(wf.nC);
  snap.isClosedShell = wf.iCS;
  snap.isSpinor   = (wf.nC > 1);
  snap.isFourComp = (wf.nC == 4);
  snap.speedOfLightAU = SpeedOfLight();
  snap.sourceFormat = snap.isSpinor ? "PGA-WFX-2.0" : "AIM-WFX-3.0";

  if (!meta.title.empty()) snap.title = meta.title;
  if (!meta.methodName.empty()) snap.methodName = meta.methodName;

  snap.nuclearNames.resize(snap.nAtoms);
  snap.atomicNumbers.resize(snap.nAtoms);
  snap.nuclearCharges.resize(snap.nAtoms);
  snap.coordsBohr.resize(3 * snap.nAtoms);
  bool hasVel = false;
  for (int32_t a = 0; a < snap.nAtoms; ++a) {
    const auto &at = mol.atoms[a];
    snap.atomicNumbers[a] = static_cast<int32_t>(at.atomicNumber);
    snap.nuclearCharges[a] = at.nucCharge;
    snap.nuclearNames[a] = elementSymbolFromZ(snap.atomicNumbers[a]) + std::to_string(a + 1);
    for (int k = 0; k < 3; ++k) {
      snap.coordsBohr[3 * a + k] = at.coord[k];
      if (std::abs(at.velocity[k]) > 0.0) hasVel = true;
    }
  }
  if (hasVel) {
    snap.nuclearVelocitiesAU.resize(3 * snap.nAtoms);
    for (int32_t a = 0; a < snap.nAtoms; ++a)
      for (int k = 0; k < 3; ++k)
        snap.nuclearVelocitiesAU[3 * a + k] = mol.atoms[a].velocity[k];
  }
  if (finiteWidthNuc && mol.chargeDist.size() == mol.nAtoms) {
    snap.nuclearChargeModel = "GAUSSIAN";
    snap.nuclearGaussianExp.resize(snap.nAtoms);
    for (int32_t a = 0; a < snap.nAtoms; ++a)
      snap.nuclearGaussianExp[a] = mol.chargeDist[a].alpha.empty() ? 0.0 : mol.chargeDist[a].alpha[0];
  } else {
    snap.nuclearChargeModel = "POINT";
  }

  // EM fields
  EMPerturbation pertCopy = pert;
  snap.eFieldAU = pertCopy.getDipoleAmp(Electric);
  snap.bFieldAU = pertCopy.getDipoleAmp(Magnetic);
  snap.londonGIAO = (wf.basisSet().basisType == COMPLEX_GIAO);
  if (snap.londonGIAO) snap.keywords = "GIAO";
  snap.timeAU = meta.timeAU;
  snap.timeStepIndex = meta.timeStepIndex;
  snap.isTDFrame = meta.isTDFrame;
  double eNorm = std::abs(snap.eFieldAU[0]) + std::abs(snap.eFieldAU[1]) + std::abs(snap.eFieldAU[2]);
  double bNorm = std::abs(snap.bFieldAU[0]) + std::abs(snap.bFieldAU[1]) + std::abs(snap.bFieldAU[2]);
  snap.hasExtFieldFrame = meta.isTDFrame || eNorm > 0.0 || bNorm > 0.0 || snap.londonGIAO;
}

/* `C` holds the spinors of the exported 1-RDM block, one per column (the MO coefficients of the state, or
 * the natural spinors of a density that was read). */
template <typename MatsT, typename IntsT>
void populateTwoCompChargeNaturalOrbitals(
    WavefunctionSnapshot &snap,
    SingleSlater<MatsT, IntsT> &ss,
    const UnfoldedBasisData &ubasis,
    const cqmatrix::Matrix<MatsT> &C) {
  // The real spatial projection below requires real-valued basis functions.
  // The native spinors and their complex 1-RDM remain available for London AOs.
  if (ss.nC != 2 || snap.londonGIAO || snap.oneRDMs.empty() || !ss.aoints_ || !ss.aoints_->overlap) return;
  const size_t NB = ss.nAlphaOrbital();
  if (NB == 0 || NB > static_cast<size_t>(std::numeric_limits<int32_t>::max()) / 2) return;
  const size_t nSpinor = 2 * NB;
  const auto &rdm1 = snap.oneRDMs[0];
  if (static_cast<size_t>(rdm1.dimension) != nSpinor ||
      nSpinor > std::numeric_limits<size_t>::max() / nSpinor ||
      rdm1.re.size() != nSpinor * nSpinor ||
      (!rdm1.im.empty() && rdm1.im.size() != rdm1.re.size())) return;

  // Build C_alpha, C_beta (NB x nSpinor, ColMajor) and spinor 1-RDM D_MO (nSpinor x nSpinor).
  std::vector<dcomplex> Ca(NB * nSpinor), Cb(NB * nSpinor), Dmo(nSpinor * nSpinor);
  for (size_t p = 0; p < nSpinor; ++p) {
    for (size_t mu = 0; mu < NB; ++mu) {
      Ca[mu + p * NB] = dcomplex(reVal(C(mu, p)), imVal(C(mu, p)));
      Cb[mu + p * NB] = dcomplex(reVal(C(NB + mu, p)), imVal(C(NB + mu, p)));
    }
    for (size_t q = 0; q < nSpinor; ++q) {
      const size_t idx = p * nSpinor + q;
      const double im = rdm1.im.empty() ? 0.0 : rdm1.im[idx];
      Dmo[p + q * nSpinor] = dcomplex(rdm1.re[idx], im);
    }
  }

  std::vector<dcomplex> tmp(NB * nSpinor), Daa(NB * NB), Dbb(NB * NB);
  blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans,
             NB, nSpinor, nSpinor, dcomplex(1.0, 0.0), Ca.data(), NB,
             Dmo.data(), nSpinor, dcomplex(0.0, 0.0), tmp.data(), NB);
  blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::ConjTrans,
             NB, NB, nSpinor, dcomplex(1.0, 0.0), tmp.data(), NB,
             Ca.data(), NB, dcomplex(0.0, 0.0), Daa.data(), NB);

  blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans,
             NB, nSpinor, nSpinor, dcomplex(1.0, 0.0), Cb.data(), NB,
             Dmo.data(), nSpinor, dcomplex(0.0, 0.0), tmp.data(), NB);
  blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::ConjTrans,
             NB, NB, nSpinor, dcomplex(1.0, 0.0), tmp.data(), NB,
             Cb.data(), NB, dcomplex(0.0, 0.0), Dbb.data(), NB);

  // Real-symmetrized spatial charge density matrix M = Re(D_aa + D_bb).
  std::vector<double> mAO(NB * NB, 0.0);
  for (size_t mu = 0; mu < NB; ++mu) {
    for (size_t nu = 0; nu < NB; ++nu) {
      const double a = std::real(Daa[mu + nu * NB] + Dbb[mu + nu * NB]);
      const double b = std::real(Daa[nu + mu * NB] + Dbb[nu + mu * NB]);
      mAO[mu + nu * NB] = 0.5 * (a + b);
    }
  }

  // Orthogonalize spatial AO overlap S -> S^{1/2}, S^{-1/2}, and diagonalize S^{1/2} M S^{1/2}.
  const auto &Sraw = ss.aoints_->overlap->matrix();
  std::vector<double> sMat(NB * NB, 0.0), sEig(NB, 0.0);
  for (size_t mu = 0; mu < NB; ++mu)
    for (size_t nu = 0; nu < NB; ++nu)
      sMat[mu + nu * NB] = 0.5 * (reVal(Sraw(mu, nu)) + reVal(Sraw(nu, mu)));
  if (HermitianEigen('V', 'U', static_cast<int>(NB), sMat.data(), static_cast<int>(NB), sEig.data())) return;
  const double cutoff = std::numeric_limits<double>::epsilon() * NB * sEig.back();
  if (!(sEig.front() > cutoff) || !std::isfinite(sEig.back())) return;

  std::vector<double> sHalf(NB * NB, 0.0), sInvHalf(NB * NB, 0.0);
  for (size_t k = 0; k < NB; ++k) {
    const double sq = std::sqrt(sEig[k]);
    const double inv = 1.0 / sq;
    for (size_t i = 0; i < NB; ++i) {
      const double vi = sMat[i + k * NB];
      for (size_t j = 0; j < NB; ++j) {
        const double vj = sMat[j + k * NB];
        sHalf[i + j * NB] += sq * vi * vj;
        sInvHalf[i + j * NB] += inv * vi * vj;
      }
    }
  }

  std::vector<double> mTmp(NB * NB, 0.0), mOrth(NB * NB, 0.0), mEig(NB, 0.0);
  blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans,
             NB, NB, NB, 1.0, sHalf.data(), NB, mAO.data(), NB, 0.0, mTmp.data(), NB);
  blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans,
             NB, NB, NB, 1.0, mTmp.data(), NB, sHalf.data(), NB, 0.0, mOrth.data(), NB);
  if (HermitianEigen('V', 'U', static_cast<int>(NB), mOrth.data(), static_cast<int>(NB), mEig.data())) return;

  std::vector<double> cNO(NB * NB, 0.0);
  blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans,
             NB, NB, NB, 1.0, sInvHalf.data(), NB, mOrth.data(), NB, 0.0, cNO.data(), NB);

  const int32_t nPrimL = snap.largePrims.nPrimitives;
  int32_t nOccNO = 0;
  double trace = 0.0;
  for (double occ : mEig) {
    if (!std::isfinite(occ) || occ < -1e-9 || occ > 2.0 + 1e-9) return;
    if (occ > 1e-12) { ++nOccNO; trace += occ; }
  }
  if (std::abs(trace - snap.nElectrons) > 1e-8 * std::max(1, snap.nElectrons)) return;

  snap.nMO = nOccNO;
  snap.nExtMO = static_cast<int32_t>(NB);
  snap.moOcc.assign(nOccNO, 0.0);
  snap.moEnergies.clear();
  snap.moSpin.assign(nOccNO, "Alpha and Beta");
  snap.moPrimRe.assign(static_cast<size_t>(nOccNO) * nPrimL, 0.0);
  snap.extMoPrimRe.assign(NB * nPrimL, 0.0);
  snap.moPrimIm.clear();
  snap.extMoPrimIm.clear();

  int32_t occOut = 0;
  for (size_t idx = 0; idx < NB; ++idx) {
    const size_t k = NB - 1 - idx;
    for (const auto &map : ubasis.aoToLarge) {
      snap.extMoPrimRe[idx * nPrimL + map.primIdx] += cNO[map.aoIdx + k * NB] * map.weight;
    }
    if (occOut < nOccNO) {
      snap.moOcc[occOut] = std::max(0.0, mEig[k]);
      std::copy_n(&snap.extMoPrimRe[idx * nPrimL], nPrimL,
                  &snap.moPrimRe[static_cast<size_t>(occOut) * nPrimL]);
      ++occOut;
    }
  }
}

template <typename MatsT, typename IntsT>
void populateTwoCompChargeNaturalOrbitals(
    WavefunctionSnapshot &snap,
    SingleSlater<MatsT, IntsT> &ss,
    const UnfoldedBasisData &ubasis) {
  populateTwoCompChargeNaturalOrbitals(snap, ss, ubasis, ss.mo[0]);
}

/* Native energy terms of a single-determinant state, from the quantities ChronusQ adds up itself:
 * SingleSlater::computeEnergy (one-body, many-body and nuclear-repulsion energies), the
 * Kohn-Sham exchange-correlation energy, the applied-field dipole term of QuantumBase::computeEnergy
 * and, when built in, the D3 dispersion energy. The manifest is withheld unless these terms add up
 * to the total energy ChronusQ reports. A state with RI/Cholesky integrals keeps its manifest when it is an SCF
 * state of one or two components (scfApproximationDeclared, set by scfEnergyManifest) or a Kohn-Sham state
 * (kohnSham), because <AIM Two-Electron Approximation> declares the approximation, which leaves the
 * two-electron term unresolved in the audit instead of failing it. It is withheld for a four-component
 * Hartree-Fock state (the (LL|SS) and (SS|SS) classes are approximated separately) and for the root of a
 * correlated calculation (its callers): an exact-integral evaluation cannot reproduce their energy. A
 * time-dependent frame has the instantaneous energy of its density (frameEnergyReason). */
template <typename MatsT, typename IntsT>
std::string nativeEnergyWithholdReason(
    const SingleSlater<MatsT, IntsT> &ss, const WavefunctionSnapshot &snap, const ExportMetadata &meta,
    bool kohnSham = false, const std::string &frameEnergyReason = {}, bool scfApproximationDeclared = false) {
  /* A time-dependent frame has the instantaneous energy of its density, which is well defined without
   * being stationary: it is described when it was recomputed at the exported density, whose natural
   * orbitals (complex: the imaginary part of the density is the induced current) the one-component
   * export carries exactly. */
  if (meta.isTDFrame) {
    if (!frameEnergyReason.empty()) return "time-dependent frame: " + frameEnergyReason;
    if (ss.nC != 1)
      return "time-dependent frame of a two- or four-component state: its spinor orbitals do not carry the complex density of the frame";
  }
  if (!meta.sourceCalculationCompleted) return "source calculation was not asserted complete";
  /* One tensor serves the Coulomb and the exchange contraction of an RI/Cholesky SCF state, and the declaration
   * says so: AIM then compares the terms it evaluates and names the approximated one. */
  if (!kohnSham && ss.aoints_ && usesApproximateTwoElectronIntegrals<IntsT>(ss.aoints_->TPI) &&
      (ss.nC == 4 || !scfApproximationDeclared))
    return "RI/Cholesky two-electron integrals: an exact-integral evaluation cannot reproduce the energy";
  if (ss.fockBuilder) {
    const auto &hamiltonian = ss.fockBuilder->hamiltonianOptions_;
    const std::string oneElectron = nonStandardOneElectronOperator(hamiltonian, snap.oneElectronOperator.present);
    if (!oneElectron.empty()) {
      std::string why = oneElectron + ": not a kinetic plus nuclear-attraction operator";
      if (hamiltonian.x2cType != X2C_TYPE::OFF && !snap.oneElectronOperator.withheldReason.empty())
        why += " (" + snap.oneElectronOperator.withheldReason + ")";
      return why;
    }
    /* X2CTYPE=SPINFREE of a four-component reference leaves x2cType at OFF (the parser resets it
     * for every four-component reference), so only the one-electron flags show the spin-free
     * operator. Its one-electron energy is not that of the Dirac operator a consumer evaluates. */
    if (ss.nC == 4) {
      const std::string spinFree = nonStandardFourComponentOneElectronOperator(hamiltonian);
      if (!spinFree.empty()) return spinFree;
    }
  }
  if (snap.londonGIAO || snap.bFieldAU[0] != 0.0 || snap.bFieldAU[1] != 0.0 || snap.bFieldAU[2] != 0.0)
    return "magnetic field or GIAO basis: the energy decomposition is not described";
  return {};
}

template <typename MatsT, typename IntsT>
NativeEnergyManifest scfEnergyManifest(
    SingleSlater<MatsT, IntsT> &ss, WavefunctionSnapshot &snap, const ExportMetadata &meta,
    const std::string &frameEnergyReason = {}) {
  recordTwoElectronApproximationProvenance<IntsT>(
      snap, ss.aoints_ ? ss.aoints_->TPI : nullptr);
  NativeEnergyManifest m;
  m.withheldReason = nativeEnergyWithholdReason(
      ss, snap, meta, dynamic_cast<KohnSham<MatsT, IntsT> *>(&ss) != nullptr, frameEnergyReason, true);
  if (!m.withheldReason.empty()) return m;
  double xc = 0.0;
  if (auto *ks = dynamic_cast<KohnSham<MatsT, IntsT> *>(&ss)) xc = ks->XCEnergy;
  std::vector<NativeEnergyTerm> parts = {
      {"nuclear_repulsion", ss.molecule().nucRepEnergy},
      {"one_electron", ss.OBEnergy},
      {"two_electron", ss.MBEnergy},
      {"exchange_correlation", xc}};
  if (ss.extraEnergy != 0.0) parts.push_back({"extra_energy", ss.extraEnergy});
  double field = 0.0;
  for (int k = 0; k < 3; ++k) field += snap.eFieldAU[k] * ss.elecDipole[k];
  if (field != 0.0) parts.push_back({"electric_field_interaction", field});
#ifdef CQ_HAS_D3
  if (ss.d3Utils) parts.push_back({"dispersion_d3", ss.d3Utils->result().energy});
#endif
  return makeNativeEnergyManifest(
      meta.isTDFrame ? "TD_FRAME_" + std::to_string(meta.timeStepIndex) : std::string("SCF"),
      parts, ss.getTotalEnergy());
}

/* The energy a time-dependent frame is exported with is the energy of the density it is exported with.
 * The single-slater object carries the energy of its last Fock build, which is not that density's: the
 * frame written after the last step has the density propagated to the end of it and the energy of the
 * step before. Re-form the Fock matrix of the density the object holds and evaluate the energy as the
 * real-time driver does at a step (the same Fock build and the same field of the frame's time).
 * Returns why the energy was not recomputed, or an empty string. */
template <typename MatsT, typename IntsT>
std::string recomputeFrameEnergy(SingleSlater<MatsT, IntsT> &ss, const EMPerturbation &pert) {
  if (MPISize(ss.comm) > 1)
    return "the energy cannot be recomputed at the exported density in an MPI run";
  if (!ss.onePDM || !ss.fockBuilder || !ss.coreH || !ss.aoints_)
    return "the density, the Fock builder or the core Hamiltonian needed to recompute the energy is not available";
  try {
    EMPerturbation frameField = pert;
    ss.formFock(frameField, false);
    ss.computeEnergy(frameField);
#ifdef CQ_HAS_D3
    if (ss.d3Utils) ss.totalEnergy += ss.d3Utils->result().energy;
#endif
  } catch (...) {
    return "the energy at the exported density could not be evaluated";
  }
  if (!std::isfinite(ss.getTotalEnergy()) || !std::isfinite(ss.OBEnergy) || !std::isfinite(ss.MBEnergy))
    return "the energy at the exported density is not finite";
  return {};
}

/* The exchange-correlation functional of a converged Kohn-Sham state (<AIM Exchange-Correlation Functional
 * Definition>), read from the objects that evaluated the energy: the libxc functionals of the in-house
 * engine, or the ExchCXX description stored by the GauXC builder. It is written for the stationary state of a
 * converged, not energy-only SCF whether or not the native energy manifest is written: the record says which
 * functional was evaluated, nothing about the one-electron operator, the integrals or the energy terms. A
 * state with an X2C or other one-electron operator, an applied field or a GIAO basis, or RI or Cholesky
 * integrals therefore carries it too; the reader finds those from the Hamiltonian, field, GIAO and
 * <AIM Two-Electron Approximation> records. The exception is a collinear state with a non-standard
 * one-electron operator: the file declares that operator only for noncollinear states (<Relativistic
 * Hamiltonian>), so the record is withheld. It is not written for a multicomponent subsystem, a correlated
 * reference or a Hartree-Fock state, which never reach this function, nor for a time-dependent frame, an
 * unconverged or skipped SCF. A definition that the probe-point check (aim_xc_definition.cxx) does not
 * reproduce is withheld with its reason. */
template <typename MatsT, typename IntsT>
void attachKohnShamFunctionalDefinition(
    WavefunctionSnapshot &snap, SingleSlater<MatsT, IntsT> &ss, const ExportMetadata &meta) {
  snap.xcDefinition = XCFunctionalDefinition{};
  auto *ks = dynamic_cast<KohnSham<MatsT, IntsT> *>(&ss);
  if (!ks || !snap.isKSDFT) return;
  auto withhold = [&snap](const std::string &why) { snap.xcDefinition.withheldReason = why; };
  if (meta.isTDFrame) return withhold("time-dependent frame: the state is not stationary");
  if (!meta.sourceCalculationCompleted || !meta.sourceCalculationConverged || meta.sourceCalculationSkipped)
    return withhold("the SCF is not a completed, converged calculation");
  /* SCF/ALG = SKIP sets energyOnly (the input never selects _SKIP_SCF): the density is the guess, not a
   * converged Kohn-Sham state, whatever the driver reports */
  if (ss.scfControls.energyOnly)
    return withhold("energy-only SCF (SCF/ALG = SKIP): the density is a guess, not a converged Kohn-Sham state");
  const bool collinear = ss.nC == 1 && !(ss.onePDM && ss.onePDM->hasXY());
  if (ss.fockBuilder) {
    const std::string operatorReason = xcDefinitionOperatorWithholdReason(
        collinear, nonStandardOneElectronOperator(ss.fockBuilder->hamiltonianOptions_));
    if (!operatorReason.empty()) return withhold(operatorReason);
  }
  XCDefinitionSource source;
  source.useGauXC = ks->intParam.useGauXC;
  source.collinear = collinear;
  source.shortName = ss.refShortName_;
  source.functionals = &ks->functionals;
  source.gauxc = ss.gauxcUtils.get();
  source.nRad = ks->intParam.nRad;
  source.nAng = ks->intParam.nAng;
  source.epsilon = ks->intParam.epsilon;
  snap.xcDefinition = buildXCFunctionalDefinition(source);
}

/* One-electron energy of a correlated root: the trace of the root's AO density with the core
 * Hamiltonian, evaluated as SingleSlater::computeEnergy does. MCWaveFunction::rdm2pdm writes the
 * root's density into the reference determinant; the reference density is restored afterwards. */
template <typename MatsT, typename IntsT>
bool correlatedOneElectronEnergy(MCWaveFunction<MatsT, IntsT> &mcwfn, size_t root, double &e1) {
  auto &ref = mcwfn.reference();
  if (!ref.coreH || !ref.onePDM || root >= mcwfn.oneRDM.size()) return false;
  const auto savedDensity = *ref.onePDM;
  mcwfn.rdm2pdm(root, 1.0, false);
  double ob = ref.template computeOBProperty<DENSITY_TYPE::SCALAR>(ref.coreH->S().pointer());
  if (ref.coreH->hasZ())
    ob += ref.template computeOBProperty<DENSITY_TYPE::MZ>(ref.coreH->Z().pointer());
  if (ref.coreH->hasXY()) {
    ob += ref.template computeOBProperty<DENSITY_TYPE::MY>(ref.coreH->Y().pointer());
    ob += ref.template computeOBProperty<DENSITY_TYPE::MX>(ref.coreH->X().pointer());
  }
  *ref.onePDM = savedDensity;
  ref.ao2orthoDen();
  e1 = 0.5 * ob;
  return std::isfinite(e1);
}

/* Native energy terms of the selected root of an MCSCF/CI calculation. The reference determinant's
 * manifest does not describe a correlated root and is replaced. The one-electron energy is evaluated
 * from the root's 1-RDM; the two-electron energy is the remainder of the root energy after the
 * nuclear repulsion and the one-electron energy, so the terms add up to the reported total by
 * construction. Withheld for applied fields and for states without a selected root. */
/* Non-mutating one-electron energy of a PostHartreeFock root, evaluated by
 * transforming the root's inactive-plus-active 1-RDM into the AO basis and
 * contracting with reference.coreH. */
template <typename MatsT, typename IntsT>
bool postHFOneElectronEnergy(PostHartreeFock<MatsT, IntsT> &posthf, size_t root, double &e1) {
  auto refPtr = posthf.reference();
  if (!refPtr || !refPtr->coreH || root >= posthf.oneRDM.size() || !posthf.oneRDM[root])
    return false;
  auto &ref = *refPtr;
  const size_t nAO = ref.nAlphaOrbital() * ref.nC;
  const size_t fourCompOffset = (ref.nC == 4) ? ref.nAlphaOrbital() * 2u : 0u;
  const size_t nCoreO = posthf.corrSpace.nFCore + posthf.corrSpace.nInact;
  const size_t nCorrO = posthf.corrSpace.nCorrO;
  if (nAO == 0u || fourCompOffset + nCoreO + nCorrO > nAO ||
      posthf.oneRDM[root]->dimension() != nCorrO)
    return false;
  const double fc = (ref.nC == 1) ? 2.0 : 1.0;
  cqmatrix::Matrix<MatsT> tmpPDM(nAO);
  tmpPDM.clear();
  for (size_t i = fourCompOffset; i < fourCompOffset + nCoreO; ++i)
    tmpPDM(i, i) = MatsT(fc);
  /* PostHartreeFock::rdm2pdm places the conjugate of the MO-basis 1-RDM (SetMat 'R') before the
   * transformation to the AO basis; the density the host builds from a root is
   * C conj(oneRDM) C^H. For a real 1-RDM the conjugate changes nothing; for a complex spinor
   * 1-RDM, without it the manifest holds the one-electron energy of the transposed density
   * instead of the host's, 1e-6 to 1e-4 Eh for the Al 6-31G four-component DAS-RASCI roots (the
   * serial and parallel runs of one input differed by up to 1.2e-4 Eh, and agree to 3e-11 Eh with
   * it). */
  for (size_t p = 0; p < nCorrO; ++p)
    for (size_t q = 0; q < nCorrO; ++q)
      tmpPDM(fourCompOffset + nCoreO + p, fourCompOffset + nCoreO + q) =
          conjVal((*posthf.oneRDM[root])(p, q));
  tmpPDM = tmpPDM.transform('C', ref.mo[0].pointer(), nAO, nAO);

  const size_t hDim = ref.coreH->S().dimension();
  const size_t hSize = hDim * hDim;
  double ob = 0.0;
  if (ref.nC == 1) {
    if (hDim != nAO) return false;
    ob = OperatorTrace(hSize, tmpPDM.pointer(), ref.coreH->S().pointer());
  } else {
    const auto spinPDM = tmpPDM.template spinScatter<MatsT>();
    if (spinPDM.S().dimension() != hDim) return false;
    ob = OperatorTrace(hSize, spinPDM.S().pointer(), ref.coreH->S().pointer());
    if (ref.coreH->hasZ())
      ob += OperatorTrace(hSize, spinPDM.Z().pointer(), ref.coreH->Z().pointer());
    if (ref.coreH->hasXY()) {
      ob += OperatorTrace(hSize, spinPDM.Y().pointer(), ref.coreH->Y().pointer());
      ob += OperatorTrace(hSize, spinPDM.X().pointer(), ref.coreH->X().pointer());
    }
  }
  e1 = 0.5 * ob;
  return std::isfinite(e1);
}

template <typename MatsT, typename IntsT>
void attachPostHFEnergyManifest(
    WavefunctionSnapshot &snap, PostHartreeFock<MatsT, IntsT> &posthf, const ExportMetadata &meta,
    const std::string &densityKind) {
  auto refPtr = posthf.reference();
  if (!refPtr) return;
  auto &reference = *refPtr;
  recordTwoElectronApproximationProvenance<IntsT>(
      snap, reference.aoints_ ? reference.aoints_->TPI : nullptr);
  snap.nativeEnergy = NativeEnergyManifest{};
  auto withhold = [&snap, &reference](const std::string &why) {
    withholdCorrelatedEnergyManifest<IntsT>(
        snap, reference.aoints_ ? reference.aoints_->TPI : nullptr, why);
  };
  if (const std::string why = nativeEnergyWithholdReason(reference, snap, meta); !why.empty())
    return withhold(why);
  if (!meta.sourceCalculationConverged)
    return withhold("source CI calculation did not report convergence");
  if (snap.selectedStateId < 0 ||
      static_cast<size_t>(snap.selectedStateId) >= posthf.StateEnergy.size())
    return withhold("no selected root with a reported energy");
  if (snap.hasExtFieldFrame)
    return withhold("applied field: the energy decomposition is not exported");
  const size_t root = static_cast<size_t>(snap.selectedStateId);
  double e1 = 0.0;
  if (!postHFOneElectronEnergy(posthf, root, e1))
    return withhold("the one-electron energy of the selected root could not be evaluated");
  const double total = posthf.StateEnergy.at(root);
  const double nuclear = reference.molecule().nucRepEnergy;
  snap.nativeEnergy = makeNativeEnergyManifest(
      densityKind + "_ROOT_" + std::to_string(root),
      {{"nuclear_repulsion", nuclear},
       {"one_electron", e1},
       {"two_electron", total - nuclear - e1},
       {"exchange_correlation", 0.0}},
      total);
}

template <typename MatsT, typename IntsT>
void attachCorrelatedEnergyManifest(
    WavefunctionSnapshot &snap, MCWaveFunction<MatsT, IntsT> &mcwfn, const ExportMetadata &meta,
    const std::string &densityKind) {
  auto &reference = mcwfn.reference();
  recordTwoElectronApproximationProvenance<IntsT>(
      snap, reference.aoints_ ? reference.aoints_->TPI : nullptr);
  snap.nativeEnergy = NativeEnergyManifest{};
  auto withhold = [&snap, &reference](const std::string &why) {
    withholdCorrelatedEnergyManifest<IntsT>(
        snap, reference.aoints_ ? reference.aoints_->TPI : nullptr, why);
  };
  if (const std::string why = nativeEnergyWithholdReason(reference, snap, meta); !why.empty())
    return withhold(why);
  if (snap.selectedStateId < 0 || !mcwfn.StateEnergy ||
      static_cast<size_t>(snap.selectedStateId) >= mcwfn.StateEnergy->size())
    return withhold("no selected root with a reported energy");
  if (snap.hasExtFieldFrame || mcwfn.EFieldNuc != 0.0)
    return withhold("applied field: the energy decomposition is not exported");
  const size_t root = static_cast<size_t>(snap.selectedStateId);
  double e1 = 0.0;
  if (!correlatedOneElectronEnergy(mcwfn, root, e1))
    return withhold("the one-electron energy of the selected root could not be evaluated");
  const double total = mcwfn.StateEnergy->at(root);
  const double nuclear = reference.molecule().nucRepEnergy;
  snap.nativeEnergy = makeNativeEnergyManifest(
      densityKind + "_ROOT_" + std::to_string(root),
      {{"nuclear_repulsion", nuclear},
       {"one_electron", e1},
       {"two_electron", total - nuclear - e1},
       {"exchange_correlation", 0.0}},
      total);
}

/* Large and small alpha/beta components of spinor `s` of the snapshot, from the coefficients of its
 * AO rows. coefficient(row) is the coefficient of AO row `row` in the ChronusQ layout of a spinor:
 * 2c = [alpha NB | beta NB]; 4c = [large alpha NB | small alpha NB | large beta NB | small beta NB].
 * The small components follow from the restricted kinetic balance. */
template <typename MatsT, typename Coefficient>
void fillSpinorComponents(
    WavefunctionSnapshot &snap, const UnfoldedBasisData &ubasis, int nC, size_t NB, int32_t s,
    const Coefficient &coefficient) {
  const int32_t nPrimL = snap.largePrims.nPrimitives;
  const int32_t nPrimS = snap.smallPrims.nPrimitives;
  const double inv2c = 1.0 / (2.0 * snap.speedOfLightAU);

  // Large alpha/beta rows: 2c = [0..NB-1], [NB..2NB-1]; 4c = [0..NB-1], [2NB..3NB-1]
  const size_t laRowOff = 0;
  const size_t lbRowOff = (nC == 4) ? (2 * NB) : NB;
  for (const auto &map : ubasis.aoToLarge) {
    const MatsT ca = coefficient(laRowOff + map.aoIdx);
    const MatsT cb = coefficient(lbRowOff + map.aoIdx);
    double *dst = &snap.largeAlphaBetaReIm[(static_cast<size_t>(s) * nPrimL + map.primIdx) * 4];
    dst[0] += reVal(ca) * map.weight;
    dst[1] += imVal(ca) * map.weight;
    dst[2] += reVal(cb) * map.weight;
    dst[3] += imVal(cb) * map.weight;
  }

  // 4c Small alpha/beta via RKB sigma.p/(2c):
  // psi_S_a = (-i/2c)[d_z chi^Sa + (d_x - i d_y) chi^Sb]
  // psi_S_b = (-i/2c)[(d_x + i d_y) chi^Sa - d_z chi^Sb]
  if (nC == 4 && nPrimS > 0) {
    std::vector<double> csaRe(nPrimL, 0.0), csaIm(nPrimL, 0.0);
    std::vector<double> csbRe(nPrimL, 0.0), csbIm(nPrimL, 0.0);
    for (const auto &map : ubasis.aoToLarge) {
      const MatsT csa = coefficient(NB + map.aoIdx);
      const MatsT csb = coefficient(3 * NB + map.aoIdx);
      csaRe[map.primIdx] += reVal(csa) * map.weight;
      csaIm[map.primIdx] += imVal(csa) * map.weight;
      csbRe[map.primIdx] += reVal(csb) * map.weight;
      csbIm[map.primIdx] += imVal(csb) * map.weight;
    }
    for (const auto &d : ubasis.rkbDerivs) {
      const double A = csaRe[d.largeIdx] * d.coeff * inv2c;
      const double B = csaIm[d.largeIdx] * d.coeff * inv2c;
      const double E = csbRe[d.largeIdx] * d.coeff * inv2c;
      const double F = csbIm[d.largeIdx] * d.coeff * inv2c;
      double *dst = &snap.smallAlphaBetaReIm[(static_cast<size_t>(s) * nPrimS + d.smallIdx) * 4];
      if (d.axis == 0) {
        // (-i)(E+iF) -> S_a; (-i)(A+iB) -> S_b
        dst[0] +=  F; dst[1] += -E;
        dst[2] +=  B; dst[3] += -A;
      } else if (d.axis == 1) {
        // (-)(E+iF) -> S_a; (+)(A+iB) -> S_b
        dst[0] += -E; dst[1] += -F;
        dst[2] +=  A; dst[3] +=  B;
      } else {
        // (-i)(A+iB) -> S_a; (+i)(E+iF) -> S_b
        dst[0] +=  B; dst[1] += -A;
        dst[2] += -F; dst[3] +=  E;
      }
    }
  }
}

/* ---------------------------------------------------------------------------------------------
 * A density that was read and never solved for.
 *
 * SCF/ALG=SKIP with SCF/GUESS=READDEN loads the AO density and runs no iteration. The orbital
 * optimizer forms no orbitals for a density guess (OrbitalOptimizerNew::run skips formDensity at
 * iteration 0), so the orbital arrays of the wavefunction are only allocated, never filled, and
 * the usual exporters would write them. The state is exported as what it is: the natural orbitals
 * of the density that was read, with the eigenvalues of that density as occupations. They
 * reproduce the density, and with it the energies ChronusQ evaluated from it (the one-electron
 * energy to 1e-13 Eh for one component, to 3e-9 Eh for four: the stored four-component density is
 * idempotent only to 1e-10 in its metric, and the occupations above 1 that this leaves are
 * clamped to 1). They are not canonical orbitals, so no orbital energies are written (the
 * spinor energies of a two- or four-component file are zeros, which the format cannot omit), and
 * the state carries no pair density because nothing establishes one for a density that was not
 * solved for.
 *
 * The occupations are never scaled to the electron count of the molecule. A density projected
 * from another basis does not hold that many electrons (its trace in the new basis is not the
 * electron count), and AIM refuses a file whose occupations disagree with <Number of Electrons>
 * (aim_wfx_parse.c) or whose spinor 1-RDM trace does (aim_wfx_4c.c). Such a state is withheld,
 * with the reason on stderr, instead of being written as a file that the reader rejects.
 * ------------------------------------------------------------------------------------------- */
constexpr double kDensityOnlyScalarElectronTolerance = 1.0e-3;  // |sum(occupations) - N|, scalar layout
constexpr double kDensityOnlySpinorElectronTolerance = 1.0e-8;  // relative, spinor layout (1-RDM trace)
constexpr double kDensityOnlyOccupationFloor = 1.0e-12;
constexpr double kFrameElectronTolerance = 1.0e-8;     // relative, electrons held by the density of a time-dependent frame
constexpr double kFrameOccupationTolerance = 1.0e-8;   // |occupation - 2|, an occupied natural orbital of a determinant

template <typename MatsT, typename IntsT>
inline MatsT densityScalar(const IntsT &x) {
  if constexpr (std::is_same_v<MatsT, dcomplex>) return dcomplex(reVal(x), imVal(x));
  else return static_cast<MatsT>(reVal(x));
}

/* The metric of the ChronusQ orbital space of `ss`: S for one component, S (+) S for two, and
 * S (+) T/(2c^2) (+) S (+) T/(2c^2) for the large and small alpha and beta blocks of four (the
 * metric PostHartreeFock::pdm2rdm transforms with). */
template <typename MatsT, typename IntsT>
bool buildOrbitalMetric(SingleSlater<MatsT, IntsT> &ss, std::vector<MatsT> &metric) {
  const size_t NB = ss.nAlphaOrbital();
  const size_t nC = static_cast<size_t>(ss.nC);
  if (!ss.aoints_ || !ss.aoints_->overlap || (nC == 4 && !ss.aoints_->kinetic) ||
      (nC != 1 && nC != 2 && nC != 4) || NB == 0u ||
      NB > static_cast<size_t>(std::numeric_limits<int>::max()) / nC)
    return false;
  const size_t dim = nC * NB;
  metric.assign(dim * dim, MatsT(0.0));
  const auto &S = ss.aoints_->overlap->matrix();
  if (S.dimension() != NB) return false;
  auto put = [&](size_t offset, const cqmatrix::Matrix<IntsT> &block, double scale) {
    for (size_t nu = 0; nu < NB; ++nu)
      for (size_t mu = 0; mu < NB; ++mu)
        metric[(offset + mu) + (offset + nu) * dim] = scale * densityScalar<MatsT>(block(mu, nu));
  };
  put(0, S, 1.0);
  if (nC == 2) put(NB, S, 1.0);
  if (nC == 4) {
    const auto &T = ss.aoints_->kinetic->matrix();
    if (T.dimension() != NB) return false;
    const double c = SpeedOfLight();
    put(NB, T, 1.0 / (2.0 * c * c));
    put(2 * NB, S, 1.0);
    put(3 * NB, T, 1.0 / (2.0 * c * c));
  }
  return true;
}

template <typename MatsT, typename IntsT>
void populateDensityOnlySingleSlater(
    WavefunctionSnapshot &snap,
    SingleSlater<MatsT, IntsT> &ss,
    const ExportMetadata &meta,
    const UnfoldedBasisData &ubasis) {
  const size_t NB = ss.nAlphaOrbital();
  const size_t nC = static_cast<size_t>(ss.nC);
  const size_t dim = nC * NB;
  const int32_t nPrimL = snap.largePrims.nPrimitives;
  const int32_t nPrimS = snap.smallPrims.nPrimitives;

  auto withhold = [&snap](const std::string &why) {
    snap.basisExportValid = false;
    std::fprintf(stderr,
        "[AIM] density read with SCF/ALG=SKIP not exported (natural orbitals unavailable): %s\n",
        why.c_str());
  };
  if (!ubasis.valid || NB == 0u || nPrimL <= 0 || snap.londonGIAO || !ss.onePDM)
    return withhold("the unrolled basis or the AO density needed to form the natural orbitals is not available");
  if (ss.nC == 1 && !ss.iCS && !ss.onePDM->hasZ())
    return withhold("an unrestricted density without its spin component");

  std::vector<MatsT> metric;
  if (!buildOrbitalMetric(ss, metric)) return withhold("the orbital metric could not be built");

  std::string why;
  auto naturalOrbitals = [&](const std::vector<MatsT> &density, double maxOccupation,
                             const std::vector<MatsT> &channelMetric, size_t channelDim,
                             DensityNaturalOrbitals<MatsT> &result) {
    if (makeDensityNaturalOrbitals<MatsT>(channelDim, channelMetric, density, maxOccupation, result, &why))
      return true;
    if (result.minEigenvalue != 0.0 || result.maxEigenvalue != 0.0) {
      char range[128];
      std::snprintf(range, sizeof(range), " (eigenvalues from %.6e to %.10f, maximum occupation %g)",
                    result.minEigenvalue, result.maxEigenvalue, maxOccupation);
      why += range;
    }
    withhold(why);
    return false;
  };
  auto electronCountMatches = [&](double held, const char *what) {
    const bool spinor = nC > 1u;
    const double tolerance = spinor
        ? kDensityOnlySpinorElectronTolerance * std::max(1.0, static_cast<double>(snap.nElectrons))
        : kDensityOnlyScalarElectronTolerance;
    if (std::abs(held - static_cast<double>(snap.nElectrons)) <= tolerance) return true;
    char text[256];
    std::snprintf(text, sizeof(text),
                  "the %s holds %.10f electrons and the molecule has %d (a density projected from another basis or "
                  "converted from another reference does not keep the electron count); the reader enforces %.1e",
                  what, held, static_cast<int>(snap.nElectrons), tolerance);
    withhold(text);
    return false;
  };

  /* The first `keep` natural orbitals of `no`, taken from AO rows firstRow..firstRow+NB-1, as
   * orbitals firstOut.. of the scalar primary block (coefficients on the unrolled large primitives). */
  auto scalarCoefficients = [&](const DensityNaturalOrbitals<MatsT> &no, size_t keep, size_t firstRow,
                                size_t firstOut) {
    for (size_t k = 0; k < keep; ++k)
      for (const auto &map : ubasis.aoToLarge) {
        const MatsT c = no.coefficients[(firstRow + static_cast<size_t>(map.aoIdx)) + k * dim];
        snap.moPrimRe[(firstOut + k) * static_cast<size_t>(nPrimL) + map.primIdx] += reVal(c) * map.weight;
        if (snap.isComplex)
          snap.moPrimIm[(firstOut + k) * static_cast<size_t>(nPrimL) + map.primIdx] += imVal(c) * map.weight;
      }
  };
  auto occupiedCount = [](const DensityNaturalOrbitals<MatsT> &no) {
    size_t keep = 0;
    while (keep < no.occupations.size() && no.occupations[keep] > kDensityOnlyOccupationFloor) ++keep;
    return keep;
  };

  std::shared_ptr<cqmatrix::Matrix<MatsT>> twoComponentOrbitals;
  if (nC == 1u) {
    const auto &Ds = ss.onePDM->S();
    if (Ds.dimension() != NB) return withhold("the AO density and the basis disagree in dimension");
    std::vector<MatsT> total(NB * NB), alpha(NB * NB), beta(NB * NB);
    for (size_t nu = 0; nu < NB; ++nu)
      for (size_t mu = 0; mu < NB; ++mu) {
        const MatsT d = Ds(mu, nu);
        total[mu + nu * NB] = d;
        if (!ss.iCS) {
          const MatsT z = ss.onePDM->Z()(mu, nu);
          alpha[mu + nu * NB] = MatsT(0.5) * (d + z);
          beta[mu + nu * NB] = MatsT(0.5) * (d - z);
        }
      }
    if (ss.iCS) {
      DensityNaturalOrbitals<MatsT> no;
      if (!naturalOrbitals(total, 2.0, metric, NB, no)) return;
      if (!electronCountMatches(no.trace, "restricted density")) return;
      const size_t keep = occupiedCount(no);
      if (keep == 0u) return withhold("the density holds no occupied natural orbital");
      snap.nMO = static_cast<int32_t>(keep);
      snap.nExtMO = static_cast<int32_t>(NB);
      snap.moOcc.assign(no.occupations.begin(), no.occupations.begin() + static_cast<std::ptrdiff_t>(keep));
      snap.moEnergies.clear();
      snap.moSpin.assign(keep, "Alpha and Beta");
      snap.moPrimRe.assign(keep * static_cast<size_t>(nPrimL), 0.0);
      snap.moPrimIm.clear();
      if (snap.isComplex) snap.moPrimIm.assign(keep * static_cast<size_t>(nPrimL), 0.0);
      scalarCoefficients(no, keep, 0u, 0u);
    } else {
      DensityNaturalOrbitals<MatsT> noAlpha, noBeta;
      if (!naturalOrbitals(alpha, 1.0, metric, NB, noAlpha) || !naturalOrbitals(beta, 1.0, metric, NB, noBeta))
        return;
      if (!electronCountMatches(noAlpha.trace + noBeta.trace, "unrestricted density")) return;
      const size_t keepA = occupiedCount(noAlpha), keepB = occupiedCount(noBeta);
      if (keepA + keepB == 0u) return withhold("the density holds no occupied natural orbital");
      snap.nMO = static_cast<int32_t>(keepA + keepB);
      snap.nExtMO = static_cast<int32_t>(2u * NB);
      snap.moOcc.assign(keepA + keepB, 0.0);
      std::copy(noAlpha.occupations.begin(), noAlpha.occupations.begin() + static_cast<std::ptrdiff_t>(keepA),
                snap.moOcc.begin());
      std::copy(noBeta.occupations.begin(), noBeta.occupations.begin() + static_cast<std::ptrdiff_t>(keepB),
                snap.moOcc.begin() + static_cast<std::ptrdiff_t>(keepA));
      snap.moEnergies.clear();
      snap.moSpin.assign(keepA, "Alpha");
      snap.moSpin.insert(snap.moSpin.end(), keepB, "Beta");
      snap.moPrimRe.assign((keepA + keepB) * static_cast<size_t>(nPrimL), 0.0);
      snap.moPrimIm.clear();
      if (snap.isComplex) snap.moPrimIm.assign((keepA + keepB) * static_cast<size_t>(nPrimL), 0.0);
      scalarCoefficients(noAlpha, keepA, 0u, 0u);
      scalarCoefficients(noBeta, keepB, 0u, keepA);
    }
    clearIfZero(snap.moPrimIm);
  } else {
    /* Two- and four-component: the spinors of the state are the natural spinors of the full
     * spinor density, at most one electron each. */
    const auto gathered = ss.onePDM->template spinGather<MatsT>();
    if (gathered.dimension() != dim) return withhold("the AO density and the basis disagree in dimension");
    std::vector<MatsT> density(dim * dim);
    for (size_t nu = 0; nu < dim; ++nu)
      for (size_t mu = 0; mu < dim; ++mu) density[mu + nu * dim] = gathered(mu, nu);
    DensityNaturalOrbitals<MatsT> no;
    if (!naturalOrbitals(density, 1.0, metric, dim, no)) return;
    if (!electronCountMatches(no.trace, nC == 2u ? "two-component spinor density" : "four-component spinor density"))
      return;

    const size_t nSpinor = 2u * NB;
    snap.nSpinors = static_cast<int32_t>(nSpinor);
    snap.nKramersPairs = static_cast<int32_t>(nSpinor / 2u);
    snap.pairIndex0.resize(nSpinor);
    snap.kramersPartner.resize(nSpinor);
    snap.spinorEnergies.assign(nSpinor, 0.0);
    snap.spinorOcc.assign(nSpinor, 0.0);
    snap.shellClass.assign(nSpinor, 0);
    snap.largeAlphaBetaReIm.assign(nSpinor * static_cast<size_t>(nPrimL) * 4u, 0.0);
    if (nC == 4u && nPrimS > 0)
      snap.smallAlphaBetaReIm.assign(nSpinor * static_cast<size_t>(nPrimS) * 4u, 0.0);
    for (size_t s = 0; s < nSpinor; ++s) {
      snap.pairIndex0[s] = static_cast<int32_t>(s / 2u);
      snap.kramersPartner[s] = (s % 2u == 0u) ? 1 : -1;
      snap.spinorOcc[s] = no.occupations[s];
      fillSpinorComponents<MatsT>(snap, ubasis, ss.nC, NB, static_cast<int32_t>(s),
                                  [&](size_t row) { return no.coefficients[row + s * dim]; });
    }
    /* Four components: the spinors beyond the first 2NB would be the negative-energy continuum. A
     * density that reaches there is not an electronic density of the no-pair state. */
    for (size_t s = nSpinor; s < no.occupations.size(); ++s)
      if (no.occupations[s] > kDensityOnlyOccupationFloor)
        return withhold("the density holds occupation beyond the first 2NB natural spinors");

    RDM1Block rdm1;
    rdm1.stateIndex0 = 0;
    rdm1.stateId = 0;
    rdm1.kind = meta.densityKind.empty() ? "SCF" : meta.densityKind;
    rdm1.spinComponent = "spinor";
    rdm1.dimension = static_cast<int32_t>(nSpinor);
    rdm1.re.assign(nSpinor * nSpinor, 0.0);
    rdm1.im.assign(nSpinor * nSpinor, 0.0);
    for (size_t p = 0; p < nSpinor; ++p) rdm1.re[p * nSpinor + p] = snap.spinorOcc[p];
    snap.oneRDMs.push_back(std::move(rdm1));

    if (nC == 2u) {
      twoComponentOrbitals = std::make_shared<cqmatrix::Matrix<MatsT>>(dim);
      for (size_t q = 0; q < dim; ++q)
        for (size_t p = 0; p < dim; ++p) (*twoComponentOrbitals)(p, q) = no.coefficients[p + q * dim];
    }
  }

  /* Nothing here establishes a pair density: the occupations are fractional in general, and a
   * determinant would be a claim about a state that was not solved for. */
  snap.pairUnavailable = true;
  appendPrimaryStateIdentity(snap, meta, ss.getTotalEnergy());
  const auto primary = std::find_if(snap.stateIdentities.begin(), snap.stateIdentities.end(),
      [](const StateIdentityRecord &entry) { return entry.stateId == 0; });
  if (primary != snap.stateIdentities.end())
    appendDataStatus(*primary, "density natural orbitals; no orbital energies");
  snap.nativeEnergy = scfEnergyManifest(ss, snap, meta);
  if (nC == 2u && twoComponentOrbitals)
    populateTwoCompChargeNaturalOrbitals(snap, ss, ubasis, *twoComponentOrbitals);
}

template <typename MatsT, typename IntsT>
void populateSingleSlaterTyped(
    WavefunctionSnapshot &snap,
    SingleSlater<MatsT, IntsT> &ss,
    const EMPerturbation &pert,
    const ExportMetadata &meta, bool projectCharge = true) {
  bool finiteNuc = false;
  bool isKS = false;
  std::string relHam = "NONE";
  if (dynamic_cast<KohnSham<MatsT, IntsT> *>(&ss) != nullptr) isKS = true;

  HamiltonianOptions hopts;
  if (ss.fockBuilder) {
    hopts = ss.fockBuilder->hamiltonianOptions_;
    finiteNuc = hopts.finiteWidthNuc;
  }
  if (hopts.dksType != DKS_TYPE::OFF) isKS = true;
  snap.isKSDFT = isKS;
  snap.pairUnavailable = isKS;

  snap.nativeOperator = NativeOperatorRecord{};
  if (ss.nC == 4) {
    const FourComponentOperator op = describeFourComponentOperator(hopts);
    relHam = op.label;
    snap.nativeOperator = op.record;
    if (op.record.present && ss.aoints_ && usesApproximateTwoElectronIntegrals<IntsT>(ss.aoints_->TPI)) {
      snap.nativeOperator = NativeOperatorRecord{};
      snap.nativeOperator.withheldReason =
          "RI/Cholesky two-electron integrals: the operator is not evaluated exactly";
    }
  } else if (ss.nC == 2) {
    relHam = (hopts.x2cType != X2C_TYPE::OFF) ? "2C-X2C" : "2C-GHF";
    snap.nativeOperator.withheldReason = "two-component state: no integral-class description";
  } else {
    snap.nativeOperator.withheldReason = "nonrelativistic Coulomb operator";
  }
  snap.relHamiltonian = relHam;
  if (meta.methodName.empty()) {
    snap.methodName = ss.refShortName_.empty() ? (isKS ? "KS" : "SCF") : ss.refShortName_;
  }

  fillGeometryAndFields(snap, ss, pert, finiteNuc, meta);

  /* The X2C one-electron operator, named by what the SCF used (a label cannot tell the variants apart). */
  if (hopts.x2cType != X2C_TYPE::OFF)
    snap.oneElectronOperator =
        describeX2COneElectronOperator(hopts, static_cast<int>(ss.nC), snap.nuclearChargeModel, snap.speedOfLightAU);

  /* The electronic subsystem of a multicomponent state is exported through this function too, and its frame is not the
   * state's: its Fock matrix needs the other species, and the manifest of the state is withheld (below). Its frames
   * are exported as they were, and so are the frames of a two- or four-component state, whose spinor orbitals are not
   * the natural orbitals of the density of the frame. */
  const bool neoSubsystem = ss.fockBuilder && dynamic_cast<NEOFockBase<MatsT, IntsT> *>(ss.fockBuilder.get()) != nullptr;
  const bool exactFrame = meta.isTDFrame && !neoSubsystem && ss.nC == 1;

  /* A time-dependent frame is described by the energy of the density it is exported with. */
  std::string frameEnergyReason;
  if (exactFrame) frameEnergyReason = recomputeFrameEnergy(ss, pert);
  const double stateEnergy = frameEnergyReason.empty() ? ss.getTotalEnergy()
                                                       : std::numeric_limits<double>::quiet_NaN();

  const UnfoldedBasisData ubasis = unfoldBasis(ss.molecule(), ss.basisSet(), ss.nC == 4);
  snap.largePrims = ubasis.largePrims;
  snap.smallPrims = ubasis.smallPrims;
  snap.largeShells = ubasis.largeShells;
  if (ss.nC == 4 && !snap.smallPrims.centerIndex0.empty())
    snap.smallBasisProvenance = "RKB_DERIVATIVE_GENERATED_FROM_ELECTRONIC_LARGE_BASIS";
  snap.basisExportValid = ubasis.valid;

  const size_t NB = ss.nAlphaOrbital();
  const int32_t nPrimL = snap.largePrims.nPrimitives;
  const int32_t nPrimS = snap.smallPrims.nPrimitives;
  snap.isComplex = std::is_same_v<MatsT, dcomplex>;

  /* SCF/ALG=SKIP on a density guess: there are no orbitals to export, only the density. */
  if (meta.sourceCalculationSkipped && !meta.isTDFrame && singleSlaterScfSkippedOnDensityGuess(ss)) {
    populateDensityOnlySingleSlater(snap, ss, meta, ubasis);
    return;
  }

  if (ss.nC == 1) {
    const int32_t nOccTotal = ss.iCS ? static_cast<int32_t>(ss.nOA)
                                     : static_cast<int32_t>(ss.nOA + ss.nOB);
    const int32_t nAllMO = ss.iCS ? static_cast<int32_t>(NB) : static_cast<int32_t>(2 * NB);
    const int32_t useMO = (meta.isTDFrame) ? nAllMO : nOccTotal;
    const bool rhfDeterminant = std::is_same_v<MatsT, double> && !meta.isTDFrame &&
        ss.iCS && !isKS && dynamic_cast<HartreeFock<MatsT, IntsT> *>(&ss) != nullptr;
    snap.nMO = useMO;
    snap.nExtMO = nAllMO;
    snap.moOcc.assign(useMO, 0.0);
    snap.moEnergies.assign(useMO, 0.0);
    snap.moSpin.resize(useMO);
    snap.moPrimRe.assign(static_cast<size_t>(useMO) * nPrimL, 0.0);
    if (snap.isComplex)
      snap.moPrimIm.assign(static_cast<size_t>(useMO) * nPrimL, 0.0);

    auto appendMOBlock = [&](int32_t moOutOff, const cqmatrix::Matrix<MatsT> &moMat,
                             const double *eps, int32_t count, double occVal, const std::string &spinLabel) {
      for (int32_t m = 0; m < count; ++m) {
        int32_t dst = moOutOff + m;
        snap.moOcc[dst] = occVal;
        snap.moEnergies[dst] = eps ? eps[m] : 0.0;
        snap.moSpin[dst] = spinLabel;
        for (const auto &map : ubasis.aoToLarge) {
          const MatsT c = moMat(map.aoIdx, m);
          snap.moPrimRe[static_cast<size_t>(dst) * nPrimL + map.primIdx] += reVal(c) * map.weight;
          if (snap.isComplex)
            snap.moPrimIm[static_cast<size_t>(dst) * nPrimL + map.primIdx] += imVal(c) * map.weight;
        }
      }
    };

    if (ss.iCS && exactFrame) {
      /* The density of a frame is complex Hermitian: the induced current is its imaginary part, and it enters
       * the exchange energy. The orbitals of the frame are therefore the natural orbitals of that density,
       * complex, with its occupations: they carry the whole of it (a determinant that the propagation keeps has
       * its occupied natural orbitals at 2), where the orbitals of the initial state with the diagonal of the
       * density in them carry only a part of it. */
      auto withholdFrame = [&snap](const std::string &why) {
        snap.basisExportValid = false;
        std::fprintf(stderr, "[AIM] time-dependent frame not exported (natural orbitals unavailable): %s\n",
                     why.c_str());
      };
      std::vector<MatsT> metric;
      std::string why;
      if (!ubasis.valid || NB == 0u || nPrimL <= 0 || !ss.onePDM || ss.onePDM->S().dimension() != NB ||
          !buildOrbitalMetric(ss, metric)) {
        withholdFrame("the unrolled basis, the AO density or the orbital metric is not available");
      } else {
        const auto &Ds = ss.onePDM->S();
        std::vector<MatsT> total(NB * NB);
        for (size_t nu = 0; nu < NB; ++nu)
          for (size_t mu = 0; mu < NB; ++mu) total[mu + nu * NB] = Ds(mu, nu);
        DensityNaturalOrbitals<MatsT> no;
        if (!makeDensityNaturalOrbitals<MatsT>(NB, metric, total, 2.0, no, &why)) {
          withholdFrame(why);
        } else if (std::abs(no.trace - static_cast<double>(snap.nElectrons)) >
                   kFrameElectronTolerance * std::max(1.0, static_cast<double>(snap.nElectrons))) {
          char text[192];
          std::snprintf(text, sizeof(text), "the density holds %.12f electrons and the molecule has %d",
                        no.trace, static_cast<int>(snap.nElectrons));
          withholdFrame(text);
        } else {
          size_t keep = 0;
          while (keep < no.occupations.size() && no.occupations[keep] > kDensityOnlyOccupationFloor) ++keep;
          if (keep == 0u) {
            withholdFrame("the density holds no occupied natural orbital");
          } else {
            snap.nMO = static_cast<int32_t>(keep);
            snap.nExtMO = static_cast<int32_t>(NB);
            snap.moOcc.assign(no.occupations.begin(), no.occupations.begin() + static_cast<std::ptrdiff_t>(keep));
            snap.moEnergies.clear();
            snap.moSpin.assign(keep, "Alpha and Beta");
            snap.moPrimRe.assign(keep * static_cast<size_t>(nPrimL), 0.0);
            snap.moPrimIm.clear();
            if (snap.isComplex) snap.moPrimIm.assign(keep * static_cast<size_t>(nPrimL), 0.0);
            for (size_t k = 0; k < keep; ++k)
              for (const auto &map : ubasis.aoToLarge) {
                const MatsT c = no.coefficients[static_cast<size_t>(map.aoIdx) + k * NB];
                snap.moPrimRe[k * static_cast<size_t>(nPrimL) + map.primIdx] += reVal(c) * map.weight;
                if (snap.isComplex)
                  snap.moPrimIm[k * static_cast<size_t>(nPrimL) + map.primIdx] += imVal(c) * map.weight;
              }
            /* A determinant has every occupation 0 or 2. The propagation of a determinant keeps it one, and
             * a density that has stopped being one is no determinant: its pair density is not established. */
            for (size_t k = 0; k < keep; ++k)
              if (std::abs(no.occupations[k] - 2.0) > kFrameOccupationTolerance) snap.pairUnavailable = true;
          }
        }
      }
    } else if (ss.iCS) {
      appendMOBlock(0, ss.mo[0], ss.eps1, useMO, 2.0, "Alpha and Beta");
      bool fullRHFOrbitalMapValid = rhfDeterminant && ubasis.valid && NB > 0u && nPrimL > 0 &&
          NB <= std::numeric_limits<size_t>::max() / static_cast<size_t>(nPrimL);
      if (fullRHFOrbitalMapValid) {
        snap.extMoPrimRe.assign(NB * static_cast<size_t>(nPrimL), 0.0);
        for (size_t mo = 0; mo < NB; ++mo)
          for (const auto &map : ubasis.aoToLarge) {
            if (map.aoIdx < 0 || static_cast<size_t>(map.aoIdx) >= NB || map.primIdx < 0 ||
                map.primIdx >= nPrimL || !std::isfinite(map.weight)) {
              fullRHFOrbitalMapValid = false;
              break;
            }
            const double coefficient = reVal(ss.mo[0](static_cast<size_t>(map.aoIdx), mo));
            if (!std::isfinite(coefficient)) {
              fullRHFOrbitalMapValid = false;
              break;
            }
            snap.extMoPrimRe[mo * static_cast<size_t>(nPrimL) +
                             static_cast<size_t>(map.primIdx)] += coefficient * map.weight;
          }
        for (double coefficient : snap.extMoPrimRe)
          if (!std::isfinite(coefficient)) fullRHFOrbitalMapValid = false;
        for (size_t mo = 0; fullRHFOrbitalMapValid && mo < static_cast<size_t>(useMO); ++mo)
          for (int32_t primitive = 0; primitive < nPrimL; ++primitive)
            if (!pairReconstructionClose(
                    snap.moPrimRe[mo * static_cast<size_t>(nPrimL) + static_cast<size_t>(primitive)],
                    snap.extMoPrimRe[mo * static_cast<size_t>(nPrimL) + static_cast<size_t>(primitive)])) {
              fullRHFOrbitalMapValid = false;
              break;
            }
      }
      if (rhfDeterminant && !fullRHFOrbitalMapValid) {
        snap.rhfDeterminant1RdmUnavailableReason =
            "the complete RHF MO-to-primitive map was incomplete, non-finite, or inconsistent with the occupied WFX orbitals";
        snap.rhfDeterminant2RdmUnavailableReason =
            "the determinant-factorized 2-RDM was withheld because the complete RHF orbital map was not verified";
      }
      if (meta.isTDFrame) {
        for (int32_t m = 0; m < useMO; ++m) snap.moOcc[m] = 0.0;
        // Compute time-dependent 1-RDM in MO basis: D_MO = C^dagger S D_AO S C
        const size_t nB = NB;
        cqmatrix::Matrix<MatsT> DMO(nB), tmp1(nB), tmp2(nB);
        const auto &S = ss.aoints_->overlap->matrix();
        blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans,
                   nB, nB, nB, MatsT(1.), ss.onePDM->S().pointer(), nB,
                   S.pointer(), nB, MatsT(0.), tmp1.pointer(), nB);
        blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans,
                   nB, nB, nB, MatsT(1.), S.pointer(), nB,
                   tmp1.pointer(), nB, MatsT(0.), tmp2.pointer(), nB);
        DMO = tmp2.transform('N', ss.mo[0].pointer(), nB, nB);
        RDM1Block blk;
        blk.stateIndex0 = 0;
        blk.stateId = 0;
        blk.kind = meta.densityKind.empty() ? "TD" : meta.densityKind;
        blk.spinComponent = "spin_summed";
        blk.dimension = useMO;
        blk.re.resize(nB * nB);
        if (snap.isComplex) blk.im.resize(nB * nB);
        for (size_t p = 0; p < nB; ++p) {
          snap.moOcc[p] = std::real(DMO(p, p));
          for (size_t q = 0; q < nB; ++q) {
            blk.re[p * nB + q] = std::real(DMO(p, q));
            if (snap.isComplex) blk.im[p * nB + q] = std::imag(DMO(p, q));
          }
        }
        snap.oneRDMs.push_back(std::move(blk));
      }
    } else if (meta.isTDFrame) {
      snap.pairUnavailable = true;
      if (!ubasis.valid || NB == 0u || nPrimL <= 0 ||
          NB > std::numeric_limits<size_t>::max() / NB ||
          !ss.onePDM || !ss.aoints_ || !ss.aoints_->overlap ||
          ss.onePDM->S().nRows() != NB ||
          ss.aoints_->overlap->matrix().nRows() != NB ||
          (ss.onePDM->hasZ() && ss.onePDM->Z().nRows() != NB)) {
        snap.basisExportValid = false;
      } else {
        const auto &S = ss.aoints_->overlap->matrix();
        const auto &PS = ss.onePDM->S();
        const bool hasZ = ss.onePDM->hasZ();
        std::vector<dcomplex> overlapAO(NB * NB, 0.0);
        std::vector<dcomplex> pAlphaAO(NB * NB, 0.0);
        std::vector<dcomplex> pBetaAO(NB * NB, 0.0);
        for (size_t nu = 0; nu < NB; ++nu) {
          for (size_t mu = 0; mu < NB; ++mu) {
            const size_t idx = mu + nu * NB;
            overlapAO[idx] = dcomplex(reVal(S(mu, nu)), imVal(S(mu, nu)));
            const dcomplex pS(reVal(PS(mu, nu)), imVal(PS(mu, nu)));
            const dcomplex pZ = hasZ
                ? dcomplex(reVal(ss.onePDM->Z()(mu, nu)), imVal(ss.onePDM->Z()(mu, nu)))
                : dcomplex(0.0, 0.0);
            pAlphaAO[idx] = 0.5 * (pS + pZ);
            pBetaAO[idx] = 0.5 * (pS - pZ);
          }
        }
        std::vector<double> occA, occB;
        std::vector<dcomplex> cAlphaNO, cBetaNO;
        if (!makeUnrestrictedTDChannelNaturalOrbitals(
                NB, static_cast<double>(ss.nOA), overlapAO, pAlphaAO, occA, cAlphaNO) ||
            !makeUnrestrictedTDChannelNaturalOrbitals(
                NB, static_cast<double>(ss.nOB), overlapAO, pBetaAO, occB, cBetaNO)) {
          snap.basisExportValid = false;
        } else {
          const size_t nKeepA = occA.size();
          const size_t nKeepB = occB.size();
          const size_t nKeep = nKeepA + nKeepB;
          snap.nMO = static_cast<int32_t>(nKeep);
          snap.moOcc.assign(nKeep, 0.0);
          snap.moEnergies.clear();
          snap.moSpin.resize(nKeep);
          snap.moPrimRe.assign(nKeep * static_cast<size_t>(nPrimL), 0.0);
          snap.moPrimIm.assign(nKeep * static_cast<size_t>(nPrimL), 0.0);
          auto emitChannelNO = [&](size_t moOutOff, const std::vector<double> &occ,
                                   const std::vector<dcomplex> &cNO, const std::string &spinLabel) {
            for (size_t m = 0; m < occ.size(); ++m) {
              const size_t dst = moOutOff + m;
              snap.moOcc[dst] = occ[m];
              snap.moSpin[dst] = spinLabel;
              for (const auto &map : ubasis.aoToLarge) {
                const dcomplex c = cNO[map.aoIdx + m * NB] * map.weight;
                snap.moPrimRe[dst * static_cast<size_t>(nPrimL) + map.primIdx] += std::real(c);
                snap.moPrimIm[dst * static_cast<size_t>(nPrimL) + map.primIdx] += std::imag(c);
              }
            }
          };
          emitChannelNO(0u, occA, cAlphaNO, "Alpha");
          emitChannelNO(nKeepA, occB, cBetaNO, "Beta");
        }
      }
    } else {
      int32_t nA = static_cast<int32_t>(ss.nOA);
      int32_t nB = static_cast<int32_t>(ss.nOB);
      appendMOBlock(0, ss.mo[0], ss.eps1, nA, 1.0, "Alpha");
      appendMOBlock(nA, ss.mo[1], ss.eps2, nB, 1.0, "Beta");
    }
    clearIfZero(snap.moPrimIm);
    appendPrimaryStateIdentity(snap, meta, stateEnergy);
    snap.nativeEnergy = scfEnergyManifest(ss, snap, meta, frameEnergyReason);
    auto primaryState = std::find_if(
        snap.stateIdentities.begin(), snap.stateIdentities.end(),
        [](const StateIdentityRecord &entry) { return entry.stateId == 0; });
    if (rhfDeterminant && primaryState != snap.stateIdentities.end()) {
      primaryState->densityKind = "HF_DETERMINANT";
      if (!meta.sourceCalculationCompleted) {
        snap.rhfDeterminant1RdmUnavailableReason =
            "the source SCF was not marked complete; exact determinant data were withheld";
        snap.rhfDeterminant2RdmUnavailableReason =
            "the rank-2 tensor requires a completed and converged source SCF";
      } else if (!meta.sourceCalculationConverged) {
        snap.rhfDeterminant1RdmUnavailableReason =
            "ChronusQ did not report native SCF convergence; exact determinant data were withheld";
        snap.rhfDeterminant2RdmUnavailableReason =
            "the rank-2 tensor requires a solved and converged RHF determinant";
      } else if (snap.nAlpha != snap.nBeta || snap.nAlpha != static_cast<int32_t>(ss.nOA) ||
                 snap.nElectrons != 2 * snap.nAlpha || snap.nMO != snap.nAlpha ||
                 snap.nExtMO != static_cast<int32_t>(NB)) {
        snap.rhfDeterminant1RdmUnavailableReason =
            "the native restricted-HF spin counts, occupations, or full orbital dimension did not match";
        snap.rhfDeterminant2RdmUnavailableReason =
            "the full-space pair tensor was withheld because the RHF determinant occupation map was inconsistent";
      } else if (snap.rhfDeterminant1RdmUnavailableReason.empty()) {
        const size_t dim = NB;
        if (!ubasis.valid || dim == 0u ||
            dim > std::numeric_limits<size_t>::max() / static_cast<size_t>(nPrimL) ||
            snap.extMoPrimRe.size() != dim * static_cast<size_t>(nPrimL) ||
            !ss.onePDM || !ss.aoints_ || !ss.aoints_->overlap ||
            ss.onePDM->S().nRows() != dim ||
            ss.aoints_->overlap->matrix().nRows() != dim ||
            ss.mo[0].nRows() != dim) {
          snap.rhfDeterminant1RdmUnavailableReason =
              "the native AO density, overlap, coefficient matrix, or primitive map had incompatible dimensions";
          snap.rhfDeterminant2RdmUnavailableReason =
              "the full-space pair tensor was withheld because the native RHF 1-RDM basis was not verified";
        } else {
          const auto &overlap = ss.aoints_->overlap->matrix();
          const auto &densityAO = ss.onePDM->S();
          bool validDensity = true;
          for (size_t p = 0; p < dim && validDensity; ++p)
            for (size_t q = 0; q < dim && validDensity; ++q) {
              double metricOverlap = 0.0;
              for (size_t mu = 0; mu < dim; ++mu) {
                const double cMuP = reVal(ss.mo[0](mu, p));
                if (!std::isfinite(cMuP)) { validDensity = false; break; }
                for (size_t nu = 0; nu < dim; ++nu) {
                  const double sMuNu = reVal(overlap(mu, nu));
                  const double cNuQ = reVal(ss.mo[0](nu, q));
                  if (!std::isfinite(sMuNu) || !std::isfinite(cNuQ)) {
                    validDensity = false;
                    break;
                  }
                  metricOverlap += cMuP * sMuNu * cNuQ;
                }
              }
              if (!pairReconstructionClose(metricOverlap, p == q ? 1.0 : 0.0))
                validDensity = false;
            }

          cqmatrix::Matrix<MatsT> dmo(dim), tmp1(dim), tmp2(dim);
          const MatsT *densityData = densityAO.pointer();
          const auto *overlapData = overlap.pointer();
          blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans,
                     dim, dim, dim, MatsT(1.), densityData, dim, overlapData, dim,
                     MatsT(0.), tmp1.pointer(), dim);
          blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans,
                     dim, dim, dim, MatsT(1.), overlapData, dim, tmp1.pointer(), dim,
                     MatsT(0.), tmp2.pointer(), dim);
          dmo = tmp2.transform('N', ss.mo[0].pointer(), dim, dim);

          RDM1Block rdm1;
          rdm1.stateIndex0 = 0;
          rdm1.stateId = 0;
          rdm1.kind = "HF_DETERMINANT";
          rdm1.spinComponent = "spin_summed";
          rdm1.dimension = static_cast<int32_t>(dim);
          rdm1.re.resize(dim * dim);
          for (size_t p = 0; p < dim; ++p)
            for (size_t q = 0; q < dim; ++q)
              rdm1.re[p * dim + q] = reVal(dmo(p, q));

          double trace = 0.0;
          for (size_t p = 0; p < dim; ++p) {
            for (size_t q = 0; q < dim; ++q) {
              const double value = rdm1.re[p * dim + q];
              const double expected = p == q && p < static_cast<size_t>(snap.nAlpha) ? 2.0 : 0.0;
              if (!std::isfinite(value) ||
                  !pairReconstructionClose(value, expected) ||
                  !pairReconstructionClose(value, rdm1.re[q * dim + p])) {
                validDensity = false;
                break;
              }
              if (p == q) trace += value;
            }
            if (!validDensity) break;
          }
          if (!pairReconstructionClose(trace, static_cast<double>(snap.nElectrons)))
            validDensity = false;
          for (size_t p = 0; p < dim && validDensity; ++p)
            for (size_t q = 0; q < dim && validDensity; ++q) {
              double square = 0.0;
              for (size_t r = 0; r < dim; ++r)
                square += rdm1.re[p * dim + r] * rdm1.re[r * dim + q];
              if (!pairReconstructionClose(square, 2.0 * rdm1.re[p * dim + q]))
                validDensity = false;
            }

          if (!validDensity) {
            snap.rhfDeterminant1RdmUnavailableReason =
                "the native RHF density failed MO orthonormality, Hermiticity, occupation-spectrum, trace, or idempotency checks";
            snap.rhfDeterminant2RdmUnavailableReason =
                "the determinant-factorized 2-RDM was withheld because its matching native 1-RDM was not verified";
          } else {
            snap.oneRDMs.push_back(rdm1);
            if (dim > std::numeric_limits<size_t>::max() / dim ||
                dim * dim > std::numeric_limits<size_t>::max() / (dim * dim)) {
              snap.rhfDeterminant2RdmUnavailableReason =
                  "the full-space RHF pair tensor dimensions overflow the host address range";
            } else {
              const size_t n2 = dim * dim;
              const size_t n4 = n2 * n2;
              constexpr size_t maxRHFPairTensorElements = 16u * 1024u * 1024u;
              if (n4 > maxRHFPairTensorElements) {
                snap.rhfDeterminant2RdmUnavailableReason =
                    "the full-space RHF pair tensor exceeds the configured 128 MiB export limit";
              } else {
                RDM2Block pair;
                pair.stateIndex0 = 0;
                pair.stateId = 0;
                pair.kind = "HF_DETERMINANT";
                pair.basisScope = "full_space";
                pair.spinComponent = "spin_summed";
                pair.nActive = static_cast<int32_t>(dim);
                pair.re.resize(n4);
                for (size_t p = 0; p < dim; ++p)
                  for (size_t q = 0; q < dim; ++q)
                    for (size_t r = 0; r < dim; ++r)
                      for (size_t s = 0; s < dim; ++s) {
                        const size_t index = (((p * dim + q) * dim + r) * dim) + s;
                        pair.re[index] = rdm1.re[p * dim + q] * rdm1.re[r * dim + s] -
                            0.5 * rdm1.re[p * dim + s] * rdm1.re[r * dim + q];
                      }
                snap.twoRDMs.push_back(std::move(pair));
              }
            }
          }
        }
      }
      if (!snap.rhfDeterminant1RdmUnavailableReason.empty() &&
          snap.rhfDeterminant2RdmUnavailableReason.empty())
        snap.rhfDeterminant2RdmUnavailableReason =
            "the full-space pair tensor requires a matching verified RHF determinant 1-RDM";
    } else if (!meta.isTDFrame) {
      const bool openShellHF = std::is_same_v<MatsT, double> && !ss.iCS && !isKS &&
          dynamic_cast<HartreeFock<MatsT, IntsT> *>(&ss) != nullptr;
      if (!meta.sourceCalculationCompleted || !meta.sourceCalculationConverged) {
        snap.pairUnavailable = true;
        snap.rhfDeterminant1RdmUnavailableReason =
            "the source SCF did not complete and converge; determinant pair data are unavailable";
      } else if (openShellHF) {
        snap.rhfDeterminant1RdmUnavailableReason =
            "exact open-shell UHF/ROHF determinant exchange is carried by the spin-labeled Alpha/Beta primary orbitals rather than a spin-summed rank-2 archive tensor";
      } else {
        snap.rhfDeterminant1RdmUnavailableReason =
            "exact determinant RDM export currently supports only real restricted closed-shell Hartree-Fock states";
      }
      snap.rhfDeterminant2RdmUnavailableReason = snap.rhfDeterminant1RdmUnavailableReason;
    }
    return;
  }

  // 2c or 4c spinor SingleSlater
  const size_t fourCompOff = (ss.nC == 4) ? (2 * NB) : 0;
  const int32_t nElecMO = static_cast<int32_t>(2 * NB);
  snap.nSpinors = nElecMO;
  snap.nKramersPairs = nElecMO / 2;
  snap.pairIndex0.resize(nElecMO);
  snap.kramersPartner.resize(nElecMO);
  snap.spinorEnergies.resize(nElecMO);
  snap.spinorOcc.resize(nElecMO, 0.0);
  snap.shellClass.resize(nElecMO, 0);
  snap.largeAlphaBetaReIm.assign(static_cast<size_t>(nElecMO) * nPrimL * 4, 0.0);
  if (ss.nC == 4 && nPrimS > 0)
    snap.smallAlphaBetaReIm.assign(static_cast<size_t>(nElecMO) * nPrimS * 4, 0.0);

  for (int32_t s = 0; s < nElecMO; ++s) {
    const size_t col = fourCompOff + static_cast<size_t>(s);
    snap.pairIndex0[s] = s / 2;
    snap.kramersPartner[s] = (s % 2 == 0) ? 1 : -1;
    snap.spinorEnergies[s] = ss.eps1 ? ss.eps1[col] : 0.0;
    snap.spinorOcc[s] = (static_cast<size_t>(s) < ss.nO) ? 1.0 : 0.0;
    fillSpinorComponents<MatsT>(snap, ubasis, ss.nC, NB, s,
                                [&](size_t row) { return ss.mo[0](row, col); });
  }

  RDM1Block rdm1;
  rdm1.stateIndex0 = 0;
  rdm1.stateId = 0;
  rdm1.kind = meta.densityKind.empty() ? "SCF" : meta.densityKind;
  rdm1.spinComponent = "spinor";
  rdm1.dimension = nElecMO;
  rdm1.re.assign(static_cast<size_t>(nElecMO) * nElecMO, 0.0);
  rdm1.im.assign(static_cast<size_t>(nElecMO) * nElecMO, 0.0);

  if (meta.isTDFrame && ss.nC == 2) {
    const size_t nAO = 2 * NB;
    cqmatrix::Matrix<MatsT> S2c(nAO);
    S2c.clear();
    SetMat('N', NB, NB, MatsT(1.), ss.aoints_->overlap->matrix().pointer(), NB, S2c.pointer(), nAO);
    SetMat('N', NB, NB, MatsT(1.), ss.aoints_->overlap->matrix().pointer(), NB,
           S2c.pointer() + nAO * NB + NB, nAO);
    auto dAO = ss.onePDM->template spinGather<MatsT>();
    cqmatrix::Matrix<MatsT> tmp1(nAO), tmp2(nAO), dMO(nAO);
    blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans,
               nAO, nAO, nAO, MatsT(1.), dAO.pointer(), nAO, S2c.pointer(), nAO,
               MatsT(0.), tmp1.pointer(), nAO);
    blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans,
               nAO, nAO, nAO, MatsT(1.), S2c.pointer(), nAO, tmp1.pointer(), nAO,
               MatsT(0.), tmp2.pointer(), nAO);
    dMO = tmp2.transform('N', ss.mo[0].pointer(), nAO, nAO);
    for (int32_t p = 0; p < nElecMO; ++p) {
      snap.spinorOcc[p] = std::real(dMO(p, p));
      for (int32_t q = 0; q < nElecMO; ++q) {
        rdm1.re[static_cast<size_t>(p) * nElecMO + q] = reVal(dMO(p, q));
        rdm1.im[static_cast<size_t>(p) * nElecMO + q] = imVal(dMO(p, q));
      }
    }
  } else {
    for (int32_t p = 0; p < nElecMO; ++p)
      rdm1.re[static_cast<size_t>(p) * nElecMO + p] = snap.spinorOcc[p];
  }
  snap.oneRDMs.push_back(std::move(rdm1));
  if (!meta.isTDFrame && (!meta.sourceCalculationCompleted || !meta.sourceCalculationConverged))
    snap.pairUnavailable = true;
  appendPrimaryStateIdentity(snap, meta, stateEnergy);
  snap.nativeEnergy = scfEnergyManifest(ss, snap, meta, frameEnergyReason);
  if (projectCharge && ss.nC == 2) populateTwoCompChargeNaturalOrbitals(snap, ss, ubasis);
}

template <typename MatsT, typename IntsT>
void populateMCWaveFunctionTyped(
    WavefunctionSnapshot &snap,
    MCWaveFunction<MatsT, IntsT> &mcwfn,
    const EMPerturbation &pert,
    const ExportMetadata &meta,
    std::vector<dcomplex> *eActiveRotationOut = nullptr) {
  if (eActiveRotationOut) eActiveRotationOut->clear();
  ExportMetadata refMeta = meta;
  if (refMeta.methodName.empty()) {
    if (mcwfn.MOPartition.scheme == GAS) refMeta.methodName = "GASSCF";
    else if (mcwfn.MOPartition.scheme == RAS) refMeta.methodName = "RASSCF";
    else refMeta.methodName = "CASSCF";
  }
  populateSingleSlaterTyped(snap, mcwfn.reference(), pert, refMeta, false);
  snap.isKSDFT = false;
  snap.pairUnavailable = false;
  snap.oneRDMs.clear();
  snap.twoRDMs.clear();
  snap.stateIdentities.clear();

  const auto &mopart = mcwfn.MOPartition;
  const int32_t nCorrO = static_cast<int32_t>(mopart.nCorrO);
  const int32_t nInact = static_cast<int32_t>(mopart.nInact + mopart.nFCore);
  const int32_t nElecMO = static_cast<int32_t>(mopart.nElecMO);
  const double fc = (mcwfn.getnC() == 1) ? 2.0 : 1.0;
  const double expectedActiveElectrons = snap.nElectrons - fc * static_cast<double>(nInact);
  snap.nFixedInactiveOrbitals = nInact >= 0 &&
      nCorrO >= 0 && nInact <= nElecMO && nCorrO <= nElecMO - nInact
      ? nInact : -1;

  if (mopart.scheme == GAS && !mopart.gasSpaces.empty()) {
    snap.gasSpaces.clear();
    for (const auto &g : mopart.gasSpaces) {
      snap.gasSpaces.push_back({
        static_cast<int32_t>(g.nOrbitals),
        static_cast<int32_t>(g.minElec),
        static_cast<int32_t>(g.maxElec)});
    }
  }

  snap.nRoots = static_cast<int32_t>(mcwfn.NStates);
  snap.nActive = nCorrO;
  snap.activeIndices0.resize(nCorrO);
  for (int32_t t = 0; t < nCorrO; ++t) snap.activeIndices0[t] = nInact + t;
  snap.stateAverage = mcwfn.StateAverage;
  snap.saWeights = mcwfn.SAWeight;

  // For 1c MCWaveFunction, also emit extended MO coefficients across all nElecMO orbitals
  if (mcwfn.getnC() == 1) {
    auto &ss = mcwfn.reference();
    const UnfoldedBasisData ubasis = unfoldBasis(ss.molecule(), ss.basisSet(), false);
    const int32_t nPrimL = snap.largePrims.nPrimitives;
    snap.nExtMO = nElecMO;
    snap.extMoPrimRe.assign(static_cast<size_t>(nElecMO) * nPrimL, 0.0);
    if (snap.isComplex) {
      snap.extMoPrimIm.assign(static_cast<size_t>(nElecMO) * nPrimL, 0.0);
    }
    for (int32_t m = 0; m < nElecMO; ++m) {
      for (const auto &map : ubasis.aoToLarge) {
        const MatsT c = ss.mo[0](map.aoIdx, m);
        snap.extMoPrimRe[static_cast<size_t>(m) * nPrimL + map.primIdx] += reVal(c) * map.weight;
        if (snap.isComplex)
          snap.extMoPrimIm[static_cast<size_t>(m) * nPrimL + map.primIdx] += imVal(c) * map.weight;
      }
    }
    clearIfZero(snap.extMoPrimIm);
    if (meta.sourceCalculationCompleted && meta.selectedRoot >= 0) {
      if (static_cast<size_t>(meta.selectedRoot) < mcwfn.oneRDM.size()) {
        const auto status = populateScalarNaturalOrbitalPayload(
            snap, ss, nInact, nCorrO, nElecMO,
            mcwfn.oneRDM[static_cast<size_t>(meta.selectedRoot)],
            eActiveRotationOut);
        if (status == ScalarNaturalOrbitalExportStatus::invalid)
          snap.basisExportValid = false;
      } else {
        // A selected correlated scalar state must not silently fall back to
        // the reference determinant when its selected spatial 1-RDM is absent.
        snap.basisExportValid = false;
      }
    }
  } else {
    // Update spinor occupations from state 0 1-RDM
    for (int32_t s = 0; s < nElecMO; ++s) {
      if (s < nInact) snap.spinorOcc[s] = 1.0;
      else if (s < nInact + nCorrO && !mcwfn.oneRDM.empty())
        snap.spinorOcc[s] = std::real(mcwfn.oneRDM[0](s - nInact, s - nInact));
      else snap.spinorOcc[s] = 0.0;
    }
  }

  const std::string kind = correlatedDensityKind(meta);
  const size_t nExtractRoots = std::max({mcwfn.NStates, mcwfn.oneRDM.size(), mcwfn.twoRDMs.size()});
  for (size_t st = 0; st < nExtractRoots; ++st) {
    const bool hasOneRDM = meta.sourceCalculationCompleted && st < mcwfn.oneRDM.size();
    const bool hasTwoRDM = meta.sourceCalculationCompleted && st < mcwfn.twoRDMs.size() &&
        static_cast<bool>(mcwfn.twoRDMs[st]);
    bool validOneRDM = false;
    if (hasOneRDM) {
      RDM1Block r1;
      r1.stateIndex0 = static_cast<int32_t>(st);
      r1.stateId = static_cast<int64_t>(st);
      r1.kind = kind;
      r1.spinComponent = snap.isSpinor ? "spinor" : "spin_summed";
      r1.dimension = nElecMO;
      r1.re.assign(static_cast<size_t>(nElecMO) * nElecMO, 0.0);
      if (snap.isSpinor || snap.isComplex)
        r1.im.assign(static_cast<size_t>(nElecMO) * nElecMO, 0.0);
      for (int32_t i = 0; i < nInact; ++i)
        r1.re[static_cast<size_t>(i) * nElecMO + i] = fc;
      for (int32_t p = 0; p < nCorrO; ++p) {
        for (int32_t q = 0; q < nCorrO; ++q) {
          const MatsT v = mcwfn.oneRDM[st](p, q);
          const size_t gp = static_cast<size_t>(nInact + p);
          const size_t gq = static_cast<size_t>(nInact + q);
          r1.re[gp * nElecMO + gq] = reVal(v);
          if (!r1.im.empty()) r1.im[gp * nElecMO + gq] = imVal(v);
        }
      }
      double activeElectrons = 0.0;
      validOneRDM = validateStateOneRDM(
          r1, snap.nElectrons, expectedActiveElectrons, snap.activeIndices0, activeElectrons);
      if (validOneRDM) snap.oneRDMs.push_back(std::move(r1));
    }

    if (hasTwoRDM) {
      RDM2Block r2;
      r2.stateIndex0 = static_cast<int32_t>(st);
      r2.stateId = static_cast<int64_t>(st);
      r2.kind = kind;
      r2.spinComponent = snap.isSpinor ? "spinor" : "spin_summed";
      r2.nActive = nCorrO;
      const size_t n = static_cast<size_t>(nCorrO);
      if (n == 0 || n > std::numeric_limits<size_t>::max() / n ||
          n * n > std::numeric_limits<size_t>::max() / (n * n)) continue;
      const size_t n4 = n * n * n * n;
      r2.re.resize(n4);
      if (snap.isSpinor || snap.isComplex) r2.im.resize(n4);
      const auto &T = *mcwfn.twoRDMs[st];
      for (int32_t p = 0; p < nCorrO; ++p)
        for (int32_t q = 0; q < nCorrO; ++q)
          for (int32_t r = 0; r < nCorrO; ++r)
            for (int32_t s = 0; s < nCorrO; ++s) {
              const size_t idx = (((static_cast<size_t>(p) * nCorrO + q) * nCorrO + r) * nCorrO) + s;
              const MatsT v = T(p, q, r, s);
              r2.re[idx] = reVal(v);
              if (!r2.im.empty()) r2.im[idx] = imVal(v);
            }
      if (validateStateTwoRDM(r2, expectedActiveElectrons))
        snap.twoRDMs.push_back(std::move(r2));
    }

  }
  const std::vector<double> *energies = mcwfn.StateEnergy.get();
  rebuildCorrelatedStateCatalog(snap, meta, kind, mcwfn.NStates, energies,
                                mcwfn.SAWeight, mcwfn.StateAverage,
                                mcwfn.SSqState, mcwfn.SExpectState);
  attachCorrelatedEnergyManifest(snap, mcwfn, meta, kind);
  /* finalizeStateRdmLinks verifies the retained MO map and the exact
   * inactive-plus-active reconstruction before publishing pair availability. */
  if (mcwfn.getnC() == 2) {
    auto &ss = mcwfn.reference();
    const UnfoldedBasisData ubasis = unfoldBasis(ss.molecule(), ss.basisSet(), false);
    populateTwoCompChargeNaturalOrbitals(snap, ss, ubasis);
  }
}

template <typename MatsT, typename IntsT>
void populatePostHFTyped(
    WavefunctionSnapshot &snap,
    PostHartreeFock<MatsT, IntsT> &posthf,
    const EMPerturbation &pert,
    const ExportMetadata &meta) {
  ExportMetadata refMeta = meta;
  if (refMeta.methodName.empty())
    refMeta.methodName = !posthf.corrSpace.gasSpaces.empty() ? "GASSCF" : "CI";
  populateSingleSlaterTyped(snap, *posthf.reference(), pert, refMeta, false);
  snap.isKSDFT = false;
  snap.pairUnavailable = false;
  snap.oneRDMs.clear();
  snap.twoRDMs.clear();
  snap.stateIdentities.clear();

  const auto &corrS = posthf.corrSpace;
  const int32_t nCorrO = static_cast<int32_t>(corrS.nCorrO);
  const int32_t nInact = static_cast<int32_t>(corrS.nInact + corrS.nFCore);
  const int32_t nElecMO = static_cast<int32_t>(corrS.nElecMO);
  const double coreOccupancy = snap.isSpinor ? 1.0 : 2.0;
  const double expectedActiveElectrons = snap.nElectrons - coreOccupancy * static_cast<double>(nInact);
  snap.nFixedInactiveOrbitals = nInact >= 0 &&
      nCorrO >= 0 && nInact <= nElecMO && nCorrO <= nElecMO - nInact
      ? nInact : -1;

  if (!corrS.gasSpaces.empty()) {
    snap.gasSpaces.clear();
    for (const auto &g : corrS.gasSpaces) {
      snap.gasSpaces.push_back({
        static_cast<int32_t>(g.nOrbitals),
        static_cast<int32_t>(g.minOcc),
        static_cast<int32_t>(g.maxOcc)});
    }
  }

  snap.nRoots = static_cast<int32_t>(posthf.NStates);
  snap.nActive = nCorrO;
  snap.activeIndices0.resize(nCorrO);
  for (int32_t t = 0; t < nCorrO; ++t) snap.activeIndices0[t] = nInact + t;
  snap.stateAverage = posthf.StateAverage;
  snap.saWeights = posthf.SAWeight;

  if (posthf.reference() && posthf.reference()->nC == 1 && nElecMO > 0) {
    auto &ss = *posthf.reference();
    const UnfoldedBasisData ubasis = unfoldBasis(ss.molecule(), ss.basisSet(), false);
    const int32_t nPrimL = snap.largePrims.nPrimitives;
    if (nPrimL > 0 && static_cast<size_t>(nElecMO) <=
            std::numeric_limits<size_t>::max() / static_cast<size_t>(nPrimL)) {
      snap.nExtMO = nElecMO;
      snap.extMoPrimRe.assign(static_cast<size_t>(nElecMO) * nPrimL, 0.0);
      if (snap.isComplex)
        snap.extMoPrimIm.assign(static_cast<size_t>(nElecMO) * nPrimL, 0.0);
      for (int32_t m = 0; m < nElecMO; ++m)
        for (const auto &map : ubasis.aoToLarge) {
          const MatsT coefficient = ss.mo[0](map.aoIdx, m);
          const size_t index = static_cast<size_t>(m) * nPrimL + map.primIdx;
          snap.extMoPrimRe[index] += reVal(coefficient) * map.weight;
          if (snap.isComplex)
            snap.extMoPrimIm[index] += imVal(coefficient) * map.weight;
        }
      clearIfZero(snap.extMoPrimIm);
      if (meta.sourceCalculationCompleted && meta.selectedRoot >= 0) {
        if (static_cast<size_t>(meta.selectedRoot) < posthf.oneRDM.size() &&
            posthf.oneRDM[static_cast<size_t>(meta.selectedRoot)]) {
          const auto status = populateScalarNaturalOrbitalPayload(
              snap, ss, nInact, nCorrO, nElecMO,
              *posthf.oneRDM[static_cast<size_t>(meta.selectedRoot)]);
          if (status == ScalarNaturalOrbitalExportStatus::invalid)
            snap.basisExportValid = false;
        } else {
          // Keep the primary basis unavailable rather than presenting the
          // ROHF/UHF reference determinant as the selected correlated state.
          snap.basisExportValid = false;
        }
      }
    }
  }

  for (int32_t s = 0; s < nElecMO; ++s) {
    if (s < nInact) snap.spinorOcc[s] = 1.0;
    else if (s < nInact + nCorrO && !posthf.oneRDM.empty() && posthf.oneRDM[0])
      snap.spinorOcc[s] = std::real((*posthf.oneRDM[0])(s - nInact, s - nInact));
    else snap.spinorOcc[s] = 0.0;
  }

  const std::string kind = correlatedDensityKind(meta);
  const size_t nExtractRoots = std::max({posthf.NStates, posthf.oneRDM.size(), posthf.twoRDMs.size()});
  for (size_t st = 0; st < nExtractRoots; ++st) {
    const bool hasOneRDM = meta.sourceCalculationCompleted && st < posthf.oneRDM.size() &&
        static_cast<bool>(posthf.oneRDM[st]);
    const bool hasTwoRDM = meta.sourceCalculationCompleted && st < posthf.twoRDMs.size() &&
        static_cast<bool>(posthf.twoRDMs[st]);
    bool validOneRDM = false;
    if (hasOneRDM) {
      RDM1Block r1;
      r1.stateIndex0 = static_cast<int32_t>(st);
      r1.stateId = static_cast<int64_t>(st);
      r1.kind = kind;
      r1.spinComponent = snap.isSpinor ? "spinor" : "spin_summed";
      r1.dimension = nElecMO;
      r1.re.assign(static_cast<size_t>(nElecMO) * nElecMO, 0.0);
      r1.im.assign(static_cast<size_t>(nElecMO) * nElecMO, 0.0);
      for (int32_t i = 0; i < nInact; ++i)
        r1.re[static_cast<size_t>(i) * nElecMO + i] = snap.isSpinor ? 1.0 : 2.0;
      for (int32_t p = 0; p < nCorrO; ++p)
        for (int32_t q = 0; q < nCorrO; ++q) {
          const MatsT v = (*posthf.oneRDM[st])(p, q);
          const size_t gp = static_cast<size_t>(nInact + p);
          const size_t gq = static_cast<size_t>(nInact + q);
          r1.re[gp * nElecMO + gq] = reVal(v);
          r1.im[gp * nElecMO + gq] = imVal(v);
        }
      double activeElectrons = 0.0;
      validOneRDM = validateStateOneRDM(
          r1, snap.nElectrons, expectedActiveElectrons, snap.activeIndices0, activeElectrons);
      if (validOneRDM) snap.oneRDMs.push_back(std::move(r1));
    }

    if (hasTwoRDM && nCorrO > 0) {
      RDM2Block r2;
      r2.stateIndex0 = static_cast<int32_t>(st);
      r2.stateId = static_cast<int64_t>(st);
      r2.kind = kind;
      r2.spinComponent = snap.isSpinor ? "spinor" : "spin_summed";
      r2.nActive = nCorrO;
      const size_t n = static_cast<size_t>(nCorrO);
      if (n > std::numeric_limits<size_t>::max() / n ||
          n * n > std::numeric_limits<size_t>::max() / (n * n)) continue;
      const size_t n4 = n * n * n * n;
      r2.re.resize(n4);
      r2.im.resize(n4);
      const auto &T = *posthf.twoRDMs[st];
      for (int32_t p = 0; p < nCorrO; ++p)
        for (int32_t q = 0; q < nCorrO; ++q)
          for (int32_t r = 0; r < nCorrO; ++r)
            for (int32_t s = 0; s < nCorrO; ++s) {
              const size_t idx = (((static_cast<size_t>(p) * nCorrO + q) * nCorrO + r) * nCorrO) + s;
              const MatsT v = T(p, q, r, s);
              r2.re[idx] = reVal(v);
              r2.im[idx] = imVal(v);
            }
      if (validateStateTwoRDM(r2, expectedActiveElectrons))
        snap.twoRDMs.push_back(std::move(r2));
    }

  }
  rebuildCorrelatedStateCatalog(snap, meta, kind, posthf.NStates, &posthf.StateEnergy,
                                posthf.SAWeight, posthf.StateAverage,
                                posthf.SSqState, posthf.SExpectState);
  attachPostHFEnergyManifest(snap, posthf, meta, kind);
  /* finalizeStateRdmLinks verifies the retained MO map and the exact
   * inactive-plus-active reconstruction before publishing pair availability. */
  if (posthf.reference() && posthf.reference()->nC == 2) {
    auto &ss = *posthf.reference();
    const UnfoldedBasisData ubasis = unfoldBasis(ss.molecule(), ss.basisSet(), false);
    populateTwoCompChargeNaturalOrbitals(snap, ss, ubasis);
  }
}

/* ============================================================================================
 * Coupled cluster: CCSD and EOM-CCSD
 *
 * ChronusQ's coupled-cluster code forms the one-particle blocks oo, ov, vo and vv of
 *   gamma_pq = <L| exp(-T) a_p^+ a_q exp(T) |R>
 * (EOMCCSDDensity.hpp, EOMRCCSD.hpp): the left state is the ground-state Lambda or the EOM
 * left vector, the right state the reference with T or the EOM right vector. gamma is not
 * Hermitian: the exported density is its Hermitian part (gamma + gamma^+)/2, whose natural
 * orbitals and occupations are written as they come out. No two-particle density exists in
 * that code, so no rank-2 record is written and the pair density is declared unavailable.
 * ============================================================================================ */

constexpr double kCcOccTol = 1.0e-10;

struct CcDensityStats {
  double traceRe = 0.0, traceIm = 0.0;
  double antiHermitianMax = 0.0;  // max |g_pq - conj(g_qp)| / 2, the part that is dropped
  double antiHermitianFro = 0.0;  // Frobenius norm of the part that is dropped
  double occMin = 0.0, occMax = 0.0;  // eigenvalues of the Hermitian part in the basis of the density
  size_t nBelowZero = 0, nAboveLimit = 0;
};

/* The Hermitian part h = (g + g^+)/2 of g[p*n+q] = <a_p^+ a_q>, what the split drops, and the
 * eigenvalues of h in its own basis (the occupations of its natural spin orbitals, or of its
 * spin-summed natural orbitals when `limit` is 2). */
bool ccHermitianPart(const std::vector<dcomplex> &g, size_t n, double limit,
                     std::vector<dcomplex> &h, CcDensityStats &st) {
  st = CcDensityStats{};
  if (n == 0 || n > static_cast<size_t>(std::numeric_limits<int>::max()) ||
      n > std::numeric_limits<size_t>::max() / n || g.size() != n * n) return false;
  h.assign(n * n, dcomplex(0.0, 0.0));
  for (size_t p = 0; p < n; ++p)
    for (size_t q = 0; q < n; ++q) {
      const dcomplex a = g[p * n + q];
      const dcomplex b = std::conj(g[q * n + p]);
      if (!std::isfinite(a.real()) || !std::isfinite(a.imag())) return false;
      h[p * n + q] = 0.5 * (a + b);
      const double d = 0.5 * std::abs(a - b);
      st.antiHermitianMax = std::max(st.antiHermitianMax, d);
      st.antiHermitianFro += d * d;
    }
  st.antiHermitianFro = std::sqrt(st.antiHermitianFro);
  for (size_t p = 0; p < n; ++p) {
    st.traceRe += std::real(g[p * n + p]);
    st.traceIm += std::imag(g[p * n + p]);
  }
  std::vector<dcomplex> a(n * n);
  for (size_t p = 0; p < n; ++p)
    for (size_t q = 0; q < n; ++q) a[p + q * n] = h[p * n + q];
  std::vector<double> w(n, 0.0);
  if (HermitianEigen('N', 'U', static_cast<int>(n), a.data(), static_cast<int>(n), w.data()) != 0)
    return false;
  st.occMin = w.front();
  st.occMax = w.back();
  for (double x : w) {
    if (!(x >= -kCcOccTol)) ++st.nBelowZero;
    if (!(x <= limit + kCcOccTol)) ++st.nAboveLimit;
  }
  return std::isfinite(st.occMin) && std::isfinite(st.occMax);
}

/* The spin-summed AO charge density M[mu + nu*NB] (real, symmetric) of the Hermitian density
 * gammaH over the orbitals C[row + p*nRows]. With Gamma_pq = <a_p^+ a_q> the AO density matrix
 * is P = C Gamma^T C^+ (the expectation value of an operator O is Tr(O P)); for a spinor basis the
 * charge density is the sum of the two diagonal spin blocks. The antisymmetric and imaginary
 * parts of the AO matrix cancel in the density of real basis functions and are dropped. */
bool ccAoChargeDensity(const std::vector<dcomplex> &gammaH, size_t n, const std::vector<dcomplex> &C,
                       size_t nRows, bool twoComponent, size_t NB, std::vector<double> &M) {
  if (n == 0 || nRows == 0 || NB == 0 || gammaH.size() != n * n || C.size() != nRows * n ||
      nRows != (twoComponent ? 2u * NB : NB) || n > nRows) return false;
  std::vector<dcomplex> dmo(n * n), tmp(nRows * n), P(nRows * nRows);
  for (size_t p = 0; p < n; ++p)
    for (size_t q = 0; q < n; ++q) dmo[p + q * n] = gammaH[q * n + p];
  blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans, nRows, n, n,
             dcomplex(1.0, 0.0), C.data(), nRows, dmo.data(), n, dcomplex(0.0, 0.0), tmp.data(), nRows);
  blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::ConjTrans, nRows, nRows, n,
             dcomplex(1.0, 0.0), tmp.data(), nRows, C.data(), nRows, dcomplex(0.0, 0.0), P.data(), nRows);
  M.assign(NB * NB, 0.0);
  for (size_t mu = 0; mu < NB; ++mu)
    for (size_t nu = 0; nu < NB; ++nu) {
      auto charge = [&](size_t a, size_t b) {
        double x = std::real(P[a + b * nRows]);
        if (twoComponent) x += std::real(P[(NB + a) + (NB + b) * nRows]);
        return x;
      };
      M[mu + nu * NB] = 0.5 * (charge(mu, nu) + charge(nu, mu));
    }
  return std::all_of(M.begin(), M.end(), [](double x) { return std::isfinite(x); });
}

/* Natural orbitals of the charge density M in the metric S: diagonalize S^1/2 M S^1/2, C = S^-1/2 V.
 * The occupations are the eigenvalues, in descending order, with no clipping and no bound test;
 * c[ao + k*NB] is natural orbital k. */
bool ccChargeNaturalOrbitals(const std::vector<double> &M, const std::vector<double> &Sraw, size_t NB,
                             std::vector<double> &occ, std::vector<double> &c) {
  if (NB == 0 || NB > static_cast<size_t>(std::numeric_limits<int>::max()) ||
      M.size() != NB * NB || Sraw.size() != NB * NB) return false;
  std::vector<double> sMat(NB * NB), sEig(NB, 0.0);
  for (size_t mu = 0; mu < NB; ++mu)
    for (size_t nu = 0; nu < NB; ++nu) sMat[mu + nu * NB] = 0.5 * (Sraw[mu + nu * NB] + Sraw[nu + mu * NB]);
  if (HermitianEigen('V', 'U', static_cast<int>(NB), sMat.data(), static_cast<int>(NB), sEig.data()) != 0)
    return false;
  const double cutoff = std::numeric_limits<double>::epsilon() * static_cast<double>(NB) * sEig.back();
  if (!(sEig.front() > cutoff) || !std::isfinite(sEig.back())) return false;
  std::vector<double> sHalf(NB * NB, 0.0), sInvHalf(NB * NB, 0.0);
  for (size_t k = 0; k < NB; ++k) {
    const double sq = std::sqrt(sEig[k]);
    const double inv = 1.0 / sq;
    for (size_t i = 0; i < NB; ++i) {
      const double vi = sMat[i + k * NB];
      for (size_t j = 0; j < NB; ++j) {
        const double vj = sMat[j + k * NB];
        sHalf[i + j * NB] += sq * vi * vj;
        sInvHalf[i + j * NB] += inv * vi * vj;
      }
    }
  }
  std::vector<double> mTmp(NB * NB, 0.0), mOrth(NB * NB, 0.0), mEig(NB, 0.0);
  blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans, NB, NB, NB, 1.0,
             sHalf.data(), NB, M.data(), NB, 0.0, mTmp.data(), NB);
  blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans, NB, NB, NB, 1.0,
             mTmp.data(), NB, sHalf.data(), NB, 0.0, mOrth.data(), NB);
  if (HermitianEigen('V', 'U', static_cast<int>(NB), mOrth.data(), static_cast<int>(NB), mEig.data()) != 0)
    return false;
  std::vector<double> cAll(NB * NB, 0.0);
  blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::NoTrans, NB, NB, NB, 1.0,
             sInvHalf.data(), NB, mOrth.data(), NB, 0.0, cAll.data(), NB);
  occ.assign(NB, 0.0);
  c.assign(NB * NB, 0.0);
  for (size_t idx = 0; idx < NB; ++idx) {
    const size_t k = NB - 1u - idx;
    occ[idx] = mEig[k];
    std::copy_n(&cAll[k * NB], NB, &c[idx * NB]);
  }
  return std::all_of(occ.begin(), occ.end(), [](double x) { return std::isfinite(x); }) &&
         std::all_of(c.begin(), c.end(), [](double x) { return std::isfinite(x); });
}

/* The three AO dipole matrices of the calculation, real parts, each [mu + nu*NB]. */
template <typename IntsT>
bool ccAoDipoles(const Integrals<IntsT> &ints, size_t NB, std::array<std::vector<double>, 3> &d) {
  if (!ints.lenElectric) return false;
  static const char *names[3] = {"X", "Y", "Z"};
  for (size_t j = 0; j < 3; ++j) {
    const auto &op = (*ints.lenElectric)[std::string(names[j])];
    if (!op || op->matrix().dimension() != NB) return false;
    d[j].assign(NB * NB, 0.0);
    for (size_t mu = 0; mu < NB; ++mu)
      for (size_t nu = 0; nu < NB; ++nu) d[j][mu + nu * NB] = std::real(op->matrix()(mu, nu));
  }
  return true;
}

/* A core Hamiltonian that is a spin-free scalar operator has vanishing Z, Y and X Pauli components
 * (a two-component reference stores them even then). */
template <typename MatsT>
bool ccPauliComponentsVanish(const cqmatrix::PauliSpinorMatrices<MatsT> &h) {
  auto vanishes = [](const cqmatrix::Matrix<MatsT> &m) {
    const size_t n = m.dimension();
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < n; ++j)
        if (!(std::abs(m(i, j)) <= 1.0e-12)) return false;
    return true;
  };
  if (h.hasZ() && !vanishes(h.Z())) return false;
  if (h.hasXY() && (!vanishes(h.Y()) || !vanishes(h.X()))) return false;
  return true;
}

/* Tr(O M) for a real AO matrix O and a symmetric charge density M. */
inline double ccTraceProduct(const std::vector<double> &O, const std::vector<double> &M, size_t NB) {
  double sum = 0.0;
  for (size_t mu = 0; mu < NB; ++mu)
    for (size_t nu = 0; nu < NB; ++nu) sum += O[mu + nu * NB] * M[nu + mu * NB];
  return sum;
}

inline std::string ccFormat(double x, int precision = 3) {
  std::ostringstream os;
  os << std::scientific << std::setprecision(precision) << x;
  return os.str();
}

/* The density kind of a coupled-cluster state: an EOM root or the ground state (AIM CONVENTIONS.md 4.9). */
inline std::string ccDensityKind(int64_t nativeRoot) {
  return nativeRoot >= 0 ? "EOM_CC_UNRELAXED" : "CC_LAMBDA_UNRELAXED";
}

inline std::string ccFixed(double x, int precision = 4) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(precision) << x;
  return os.str();
}

/* The thresholds ChronusQ applies when a job sets none (CoupledClusterSettings::eConv and tConv,
 * EOMSettings::davidson_residual_conv). A job may set looser ones, up to values that no iteration can
 * fail (ETOL = 1e+2), and the solver then reports success after one step. A state is exported as
 * converged only when the last iteration of every solve behind it reached these bounds. */
constexpr double kCcEnergyBound = 1.0e-8;
constexpr double kCcAmplitudeBound = 1.0e-6;
constexpr double kCcResidualBound = 1.0e-5;

struct CcConvergenceVerdict {
  bool established = false;
  std::string brief;    // for the 127-byte state status; empty when established
  std::string summary;  // the numbers of the solves behind the state, for the coverage text
};

/* Whether the solves behind a state had converged, from what the solvers measured in their last
 * iteration: the T amplitudes for every state, the Lambda amplitudes for a ground-state density, and
 * the right (and left) Davidson residuals of a root. */
inline CcConvergenceVerdict ccConvergenceVerdict(
    const CoupledClusterConvergence &c, int64_t nativeRoot, bool hasDensity) {
  CcConvergenceVerdict v;
  std::string failure;
  auto fail = [&](const std::string &brief, const std::string &why) {
    if (v.brief.empty()) v.brief = brief;
    if (!failure.empty()) failure += "; ";
    failure += why;
  };
  std::string numbers;
  auto addNumbers = [&](const std::string &text) {
    if (!numbers.empty()) numbers += "; ";
    numbers += text;
  };

  if (c.tIterations < 0) {
    fail("T amplitudes read, not iterated",
         "T amplitudes read from a restart file, not iterated");
    addNumbers("T not iterated");
  } else {
    addNumbers("T " + std::to_string(c.tIterations) + " dE " + ccFormat(c.tEnergyChange, 1) +
               " dT " + ccFormat(c.tAmplitudeChange, 1));
    if (!(c.tEnergyChange <= kCcEnergyBound) || !(c.tAmplitudeChange <= kCcAmplitudeBound))
      fail("T solve dT " + ccFormat(c.tAmplitudeChange, 1), "T changes above the bounds");
  }
  if (nativeRoot < 0) {
    if (hasDensity) {
      if (c.lambdaIterations < 0) {
        fail("Lambda not iterated", "Lambda not iterated");
        addNumbers("Lambda not iterated");
      } else {
        addNumbers("Lambda " + std::to_string(c.lambdaIterations) + " dPE " +
                   ccFormat(c.lambdaEnergyChange, 1) + " dL " + ccFormat(c.lambdaAmplitudeChange, 1));
        if (!(c.lambdaEnergyChange <= kCcEnergyBound) || !(c.lambdaAmplitudeChange <= kCcAmplitudeBound))
          fail("Lambda dL " + ccFormat(c.lambdaAmplitudeChange, 1),
               "Lambda changes above the bounds");
      }
    }
  } else {
    const size_t root = static_cast<size_t>(nativeRoot);
    const bool haveRight = root < c.rightResidual.size() && c.rightResidual[root] >= 0.0;
    const bool haveLeft = root < c.leftResidual.size() && c.leftResidual[root] >= 0.0;
    if (!haveRight) {
      fail("right residual unknown", "right EOM residual not recorded");
      addNumbers("right residual unknown");
    } else {
      addNumbers("right residual " + ccFormat(c.rightResidual[root], 1));
      if (!(c.rightResidual[root] <= kCcResidualBound))
        fail("right residual " + ccFormat(c.rightResidual[root], 1),
             "right EOM residual above the bound");
    }
    if (haveLeft) {
      addNumbers("left residual " + ccFormat(c.leftResidual[root], 1));
      if (!(c.leftResidual[root] <= kCcResidualBound))
        fail("left residual " + ccFormat(c.leftResidual[root], 1),
             "left EOM residual above the bound");
    } else if (hasDensity) {
      fail("left residual unknown", "left EOM residual not recorded");
      addNumbers("left residual unknown");
    }
  }
  v.established = failure.empty();
  const std::string bounds = "bounds " + ccFormat(kCcEnergyBound, 0) + ", " + ccFormat(kCcAmplitudeBound, 0) +
      " (residuals " + ccFormat(kCcResidualBound, 0) + "), the ChronusQ defaults; criteria of the run " +
      ccFormat(c.energyCriterion, 0) + ", " + ccFormat(c.amplitudeCriterion, 0) + ", " +
      ccFormat(c.davidsonCriterion, 0);
  v.summary = v.established
      ? "Converged. Last iteration: " + numbers + "; " + bounds + "."
      : "NOT CONVERGED: " + failure + ". Last iteration: " + numbers + "; " + bounds +
        ". The density is that of an unfinished iteration.";
  return v;
}

/* The state status line from items in order of priority: an item that does not fit is left out, and
 * the shorter ones after it may still fit. (appendDataStatus replaces the whole line when one item
 * overflows; a convergence failure and the occupations must not be lost that way.) */
inline std::string ccComposeStatus(const std::vector<std::string> &items, size_t cap) {
  std::string out;
  for (const auto &item : items) {
    if (item.empty()) continue;
    const size_t add = item.size() + (out.empty() ? 0u : 2u);
    if (out.size() + add > cap) continue;
    if (!out.empty()) out += "; ";
    out += item;
  }
  return out;
}

/* Joins text parts into one string of at most `cap` bytes. Droppable parts (explanations) are removed
 * from the end until the rest fits; the others carry numbers and facts and are never removed. */
inline std::string ccFitText(const std::vector<std::pair<std::string, bool>> &parts, size_t cap) {
  std::vector<bool> keep(parts.size(), true);
  auto joined = [&]() {
    std::string out;
    for (size_t i = 0; i < parts.size(); ++i) {
      if (!keep[i] || parts[i].first.empty()) continue;
      if (!out.empty()) out += ' ';
      out += parts[i].first;
    }
    return out;
  };
  std::string out = joined();
  for (size_t i = parts.size(); i-- > 0 && out.size() > cap;) {
    if (!parts[i].second) continue;
    keep[i] = false;
    out = joined();
  }
  if (out.size() > cap) {  // not reachable with the parts in use; the file must stay loadable
    out.resize(cap - 3);
    out += "...";
  }
  return out;
}

/* The pair density of a coupled-cluster state in the form the files carry it. The coupled-cluster code hands over the
 * raw unrelaxed density P[((p*n+q)*n+r)*n+s] = <a_p^+ a_r^+ a_s a_q> (chemist order), which is not Hermitian:
 * P[p,q,r,s] and conj(P[q,p,s,r]) differ. The file stores the Hermitian part H = (P + P^+)/2, the one AIM uses (it has
 * exactly the symmetries of an expectation value), and the raw tensor next to it as an archive record that AIM does not
 * use, with the size of the part the Hermitian part drops. Neither is N-representable in general. */
struct CcPairPrepared {
  bool ok = false;
  std::string refusal;                      // a stable code, then the explanation
  size_t n = 0;
  std::vector<double> reH, imH;             // the Hermitian part (imH empty for a spin-summed real reference)
  std::vector<double> reRaw, imRaw;         // the raw density
  double antiHermitianMax = 0.0;            // max |P[pqrs] - conj(P[qpsr])| / 2
  double antiHermitianFro = 0.0;            // its Frobenius norm
  double exchangeMax = 0.0;                 // max |P[pqrs] - P[rspq]| (the two particles are the same: zero)
  double traceRe = 0.0, traceIm = 0.0;      // sum P[p,p,r,r]: N(N-1)
  double partialTraceMax = 0.0;             // max |sum_r H[p,q,r,r] - (N-1) gammaH[p,q]|
  double hostPartialTrace = 0.0;            // the same check of the raw density, made by the coupled-cluster code
  size_t nElectrons = 0;
};

CcPairPrepared prepareCcPair(const aim::CoupledClusterPairExport &pair, size_t nMO, bool restricted,
                             size_t nElectrons, const std::vector<dcomplex> &gammaH) {
  CcPairPrepared out;
  out.nElectrons = nElectrons;
  out.n = nMO;
  if (!pair.unavailableReason.empty()) {
    out.refusal = pair.unavailableReason;
    return out;
  }
  const size_t n = nMO;
  if (n == 0 || n > std::numeric_limits<size_t>::max() / n || n * n > std::numeric_limits<size_t>::max() / (n * n) ||
      pair.n != n || pair.restricted != restricted || pair.pair.size() != n * n * n * n || pair.gamma.size() != n * n ||
      gammaH.size() != n * n) {
    out.refusal = "cc_pair_export_check_failed: the pair density has " + std::to_string(pair.pair.size()) +
                  " elements for " + std::to_string(pair.n) + " orbitals, the one-particle density " +
                  std::to_string(nMO) + " orbitals";
    return out;
  }
  const size_t n2 = n * n, n4 = n2 * n2;
  const auto &P = pair.pair;
  out.reH.assign(n4, 0.0);
  out.reRaw.assign(n4, 0.0);
  if (!restricted) {
    out.imH.assign(n4, 0.0);
    out.imRaw.assign(n4, 0.0);
  }
  double imagMax = 0.0;
  for (size_t p = 0; p < n; ++p)
    for (size_t q = 0; q < n; ++q)
      for (size_t r = 0; r < n; ++r)
        for (size_t t = 0; t < n; ++t) {
          const size_t i = ((p * n + q) * n + r) * n + t, j = ((q * n + p) * n + t) * n + r,
                       k = ((r * n + t) * n + p) * n + q;
          const dcomplex a = P[i], b = std::conj(P[j]);
          if (!std::isfinite(a.real()) || !std::isfinite(a.imag())) {
            out.refusal = "cc_pair_export_check_failed: the pair density is not finite";
            return out;
          }
          const dcomplex h = 0.5 * (a + b);
          const double d = 0.5 * std::abs(a - b);
          out.antiHermitianMax = std::max(out.antiHermitianMax, d);
          out.antiHermitianFro += d * d;
          out.exchangeMax = std::max(out.exchangeMax, std::abs(a - P[k]));
          out.reH[i] = h.real();
          out.reRaw[i] = a.real();
          if (restricted) imagMax = std::max(imagMax, std::max(std::abs(a.imag()), std::abs(h.imag())));
          else {
            out.imH[i] = h.imag();
            out.imRaw[i] = a.imag();
          }
        }
  out.antiHermitianFro = std::sqrt(out.antiHermitianFro);
  if (restricted && imagMax > 1.0e-10) {
    out.refusal = "cc_pair_export_check_failed: the spin-summed pair density of a real closed-shell reference has an "
                  "imaginary part of " + ccFormat(imagMax);
    return out;
  }
  for (size_t p = 0; p < n; ++p)
    for (size_t r = 0; r < n; ++r) {
      const size_t i = ((p * n + p) * n + r) * n + r;
      out.traceRe += out.reH[i];
      if (!restricted) out.traceIm += out.imH[i];
    }
  const double N = static_cast<double>(nElectrons);
  for (size_t p = 0; p < n; ++p)
    for (size_t q = 0; q < n; ++q) {
      double cRe = 0.0, cIm = 0.0;
      for (size_t r = 0; r < n; ++r) {
        const size_t i = ((p * n + q) * n + r) * n + r;
        cRe += out.reH[i];
        if (!restricted) cIm += out.imH[i];
      }
      const dcomplex expected = (N - 1.0) * gammaH[p * n + q];
      out.partialTraceMax = std::max(out.partialTraceMax, std::abs(dcomplex(cRe, cIm) - expected));
    }
  out.hostPartialTrace = pair.selfCheckPartialTrace;
  const double tol = 1.0e-7 * (1.0 + N * N);
  if (!(std::abs(out.traceRe - N * (N - 1.0)) <= tol) || !(std::abs(out.traceIm) <= tol) ||
      !(out.partialTraceMax <= 1.0e-7 * (1.0 + N)) || !(out.exchangeMax <= 1.0e-9 * (1.0 + N))) {
    out.refusal = "cc_pair_export_check_failed: the Hermitian part of the pair density has trace " +
                  ccFixed(out.traceRe, 8) + " (N(N-1) = " + ccFixed(N * (N - 1.0), 1) + "), partial-trace residual " +
                  ccFormat(out.partialTraceMax) + ", exchange asymmetry " + ccFormat(out.exchangeMax);
    return out;
  }
  out.ok = true;
  return out;
}

/* The spin-free scalar image of a two-component coupled-cluster state.
 *
 * AIM partitions a nonrelativistic state through the spin-summed density and pair density in real spatial orbitals; for a
 * spinor file it follows that route only when the file declares the image (<AIM Spin-Free Image>), because the spinor route
 * partitions Dirac operators. The image is exact for a spin-free Hamiltonian: the spinors p, which hold the spin-orbital
 * density gamma and the pair density P (chemist order), are projected on the real orbitals P x spin of the natural orbitals
 * of the charge density, T[(sigma P), p] = <NO_P sigma|phi_p>, and the spin variable of each particle is summed,
 *   g[P,Q]     = sum_sigma  gamma'[(sigma P),(sigma Q)],
 *   P2[P,Q,R,S] = sum_{sigma tau} P'[(sigma P),(sigma Q),(tau R),(tau S)]     (all over the transformed tensors).
 * The projection is a unitary change of basis over all 2 NB spinors, so that nothing is lost; the real part is kept,
 * which has the symmetries of the spin-summed density and gives the same energy as the whole (the imaginary part of a
 * Hermitian pair contracts to zero with real symmetric integrals). Its size is reported. */
struct CcSpinFreeImage {
  bool ok = false;
  std::string refusal;
  size_t nb = 0;
  std::vector<double> gamma, pair;   // [NB^2], [NB^4]
  double imaginaryMax = 0.0;         // largest imaginary part dropped from the spin-summed pair
  double gammaDiagonalDeviation = 0.0;  // off-diagonal elements of the image density (it is diagonal in the natural orbitals)
};

CcSpinFreeImage buildCcSpinFreeImage(const std::vector<dcomplex> &gammaH, const std::vector<double> &pairReH,
                                     const std::vector<double> &pairImH, size_t nMO, const std::vector<dcomplex> &C,
                                     size_t nRows, size_t NB, const std::vector<double> &sAO,
                                     const std::vector<double> &noC, const std::vector<double> &noOcc) {
  CcSpinFreeImage out;
  out.nb = NB;
  if (nRows != 2 * NB || nMO != nRows || C.size() != nRows * nMO || gammaH.size() != nMO * nMO ||
      pairReH.size() != nMO * nMO * nMO * nMO || pairImH.size() != pairReH.size() || noC.size() != NB * NB) {
    out.refusal = "the orbitals do not span the spin-AO space of the natural orbitals";
    return out;
  }
  const size_t n = nMO;
  // T[a, p], a = sigma*NB + P:  sum_{mu nu} noC[mu,P] S[mu,nu] C[(sigma nu), p]
  std::vector<double> sno(NB * NB, 0.0);  // sno[nu + P*NB] = sum_mu S[nu,mu] noC[mu,P]
  for (size_t P = 0; P < NB; ++P)
    for (size_t nu = 0; nu < NB; ++nu) {
      double x = 0.0;
      for (size_t mu = 0; mu < NB; ++mu) x += sAO[nu + mu * NB] * noC[mu + P * NB];
      sno[nu + P * NB] = x;
    }
  std::vector<dcomplex> T(n * n, dcomplex(0.0, 0.0));
  for (size_t sg = 0; sg < 2; ++sg)
    for (size_t P = 0; P < NB; ++P)
      for (size_t p = 0; p < n; ++p) {
        dcomplex x(0.0, 0.0);
        for (size_t nu = 0; nu < NB; ++nu) x += sno[nu + P * NB] * C[(sg * NB + nu) + p * nRows];
        T[(sg * NB + P) * n + p] = x;
      }
  // unitarity: T T^+ = 1 (the spinors are orthonormal in the AO metric and complete)
  double unitary = 0.0;
  for (size_t a = 0; a < n; ++a)
    for (size_t b = 0; b < n; ++b) {
      dcomplex x(0.0, 0.0);
      for (size_t p = 0; p < n; ++p) x += T[a * n + p] * std::conj(T[b * n + p]);
      unitary = std::max(unitary, std::abs(x - (a == b ? 1.0 : 0.0)));
    }
  if (!(unitary <= 1.0e-8)) {
    out.refusal = "the projection of the spinors on the natural orbitals is not unitary (deviation " + ccFormat(unitary) + ")";
    return out;
  }
  // one-particle: g'[a,b] = sum_pq conj(T[a,p]) T[b,q] gamma[p,q]
  std::vector<dcomplex> tmp(n * n, dcomplex(0.0, 0.0)), g1(n * n, dcomplex(0.0, 0.0));
  for (size_t a = 0; a < n; ++a)
    for (size_t q = 0; q < n; ++q) {
      dcomplex x(0.0, 0.0);
      for (size_t p = 0; p < n; ++p) x += std::conj(T[a * n + p]) * gammaH[p * n + q];
      tmp[a * n + q] = x;
    }
  for (size_t a = 0; a < n; ++a)
    for (size_t b = 0; b < n; ++b) {
      dcomplex x(0.0, 0.0);
      for (size_t q = 0; q < n; ++q) x += tmp[a * n + q] * T[b * n + q];
      g1[a * n + b] = x;
    }
  out.gamma.assign(NB * NB, 0.0);
  for (size_t sg = 0; sg < 2; ++sg)
    for (size_t P = 0; P < NB; ++P)
      for (size_t Q = 0; Q < NB; ++Q) out.gamma[P * NB + Q] += std::real(g1[(sg * NB + P) * n + (sg * NB + Q)]);
  for (size_t P = 0; P < NB; ++P)
    for (size_t Q = 0; Q < NB; ++Q)
      if (P != Q) out.gammaDiagonalDeviation = std::max(out.gammaDiagonalDeviation, std::abs(out.gamma[P * NB + Q]));
  (void)noOcc;
  // two-particle: P'[a,b,c,d] = sum conj(T[a,p]) T[b,q] conj(T[c,r]) T[d,s] P[p,q,r,s]  (four index transformations)
  std::vector<dcomplex> A(n * n * n * n), B(n * n * n * n);
  for (size_t i = 0; i < A.size(); ++i) A[i] = dcomplex(pairReH[i], pairImH[i]);
  auto transform = [&](size_t axis, bool conjugate) {
    const size_t after = [&] { size_t m = 1; for (size_t k = axis + 1; k < 4; ++k) m *= n; return m; }();
    const size_t before = [&] { size_t m = 1; for (size_t k = 0; k < axis; ++k) m *= n; return m; }();
    for (size_t b = 0; b < before; ++b)
      for (size_t a = 0; a < n; ++a)
        for (size_t t = 0; t < after; ++t) {
          dcomplex x(0.0, 0.0);
          for (size_t p = 0; p < n; ++p)
            x += (conjugate ? std::conj(T[a * n + p]) : T[a * n + p]) * A[(b * n + p) * after + t];
          B[(b * n + a) * after + t] = x;
        }
    A.swap(B);
  };
  transform(0, true);
  transform(1, false);
  transform(2, true);
  transform(3, false);
  out.pair.assign(NB * NB * NB * NB, 0.0);
  for (size_t sg = 0; sg < 2; ++sg)
    for (size_t tau = 0; tau < 2; ++tau)
      for (size_t P = 0; P < NB; ++P)
        for (size_t Q = 0; Q < NB; ++Q)
          for (size_t R = 0; R < NB; ++R)
            for (size_t S = 0; S < NB; ++S) {
              const dcomplex x = A[(((sg * NB + P) * n + (sg * NB + Q)) * n + (tau * NB + R)) * n + (tau * NB + S)];
              out.pair[((P * NB + Q) * NB + R) * NB + S] += x.real();
              out.imaginaryMax = std::max(out.imaginaryMax, std::abs(x.imag()));
            }
  out.ok = std::all_of(out.pair.begin(), out.pair.end(), [](double x) { return std::isfinite(x); }) &&
           std::all_of(out.gamma.begin(), out.gamma.end(), [](double x) { return std::isfinite(x); });
  if (!out.ok) out.refusal = "the spin-free image is not finite";
  return out;
}

template <typename MatsT, typename IntsT>
void populateCoupledClusterTyped(
    WavefunctionSnapshot &snap, SingleSlater<MatsT, IntsT> &ref, const EMPerturbation &pert,
    const ExportMetadata &meta, const CoupledClusterExport &cc) {
  const bool restricted = cc.restricted;
  const bool anyDensity = std::any_of(cc.states.begin(), cc.states.end(),
      [](const CoupledClusterStateExport &s) { return !s.gamma.empty(); });
  ExportMetadata refMeta = meta;
  if (anyDensity) {
    refMeta.methodName = cc.method.empty() ? std::string("CC") : cc.method;
  } else {
    /* No coupled-cluster density: the selected state is the reference determinant and keeps the label
     * of the reference method; the coupled-cluster states follow as records without a density. */
    refMeta.methodName.clear();
    refMeta.title = meta.title + " (reference determinant only: this job forms no density)";
  }
  refMeta.densityKind.clear();
  refMeta.selectedRoot = 0;
  refMeta.sourceCalculationCompleted = true;
  refMeta.sourceCalculationConverged = singleSlaterExportConverged(true, meta.sourceCalculationSkipped);
  populateSingleSlaterTyped(snap, ref, pert, refMeta, false);
  snap.isKSDFT = false;

  /* Why a state has no pair density: a stable code, then the explanation. A state whose one-particle density the code
   * forms has its pair density formed next to it (CCSDPair.hpp: CCSD ground state and EOM-CCSD roots of a spin-orbital or a
   * closed-shell reference); the other methods and variants form neither. */
  auto unsupportedPairReason = [&](const CoupledClusterStateExport &st) {
    if (st.nativeRoot >= 0)
      return std::string("eom_cc_pair_density_unsupported: ChronusQ forms the pair density of an EOM-CCSD excitation-energy "
                         "root (the left and right vectors of the roots of an EE calculation), and no density of any kind "
                         "for this EOM-CC variant (") +
             (st.densityUnavailableReason.empty() ? std::string("its density routines are transition densities or empty")
                                                  : st.densityUnavailableReason) + ")";
    return std::string("cc_pair_density_unsupported: ChronusQ forms the pair density of the CCSD Lambda ground state only; "
                       "for this method it forms no one-particle density either (") +
           (st.densityUnavailableReason.empty() ? std::string("no Lambda equations are solved") : st.densityUnavailableReason) +
           ")";
  };

  /* States of the run that carry no density: records with a stated reason, never selected. */
  auto addStateWithoutDensity = [&](int64_t id, const CoupledClusterStateExport &st) {
    StateIdentityRecord record;
    record.stateId = id;
    record.producer = "ChronusQ";
    record.method = st.method.empty() ? cc.method : st.method;
    record.densityKind = ccDensityKind(st.nativeRoot);
    record.hasNativeRoot = st.nativeRoot >= 0;
    record.nativeRoot = st.nativeRoot;
    record.nativeRootIndexBase = st.nativeRoot >= 0 ? 0 : -1;
    record.nativeRootResolved = st.nativeRoot >= 0;
    record.symmetry = "A";
    record.spinSector = stateSpinSector(snap);
    record.label = st.nativeRoot >= 0 ? "ChronusQ " + record.method + " root " + std::to_string(st.nativeRoot)
                                      : "ChronusQ " + record.method + " ground state";
    record.hasEnergy = st.hasEnergy && std::isfinite(st.energyHartree) && cc.electronShift == 0;
    record.energyHartree = record.hasEnergy ? st.energyHartree : 0.0;
    record.solved = true;
    const CcConvergenceVerdict verdict = ccConvergenceVerdict(cc.convergence, st.nativeRoot, false);
    record.converged = verdict.established;
    record.selected = false;
    std::vector<std::string> status;
    if (!verdict.established) status.push_back("NOT CONVERGED: " + verdict.brief);
    if (cc.electronShift != 0) status.push_back("N+shift electrons, no energy for the N-electron file");
    status.push_back("no one-particle density formed by ChronusQ for this state");
    status.push_back("no point-group symmetry used: irrep A of C1");
    record.dataStatus = ccComposeStatus(status, kStateTextMax);
    appendStateIdentity(snap, std::move(record));
    const std::string why = st.densityUnavailableReason.empty()
        ? std::string("the ChronusQ coupled-cluster code forms no one-particle density for this method")
        : st.densityUnavailableReason;
    snap.presetCoverage.push_back({id, 1, {"electron"}, record.densityKind, "UNAVAILABLE", why});
    /* a state that has a density whose pair density the code did not form states why (the stored reason, or
     * the exporter's own refusal), a state without any density the unsupported variant */
    std::string pairWhy = unsupportedPairReason(st);
    if (!st.gamma.empty()) {
      const auto *stored = findCoupledClusterPair(st.nativeRoot);
      pairWhy = stored && !stored->unavailableReason.empty()
          ? stored->unavailableReason
          : (stored ? std::string("cc_pair_export_check_failed: the pair density of this state was not written")
                    : std::string("cc_pair_density_not_formed: the job did not form it (CHRONUSQ_AIM_CC_PAIR=0)"));
    }
    snap.presetCoverage.push_back({id, 2, {"electron", "electron"}, record.densityKind, "UNAVAILABLE", pairWhy});
  };

  if (!anyDensity) {
    if (cc.sourceSkippedScf) {
      /* A restart that skips the SCF leaves the reference object without its orbitals: the reference
       * state of this file would be made of uninitialized memory. There is nothing sound to write. */
      std::fprintf(stderr, "[AIM] coupled-cluster export refused: the SCF was skipped, so the reference "
                           "orbitals are not in the reference object, and the job forms no density\n");
      snap.basisExportValid = false;
      return;
    }
    int64_t nextId = static_cast<int64_t>(snap.stateIdentities.size());
    for (const auto &st : cc.states) addStateWithoutDensity(nextId++, st);
    return;
  }

  // Validate the data against the reference before anything is derived from it.
  const size_t NB = ref.nAlphaOrbital();
  const size_t nMO = cc.nMO;
  const bool shapeOk = restricted ? (ref.nC == 1 && ref.iCS) : (ref.nC == 2);
  const size_t nRows = NB * static_cast<size_t>(ref.nC);
  if (!shapeOk || NB == 0 || nMO == 0 || cc.nRows != nRows || nMO > nRows ||
      cc.moCoefficients.size() != nRows * nMO || !ref.aoints_ || !ref.aoints_->overlap ||
      ref.aoints_->overlap->matrix().dimension() != NB || !snap.basisExportValid ||
      !std::all_of(cc.moCoefficients.begin(), cc.moCoefficients.end(),
                   [](const dcomplex &x) { return std::isfinite(x.real()) && std::isfinite(x.imag()); })) {
    std::fprintf(stderr, "[AIM] coupled-cluster export refused: the density, orbital and reference "
                         "dimensions do not agree\n");
    snap.basisExportValid = false;
    return;
  }
  const UnfoldedBasisData ubasis = unfoldBasis(ref.molecule(), ref.basisSet(), false);
  const int32_t nPrimL = snap.largePrims.nPrimitives;
  if (!ubasis.valid || nPrimL <= 0) {
    snap.basisExportValid = false;
    return;
  }
  std::vector<double> sAO(NB * NB);
  for (size_t mu = 0; mu < NB; ++mu)
    for (size_t nu = 0; nu < NB; ++nu)
      sAO[mu + nu * NB] = reVal(ref.aoints_->overlap->matrix()(mu, nu));
  std::array<std::vector<double>, 3> dipoleAO;
  const bool haveDipoleInts = ccAoDipoles(*ref.aoints_, NB, dipoleAO);

  // The reference determinant's own AO charge density, to calibrate the one-electron energy evaluator:
  // its occupied orbitals are the first columns of the orbitals of the calculation.
  std::vector<double> mRef(NB * NB, 0.0);
  {
    const size_t nOcc = restricted ? static_cast<size_t>(ref.nOA) : static_cast<size_t>(ref.nO);
    for (size_t i = 0; i < nOcc && i < nMO; ++i)
      for (size_t mu = 0; mu < NB; ++mu)
        for (size_t nu = 0; nu < NB; ++nu) {
          const dcomplex a = cc.moCoefficients[mu + i * nRows];
          const dcomplex b = cc.moCoefficients[nu + i * nRows];
          double x = std::real(a * std::conj(b));
          if (restricted) x *= 2.0;
          else x += std::real(cc.moCoefficients[(NB + mu) + i * nRows] *
                              std::conj(cc.moCoefficients[(NB + nu) + i * nRows]));
          mRef[mu + nu * NB] += x;
        }
  }

  // Replace the reference state by the coupled-cluster states.
  snap.oneRDMs.clear();
  snap.twoRDMs.clear();
  snap.stateIdentities.clear();
  snap.presetCoverage.clear();
  snap.rhfDeterminant1RdmUnavailableReason.clear();
  snap.rhfDeterminant2RdmUnavailableReason.clear();
  snap.nActive = 0;
  snap.activeIndices0.clear();
  snap.nFixedInactiveOrbitals = -1;
  snap.gasSpaces.clear();
  snap.pairUnavailable = true;
  snap.nRoots = static_cast<int32_t>(cc.states.size());
  snap.stateAverage = false;
  snap.saWeights.clear();

  /* NEVARIATION: the coupled-cluster calculation occupies more spinors than the reference has electrons, so
   * its densities describe the system with one electron more (a neutral atom built on cation orbitals). The
   * file then describes that system: its charge and electron count follow the density. The multiplicity
   * is the lowest one the electron parity allows; the spin state of the changed determinant is not known. */
  if (cc.electronShift != 0) {
    if (cc.electronShift != 1 || restricted) {
      std::fprintf(stderr, "[AIM] coupled-cluster export refused: the calculation changes the electron number by %lld "
                           "(NEVARIATION); only +1 on a two-component reference is exported, because the spin state "
                           "of the changed determinant is not known\n",
                   static_cast<long long>(cc.electronShift));
      snap.basisExportValid = false;
      return;
    }
    snap.nElectrons += static_cast<int32_t>(cc.electronShift);
    snap.netCharge -= static_cast<int32_t>(cc.electronShift);
    snap.multiplicity = (snap.nElectrons % 2 == 0) ? 1 : 2;
  }

  const double occLimit = restricted ? 2.0 : 1.0;
  const double dipoleTol = 1.0e-7;
  struct Prepared {
    bool ok = false;
    std::vector<dcomplex> gammaH;
    CcDensityStats stats;
    std::vector<double> chargeM;
    std::vector<double> noOcc, noC;
    double noOccMin = 0.0, noOccMax = 0.0;
    size_t noBelow = 0, noAbove = 0;
    double traceM = 0.0;
    bool dipoleChecked = false;
    double dipoleErr = 0.0, dipoleNoErr = 0.0, dipoleImagNative = 0.0;
    std::string refusal;
  };
  std::vector<Prepared> prepared(cc.states.size());
  for (size_t s = 0; s < cc.states.size(); ++s) {
    const auto &st = cc.states[s];
    Prepared &pr = prepared[s];
    if (st.gamma.empty()) continue;
    if (st.gamma.size() != nMO * nMO ||
        !ccHermitianPart(st.gamma, nMO, occLimit, pr.gammaH, pr.stats)) {
      pr.refusal = "the density could not be symmetrized";
      continue;
    }
    if (!(std::abs(pr.stats.traceRe - static_cast<double>(snap.nElectrons)) <= 1.0e-6 * (1.0 + snap.nElectrons)) ||
        !(std::abs(pr.stats.traceIm) <= 1.0e-6)) {
      pr.refusal = "the trace of the density (" + ccFixed(pr.stats.traceRe, 8) + ") is not the electron count (" +
                   std::to_string(snap.nElectrons) + ")";
      continue;
    }
    if (!ccAoChargeDensity(pr.gammaH, nMO, cc.moCoefficients, nRows, !restricted, NB, pr.chargeM) ||
        !ccChargeNaturalOrbitals(pr.chargeM, sAO, NB, pr.noOcc, pr.noC)) {
      pr.refusal = "the natural orbitals could not be formed";
      continue;
    }
    pr.noOccMin = pr.noOcc.back();
    pr.noOccMax = pr.noOcc.front();
    for (double x : pr.noOcc) {
      if (!(x >= -kCcOccTol)) ++pr.noBelow;
      if (!(x <= 2.0 + kCcOccTol)) ++pr.noAbove;
    }
    for (size_t mu = 0; mu < NB; ++mu)
      for (size_t nu = 0; nu < NB; ++nu) pr.traceM += pr.chargeM[mu + nu * NB] * sAO[nu + mu * NB];
    // The payload must reproduce the density it stands for (AO matrices and natural orbitals).
    double maxM = 0.0, maxResidual = 0.0;
    for (size_t mu = 0; mu < NB; ++mu)
      for (size_t nu = 0; nu < NB; ++nu) {
        double rec = 0.0;
        for (size_t k = 0; k < NB; ++k) rec += pr.noOcc[k] * pr.noC[mu + k * NB] * pr.noC[nu + k * NB];
        maxM = std::max(maxM, std::abs(pr.chargeM[mu + nu * NB]));
        maxResidual = std::max(maxResidual, std::abs(rec - pr.chargeM[mu + nu * NB]));
      }
    if (maxResidual > 1.0e-9 * (1.0 + maxM)) {
      pr.refusal = "the natural orbitals do not reproduce the AO density (" + ccFormat(maxResidual) + ")";
      continue;
    }
    // The native check: the coupled-cluster code's own dipole contraction against the exported density.
    if (st.hasNativeDipole && haveDipoleInts) {
      pr.dipoleChecked = true;
      std::vector<double> mNo(NB * NB, 0.0);
      for (size_t k = 0; k < NB; ++k)
        for (size_t mu = 0; mu < NB; ++mu)
          for (size_t nu = 0; nu < NB; ++nu) mNo[mu + nu * NB] += pr.noOcc[k] * pr.noC[mu + k * NB] * pr.noC[nu + k * NB];
      for (size_t j = 0; j < 3; ++j) {
        const double fromGamma = ccTraceProduct(dipoleAO[j], pr.chargeM, NB);
        const double fromNo = ccTraceProduct(dipoleAO[j], mNo, NB);
        pr.dipoleErr = std::max(pr.dipoleErr, std::abs(fromGamma - st.nativeDipoleAU[j]));
        pr.dipoleNoErr = std::max(pr.dipoleNoErr, std::abs(fromNo - st.nativeDipoleAU[j]));
        pr.dipoleImagNative = std::max(pr.dipoleImagNative, std::abs(st.nativeDipoleImagAU[j]));
      }
      if (pr.dipoleErr > dipoleTol || pr.dipoleNoErr > dipoleTol) {
        pr.refusal = "the native dipole check failed (density " + ccFormat(pr.dipoleErr) +
                     ", natural orbitals " + ccFormat(pr.dipoleNoErr) + ")";
        continue;
      }
    }
    pr.ok = true;
  }

  // The selected state: the requested one, else the first with a usable density.
  int64_t selected = -1;
  if (meta.selectedRoot >= 0 && static_cast<size_t>(meta.selectedRoot) < prepared.size() &&
      prepared[static_cast<size_t>(meta.selectedRoot)].ok) selected = meta.selectedRoot;
  for (size_t s = 0; selected < 0 && s < prepared.size(); ++s)
    if (prepared[s].ok) selected = static_cast<int64_t>(s);
  if (selected < 0) {
    for (size_t s = 0; s < prepared.size(); ++s)
      if (!prepared[s].refusal.empty())
        std::fprintf(stderr, "[AIM] coupled-cluster state %zu not exported: %s\n", s, prepared[s].refusal.c_str());
    snap.basisExportValid = false;
    return;
  }
  snap.selectedStateId = selected;

  /* The pair density of the selected state, written with its file (AIM reads the selected state of a file, and each
   * state with a density has a file of its own, so that the dense n^4 tensors are not repeated in every one of them). */
  const auto &selectedState = cc.states[static_cast<size_t>(selected)];
  const aim::CoupledClusterPairExport *storedPair = findCoupledClusterPair(selectedState.nativeRoot);
  CcPairPrepared pairPrep;
  if (storedPair)
    pairPrep = prepareCcPair(*storedPair, nMO, restricted, static_cast<size_t>(snap.nElectrons),
                             prepared[static_cast<size_t>(selected)].gammaH);
  const bool pairExported = storedPair != nullptr && pairPrep.ok;
  if (pairExported) {
    snap.nActive = static_cast<int32_t>(nMO);
    snap.activeIndices0.resize(nMO);
    for (size_t k = 0; k < nMO; ++k) snap.activeIndices0[k] = static_cast<int32_t>(k);
    snap.nFixedInactiveOrbitals = 0;
    snap.pairUnavailable = false;
  }

  // Reference orbitals in the order of the density, as extended orbitals (spatial references only).
  if (restricted) {
    snap.nExtMO = static_cast<int32_t>(nMO);
    snap.extMoPrimRe.assign(nMO * static_cast<size_t>(nPrimL), 0.0);
    snap.extMoPrimIm.clear();
    for (size_t m = 0; m < nMO; ++m)
      for (const auto &map : ubasis.aoToLarge) {
        snap.extMoPrimRe[m * static_cast<size_t>(nPrimL) + static_cast<size_t>(map.primIdx)] +=
            std::real(cc.moCoefficients[static_cast<size_t>(map.aoIdx) + m * nRows]) * map.weight;
      }
  }

  if (!restricted) {
    /* The spinors of the file are the orbitals of the calculation, in the order of the density (the
     * reference object holds them only after an SCF; a restart that skips the SCF reads them). */
    if (snap.nSpinors != static_cast<int32_t>(nMO) ||
        snap.largeAlphaBetaReIm.size() != nMO * static_cast<size_t>(nPrimL) * 4u) {
      std::fprintf(stderr, "[AIM] coupled-cluster export refused: the spinor list does not match the density\n");
      snap.basisExportValid = false;
      return;
    }
    if (cc.sourceSkippedScf)  // the orbital energies of an SCF that did not run are not known
      std::fill(snap.spinorEnergies.begin(), snap.spinorEnergies.end(), 0.0);
    snap.largeAlphaBetaReIm.assign(nMO * static_cast<size_t>(nPrimL) * 4u, 0.0);
    for (size_t p = 0; p < nMO; ++p)
      for (const auto &map : ubasis.aoToLarge) {
        const dcomplex ca = cc.moCoefficients[static_cast<size_t>(map.aoIdx) + p * nRows];
        const dcomplex cb = cc.moCoefficients[(NB + static_cast<size_t>(map.aoIdx)) + p * nRows];
        double *dst = &snap.largeAlphaBetaReIm[(p * static_cast<size_t>(nPrimL) + static_cast<size_t>(map.primIdx)) * 4u];
        dst[0] += ca.real() * map.weight;
        dst[1] += ca.imag() * map.weight;
        dst[2] += cb.real() * map.weight;
        dst[3] += cb.imag() * map.weight;
      }
  }

  // The primary payload: natural orbitals of the selected state, occupations unclipped.
  {
    const Prepared &pr = prepared[static_cast<size_t>(selected)];
    size_t nKeep = 0;
    for (double x : pr.noOcc) if (std::abs(x) > 1.0e-12) ++nKeep;
    snap.nMO = static_cast<int32_t>(nKeep);
    snap.moOcc.assign(nKeep, 0.0);
    snap.moEnergies.clear();
    snap.moSpin.assign(nKeep, "Alpha and Beta");
    snap.moPrimRe.assign(nKeep * static_cast<size_t>(nPrimL), 0.0);
    snap.moPrimIm.clear();
    size_t kept = 0;
    for (size_t k = 0; k < NB && kept < nKeep; ++k) {
      if (!(std::abs(pr.noOcc[k]) > 1.0e-12)) continue;
      snap.moOcc[kept] = pr.noOcc[k];
      for (const auto &map : ubasis.aoToLarge)
        snap.moPrimRe[kept * static_cast<size_t>(nPrimL) + static_cast<size_t>(map.primIdx)] +=
            pr.noC[static_cast<size_t>(map.aoIdx) + k * NB] * map.weight;
      ++kept;
    }
    if (!restricted) {
      // Two-component files carry all charge natural orbitals as the extended set.
      snap.nExtMO = static_cast<int32_t>(NB);
      snap.extMoPrimRe.assign(NB * static_cast<size_t>(nPrimL), 0.0);
      snap.extMoPrimIm.clear();
      for (size_t k = 0; k < NB; ++k)
        for (const auto &map : ubasis.aoToLarge)
          snap.extMoPrimRe[k * static_cast<size_t>(nPrimL) + static_cast<size_t>(map.primIdx)] +=
              pr.noC[static_cast<size_t>(map.aoIdx) + k * NB] * map.weight;
      // Spinor occupations: the diagonal of the selected state's Hermitian density.
      for (size_t p = 0; p < nMO && p < snap.spinorOcc.size(); ++p)
        snap.spinorOcc[p] = std::real(pr.gammaH[p * nMO + p]);
    }
  }

  // Density blocks, state records and the coverage each one states.
  std::vector<RDM1Block> imageOnes;  // the spin-free scalar image of a two-component state (after the spinor blocks)
  std::vector<RDM2Block> imageTwos;
  std::string imageNote;
  for (size_t s = 0; s < cc.states.size(); ++s) {
    const auto &st = cc.states[s];
    const Prepared &pr = prepared[s];
    const int64_t id = static_cast<int64_t>(s);
    if (!pr.ok) {
      CoupledClusterStateExport shown = st;
      if (!pr.refusal.empty()) shown.densityUnavailableReason = "export refused: " + pr.refusal;
      addStateWithoutDensity(id, shown);
      if (id == selected) snap.basisExportValid = false;
      continue;
    }
    /* The coupled-cluster kinds of CONVENTIONS.md 4.9: the density of a ground state from its Lambda and T
     * amplitudes, or of an EOM-CC state from its left and right vectors, with no orbital response. The
     * truncation (CCSD, DF-CCSD) is in the method of the state record. */
    const std::string kind = ccDensityKind(st.nativeRoot);
    RDM1Block block;
    block.stateIndex0 = static_cast<int32_t>(s);
    block.stateId = id;
    block.kind = kind;
    block.spinComponent = restricted ? "spin_summed" : "spinor";
    block.dimension = static_cast<int32_t>(nMO);
    block.re.assign(nMO * nMO, 0.0);
    if (!restricted) block.im.assign(nMO * nMO, 0.0);
    for (size_t i = 0; i < nMO * nMO; ++i) {
      block.re[i] = pr.gammaH[i].real();
      if (!restricted) block.im[i] = pr.gammaH[i].imag();
    }
    snap.oneRDMs.push_back(std::move(block));

    StateIdentityRecord record;
    record.stateId = id;
    record.producer = "ChronusQ";
    record.method = st.method.empty() ? cc.method : st.method;
    record.densityKind = kind;
    record.hasNativeRoot = st.nativeRoot >= 0;
    record.nativeRoot = st.nativeRoot;
    record.nativeRootIndexBase = st.nativeRoot >= 0 ? 0 : -1;
    record.nativeRootResolved = st.nativeRoot >= 0;
    record.symmetry = "A";
    record.spinSector = stateSpinSector(snap);
    if (restricted) {
      // The spin-adapted closed-shell equations describe singlets only.
      record.hasMultiplicity = true;
      record.multiplicity = 1;
      record.spinSector += "; multiplicity=1";
    }
    record.label = st.nativeRoot >= 0 ? "ChronusQ " + record.method + " root " + std::to_string(st.nativeRoot)
                                      : "ChronusQ " + record.method + " ground state";
    record.hasEnergy = st.hasEnergy && std::isfinite(st.energyHartree);
    record.energyHartree = record.hasEnergy ? st.energyHartree : 0.0;
    record.solved = true;
    /* The converged flag is the solvers: the last iteration of every solve behind the state must have
     * reached the ChronusQ default thresholds, whatever criterion the job set. */
    const CcConvergenceVerdict verdict = ccConvergenceVerdict(cc.convergence, st.nativeRoot, true);
    record.converged = verdict.established;
    record.selected = id == selected;
    record.primaryPayloadIsStateDensity = true;
    /* The state text holds 127 bytes. Items in order of priority; one that does not fit is left out:
     * a failed convergence, natural occupations outside [0,2], what the density is, the missing pair
     * density, the occupation range, the size of the dropped part. */
    /* Outside the range of a density matrix: a spin-orbital eigenvalue of the Hermitian part below 0 or
     * above 1 (above 2 for the spin-summed density of a closed-shell reference), or a natural occupation
     * of the charge density below 0 or above 2. The numbers and counts are in the coverage text. */
    const bool outsideRange = pr.noBelow + pr.noAbove + pr.stats.nBelowZero + pr.stats.nAboveLimit > 0;
    const std::string occText = "NO occ " + ccFixed(pr.noOccMin, 6) + ".." + ccFixed(pr.noOccMax, 6) + " unclipped";
    std::vector<std::string> status;
    if (!verdict.established) status.push_back("NOT CONVERGED: " + verdict.brief);
    if (outsideRange) status.push_back("occupations OUTSIDE range");
    status.push_back(st.nativeRoot >= 0 ? "EOM L/R 1-RDM, unrelaxed, Herm. part"
                                        : "Lambda 1-RDM, unrelaxed, Herm. part");
    if (id == selected && pairExported)
      status.push_back("2-RDM Herm. part, anti-Herm " + ccFormat(pairPrep.antiHermitianMax, 1));
    else if (id != selected && findCoupledClusterPair(st.nativeRoot) != nullptr &&
             findCoupledClusterPair(st.nativeRoot)->unavailableReason.empty())
      status.push_back("2-RDM in the file of this state");
    else
      status.push_back("no 2-RDM");
    status.push_back(occText);
    status.push_back("anti-Herm " + ccFormat(pr.stats.antiHermitianMax, 1));
    if (!record.hasEnergy) status.push_back("state energy unavailable");
    record.dataStatus = ccComposeStatus(status, kStateTextMax);
    appendStateIdentity(snap, std::move(record));

    /* The coverage text holds 1023 bytes (AIM refuses a longer one): the facts and numbers are kept,
     * the explanations are dropped first when the text does not fit. */
    std::vector<std::pair<std::string, bool>> parts;
    parts.push_back({std::string("Hermitian part (g+g^+)/2 of the unrelaxed (no orbital response) coupled-cluster "
                                 "one-particle density g_pq = expectation value of a+_p a_q, from the ChronusQ code, "
                                 "built from ") +
                     (st.nativeRoot >= 0 ? "the left and right EOM vectors of this root"
                                         : "the ground-state Lambda and T amplitudes") +
                     (restricted ? "; spin-summed, closed-shell RHF reference."
                                 : "; spin-orbital basis, two-component reference."), false});
    parts.push_back({"Trace " + ccFixed(pr.stats.traceRe, 10) + " (Im " + ccFormat(pr.stats.traceIm, 1) + "), " +
                     std::to_string(snap.nElectrons) + " electrons.", false});
    parts.push_back({"Dropped anti-Hermitian part: max " + ccFormat(pr.stats.antiHermitianMax, 2) +
                     ", norm " + ccFormat(pr.stats.antiHermitianFro, 2) + ".", false});
    parts.push_back({"It gives zero (real symmetric operators) or purely imaginary (Hermitian operators) "
                     "expectation values.", true});
    parts.push_back({"Hermitian-part eigenvalues " + ccFixed(pr.stats.occMin, 6) + " .. " +
                     ccFixed(pr.stats.occMax, 6) + " (" + std::to_string(pr.stats.nBelowZero) + " below 0, " +
                     std::to_string(pr.stats.nAboveLimit) + " above " + (restricted ? "2" : "1") +
                     "); charge natural occupations, unclipped, " +
                     ccFixed(pr.noOccMin, 6) + " .. " + ccFixed(pr.noOccMax, 6) + " (" +
                     std::to_string(pr.noBelow) + " below 0, " + std::to_string(pr.noAbove) + " above 2).", false});
    parts.push_back({"A coupled-cluster density need not be N-representable.", true});
    if (pr.dipoleChecked)
      parts.push_back({"Native dipole check: density and natural orbitals agree with the coupled-cluster dipole to " +
                       ccFormat(std::max(pr.dipoleErr, pr.dipoleNoErr), 1) + " au.", false});
    parts.push_back({verdict.summary, false});
    if (cc.electronShift != 0)
      parts.push_back({"NEVARIATION +" + std::to_string(cc.electronShift) + ": the density of the system with " +
                       std::to_string(snap.nElectrons) + " electrons, on the orbitals of the reference with " +
                       std::to_string(snap.nElectrons - static_cast<int32_t>(cc.electronShift)) + ".", false});
    if (std::abs(st.energyImagHartree) > 1.0e-8)
      parts.push_back({"Imaginary part of the state energy: " + ccFormat(st.energyImagHartree, 2) + " Eh.", false});
    if (cc.nFrozenCore > 0 || cc.nFrozenVirtual > 0)
      parts.push_back({"Frozen: " + std::to_string(cc.nFrozenCore) + " core (reference occupation, uncorrelated), " +
                       std::to_string(cc.nFrozenVirtual) + " virtual (empty).", false});
    if (!cc.note.empty()) parts.push_back({cc.note, true});
    const std::string reason = ccFitText(parts, 1000);
    snap.presetCoverage.push_back({id, 1, {"electron"}, kind, "AVAILABLE", reason});

    if (id == selected && pairExported) {
      /* A two-component state of a spin-free Hamiltonian also gets its spin-free scalar image (see buildCcSpinFreeImage). */
      if (!restricted) {
        /* the image is read as the state of the kinetic plus nuclear-attraction operator: the declaration is made only for
         * a core Hamiltonian that is that operator (no X2C, no spin-orbit or scalar-relativistic one-electron terms) */
        const bool plainOneElectron = ref.fockBuilder &&
            nonStandardOneElectronOperator(ref.fockBuilder->hamiltonianOptions_, snap.oneElectronOperator.present).empty();
        if (!(ref.coreH && ref.coreH->S().dimension() == NB && ccPauliComponentsVanish(*ref.coreH)) ||
            snap.hasExtFieldFrame || snap.isKSDFT || !plainOneElectron) {
          imageNote = "No spin-free scalar image is written: the core Hamiltonian is not the spin-free kinetic plus "
                      "nuclear-attraction operator.";
        } else {
          CcSpinFreeImage image = buildCcSpinFreeImage(pr.gammaH, pairPrep.reH, pairPrep.imH, nMO, cc.moCoefficients,
                                                       nRows, NB, sAO, pr.noC, pr.noOcc);
          if (image.ok) {
            const double N = static_cast<double>(snap.nElectrons);
            const size_t nb = NB, nb2 = nb * nb;
            double trace = 0.0, partial = 0.0, asym = 0.0;
            for (size_t P = 0; P < nb; ++P)
              for (size_t R = 0; R < nb; ++R) trace += image.pair[((P * nb + P) * nb + R) * nb + R];
            for (size_t P = 0; P < nb; ++P)
              for (size_t Q = 0; Q < nb; ++Q) {
                double c = 0.0;
                for (size_t R = 0; R < nb; ++R) c += image.pair[((P * nb + Q) * nb + R) * nb + R];
                partial = std::max(partial, std::abs(c - (N - 1.0) * image.gamma[P * nb + Q]));
              }
            for (size_t i = 0; i < nb2 * nb2; ++i) {
              const size_t P = i / (nb * nb * nb), Q = (i / (nb * nb)) % nb, R = (i / nb) % nb, S = i % nb;
              asym = std::max(asym, std::abs(image.pair[i] - image.pair[((Q * nb + P) * nb + S) * nb + R]));
              asym = std::max(asym, std::abs(image.pair[i] - image.pair[((R * nb + S) * nb + P) * nb + Q]));
            }
            if (std::abs(trace - N * (N - 1.0)) <= 1.0e-6 * (1.0 + N * N) && partial <= 1.0e-6 * (1.0 + N) &&
                asym <= 1.0e-8 * (1.0 + N) && image.gammaDiagonalDeviation <= 1.0e-6) {
              RDM1Block one;
              one.stateIndex0 = static_cast<int32_t>(s);
              one.stateId = id;
              one.kind = kind;
              one.spinComponent = "spin_free_image";
              one.dimension = static_cast<int32_t>(nb);
              one.re = image.gamma;
              RDM2Block two;
              two.stateIndex0 = static_cast<int32_t>(s);
              two.stateId = id;
              two.kind = kind;
              two.basisScope = "full_space";
              two.nActive = static_cast<int32_t>(nb);
              two.spinComponent = "spin_free_image";
              two.re = image.pair;
              imageOnes.push_back(std::move(one));
              imageTwos.push_back(std::move(two));
              imageNote = "The file also carries the spin-free scalar image of this state (real natural orbitals of the "
                          "charge density, spin summed; dropped imaginary part max " + ccFormat(image.imaginaryMax, 1) +
                          "), which AIM partitions.";
            } else {
              imageNote = "No spin-free scalar image is written: its checks failed (trace " + ccFixed(trace, 8) +
                          ", partial trace " + ccFormat(partial, 1) + ", symmetry " + ccFormat(asym, 1) + ", off-diagonal " +
                          ccFormat(image.gammaDiagonalDeviation, 1) + ").";
            }
          } else {
            imageNote = "No spin-free scalar image is written: " + image.refusal + ".";
          }
        }
      }
      /* Hermitian part (stored, used by AIM) and the raw density (archive record, not used). */
      const std::string spin = restricted ? "spin_summed" : "spinor";
      RDM2Block herm;
      herm.stateIndex0 = static_cast<int32_t>(s);
      herm.stateId = id;
      herm.kind = kind;
      herm.basisScope = "full_space";
      herm.nActive = static_cast<int32_t>(nMO);
      herm.spinComponent = spin;
      herm.re = pairPrep.reH;
      herm.im = pairPrep.imH;
      RDM2Block raw = herm;
      raw.kind = kind + "_RAW";
      raw.re = pairPrep.reRaw;
      raw.im = pairPrep.imRaw;
      snap.twoRDMs.push_back(std::move(herm));
      snap.twoRDMs.push_back(std::move(raw));
      pairPrep.reH.clear(); pairPrep.reH.shrink_to_fit();
      pairPrep.imH.clear(); pairPrep.imH.shrink_to_fit();
      pairPrep.reRaw.clear(); pairPrep.reRaw.shrink_to_fit();
      pairPrep.imRaw.clear(); pairPrep.imRaw.shrink_to_fit();

      const double N = static_cast<double>(snap.nElectrons);
      std::vector<std::pair<std::string, bool>> pparts;
      pparts.push_back({std::string("Hermitian part (P+P^+)/2 of the unrelaxed (no orbital response) coupled-cluster pair "
                                    "density P[p,q,r,s] = expectation value of a+_p a+_r a_s a_q (chemist order), from the ChronusQ code, built "
                                    "from ") +
                        (st.nativeRoot >= 0 ? "the left and right EOM vectors of this root"
                                            : "the ground-state Lambda and T amplitudes") +
                        (restricted ? "; spin-summed, closed-shell RHF reference."
                                    : "; spin-orbital basis, two-component reference."), false});
      pparts.push_back({"This is the density AIM uses; the raw one, which is not Hermitian, is archived as " + kind +
                        "_RAW and not used. Dropped anti-Hermitian part: max " + ccFormat(pairPrep.antiHermitianMax, 2) +
                        ", norm " + ccFormat(pairPrep.antiHermitianFro, 2) + ".", false});
      pparts.push_back({"Trace " + ccFixed(pairPrep.traceRe, 8) + " (N(N-1) = " + ccFixed(N * (N - 1.0), 1) +
                        "), partial-trace residual " + ccFormat(pairPrep.partialTraceMax, 1) + ", raw " +
                        ccFormat(pairPrep.hostPartialTrace, 1) + ", particle-exchange asymmetry " +
                        ccFormat(pairPrep.exchangeMax, 1) + ".", false});
      pparts.push_back({"A coupled-cluster pair density need not be N-representable or positive; AIM neither requires nor "
                        "tests that. It reproduces the coupled-cluster energy as the energy expectation value of the "
                        "Lagrangian of the state (Tr(h gamma) + 1/2 sum (pq|rs) P).", true});
      if (!imageNote.empty()) pparts.push_back({imageNote, true});
      pparts.push_back({verdict.summary, false});
      snap.presetCoverage.push_back({id, 2, {"electron", "electron"}, kind, "AVAILABLE", ccFitText(pparts, 1000)});
    } else if (id == selected) {
      const std::string why = storedPair
          ? (pairPrep.refusal.empty() ? std::string("cc_pair_export_check_failed: the pair density was not written")
                                      : pairPrep.refusal)
          : std::string("cc_pair_density_not_formed: the job did not form it (CHRONUSQ_AIM_CC_PAIR=0)");
      snap.presetCoverage.push_back({id, 2, {"electron", "electron"}, kind, "UNAVAILABLE", why});
    } else {
      const auto *other = findCoupledClusterPair(st.nativeRoot);
      if (other && other->unavailableReason.empty())
        snap.presetCoverage.push_back({id, 2, {"electron", "electron"}, kind, "NOT_EXPORTED",
            "the pair density of this state is written in the file of this state, not in the file of another state "
            "(each state with a density has its own file, so that the n^4 tensors are not repeated)"});
      else
        snap.presetCoverage.push_back({id, 2, {"electron", "electron"}, kind, "UNAVAILABLE",
            other ? other->unavailableReason
                  : std::string("cc_pair_density_not_formed: the job did not form it (CHRONUSQ_AIM_CC_PAIR=0)")});
    }
  }

  for (auto &block : imageOnes) snap.oneRDMs.push_back(std::move(block));
  for (auto &block : imageTwos) snap.twoRDMs.push_back(std::move(block));

  // Native energy manifest of the selected state, where its terms can be reproduced.
  {
    const std::string label = cc.states[static_cast<size_t>(selected)].nativeRoot >= 0
        ? "EOMCCSD_ROOT_" + std::to_string(cc.states[static_cast<size_t>(selected)].nativeRoot)
        : std::string("CCSD_LAMBDA_GROUND");
    const Prepared &pr = prepared[static_cast<size_t>(selected)];
    const auto &st = cc.states[static_cast<size_t>(selected)];
    auto &tpi = ref.aoints_->TPI;
    recordTwoElectronApproximationProvenance<IntsT>(snap, tpi);
    auto withhold = [&](const std::string &why) {
      withholdCorrelatedEnergyManifest<IntsT>(snap, tpi, why);
    };
    snap.nativeEnergy = NativeEnergyManifest{};
    if (const std::string why = nativeEnergyWithholdReason(ref, snap, refMeta); !why.empty()) {
      withhold(why);
    } else if (snap.hasExtFieldFrame) {
      withhold("applied field: the energy decomposition is not exported");
    } else if (!st.hasEnergy || !std::isfinite(st.energyHartree)) {
      withhold("no energy for the selected state");
    } else if (!ref.coreH) {
      withhold("the SCF was skipped: the core Hamiltonian of the reference was not built");
    } else if (ref.coreH->S().dimension() != NB || !ccPauliComponentsVanish(*ref.coreH)) {
      withhold("the core Hamiltonian is not a spin-free scalar operator");
    } else {
      std::vector<double> hS(NB * NB);
      for (size_t mu = 0; mu < NB; ++mu)
        for (size_t nu = 0; nu < NB; ++nu) hS[mu + nu * NB] = reVal(ref.coreH->S()(mu, nu));
      const double rawRef = ccTraceProduct(hS, mRef, NB);
      const double refOb = std::real(ref.OBEnergy);
      /* ChronusQ writes OBEnergy = 1/2 Tr(P_S H_S) with P_S the spin sum of the density and H_S the
       * spin sum of the core Hamiltonian; the evaluator is used only if it reproduces that energy of
       * the reference determinant. */
      const double calibration = rawRef != 0.0 ? refOb / rawRef : 0.0;
      if (!(std::abs(calibration - 0.5) < 1.0e-8)) {
        withhold("the one-electron energy evaluator does not reproduce the reference determinant's energy (ratio " +
                 ccFormat(calibration, 3) + ")");
      } else {
        const double e1 = calibration * ccTraceProduct(hS, pr.chargeM, NB);
        const double nuclear = ref.molecule().nucRepEnergy;
        const double total = st.energyHartree;
        snap.nativeEnergy = makeNativeEnergyManifest(
            label,
            {{"nuclear_repulsion", nuclear},
             {"one_electron", e1},
             {"two_electron", total - nuclear - e1},
             {"exchange_correlation", 0.0}},
            total);
      }
    }
  }
}


template <typename MatsT, typename IntsT>
WavefunctionSnapshot::QuantumSpeciesExport buildQuantumSpeciesExport(
    const std::string &label,
    SingleSlater<MatsT, IntsT> &spSS,
    bool isTDFrame,
    MCWaveFunction<MatsT, IntsT> *spMC,
    MCWaveFunction<MatsT, IntsT> *eMC,
    const WavefunctionSnapshot *eSnap,
    const std::vector<dcomplex> *eActiveRotation,
    InCore4indexTPI<MatsT> *gammaEP,
    bool gammaEIsFirst,
    size_t stateIndex,
    std::string *eaWithholdReasonOut = nullptr) {
  if (eaWithholdReasonOut) eaWithholdReasonOut->clear();
  WavefunctionSnapshot::QuantumSpeciesExport sp;
  sp.stateId = static_cast<int64_t>(stateIndex);
  const Molecule &mol = spSS.molecule();
  const UnfoldedBasisData ubasis = unfoldBasis(mol, spSS.basisSet(), false);
  sp.prims = ubasis.largePrims;
  sp.primCentersBohr = ubasis.largePrimCentersBohr;

  int32_t nearestAtom0 = 0;
  if (!spSS.basisSet().shells.empty())
    nearestAtom0 = findNearestAtom(mol, spSS.basisSet().shells[0].O);
  const auto &at = mol.atoms[nearestAtom0];

  sp.massMe = spSS.particle.mass;
  sp.charge = spSS.particle.charge;
  if (at.atomicNumber == 1 && at.massNumber == 2) {
    sp.symbol = (label == "QP" || label == "D") ? "D" : ("D_" + label);
    sp.spin = 1.0;
    sp.statistics = "BOSON";
  } else if (at.atomicNumber == 1 && at.massNumber == 3) {
    sp.symbol = (label == "QP" || label == "T") ? "T" : ("T_" + label);
    sp.spin = 0.5;
    sp.statistics = "FERMION";
  } else {
    sp.symbol = (label == "QP") ? "H" : label;
    sp.spin = 0.5;
    sp.statistics = "FERMION";
  }
  sp.nParticles = static_cast<double>(spSS.nO);

  const int32_t nPrims = sp.prims.nPrimitives;
  const size_t nAO = spSS.nAlphaOrbital() * spSS.nC;

  auto populatePrimRDM1FromAO = [&](const cqmatrix::Matrix<MatsT> &denAO) {
    sp.nOrb = 0;
    sp.primRDM1.assign(static_cast<size_t>(nPrims) * nPrims, 0.0);
    for (const auto &m1 : ubasis.aoToLarge) {
      for (const auto &m2 : ubasis.aoToLarge) {
        const double val = reVal(denAO(m1.aoIdx, m2.aoIdx)) * m1.weight * m2.weight;
        sp.primRDM1[static_cast<size_t>(m1.primIdx) * nPrims + m2.primIdx] += val;
      }
    }
    for (int32_t p = 0; p < nPrims; ++p) {
      for (int32_t q = p + 1; q < nPrims; ++q) {
        const size_t pq = static_cast<size_t>(p) * nPrims + q;
        const size_t qp = static_cast<size_t>(q) * nPrims + p;
        const double sym = 0.5 * (sp.primRDM1[pq] + sp.primRDM1[qp]);
        sp.primRDM1[pq] = sym;
        sp.primRDM1[qp] = sym;
      }
    }
  };

  if (spMC != nullptr) {
    const auto &mopart = spMC->MOPartition;
    const size_t nInact = mopart.nInact + mopart.nFCore;
    const size_t nCorrO = mopart.nCorrO;
    const size_t nOccAct = nInact + nCorrO;
    cqmatrix::Matrix<MatsT> *actRDM1 = stateIndex < spMC->oneRDM.size()
        ? &spMC->oneRDM[stateIndex] : nullptr;
    bool spHasNaturalOrbitals = false;
    std::vector<dcomplex> spActiveRotation;
    if (!isTDFrame && std::is_same_v<MatsT, double> && spSS.nC == 1 && nOccAct > 0u &&
        nOccAct <= nAO && spSS.aoints_ && spSS.aoints_->overlap &&
        spSS.aoints_->overlap->matrix().dimension() == nAO &&
        (actRDM1 || nCorrO == 0u) && ubasis.valid && nPrims > 0) {
      std::vector<dcomplex> refAO(nAO * nOccAct, 0.0);
      std::vector<dcomplex> refS(nAO * nAO, 0.0);
      std::vector<dcomplex> refPrim(static_cast<size_t>(nPrims) * nOccAct, 0.0);
      for (size_t m = 0; m < nOccAct; ++m) {
        for (size_t mu = 0; mu < nAO; ++mu) refAO[mu + m * nAO] = spSS.mo[0](mu, m);
        for (const auto &map : ubasis.aoToLarge)
          refPrim[static_cast<size_t>(map.primIdx) + m * static_cast<size_t>(nPrims)] +=
              dcomplex(reVal(spSS.mo[0](map.aoIdx, m)) * map.weight, 0.0);
      }
      const auto &srcS = spSS.aoints_->overlap->matrix();
      for (size_t nu = 0; nu < nAO; ++nu)
        for (size_t mu = 0; mu < nAO; ++mu)
          refS[mu + nu * nAO] = srcS(mu, nu);
      if (nCorrO > 0u && actRDM1) {
        std::vector<dcomplex> actRDM(nCorrO * nCorrO, 0.0);
        for (size_t p = 0; p < nCorrO; ++p)
          for (size_t q = 0; q < nCorrO; ++q)
            actRDM[p + q * nCorrO] = (*actRDM1)(p, q);
        const double expectedAct = sp.nParticles - static_cast<double>(nInact);
        const double maxOcc = (sp.statistics == "FERMION") ? 1.0 : std::max(0.0, expectedAct);
        ScalarNaturalOrbitals spNO;
        if (makeScalarNaturalOrbitals(nAO, static_cast<size_t>(nPrims), nOccAct, nInact, nCorrO,
                                      expectedAct, refAO, refS, refPrim, actRDM, spNO,
                                      1.0, maxOcc)) {
          sp.nOrb = static_cast<int32_t>(nOccAct);
          sp.orbOcc = std::move(spNO.occupations);
          sp.orbCoeffs.assign(nOccAct * static_cast<size_t>(nPrims), 0.0);
          bool realOK = true;
          for (size_t m = 0; m < nOccAct && realOK; ++m)
            for (int32_t ip = 0; ip < nPrims; ++ip) {
              const dcomplex c = spNO.primitiveCoefficients[static_cast<size_t>(ip) + m * static_cast<size_t>(nPrims)];
              if (!std::isfinite(std::real(c)) || std::abs(std::imag(c)) > 1.0e-10) {
                realOK = false;
                break;
              }
              sp.orbCoeffs[m * static_cast<size_t>(nPrims) + static_cast<size_t>(ip)] = std::real(c);
            }
          if (realOK) {
            sp.primRDM1.clear();
            spActiveRotation = std::move(spNO.activeRotation);
            spHasNaturalOrbitals = true;
          } else {
            sp.nOrb = 0;
            sp.orbOcc.clear();
            sp.orbCoeffs.clear();
          }
        }
      } else if (nCorrO == 0u) {
        double maxGramErr = 0.0;
        for (size_t p = 0; p < nInact; ++p)
          for (size_t q = 0; q < nInact; ++q) {
            dcomplex g = 0.0;
            for (size_t mu = 0; mu < nAO; ++mu)
              for (size_t nu = 0; nu < nAO; ++nu)
                g += std::conj(refAO[mu + p * nAO]) * refS[mu + nu * nAO] * refAO[nu + q * nAO];
            maxGramErr = std::max(maxGramErr, std::abs(g - dcomplex(p == q ? 1.0 : 0.0, 0.0)));
          }
        if (maxGramErr <= 1.0e-8) {
          sp.nOrb = static_cast<int32_t>(nInact);
          sp.orbOcc.assign(nInact, 1.0);
          sp.orbCoeffs.assign(nInact * static_cast<size_t>(nPrims), 0.0);
          for (size_t m = 0; m < nInact; ++m)
            for (int32_t ip = 0; ip < nPrims; ++ip)
              sp.orbCoeffs[m * static_cast<size_t>(nPrims) + static_cast<size_t>(ip)] =
                  std::real(refPrim[static_cast<size_t>(ip) + m * static_cast<size_t>(nPrims)]);
          sp.primRDM1.clear();
          spHasNaturalOrbitals = true;
        }
      }
    }
    if (!spHasNaturalOrbitals && (actRDM1 || nCorrO == 0u)) {
      cqmatrix::Matrix<MatsT> dMO(nOccAct);
      dMO.clear();
      for (size_t i = 0; i < nInact; ++i) dMO(i, i) = MatsT(1.0);
      if (actRDM1) {
        for (size_t t = 0; t < nCorrO; ++t)
          for (size_t u = 0; u < nCorrO; ++u)
            dMO(nInact + t, nInact + u) = (*actRDM1)(t, u);
      }
      cqmatrix::Matrix<MatsT> dAO(nAO);
      std::vector<MatsT> scr(nAO * nOccAct);
      blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::Trans,
                 nAO, nOccAct, nOccAct, MatsT(1.0), spSS.mo[0].pointer(), nAO,
                 dMO.pointer(), nOccAct, MatsT(0.0), scr.data(), nAO);
      blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::ConjTrans,
                 nAO, nAO, nOccAct, MatsT(1.0), scr.data(), nAO,
                 spSS.mo[0].pointer(), nAO, MatsT(0.0), dAO.pointer(), nAO);
      populatePrimRDM1FromAO(dAO);
    }

    if (gammaEP && eMC && eMC->MOPartition.nCorrO > 0 && nCorrO > 0) {
      const size_t eInact = eMC->MOPartition.nInact + eMC->MOPartition.nFCore;
      const size_t eCorr = eMC->MOPartition.nCorrO;
      const size_t eTotalOrb = eInact + eCorr;
      const size_t sTotalOrb = nInact + nCorrO;
      const bool useExtElectronicBasis = eSnap != nullptr && eSnap->nExtMO > 0;
      const RDM1Block *selectedERdm1 = nullptr;
      if (useExtElectronicBasis) {
        const size_t nExt = static_cast<size_t>(eSnap->nExtMO);
        const size_t nExt2 = nExt <= std::numeric_limits<size_t>::max() / nExt ? nExt * nExt : 0u;
        for (const auto &block : eSnap->oneRDMs) {
          if (block.stateId == eSnap->selectedStateId && block.dimension == eSnap->nExtMO &&
              nExt2 > 0u && block.re.size() == nExt2 &&
              (block.im.empty() ||
               std::all_of(block.im.begin(), block.im.end(),
                           [](double x) { return std::isfinite(x) && std::abs(x) <= 1.0e-13; }))) {
            selectedERdm1 = &block;
            break;
          }
        }
      }
      const bool baseReady = !isTDFrame && std::is_same_v<MatsT, double> &&
          eMC->getnC() == 1 && spSS.nC == 1 && spHasNaturalOrbitals &&
          eSnap != nullptr && sp.nOrb == static_cast<int32_t>(sTotalOrb) &&
          sp.orbOcc.size() == sTotalOrb && spActiveRotation.size() == nCorrO * nCorrO;
      const bool canRotateFull = baseReady && (useExtElectronicBasis
          ? (selectedERdm1 != nullptr && eSnap->nExtMO >= static_cast<int32_t>(eTotalOrb))
          : (eActiveRotation != nullptr && eSnap->nMO == static_cast<int32_t>(eTotalOrb) &&
             eSnap->moOcc.size() == eTotalOrb && eActiveRotation->size() == eCorr * eCorr));
      if (!canRotateFull) {
        if (eaWithholdReasonOut)
          *eaWithholdReasonOut =
              "cross-species e-a 2-RDM withheld: matching full-orbital real natural-orbital bases are unavailable";
      } else if (useExtElectronicBasis && eSnap->nExtMO > 128) {
        if (eaWithholdReasonOut)
          *eaWithholdReasonOut =
              "cross-species e-a 2-RDM withheld: extended electronic basis exceeds provider-independent 128-orbital eigensolver cutoff";
      } else {
        const size_t actDim = eCorr * nCorrO;
        std::vector<double> gAct(actDim * actDim, 0.0);
        bool finiteAct = true;
        for (size_t i = 0; i < eCorr && finiteAct; ++i)
          for (size_t j = 0; j < eCorr && finiteAct; ++j)
            for (size_t a = 0; a < nCorrO && finiteAct; ++a)
              for (size_t b = 0; b < nCorrO && finiteAct; ++b) {
                const MatsT v = gammaEIsFirst ? (*gammaEP)(i, j, a, b) : (*gammaEP)(a, b, i, j);
                const double vr = reVal(v);
                if (!std::isfinite(vr) || std::abs(imVal(v)) > 1.0e-10) {
                  finiteAct = false;
                  break;
                }
                gAct[(i * nCorrO + a) * actDim + (j * nCorrO + b)] = vr;
              }
        size_t outEOrb = eTotalOrb;
        std::vector<double> eTargetOcc;
        std::vector<double> fullG;
        size_t pairDim = 0u;
        bool validBuild = finiteAct;
        if (useExtElectronicBasis) {
          const size_t nExt = static_cast<size_t>(eSnap->nExtMO);
          outEOrb = nExt;
          if (nExt > std::numeric_limits<size_t>::max() / sTotalOrb) {
            validBuild = false;
          } else {
            pairDim = nExt * sTotalOrb;
            if (pairDim > std::numeric_limits<size_t>::max() / pairDim ||
                pairDim * pairDim > 16u * 1024u * 1024u)
              validBuild = false;
          }
          std::vector<double> uRev;
          if (validBuild)
            validBuild = diagonalizeOneRdmLikeAim(
                eSnap->nExtMO, selectedERdm1->re.data(), eTargetOcc, uRev);
          if (validBuild) {
            // Rotate only species active indices (a, b) -> (A, B); electronic (i, j) stay in reference active MO basis.
            std::vector<double> gSp1(actDim * actDim, 0.0);
            std::vector<double> gActSpNO(actDim * actDim, 0.0);
            for (size_t i = 0; i < eCorr; ++i)
              for (size_t j = 0; j < eCorr; ++j)
                for (size_t A = 0; A < nCorrO; ++A)
                  for (size_t b = 0; b < nCorrO; ++b) {
                    double sum = 0.0;
                    for (size_t a = 0; a < nCorrO; ++a)
                      sum += std::real(spActiveRotation[a + A * nCorrO]) *
                             gAct[(i * nCorrO + a) * actDim + (j * nCorrO + b)];
                    gSp1[(i * nCorrO + A) * actDim + (j * nCorrO + b)] = sum;
                  }
            for (size_t i = 0; i < eCorr; ++i)
              for (size_t j = 0; j < eCorr; ++j)
                for (size_t A = 0; A < nCorrO; ++A)
                  for (size_t B = 0; B < nCorrO; ++B) {
                    double sum = 0.0;
                    for (size_t b = 0; b < nCorrO; ++b)
                      sum += std::real(spActiveRotation[b + B * nCorrO]) *
                             gSp1[(i * nCorrO + A) * actDim + (j * nCorrO + b)];
                    gActSpNO[(i * nCorrO + A) * actDim + (j * nCorrO + B)] = sum;
                  }

            const size_t refPairDim = eTotalOrb * sTotalOrb;
            std::vector<double> gRef(refPairDim * refPairDim, 0.0);
            for (size_t p = 0; p < eInact; ++p)
              for (size_t A = 0; A < sTotalOrb; ++A) {
                const size_t idx = p * sTotalOrb + A;
                gRef[idx * refPairDim + idx] = selectedERdm1->re[p * nExt + p] * sp.orbOcc[A];
              }
            for (size_t p = eInact; p < eTotalOrb; ++p)
              for (size_t q = eInact; q < eTotalOrb; ++q) {
                for (size_t A = 0; A < nInact; ++A)
                  gRef[(p * sTotalOrb + A) * refPairDim + (q * sTotalOrb + A)] =
                      selectedERdm1->re[p * nExt + q] * sp.orbOcc[A];
                for (size_t A = 0; A < nCorrO; ++A)
                  for (size_t B = 0; B < nCorrO; ++B) {
                    const size_t row = p * sTotalOrb + (nInact + A);
                    const size_t col = q * sTotalOrb + (nInact + B);
                    gRef[row * refPairDim + col] =
                        gActSpNO[((p - eInact) * nCorrO + A) * actDim + ((q - eInact) * nCorrO + B)];
                  }
              }

            // Contract (p, q in 0..eTotalOrb-1) -> (I, J in 0..nExt-1) via uRev (row I, col p).
            std::vector<double> half(pairDim * refPairDim, 0.0);
            for (size_t I = 0; I < nExt; ++I) {
              const double *uRow = uRev.data() + I * nExt;
              for (size_t A = 0; A < sTotalOrb; ++A) {
                double *hRow = half.data() + (I * sTotalOrb + A) * refPairDim;
                for (size_t p = 0; p < eTotalOrb; ++p) {
                  const double up = uRow[p];
                  if (up == 0.0) continue;
                  const double *gRow = gRef.data() + (p * sTotalOrb + A) * refPairDim;
                  for (size_t c = 0; c < refPairDim; ++c) hRow[c] += up * gRow[c];
                }
              }
            }
            fullG.assign(pairDim * pairDim, 0.0);
            for (size_t I = 0; I < nExt; ++I)
              for (size_t A = 0; A < sTotalOrb; ++A) {
                const double *hRow = half.data() + (I * sTotalOrb + A) * refPairDim;
                double *fRow = fullG.data() + (I * sTotalOrb + A) * pairDim;
                for (size_t J = 0; J < nExt; ++J) {
                  const double *uCol = uRev.data() + J * nExt;
                  for (size_t B = 0; B < sTotalOrb; ++B) {
                    double sum = 0.0;
                    for (size_t q = 0; q < eTotalOrb; ++q)
                      sum += uCol[q] * hRow[q * sTotalOrb + B];
                    fRow[J * sTotalOrb + B] = sum;
                  }
                }
              }
          }
        } else {
          // Rotate active block: G_NO[I,J;A,B] = sum_{p,q,a,b} Ue[p,I] Ue[q,J] Us[a,A] Us[b,B] G_ref[p,q;a,b]
          eTargetOcc = eSnap->moOcc;
          pairDim = eTotalOrb * sTotalOrb;
          std::vector<double> gRot1(actDim * actDim, 0.0);
          std::vector<double> gRot2(actDim * actDim, 0.0);
          std::vector<double> gRot3(actDim * actDim, 0.0);
          std::vector<double> gActNO(actDim * actDim, 0.0);
          if (validBuild) {
            for (size_t I = 0; I < eCorr; ++I)
              for (size_t j = 0; j < eCorr; ++j)
                for (size_t a = 0; a < nCorrO; ++a)
                  for (size_t b = 0; b < nCorrO; ++b) {
                    double sum = 0.0;
                    for (size_t p = 0; p < eCorr; ++p)
                      sum += std::real((*eActiveRotation)[p + I * eCorr]) *
                             gAct[(p * nCorrO + a) * actDim + (j * nCorrO + b)];
                    gRot1[(I * nCorrO + a) * actDim + (j * nCorrO + b)] = sum;
                  }
            for (size_t I = 0; I < eCorr; ++I)
              for (size_t J = 0; J < eCorr; ++J)
                for (size_t a = 0; a < nCorrO; ++a)
                  for (size_t b = 0; b < nCorrO; ++b) {
                    double sum = 0.0;
                    for (size_t q = 0; q < eCorr; ++q)
                      sum += std::real((*eActiveRotation)[q + J * eCorr]) *
                             gRot1[(I * nCorrO + a) * actDim + (q * nCorrO + b)];
                    gRot2[(I * nCorrO + a) * actDim + (J * nCorrO + b)] = sum;
                  }
            for (size_t I = 0; I < eCorr; ++I)
              for (size_t J = 0; J < eCorr; ++J)
                for (size_t A = 0; A < nCorrO; ++A)
                  for (size_t b = 0; b < nCorrO; ++b) {
                    double sum = 0.0;
                    for (size_t a = 0; a < nCorrO; ++a)
                      sum += std::real(spActiveRotation[a + A * nCorrO]) *
                             gRot2[(I * nCorrO + a) * actDim + (J * nCorrO + b)];
                    gRot3[(I * nCorrO + A) * actDim + (J * nCorrO + b)] = sum;
                  }
            for (size_t I = 0; I < eCorr; ++I)
              for (size_t J = 0; J < eCorr; ++J)
                for (size_t A = 0; A < nCorrO; ++A)
                  for (size_t B = 0; B < nCorrO; ++B) {
                    double sum = 0.0;
                    for (size_t b = 0; b < nCorrO; ++b)
                      sum += std::real(spActiveRotation[b + B * nCorrO]) *
                             gRot3[(I * nCorrO + A) * actDim + (J * nCorrO + b)];
                    gActNO[(I * nCorrO + A) * actDim + (J * nCorrO + B)] = sum;
                  }
          }
          fullG.assign(pairDim * pairDim, 0.0);
          if (validBuild) {
            for (size_t i = 0; i < eInact; ++i)
              for (size_t a = 0; a < nInact; ++a) {
                const size_t idx = i * sTotalOrb + a;
                fullG[idx * pairDim + idx] = eTargetOcc[i];
              }
            for (size_t i = 0; i < eInact; ++i)
              for (size_t a = nInact; a < sTotalOrb; ++a) {
                const size_t idx = i * sTotalOrb + a;
                fullG[idx * pairDim + idx] = eTargetOcc[i] * sp.orbOcc[a];
              }
            for (size_t i = eInact; i < eTotalOrb; ++i)
              for (size_t a = 0; a < nInact; ++a) {
                const size_t idx = i * sTotalOrb + a;
                fullG[idx * pairDim + idx] = eTargetOcc[i];
              }
            for (size_t I = 0; I < eCorr; ++I)
              for (size_t J = 0; J < eCorr; ++J)
                for (size_t A = 0; A < nCorrO; ++A)
                  for (size_t B = 0; B < nCorrO; ++B) {
                    const size_t row = (eInact + I) * sTotalOrb + (nInact + A);
                    const size_t col = (eInact + J) * sTotalOrb + (nInact + B);
                    fullG[row * pairDim + col] = gActNO[(I * nCorrO + A) * actDim + (J * nCorrO + B)];
                  }
          }
        }
        bool validEa = validBuild && pairDim > 0u && fullG.size() == pairDim * pairDim;
        auto closeEa = [](double a, double b) {
          return std::isfinite(a) && std::isfinite(b) &&
              std::abs(a - b) <= 1.0e-6 * std::max(1.0, std::max(std::abs(a), std::abs(b)));
        };
        double trEa = 0.0;
        for (size_t r = 0; r < pairDim && validEa; ++r) {
          for (size_t c = 0; c < pairDim && validEa; ++c) {
            if (!closeEa(fullG[r * pairDim + c], fullG[c * pairDim + r])) validEa = false;
          }
          trEa += fullG[r * pairDim + r];
        }
        const double neCount = static_cast<double>(eSnap->nElectrons);
        const double nsCount = sp.nParticles;
        if (validEa && !closeEa(trEa, neCount * nsCount)) validEa = false;
        for (size_t i = 0; i < outEOrb && validEa; ++i)
          for (size_t j = 0; j < outEOrb && validEa; ++j) {
            double contracted = 0.0;
            for (size_t a = 0; a < sTotalOrb; ++a)
              contracted += fullG[(i * sTotalOrb + a) * pairDim + (j * sTotalOrb + a)];
            const double expected = (i == j) ? nsCount * eTargetOcc[i] : 0.0;
            if (!closeEa(contracted, expected)) validEa = false;
          }
        for (size_t a = 0; a < sTotalOrb && validEa; ++a)
          for (size_t b = 0; b < sTotalOrb && validEa; ++b) {
            double contracted = 0.0;
            for (size_t i = 0; i < outEOrb; ++i)
              contracted += fullG[(i * sTotalOrb + a) * pairDim + (i * sTotalOrb + b)];
            const double expected = (a == b) ? neCount * sp.orbOcc[a] : 0.0;
            if (!closeEa(contracted, expected)) validEa = false;
          }
        if (validEa) {
          sp.hasEa2RDM = true;
          sp.eaNEOrb = static_cast<int32_t>(outEOrb);
          sp.eaNSpOrb = static_cast<int32_t>(sTotalOrb);
          sp.gammaEa = std::move(fullG);
        } else if (eaWithholdReasonOut) {
          *eaWithholdReasonOut =
              "cross-species e-a 2-RDM withheld: reconstructed full-orbital tensor failed symmetry, trace, or partial-trace validation";
        }
      }
    }
  } else if (isTDFrame || std::is_same_v<MatsT, dcomplex>) {
    populatePrimRDM1FromAO(spSS.onePDM->S());
  } else {
    sp.nOrb = static_cast<int32_t>(spSS.nO);
    sp.orbOcc.assign(sp.nOrb, 1.0);
    sp.orbCoeffs.assign(static_cast<size_t>(sp.nOrb) * nPrims, 0.0);
    for (int32_t m = 0; m < sp.nOrb; ++m) {
      for (const auto &map : ubasis.aoToLarge) {
        sp.orbCoeffs[static_cast<size_t>(m) * nPrims + map.primIdx] +=
            reVal(spSS.mo[0](map.aoIdx, m)) * map.weight;
      }
    }
  }
  return sp;
}

template <typename MatsT, typename IntsT>
void populateMultiParticleSingleSlaterTyped(
    WavefunctionSnapshot &snap,
    MultiParticleSS<MatsT, IntsT> &mpss,
    const EMPerturbation &pert,
    const ExportMetadata &meta) {
  std::string eLabel = "E";
  const auto &order = mpss.getOrder();
  if (!mpss.getSubsystemMap().count(eLabel) && !order.empty()) eLabel = order.front();
  auto eSS = mpss.getSubSS(eLabel);
  if (!eSS) return;

  ExportMetadata eMeta = meta;
  if (eMeta.methodName.empty()) eMeta.methodName = mpss.refShortName_;
  populateSingleSlaterTyped(snap, *eSS, pert, eMeta);
  snap.nativeEnergy = NativeEnergyManifest{};
  snap.nativeEnergy.withheldReason = "multicomponent (NEO) state: the electronic subsystem energy is not the state energy";
  if (mpss.hasInterXC()) {
    snap.isKSDFT = true;
    snap.pairUnavailable = true;
  }

  snap.mcCoordinateFrame = "body_frame";
  snap.mcRdmNorm = "PARTICLE_COUNTING";
  snap.quantumSpecies.clear();
  for (const auto &label : order) {
    if (label == eLabel) continue;
    auto spSS = mpss.getSubSS(label);
    if (!spSS) continue;
    snap.quantumSpecies.push_back(buildQuantumSpeciesExport<MatsT, IntsT>(
        label, *spSS, meta.isTDFrame, nullptr, nullptr, nullptr, nullptr, nullptr, true, 0u));
  }
}

template <typename MatsT, typename IntsT>
void populateMultiParticleMCWaveFunctionTyped(
    WavefunctionSnapshot &snap,
    MultiParticleMCWaveFunction<MatsT, IntsT> &mpwfn,
    const EMPerturbation &pert,
    const ExportMetadata &meta) {
  std::string eLabel = "E";
  const auto order = mpwfn.getOrder();
  auto eWfn = mpwfn.getSubMCWaveFunction(eLabel);
  if (!eWfn && !order.empty()) {
    eLabel = order.front();
    eWfn = mpwfn.getSubMCWaveFunction(eLabel);
  }
  if (!eWfn) return;

  ExportMetadata eMeta = meta;
  if (eMeta.methodName.empty()) {
    if (eWfn->MOPartition.scheme == GAS) eMeta.methodName = "NEO-GASSCF";
    else if (eWfn->MOPartition.scheme == RAS) eMeta.methodName = "NEO-RASSCF";
    else eMeta.methodName = "NEO-CASSCF";
  }
  std::vector<dcomplex> eActiveRotation;
  populateMCWaveFunctionTyped(snap, *eWfn, pert, eMeta, &eActiveRotation);
  snap.nativeEnergy = NativeEnergyManifest{};
  snap.nativeEnergy.withheldReason = "multicomponent (NEO) state: the electronic subsystem energy is not the state energy";
  rebuildCorrelatedStateCatalog(snap, meta, correlatedDensityKind(eMeta),
                                mpwfn.NStates, mpwfn.StateEnergy.get(), mpwfn.SAWeight,
                                mpwfn.StateAverage, mpwfn.SSqState, mpwfn.SExpectState);

  snap.mcCoordinateFrame = "body_frame";
  snap.mcRdmNorm = "PARTICLE_COUNTING";
  snap.quantumSpecies.clear();
  const size_t selectedRoot = snap.selectedStateId >= 0
      ? static_cast<size_t>(snap.selectedStateId) : 0u;
  for (auto &state : snap.stateIdentities) {
    appendDataStatus(state, "non-electronic species active 2-RDMs are not represented in the ChronusQ AIM export schema");
    if (snap.selectedStateId < 0 && state.stateId == 0)
      appendDataStatus(state, "requested selected root is unavailable; non-electronic species payload falls back to state 0 and is not selected");
    else if (snap.selectedStateId < 0 || state.stateId != snap.selectedStateId)
      appendDataStatus(state, "non-electronic species and cross-species RDM payloads are emitted only for the selected root");
  }
  for (const auto &label : order) {
    if (label == eLabel) continue;
    auto spWfn = mpwfn.getSubMCWaveFunction(label);
    if (!spWfn) continue;
    InCore4indexTPI<MatsT> *gammaPtr = nullptr;
    bool eFirst = true;
    auto fwd = mpwfn.getCrossTwoRDM(selectedRoot, eLabel, label);
    if (fwd) {
      gammaPtr = fwd.get();
      eFirst = true;
    } else {
      auto rev = mpwfn.getCrossTwoRDM(selectedRoot, label, eLabel);
      if (rev) {
        gammaPtr = rev.get();
        eFirst = false;
      }
    }
    std::string eaWithholdReason;
    snap.quantumSpecies.push_back(buildQuantumSpeciesExport<MatsT, IntsT>(
        label, spWfn->reference(), meta.isTDFrame, spWfn.get(), eWfn.get(),
        &snap, &eActiveRotation, gammaPtr, eFirst, selectedRoot, &eaWithholdReason));
    if (!eaWithholdReason.empty()) {
      for (auto &state : snap.stateIdentities)
        if (state.stateId == snap.selectedStateId)
          appendDataStatus(state, eaWithholdReason);
    }
  }
}

bool nativeDcbManifestComplete(const WavefunctionSnapshot &snap, const StateIdentityRecord &state) {
  if (!snap.nativeEnergy.present || snap.nativeEnergy.state.empty() ||
      snap.nativeOperator.smallSmallModel != "NONE") return false;

  double total = 0.0, oneElectron = 0.0, nuclearRepulsion = 0.0, twoElectron = 0.0;
  bool hasTotal = false, hasOneElectron = false, hasNuclearRepulsion = false, hasTwoElectron = false;
  for (const auto &term : snap.nativeEnergy.terms) {
    if (!std::isfinite(term.value)) return false;
    if (term.name == "total") {
      if (hasTotal) return false;
      total = term.value;
      hasTotal = true;
    } else if (term.name == "one_electron") {
      if (hasOneElectron) return false;
      oneElectron = term.value;
      hasOneElectron = true;
    } else if (term.name == "nuclear_repulsion") {
      if (hasNuclearRepulsion) return false;
      nuclearRepulsion = term.value;
      hasNuclearRepulsion = true;
    } else if (term.name == "two_electron") {
      if (hasTwoElectron) return false;
      twoElectron = term.value;
      hasTwoElectron = true;
    } else if (term.value != 0.0) {
      return false;
    }
  }
  if (!hasTotal || !hasOneElectron || !hasNuclearRepulsion || !hasTwoElectron || !state.hasEnergy)
    return false;
  const double componentSum = oneElectron + nuclearRepulsion + twoElectron;
  return std::abs(total - state.energyHartree) <=
             1.0e-8 * std::max(1.0, std::abs(state.energyHartree)) &&
         std::abs(componentSum - total) <= 1.0e-6;
}

bool nativeMetadataToken(const std::string &value, size_t capacity) {
  if (value.empty() || value.size() >= capacity) return false;
  return std::all_of(value.begin(), value.end(), [](unsigned char c) { return std::isspace(c) == 0; });
}

} // namespace

void attachNative4cOperatorMetadata(WavefunctionSnapshot &snap) {
  snap.native4cOperatorMetadata.clear();
  if (!snap.isFourComp || !snap.quantumSpecies.empty() || snap.relHamiltonian != "4C-DCB" ||
      !snap.nativeOperator.present || snap.nativeOperator.classes[0] != 1 ||
      snap.nativeOperator.classes[3] != 1 ||
      (snap.nativeOperator.classes[1] == 0 && snap.nativeOperator.classes[2] == 1) ||
      !snap.nativeEnergy.present || snap.selectedStateId < 0 || !std::isfinite(snap.speedOfLightAU) ||
      !(snap.speedOfLightAU > 0.0)) return;

  const StateIdentityRecord *state = nullptr;
  for (const auto &candidate : snap.stateIdentities) {
    if (candidate.stateId != snap.selectedStateId || !candidate.selected) continue;
    if (state) return;
    state = &candidate;
  }
  if (!state || !state->solved || !state->converged || !state->hasEnergy ||
      !nativeMetadataToken(state->symmetry, 64u) || state->method.empty() || state->spinSector.empty() ||
      (state->densityKind != "SCF" && state->densityKind != "DHF" &&
       state->densityKind != "PRIMARY_ORBITALS" &&
       state->densityKind != "CI_UNRELAXED" && state->densityKind != "ZVEC_RELAXED")) return;
  const bool validRoot = state->hasNativeRoot
      ? (state->nativeRootResolved &&
         (state->nativeRootIndexBase == 0 || state->nativeRootIndexBase == 1) &&
         state->nativeRoot >= state->nativeRootIndexBase)
      : (state->nativeRootIndexBase == -1);
  if (!validRoot) return;

  const RDMBlockLink *oneRdmLink = nullptr;
  for (const auto &link : state->links) {
    if (link.rank != 1u || link.storage != "RDM_BLOCK" || link.densityKind != state->densityKind) continue;
    if (oneRdmLink) return;
    oneRdmLink = &link;
  }
  if (!oneRdmLink || oneRdmLink->wfxOrdinal < 1 ||
      !nativeMetadataToken(state->densityKind, 64u) ||
      !nativeMetadataToken(state->method, 64u) ||
      !nativeMetadataToken(state->symmetry, 64u) ||
      !nativeMetadataToken(state->spinSector, 32u) ||
      !nativeMetadataToken(snap.nativeEnergy.state, 128u)) return;

  const bool complete = nativeDcbManifestComplete(snap, *state);
  std::ostringstream metadata;
  metadata << "VERSION 1\n"
           << "OPERATOR 4C-DCB\n"
           << "KERNEL AIM_4C_BREIT_INSTANTANEOUS_V1\n"
           << "FREQUENCY_MODEL INSTANTANEOUS\n"
           << "SIGN_CONVENTION AIM_4C_BIE_V1\n"
           << "TREATMENT VARIATIONAL\n"
           << "TERM_SOURCE AIM_NATIVE_ENERGY_TERMS\n"
           << "WFX_STATE " << oneRdmLink->wfxOrdinal << "\n"
           << "STATE_ID " << state->stateId << "\n"
           << "DENSITY_KIND " << state->densityKind << "\n"
           << "MANIFEST_STATE " << snap.nativeEnergy.state << "\n"
           << "NATIVE_ROOT " << (state->hasNativeRoot ? std::to_string(state->nativeRoot) : "NA") << "\n"
           << "ROOT_INDEX_BASE " << (state->hasNativeRoot ? std::to_string(state->nativeRootIndexBase) : "NA") << "\n"
           << "METHOD " << state->method << "\n"
           << "SYMMETRY " << state->symmetry << "\n"
           << "SPIN_SECTOR " << state->spinSector << "\n"
           << "STATE_ENERGY_HARTREE " << std::setprecision(17) << std::scientific << state->energyHartree << "\n"
           << "C_AU " << std::setprecision(17) << std::scientific << snap.speedOfLightAU << "\n"
           << "SCALE 1\n"
           << "GAUNT_CURRENT_SCOPE FULL_4C\n"
           << "RETARDATION_CURRENT_SCOPE FULL_4C\n"
           << "GAUNT_INCLUDED 1\n"
           << "RETARDATION_INCLUDED 1\n"
           << "OPERATOR_MATCH " << (complete ? "EXACT" : "UNKNOWN") << "\n"
           << "COMPLETE " << (complete ? 1 : 0) << "\n";
  snap.native4cOperatorMetadata = metadata.str();
}

bool singleSlaterScfSkippedOnDensityGuess(const SingleSlaterBase &ss) {
  /* The parser turns SCF/ALG=SKIP into the conventional algorithm with energyOnly set (the
   * enumerator _SKIP_SCF is never assigned), and energyOnly is also set for the final step of a
   * stepwise NEO optimization and for X2C.FOCK. A density guess is what leaves no orbitals behind.
   * The multicomponent (NEO) states form their own orbitals in every step. */
  return ss.scfControls.energyOnly && ss.scfControls.guess == READDEN &&
         dynamic_cast<const MultiParticleSSBase *>(&ss) == nullptr;
}

WavefunctionSnapshot extractSnapshotFromSingleSlater(
    SingleSlaterBase &ss, const EMPerturbation &pert, const ExportMetadata &meta) {
  WavefunctionSnapshot snap;
  if (auto *p = dynamic_cast<MultiParticleSS<double, double> *>(&ss))
    populateMultiParticleSingleSlaterTyped(snap, *p, pert, meta);
  else if (auto *p = dynamic_cast<MultiParticleSS<dcomplex, double> *>(&ss))
    populateMultiParticleSingleSlaterTyped(snap, *p, pert, meta);
  else if (auto *p = dynamic_cast<MultiParticleSS<dcomplex, dcomplex> *>(&ss))
    populateMultiParticleSingleSlaterTyped(snap, *p, pert, meta);
  else if (auto *p = dynamic_cast<SingleSlater<double, double> *>(&ss)) {
    populateSingleSlaterTyped(snap, *p, pert, meta);
    attachKohnShamFunctionalDefinition(snap, *p, meta);
  } else if (auto *p = dynamic_cast<SingleSlater<dcomplex, double> *>(&ss)) {
    populateSingleSlaterTyped(snap, *p, pert, meta);
    attachKohnShamFunctionalDefinition(snap, *p, meta);
  } else if (auto *p = dynamic_cast<SingleSlater<dcomplex, dcomplex> *>(&ss)) {
    populateSingleSlaterTyped(snap, *p, pert, meta);
    attachKohnShamFunctionalDefinition(snap, *p, meta);
  }
  finalizeStateRdmLinks(snap);
  /* The state text is capped, and the notes finalizeStateRdmLinks appends to a spinor state replace
   * the whole text with a bare "omitted" marker when they do not fit. A skipped SCF must never lose
   * the statement that its density is not a stationary state. */
  if (meta.sourceCalculationSkipped && !meta.isTDFrame)
    for (auto &state : snap.stateIdentities)
      if (state.stateId == 0) prioritizeDataStatus(state, kSkippedScfDataStatus);
  attachNative4cOperatorMetadata(snap);
  return snap;
}

WavefunctionSnapshot extractSnapshotFromMCWaveFunction(
    MCWaveFunctionBase &mcwfn, const EMPerturbation &pert, const ExportMetadata &meta) {
  WavefunctionSnapshot snap;
  if (auto *p = dynamic_cast<MultiParticleMCWaveFunction<double, double> *>(&mcwfn))
    populateMultiParticleMCWaveFunctionTyped(snap, *p, pert, meta);
  else if (auto *p = dynamic_cast<MultiParticleMCWaveFunction<dcomplex, double> *>(&mcwfn))
    populateMultiParticleMCWaveFunctionTyped(snap, *p, pert, meta);
  else if (auto *p = dynamic_cast<MultiParticleMCWaveFunction<dcomplex, dcomplex> *>(&mcwfn))
    populateMultiParticleMCWaveFunctionTyped(snap, *p, pert, meta);
  else if (auto *p = dynamic_cast<MCWaveFunction<double, double> *>(&mcwfn))
    populateMCWaveFunctionTyped(snap, *p, pert, meta);
  else if (auto *p = dynamic_cast<MCWaveFunction<dcomplex, double> *>(&mcwfn))
    populateMCWaveFunctionTyped(snap, *p, pert, meta);
  else if (auto *p = dynamic_cast<MCWaveFunction<dcomplex, dcomplex> *>(&mcwfn))
    populateMCWaveFunctionTyped(snap, *p, pert, meta);
  finalizeStateRdmLinks(snap);
  attachNative4cOperatorMetadata(snap);
  return snap;
}

WavefunctionSnapshot extractSnapshotFromPostHartreeFock(
    PostHartreeFockBase &posthf, const EMPerturbation &pert, const ExportMetadata &meta) {
  WavefunctionSnapshot snap;
  if (auto *p = dynamic_cast<PostHartreeFock<double, double> *>(&posthf))
    populatePostHFTyped(snap, *p, pert, meta);
  else if (auto *p = dynamic_cast<PostHartreeFock<dcomplex, double> *>(&posthf))
    populatePostHFTyped(snap, *p, pert, meta);
  else if (auto *p = dynamic_cast<PostHartreeFock<dcomplex, dcomplex> *>(&posthf))
    populatePostHFTyped(snap, *p, pert, meta);
  finalizeStateRdmLinks(snap);
  attachNative4cOperatorMetadata(snap);
  return snap;
}

WavefunctionSnapshot extractSnapshotFromCoupledCluster(
    SingleSlaterBase &reference, const EMPerturbation &pert, const CoupledClusterExport &cc,
    const ExportMetadata &meta) {
  WavefunctionSnapshot snap;
  if (auto *p = dynamic_cast<SingleSlater<double, double> *>(&reference))
    populateCoupledClusterTyped(snap, *p, pert, meta, cc);
  else if (auto *p = dynamic_cast<SingleSlater<dcomplex, double> *>(&reference))
    populateCoupledClusterTyped(snap, *p, pert, meta, cc);
  else
    snap.basisExportValid = false;  // complex integrals (GIAO) are not coupled-cluster references
  finalizeStateRdmLinks(snap);
  attachNative4cOperatorMetadata(snap);
  return snap;
}

bool coupledClusterExportRequested() {
  const char *envDir = std::getenv("CHRONUSQ_AIM_EXPORT_DIR");
  return envDir && *envDir;
}

namespace {
std::string sanitizeStem(const std::string &stem) {
  std::filesystem::path p(stem);
  std::string s = p.stem().string();
  return s.empty() ? "chronusq" : s;
}

/* Say once per export what was left out of the native-operator description, so that a missing
 * block is a stated decision and not a silent absence. Time-dependent frames repeat the same
 * reasons and stay quiet. */
void reportWithheldNativeData(const WavefunctionSnapshot &snap, const ExportMetadata &meta) {
  if (meta.isTDFrame) return;
  if (snap.isFourComp && !snap.nativeOperator.present && !snap.nativeOperator.withheldReason.empty())
    std::fprintf(stderr, "[AIM] four-component operator description not exported, label %s: %s\n",
                 snap.relHamiltonian.c_str(), snap.nativeOperator.withheldReason.c_str());
  if (!snap.nativeEnergy.present && !snap.nativeEnergy.withheldReason.empty())
    std::fprintf(stderr, "[AIM] native energy manifest not exported: %s\n",
                 snap.nativeEnergy.withheldReason.c_str());
  if (snap.isKSDFT && snap.quantumSpecies.empty() && !snap.xcDefinition.present &&
      !snap.xcDefinition.withheldReason.empty())
    std::fprintf(stderr, "[AIM] exchange-correlation functional definition not exported: %s\n",
                 snap.xcDefinition.withheldReason.c_str());
}

void maybeRunDirectExport(
    const WavefunctionSnapshot &snap,
    const std::string &wfxPath,
    const std::string &h5Path,
    const std::string &dir,
    const std::string &stem) {
#ifdef CQ_ENABLE_AIM_DIRECT
  const char *envDirect = std::getenv("CHRONUSQ_AIM_DIRECT");
  if (!envDirect || !*envDirect || std::string(envDirect) == "0") return;
  if (!snap.quantumSpecies.empty()) {
    DirectMcReport report;
    if (!runDirectMcAimAnalysis(snap, 0, &report, wfxPath)) {
      std::fprintf(stderr, "[AIM-DIRECT] ChronusQ multicomponent analysis failed\n");
    } else {
      std::fprintf(stderr,
                   "[AIM-DIRECT] ChronusQ basins=%d species=%d sum_Gamma_N=%.12g "
                   "closure=%.3e unconverged=%d\n",
                   report.nBasins, report.nSpecies, report.sumGammaN,
                   report.closureResidualGammaN, report.nUnconvergedBasins);
    }
    return;
  }
  if (!h5Path.empty()) {
    int32_t directBieMode = 2; // AIM_H5_BIE_AUTO
    if (const char *envBie = std::getenv("CHRONUSQ_AIM_DIRECT_BIE"); envBie && *envBie) {
      std::string mode = envBie;
      std::transform(mode.begin(), mode.end(), mode.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      if (mode == "off" || mode == "0") directBieMode = 0;      // AIM_H5_BIE_OFF
      else if (mode == "on" || mode == "1") directBieMode = 1;  // AIM_H5_BIE_ON
      else directBieMode = 2;                                    // AIM_H5_BIE_AUTO
    }
    std::string outAimH5 = (std::filesystem::path(dir) / (stem + "_aim.aimh5")).string();
    std::string outAimWfx = (std::filesystem::path(dir) / (stem + "_aim.wfx")).string();
    if (!runDirectAimAnalysis(h5Path, outAimH5, outAimWfx, directBieMode)) {
      std::string refusalCode, refusalReason;
      int32_t nDeg = 0;
      if (readDirectAimRefusal(outAimH5, refusalCode, refusalReason, nDeg)) {
        std::fprintf(stderr, "[AIM-DIRECT] ChronusQ AIM-H5 project refused (%s): %s\n",
                     refusalCode.c_str(), refusalReason.c_str());
      } else {
        std::fprintf(stderr, "[AIM-DIRECT] ChronusQ AIM-H5 analysis failed\n");
      }
    }
  }
#else
  (void)snap;
  (void)wfxPath;
  (void)h5Path;
  (void)dir;
  (void)stem;
#endif
}
} // namespace

void autoExportSingleSlater(
    SingleSlaterBase &ss, const EMPerturbation &pert,
    const std::string &stem, bool isTDFrame, double timeAU, int32_t timeStepIndex,
    bool sourceCalculationConverged) {
  if (MPIRank(ss.comm) != 0) return;
  const char *envDir = std::getenv("CHRONUSQ_AIM_EXPORT_DIR");
  if (!envDir || !*envDir) return;
  ExportMetadata meta;
  meta.outputDir = envDir;
  meta.stem = sanitizeStem(stem);
  meta.isTDFrame = isTDFrame;
  meta.timeAU = timeAU;
  meta.timeStepIndex = timeStepIndex;
  meta.sourceCalculationCompleted = true;
  meta.sourceCalculationSkipped = !isTDFrame && singleSlaterScfSkippedOnDensityGuess(ss);
  meta.sourceCalculationConverged =
      singleSlaterExportConverged(sourceCalculationConverged, meta.sourceCalculationSkipped);
  auto snap = extractSnapshotFromSingleSlater(ss, pert, meta);
  if (meta.sourceCalculationCompleted && meta.sourceCalculationConverged && !isTDFrame &&
      dynamic_cast<MultiParticleSSBase *>(&ss) == nullptr &&
      std::isfinite(ss.scfControls.rmsdPConvTol) && ss.scfControls.rmsdPConvTol > 0.0) {
    snap.hasScfDensityConvergence = true;
    snap.scfDensityConvergence = ss.scfControls.rmsdPConvTol;
  }
  reportWithheldNativeData(snap, meta);
  std::string outPath, outH5;
#ifdef CQ_ENABLE_AIM_WFX
  outPath = (std::filesystem::path(envDir) / (meta.stem + ".wfx")).string();
  if (isTDFrame) appendTdWfxFrame(outPath, snap);
  else writeWfxFile(outPath, snap);
#endif
#ifdef CQ_ENABLE_AIM_H5
  outH5 = (std::filesystem::path(envDir) / (meta.stem + ".aimh5")).string();
  writeH5File(outH5, snap);
#endif
  if (!isTDFrame) maybeRunDirectExport(snap, outPath, outH5, envDir, meta.stem);
}

void autoExportMCWaveFunction(
    MCWaveFunctionBase &mcwfn, const EMPerturbation &pert,
    const std::string &stem, const std::string &densityKind) {
  if (MPIRank(mcwfn.comm) != 0) return;
  const char *envDir = std::getenv("CHRONUSQ_AIM_EXPORT_DIR");
  if (!envDir || !*envDir) return;
  ExportMetadata meta;
  meta.outputDir = envDir;
  meta.stem = sanitizeStem(stem);
  meta.densityKind = densityKind;
  meta.sourceCalculationCompleted = true;
  // MCSCF::run aborts when the orbital optimization does not converge, so the CI
  // diagonalization is the part that can still be unconverged here.
  meta.sourceCalculationConverged = mcwfn.CIConverged;
  auto snap = extractSnapshotFromMCWaveFunction(mcwfn, pert, meta);
  /* MCSCF::run prints its footer before this post-run auto export. For 2c states,
   * MCWaveFunction::printMOInfo clears the reference EPS1 array first; keep the
   * format-required numeric fields unchanged and identify the zero placeholders. */
  const bool selectedTwoComponentCi = mcwfn.getnC() == 2 &&
      std::any_of(snap.stateIdentities.begin(), snap.stateIdentities.end(),
                  [](const StateIdentityRecord &state) {
                    return state.selected && state.densityKind == "CI_UNRELAXED";
                  });
  const bool spinorEnergiesClearedByMCSCFPrint = selectedTwoComponentCi && !snap.spinorEnergies.empty() &&
      std::all_of(snap.spinorEnergies.begin(), snap.spinorEnergies.end(),
                  [](double energy) { return energy == 0.0; });
  if (spinorEnergiesClearedByMCSCFPrint) {
    for (auto &state : snap.stateIdentities)
      if (state.selected && state.densityKind == "CI_UNRELAXED")
        prioritizeDataStatus(state, "spinor energy zeros = unavailable");
  }
  reportWithheldNativeData(snap, meta);
  std::string outPath, outH5;
#ifdef CQ_ENABLE_AIM_WFX
  outPath = (std::filesystem::path(envDir) / (meta.stem + ".wfx")).string();
  writeWfxFile(outPath, snap);
#endif
#ifdef CQ_ENABLE_AIM_H5
  outH5 = (std::filesystem::path(envDir) / (meta.stem + ".aimh5")).string();
  writeH5File(outH5, snap);
#endif
  maybeRunDirectExport(snap, outPath, outH5, envDir, meta.stem);
}

void autoExportPostHartreeFock(
    PostHartreeFockBase &posthf, const EMPerturbation &pert,
    const std::string &stem, const std::string &densityKind) {
  if (MPIRank(posthf.comm) != 0) return;
  const char *envDir = std::getenv("CHRONUSQ_AIM_EXPORT_DIR");
  if (!envDir || !*envDir) return;
  ExportMetadata meta;
  meta.outputDir = envDir;
  meta.stem = sanitizeStem(stem);
  meta.densityKind = densityKind;
  meta.sourceCalculationCompleted = true;
  meta.sourceCalculationConverged = posthf.CIConverged;
  auto snap = extractSnapshotFromPostHartreeFock(posthf, pert, meta);
  reportWithheldNativeData(snap, meta);
  std::string outPath, outH5;
#ifdef CQ_ENABLE_AIM_WFX
  outPath = (std::filesystem::path(envDir) / (meta.stem + ".wfx")).string();
  writeWfxFile(outPath, snap);
#endif
#ifdef CQ_ENABLE_AIM_H5
  outH5 = (std::filesystem::path(envDir) / (meta.stem + ".aimh5")).string();
  writeH5File(outH5, snap);
#endif
  maybeRunDirectExport(snap, outPath, outH5, envDir, meta.stem);
}

void autoExportCoupledCluster(
    SingleSlaterBase &reference, const EMPerturbation &pert,
    const std::string &stem, const CoupledClusterExport &cc) {
  /* the pair densities the job formed are used by this export only: every rank drops them, rank 0 after it has written */
  struct DropPairs { ~DropPairs() { clearCoupledClusterPairs(); } } dropPairs;
  if (MPIRank(reference.comm) != 0) return;
  const char *envDir = std::getenv("CHRONUSQ_AIM_EXPORT_DIR");
  if (!envDir || !*envDir) return;
  ExportMetadata meta;
  meta.outputDir = envDir;
  meta.stem = sanitizeStem(stem);
  meta.title = "ChronusQ " + (cc.eomType.empty() ? cc.method : "EOM-" + cc.method + " " + cc.eomType);
  meta.methodName = cc.method;
  meta.sourceCalculationCompleted = true;
  meta.sourceCalculationSkipped = reference.scfControls.scfAlg == _SKIP_SCF;
  meta.sourceCalculationConverged =
      singleSlaterExportConverged(true, meta.sourceCalculationSkipped);

  /* One file for the selected state (the first with a density) and one for each other state with a
   * density, so that AIM, which reads one selected state of a file, can analyse every root. */
  std::vector<size_t> withDensity;
  for (size_t s = 0; s < cc.states.size(); ++s)
    if (!cc.states[s].gamma.empty()) withDensity.push_back(s);
  if (withDensity.empty()) withDensity.push_back(0u);  // the reference state and the records without density
  bool first = true;
  for (size_t s : withDensity) {
    ExportMetadata m = meta;
    m.selectedRoot = static_cast<int64_t>(s);
    if (!first && s < cc.states.size() && cc.states[s].nativeRoot >= 0)
      m.stem = meta.stem + "_eomroot" + std::to_string(cc.states[s].nativeRoot);
    else if (!first)
      m.stem = meta.stem + "_state" + std::to_string(s);
    auto snap = extractSnapshotFromCoupledCluster(reference, pert, cc, m);
    if (!snap.basisExportValid) {
      std::fprintf(stderr, "[AIM] coupled-cluster state %zu: nothing written\n", s);
      first = false;
      continue;
    }
    reportWithheldNativeData(snap, m);
    std::string outPath, outH5;
#ifdef CQ_ENABLE_AIM_WFX
    outPath = (std::filesystem::path(envDir) / (m.stem + ".wfx")).string();
    writeWfxFile(outPath, snap);
#endif
#ifdef CQ_ENABLE_AIM_H5
    outH5 = (std::filesystem::path(envDir) / (m.stem + ".aimh5")).string();
    writeH5File(outH5, snap);
#endif
    if (first) maybeRunDirectExport(snap, outPath, outH5, envDir, m.stem);
    first = false;
  }
}

} // namespace aim
} // namespace ChronusQ
