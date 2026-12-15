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
#include <chronusq_config.hpp>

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
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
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

struct AOPrimMapEntry {
  int32_t aoIdx = 0;
  int32_t primIdx = 0;
  double weight = 0.0;
};

struct UnfoldedBasisData {
  UnrolledPrimitives largePrims;
  std::vector<double> largePrimCentersBohr;
  std::vector<AOPrimMapEntry> aoToLarge;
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

using PrimKey = std::tuple<int32_t, int32_t, int32_t, int32_t, int64_t>;

PrimKey makePrimKey(int32_t atom0, int32_t lx, int32_t ly, int32_t lz, double alpha) {
  auto qAlpha = static_cast<int64_t>(std::llround(alpha * 1e12));
  return std::make_tuple(atom0, lx, ly, lz, qAlpha);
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
  // Secondary tolerance check in case rounding differs at boundary
  for (int32_t idx = 0; idx < out.nPrimitives; ++idx) {
    if (out.centerIndex0[idx] == atom0 &&
        out.lxyz[3 * idx + 0] == lx &&
        out.lxyz[3 * idx + 1] == ly &&
        out.lxyz[3 * idx + 2] == lz &&
        std::abs(out.exponents[idx] - alpha) <= 1e-12 * (1.0 + alpha)) {
      dedup.emplace(key, idx);
      return idx;
    }
  }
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

  int32_t aoOffset = 0;
  for (const auto &sh : basis.shells) {
    const int32_t atom0 = findNearestAtom(mol, sh.O);
    const int L = sh.contr[0].l;
    const bool isPure = (L >= 2 && sh.contr[0].pure);
    const int nCart = ((L + 1) * (L + 2)) / 2;
    const int nAOSh = static_cast<int>(sh.size());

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
      const double c_k   = sh.contr[0].coeff[k];
      if (std::abs(c_k) == 0.0) continue;

      if (!isPure) {
        for (int ic = 0; ic < nCart && ic < nAOSh; ++ic) {
          int32_t pIdx = getOrAddPrim(
              data.largePrims, largeDedup, atom0,
              cartLxyz[ic][0], cartLxyz[ic][1], cartLxyz[ic][2], alpha,
              &data.largePrimCentersBohr, &sh.O);
          data.aoToLarge.push_back({aoOffset + ic, pIdx, c_k});
        }
      } else {
        for (int ic = 0; ic < nCart; ++ic) {
          int32_t pIdx = getOrAddPrim(
              data.largePrims, largeDedup, atom0,
              cartLxyz[ic][0], cartLxyz[ic][1], cartLxyz[ic][2], alpha,
              &data.largePrimCentersBohr, &sh.O);
          for (int isp = 0; isp < nAOSh; ++isp) {
            double c2s = car2sph_matrix[L][isp * nCart + ic];
            if (std::abs(c2s) > 1e-16)
              data.aoToLarge.push_back({aoOffset + isp, pIdx, c_k * c2s});
          }
        }
      }
    }
    aoOffset += nAOSh;
  }

  if (buildSmallRKB) {
    for (int32_t lp = 0; lp < data.largePrims.nPrimitives; ++lp) {
      const int32_t atom0 = data.largePrims.centerIndex0[lp];
      const int32_t lx = data.largePrims.lxyz[3 * lp + 0];
      const int32_t ly = data.largePrims.lxyz[3 * lp + 1];
      const int32_t lz = data.largePrims.lxyz[3 * lp + 2];
      const double alpha = data.largePrims.exponents[lp];

      auto addAxisDeriv = [&](int axis, int32_t lval, int32_t dlx, int32_t dly, int32_t dlz) {
        if (lval > 0) {
          int32_t sm = getOrAddPrim(data.smallPrims, smallDedup, atom0, lx - dlx, ly - dly, lz - dlz, alpha);
          data.rkbDerivs.push_back({lp, sm, axis, static_cast<double>(lval)});
        }
        int32_t sp = getOrAddPrim(data.smallPrims, smallDedup, atom0, lx + dlx, ly + dly, lz + dlz, alpha);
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

template <typename MatsT, typename IntsT>
void populateTwoCompChargeNaturalOrbitals(
    WavefunctionSnapshot &snap,
    SingleSlater<MatsT, IntsT> &ss,
    const UnfoldedBasisData &ubasis) {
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
  const auto &C = ss.mo[0];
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

  if (ss.nC == 4) {
    if (hopts.SpinFree && !hopts.BareCoulomb &&
        (hopts.DiracCoulomb || hopts.DiracCoulombSSSS || hopts.Gaunt || hopts.Gauge)) {
      relHam = "SF-DYALL";
    }
    else if (hopts.Gaunt && hopts.Gauge) relHam = "4C-DCB";
    else if (hopts.Gaunt) relHam = "4C-DCG";
    else relHam = "4C-DC";
  } else if (ss.nC == 2) {
    relHam = (hopts.x2cType != X2C_TYPE::OFF) ? "2C-X2C" : "2C-GHF";
  }
  snap.relHamiltonian = relHam;
  if (meta.methodName.empty()) {
    snap.methodName = ss.refShortName_.empty() ? (isKS ? "KS" : "SCF") : ss.refShortName_;
  }

  fillGeometryAndFields(snap, ss, pert, finiteNuc, meta);

  const UnfoldedBasisData ubasis = unfoldBasis(ss.molecule(), ss.basisSet(), ss.nC == 4);
  snap.largePrims = ubasis.largePrims;
  snap.smallPrims = ubasis.smallPrims;

  const size_t NB = ss.nAlphaOrbital();
  const int32_t nPrimL = snap.largePrims.nPrimitives;
  const int32_t nPrimS = snap.smallPrims.nPrimitives;
  snap.isComplex = std::is_same_v<MatsT, dcomplex>;

  if (ss.nC == 1) {
    const int32_t nOccTotal = ss.iCS ? static_cast<int32_t>(ss.nOA)
                                     : static_cast<int32_t>(ss.nOA + ss.nOB);
    const int32_t nAllMO = ss.iCS ? static_cast<int32_t>(NB) : static_cast<int32_t>(2 * NB);
    const int32_t useMO = (meta.isTDFrame) ? nAllMO : nOccTotal;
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

    if (ss.iCS) {
      appendMOBlock(0, ss.mo[0], ss.eps1, useMO, 2.0, "Alpha and Beta");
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
        blk.kind = meta.densityKind.empty() ? "TD" : meta.densityKind;
        blk.dimension = useMO;
        blk.re.resize(nB * nB);
        for (size_t p = 0; p < nB; ++p) {
          snap.moOcc[p] = std::real(DMO(p, p));
          for (size_t q = 0; q < nB; ++q)
            blk.re[p * nB + q] = std::real(DMO(p, q));
        }
        snap.oneRDMs.push_back(std::move(blk));
      }
    } else {
      int32_t nA = meta.isTDFrame ? static_cast<int32_t>(NB) : static_cast<int32_t>(ss.nOA);
      int32_t nB = meta.isTDFrame ? static_cast<int32_t>(NB) : static_cast<int32_t>(ss.nOB);
      appendMOBlock(0, ss.mo[0], ss.eps1, nA, 1.0, "Alpha");
      appendMOBlock(nA, ss.mo[1], ss.eps2, nB, 1.0, "Beta");
    }
    clearIfZero(snap.moPrimIm);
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

  const double inv2c = 1.0 / (2.0 * snap.speedOfLightAU);

  for (int32_t s = 0; s < nElecMO; ++s) {
    const size_t col = fourCompOff + static_cast<size_t>(s);
    snap.pairIndex0[s] = s / 2;
    snap.kramersPartner[s] = (s % 2 == 0) ? 1 : -1;
    snap.spinorEnergies[s] = ss.eps1 ? ss.eps1[col] : 0.0;
    snap.spinorOcc[s] = (static_cast<size_t>(s) < ss.nO) ? 1.0 : 0.0;

    // Large alpha/beta rows: 2c = [0..NB-1], [NB..2NB-1]; 4c = [0..NB-1], [2NB..3NB-1]
    const size_t laRowOff = 0;
    const size_t lbRowOff = (ss.nC == 4) ? (2 * NB) : NB;
    for (const auto &map : ubasis.aoToLarge) {
      const MatsT ca = ss.mo[0](laRowOff + map.aoIdx, col);
      const MatsT cb = ss.mo[0](lbRowOff + map.aoIdx, col);
      double *dst = &snap.largeAlphaBetaReIm[(static_cast<size_t>(s) * nPrimL + map.primIdx) * 4];
      dst[0] += reVal(ca) * map.weight;
      dst[1] += imVal(ca) * map.weight;
      dst[2] += reVal(cb) * map.weight;
      dst[3] += imVal(cb) * map.weight;
    }

    // 4c Small alpha/beta via RKB sigma.p/(2c):
    // psi_S_a = (-i/2c)[d_z chi^Sa + (d_x - i d_y) chi^Sb]
    // psi_S_b = (-i/2c)[(d_x + i d_y) chi^Sa - d_z chi^Sb]
    if (ss.nC == 4 && nPrimS > 0) {
      std::vector<double> csaRe(nPrimL, 0.0), csaIm(nPrimL, 0.0);
      std::vector<double> csbRe(nPrimL, 0.0), csbIm(nPrimL, 0.0);
      for (const auto &map : ubasis.aoToLarge) {
        const MatsT csa = ss.mo[0](NB + map.aoIdx, col);
        const MatsT csb = ss.mo[0](3 * NB + map.aoIdx, col);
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

  RDM1Block rdm1;
  rdm1.stateIndex0 = 0;
  rdm1.kind = meta.densityKind.empty() ? "SCF" : meta.densityKind;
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
  if (projectCharge && ss.nC == 2) populateTwoCompChargeNaturalOrbitals(snap, ss, ubasis);
}

template <typename MatsT, typename IntsT>
void populateMCWaveFunctionTyped(
    WavefunctionSnapshot &snap,
    MCWaveFunction<MatsT, IntsT> &mcwfn,
    const EMPerturbation &pert,
    const ExportMetadata &meta) {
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

  const auto &mopart = mcwfn.MOPartition;
  const int32_t nCorrO = static_cast<int32_t>(mopart.nCorrO);
  const int32_t nInact = static_cast<int32_t>(mopart.nInact + mopart.nFCore);
  const int32_t nElecMO = static_cast<int32_t>(mopart.nElecMO);
  const double fc = (mcwfn.getnC() == 1) ? 2.0 : 1.0;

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
    const int32_t nOccCoreAct = nInact + nCorrO;
    snap.nMO = nOccCoreAct;
    snap.nExtMO = nElecMO;
    snap.moOcc.assign(nOccCoreAct, 0.0);
    snap.moEnergies.assign(nOccCoreAct, 0.0);
    snap.moSpin.assign(nOccCoreAct, "Alpha and Beta");
    for (int32_t i = 0; i < nInact && i < nOccCoreAct; ++i) snap.moOcc[i] = fc;
    for (int32_t t = 0; t < nCorrO && !mcwfn.oneRDM.empty(); ++t)
      snap.moOcc[nInact + t] = std::real(mcwfn.oneRDM[0](t, t));
    snap.moPrimRe.assign(static_cast<size_t>(nOccCoreAct) * nPrimL, 0.0);
    snap.extMoPrimRe.assign(static_cast<size_t>(nElecMO) * nPrimL, 0.0);
    if (snap.isComplex) {
      snap.moPrimIm.assign(static_cast<size_t>(nOccCoreAct) * nPrimL, 0.0);
      snap.extMoPrimIm.assign(static_cast<size_t>(nElecMO) * nPrimL, 0.0);
    }
    for (int32_t m = 0; m < nElecMO; ++m) {
      for (const auto &map : ubasis.aoToLarge) {
        const MatsT c = ss.mo[0](map.aoIdx, m);
        snap.extMoPrimRe[static_cast<size_t>(m) * nPrimL + map.primIdx] += reVal(c) * map.weight;
        if (snap.isComplex)
          snap.extMoPrimIm[static_cast<size_t>(m) * nPrimL + map.primIdx] += imVal(c) * map.weight;
      }
      if (m < nOccCoreAct) {
        snap.moEnergies[m] = ss.eps1 ? ss.eps1[m] : 0.0;
        std::copy_n(&snap.extMoPrimRe[static_cast<size_t>(m) * nPrimL], nPrimL,
                    &snap.moPrimRe[static_cast<size_t>(m) * nPrimL]);
        if (snap.isComplex) {
          std::copy_n(&snap.extMoPrimIm[static_cast<size_t>(m) * nPrimL], nPrimL,
                      &snap.moPrimIm[static_cast<size_t>(m) * nPrimL]);
        }
      }
    }
    clearIfZero(snap.moPrimIm);
    clearIfZero(snap.extMoPrimIm);
  } else {
    // Update spinor occupations from state 0 1-RDM
    for (int32_t s = 0; s < nElecMO; ++s) {
      if (s < nInact) snap.spinorOcc[s] = 1.0;
      else if (s < nInact + nCorrO && !mcwfn.oneRDM.empty())
        snap.spinorOcc[s] = std::real(mcwfn.oneRDM[0](s - nInact, s - nInact));
      else snap.spinorOcc[s] = 0.0;
    }
  }

  const std::string kind = meta.densityKind.empty() ? "MCSCF" : meta.densityKind;
  for (size_t st = 0; st < mcwfn.NStates; ++st) {
    RDM1Block r1;
    r1.stateIndex0 = static_cast<int32_t>(st);
    r1.kind = kind;
    r1.dimension = nElecMO;
    r1.re.assign(static_cast<size_t>(nElecMO) * nElecMO, 0.0);
    if (snap.isSpinor) r1.im.assign(static_cast<size_t>(nElecMO) * nElecMO, 0.0);
    for (int32_t i = 0; i < nInact; ++i)
      r1.re[static_cast<size_t>(i) * nElecMO + i] = fc;
    if (st < mcwfn.oneRDM.size()) {
      for (int32_t p = 0; p < nCorrO; ++p) {
        for (int32_t q = 0; q < nCorrO; ++q) {
          const MatsT v = mcwfn.oneRDM[st](p, q);
          const size_t gp = static_cast<size_t>(nInact + p);
          const size_t gq = static_cast<size_t>(nInact + q);
          r1.re[gp * nElecMO + gq] = reVal(v);
          if (snap.isSpinor) r1.im[gp * nElecMO + gq] = imVal(v);
        }
      }
    }
    snap.oneRDMs.push_back(std::move(r1));

    if (st < mcwfn.twoRDMs.size() && mcwfn.twoRDMs[st]) {
      RDM2Block r2;
      r2.stateIndex0 = static_cast<int32_t>(st);
      r2.kind = kind;
      r2.nActive = nCorrO;
      const size_t n4 = static_cast<size_t>(nCorrO) * nCorrO * nCorrO * nCorrO;
      r2.re.resize(n4);
      if (snap.isSpinor) r2.im.resize(n4);
      const auto &T = *mcwfn.twoRDMs[st];
      for (int32_t p = 0; p < nCorrO; ++p)
        for (int32_t q = 0; q < nCorrO; ++q)
          for (int32_t r = 0; r < nCorrO; ++r)
            for (int32_t s = 0; s < nCorrO; ++s) {
              const size_t idx = (((static_cast<size_t>(p) * nCorrO + q) * nCorrO + r) * nCorrO) + s;
              const MatsT v = T(p, q, r, s);
              r2.re[idx] = reVal(v);
              if (snap.isSpinor) r2.im[idx] = imVal(v);
            }
      snap.twoRDMs.push_back(std::move(r2));
    }
  }
  if (mopart.scheme == RAS || snap.twoRDMs.empty()) snap.pairUnavailable = true;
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

  const auto &corrS = posthf.corrSpace;
  const int32_t nCorrO = static_cast<int32_t>(corrS.nCorrO);
  const int32_t nInact = static_cast<int32_t>(corrS.nInact + corrS.nFCore);
  const int32_t nElecMO = static_cast<int32_t>(corrS.nElecMO);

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

  for (int32_t s = 0; s < nElecMO; ++s) {
    if (s < nInact) snap.spinorOcc[s] = 1.0;
    else if (s < nInact + nCorrO && !posthf.oneRDM.empty() && posthf.oneRDM[0])
      snap.spinorOcc[s] = std::real((*posthf.oneRDM[0])(s - nInact, s - nInact));
    else snap.spinorOcc[s] = 0.0;
  }

  const std::string kind = meta.densityKind.empty() ? "MCSCF" : meta.densityKind;
  for (size_t st = 0; st < posthf.NStates; ++st) {
    RDM1Block r1;
    r1.stateIndex0 = static_cast<int32_t>(st);
    r1.kind = kind;
    r1.dimension = nElecMO;
    r1.re.assign(static_cast<size_t>(nElecMO) * nElecMO, 0.0);
    r1.im.assign(static_cast<size_t>(nElecMO) * nElecMO, 0.0);
    for (int32_t i = 0; i < nInact; ++i)
      r1.re[static_cast<size_t>(i) * nElecMO + i] = 1.0;
    if (st < posthf.oneRDM.size() && posthf.oneRDM[st]) {
      for (int32_t p = 0; p < nCorrO; ++p)
        for (int32_t q = 0; q < nCorrO; ++q) {
          const MatsT v = (*posthf.oneRDM[st])(p, q);
          const size_t gp = static_cast<size_t>(nInact + p);
          const size_t gq = static_cast<size_t>(nInact + q);
          r1.re[gp * nElecMO + gq] = reVal(v);
          r1.im[gp * nElecMO + gq] = imVal(v);
        }
    }
    snap.oneRDMs.push_back(std::move(r1));

    if (st < posthf.twoRDMs.size() && posthf.twoRDMs[st]) {
      RDM2Block r2;
      r2.stateIndex0 = static_cast<int32_t>(st);
      r2.kind = kind;
      r2.nActive = nCorrO;
      const size_t n4 = static_cast<size_t>(nCorrO) * nCorrO * nCorrO * nCorrO;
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
      snap.twoRDMs.push_back(std::move(r2));
    }
  }
  if (snap.twoRDMs.empty()) snap.pairUnavailable = true;
  if (posthf.reference() && posthf.reference()->nC == 2) {
    auto &ss = *posthf.reference();
    const UnfoldedBasisData ubasis = unfoldBasis(ss.molecule(), ss.basisSet(), false);
    populateTwoCompChargeNaturalOrbitals(snap, ss, ubasis);
  }
}

template <typename MatsT, typename IntsT>
WavefunctionSnapshot::QuantumSpeciesExport buildQuantumSpeciesExport(
    const std::string &label,
    SingleSlater<MatsT, IntsT> &spSS,
    bool isTDFrame,
    MCWaveFunction<MatsT, IntsT> *spMC,
    MCWaveFunction<MatsT, IntsT> *eMC,
    InCore4indexTPI<MatsT> *gammaEP,
    bool gammaEIsFirst) {
  WavefunctionSnapshot::QuantumSpeciesExport sp;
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
    cqmatrix::Matrix<MatsT> dMO(nOccAct);
    dMO.clear();
    for (size_t i = 0; i < nInact; ++i) dMO(i, i) = MatsT(1.0);
    cqmatrix::Matrix<MatsT> *actRDM1 = spMC->oneRDMSOI ? spMC->oneRDMSOI.get()
        : (!spMC->oneRDM.empty() ? &spMC->oneRDM[0] : nullptr);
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

    if (gammaEP && eMC && eMC->MOPartition.nCorrO > 0 && nCorrO > 0) {
      const int32_t ne = static_cast<int32_t>(eMC->MOPartition.nCorrO);
      const int32_t nsp = static_cast<int32_t>(nCorrO);
      const size_t pairDim = static_cast<size_t>(ne) * nsp;
      sp.hasEa2RDM = true;
      sp.eaNEOrb = ne;
      sp.eaNSpOrb = nsp;
      sp.gammaEa.assign(pairDim * pairDim, 0.0);
      for (int32_t i = 0; i < ne; ++i) {
        for (int32_t j = 0; j < ne; ++j) {
          for (int32_t a = 0; a < nsp; ++a) {
            for (int32_t b = 0; b < nsp; ++b) {
              const MatsT v = gammaEIsFirst ? (*gammaEP)(i, j, a, b) : (*gammaEP)(a, b, i, j);
              const size_t row = static_cast<size_t>(i) * nsp + a;
              const size_t col = static_cast<size_t>(j) * nsp + b;
              sp.gammaEa[row * pairDim + col] = reVal(v);
            }
          }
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
        label, *spSS, meta.isTDFrame, nullptr, nullptr, nullptr, true));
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
  populateMCWaveFunctionTyped(snap, *eWfn, pert, eMeta);
  snap.nRoots = static_cast<int32_t>(mpwfn.NStates);
  snap.stateAverage = mpwfn.StateAverage;
  snap.saWeights = mpwfn.SAWeight;

  snap.mcCoordinateFrame = "body_frame";
  snap.mcRdmNorm = "PARTICLE_COUNTING";
  snap.quantumSpecies.clear();
  for (const auto &label : order) {
    if (label == eLabel) continue;
    auto spWfn = mpwfn.getSubMCWaveFunction(label);
    if (!spWfn) continue;
    InCore4indexTPI<MatsT> *gammaPtr = nullptr;
    bool eFirst = true;
    auto fwd = mpwfn.StateAverage ? mpwfn.getCrossTwoRDMSOI(eLabel, label)
                                  : mpwfn.getCrossTwoRDM(0, eLabel, label);
    if (fwd) {
      gammaPtr = fwd.get();
      eFirst = true;
    } else {
      auto rev = mpwfn.StateAverage ? mpwfn.getCrossTwoRDMSOI(label, eLabel)
                                    : mpwfn.getCrossTwoRDM(0, label, eLabel);
      if (rev) {
        gammaPtr = rev.get();
        eFirst = false;
      }
    }
    snap.quantumSpecies.push_back(buildQuantumSpeciesExport<MatsT, IntsT>(
        label, spWfn->reference(), meta.isTDFrame, spWfn.get(), eWfn.get(), gammaPtr, eFirst));
  }
}

} // namespace

WavefunctionSnapshot extractSnapshotFromSingleSlater(
    SingleSlaterBase &ss, const EMPerturbation &pert, const ExportMetadata &meta) {
  WavefunctionSnapshot snap;
  if (auto *p = dynamic_cast<MultiParticleSS<double, double> *>(&ss))
    populateMultiParticleSingleSlaterTyped(snap, *p, pert, meta);
  else if (auto *p = dynamic_cast<MultiParticleSS<dcomplex, double> *>(&ss))
    populateMultiParticleSingleSlaterTyped(snap, *p, pert, meta);
  else if (auto *p = dynamic_cast<MultiParticleSS<dcomplex, dcomplex> *>(&ss))
    populateMultiParticleSingleSlaterTyped(snap, *p, pert, meta);
  else if (auto *p = dynamic_cast<SingleSlater<double, double> *>(&ss))
    populateSingleSlaterTyped(snap, *p, pert, meta);
  else if (auto *p = dynamic_cast<SingleSlater<dcomplex, double> *>(&ss))
    populateSingleSlaterTyped(snap, *p, pert, meta);
  else if (auto *p = dynamic_cast<SingleSlater<dcomplex, dcomplex> *>(&ss))
    populateSingleSlaterTyped(snap, *p, pert, meta);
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
  return snap;
}

namespace {
std::string sanitizeStem(const std::string &stem) {
  std::filesystem::path p(stem);
  std::string s = p.stem().string();
  return s.empty() ? "chronusq" : s;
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
    std::string outAimH5 = (std::filesystem::path(dir) / (stem + "_aim.aimh5")).string();
    std::string outAimWfx = (std::filesystem::path(dir) / (stem + "_aim.wfx")).string();
    if (!runDirectAimAnalysis(h5Path, outAimH5, outAimWfx))
      std::fprintf(stderr, "[AIM-DIRECT] ChronusQ AIM-H5 analysis failed\n");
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
    const std::string &stem, bool isTDFrame, double timeAU, int32_t timeStepIndex) {
  if (MPIRank(ss.comm) != 0) return;
  const char *envDir = std::getenv("CHRONUSQ_AIM_EXPORT_DIR");
  if (!envDir || !*envDir) return;
  ExportMetadata meta;
  meta.outputDir = envDir;
  meta.stem = sanitizeStem(stem);
  meta.isTDFrame = isTDFrame;
  meta.timeAU = timeAU;
  meta.timeStepIndex = timeStepIndex;
  auto snap = extractSnapshotFromSingleSlater(ss, pert, meta);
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
  auto snap = extractSnapshotFromMCWaveFunction(mcwfn, pert, meta);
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
  auto snap = extractSnapshotFromPostHartreeFock(posthf, pert, meta);
#ifdef CQ_ENABLE_AIM_WFX
  std::string outPath = (std::filesystem::path(envDir) / (meta.stem + ".wfx")).string();
  writeWfxFile(outPath, snap);
#endif
#ifdef CQ_ENABLE_AIM_H5
  std::string outH5 = (std::filesystem::path(envDir) / (meta.stem + ".aimh5")).string();
  writeH5File(outH5, snap);
#endif
}

} // namespace aim
} // namespace ChronusQ
