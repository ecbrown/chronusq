/*
 *  This file is part of the Chronus Quantum (ChronusQ) software package
 *
 *  Copyright (C) 2014-2026 Li Research Group (University of Washington)
 *
 *  This program is free software; you ca redistribute it and/or modify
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
#pragma once

#include <orbitalrotation.hpp>
#include <mointstransformer/impl.hpp>
#include <particleintegrals/twopints/incore4indexreleri.hpp>
#include <cqlinalg/blas1.hpp>
#include <cqlinalg/blas3.hpp>
#include <cqlinalg/blasutil.hpp>
#include <cqlinalg/ortho.hpp>

namespace ChronusQ {
  
  /* 
   * form generalized Fock matrix 1
   *  
   * F1_pq = factor * (hCore_pq + \sum_tu 1PDM_{tu} [(pq|tu) - xFC * (pu|tq)])
   *
   *  for 1C,        factor = 2.0, xFC = 0.5
   *  for 2C and 4C, factor = 1.0, xFC = 1.0
   *
   */
  template <typename MatsT, typename IntsT>
  void OrbitalRotation<MatsT, IntsT>::formGeneralizedFock1(EMPerturbation & pert,
    cqmatrix::Matrix<MatsT> & oneRDM, MatsT * F1, const std::string & moType,
    bool deltaPQ) {
    
    // unpack pq_size
    auto pq_sizes = mcwfn_.mointsTF->parseMOType(moType);
    size_t np   = pq_sizes[0].second;
    size_t nq   = pq_sizes[1].second;
    size_t npq  = np * nq;
    size_t npqDim = deltaPQ ? np: npq;
    size_t nCorrO = mcwfn_.MOPartition.nCorrO;
    size_t nCorrO2 = nCorrO * nCorrO;
    
    // populate F1 as hCore_pq
    mcwfn_.mointsTF->transformHCore(pert, F1, moType, deltaPQ, 'i');
    
    auto tsize  = mcwfn_.mointsTF->parseMOType("t");
    size_t toff = tsize[0].first;
    size_t nt   = tsize[0].second;
    size_t nAO  = mcwfn_.reference().nAlphaOrbital() * mcwfn_.reference().nC;
    
    cqmatrix::Matrix<MatsT> Den(nAO);
    MatsT * SCR = CQMemManager::get().malloc<MatsT>(std::max(nAO*nt, npqDim)); 
    MatsT * tMO = mcwfn_.reference().mo[0].pointer() + toff*nAO;

    // form densty D(nu,mu) = C(nu, u) 1PDM_{tu} C(mu, t)^*
    blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::Trans, 
      nAO, nt, nt, MatsT(1.), tMO, nAO, oneRDM.pointer(), nt, MatsT(0.), SCR, nAO);

    blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::ConjTrans, 
      nAO, nAO, nt, MatsT(1.), SCR, nAO, tMO, nAO, MatsT(0.), Den.pointer(), nAO);
    
    // get G(Dtu)_pq
    mcwfn_.mointsTF->transformGD(pert, Den, true, SCR, moType, deltaPQ, true, "tu");
    
    // add to F1
    if (mcwfn_.reference().nC == 1) blas::scal(npqDim, MatsT(2.), F1, 1);
    blas::axpy(npqDim, MatsT(1.), SCR, 1, F1, 1);

    // Coupled inter-species Coulomb contribution from other NEO quantum subsystems
    if (parentMP_) {
      auto mpss = parentMP_->getMultiParticleSS();
      const double fcSub = (mcwfn_.reference().nC == 1) ? 2.0 : 1.0;
      const double qSub = mcwfn_.getParticleCharge();
      for (const auto &otherLabel : parentMP_->getOrder()) {
        if (otherLabel == subLabel_) continue;
        auto otherWfn = parentMP_->getSubMCWaveFunction(otherLabel);
        auto &otherSS = otherWfn->reference();
        const double qOther = otherWfn->getParticleCharge();
        const double fcOther = (otherSS.nC == 1) ? 2.0 : 1.0;
        const size_t nAOOther = otherSS.nAlphaOrbital() * otherSS.nC;

        cqmatrix::Matrix<MatsT> savedOtherDen(otherSS.onePDM->S());
        cqmatrix::Matrix<MatsT> totOtherDen(nAOOther);
        if (otherWfn->MOPartition.nInact > 0) {
          auto coreDen = otherWfn->mointsTF->formInactDen('i');
          totOtherDen = MatsT(fcOther) * (*coreDen);
        } else {
          totOtherDen.clear();
        }
        if (otherWfn->MOPartition.nCorrO > 0 && otherWfn->oneRDMSOI) {
          auto oTSize = otherWfn->mointsTF->parseMOType("t");
          const size_t oOff = oTSize[0].first;
          const size_t oNt = oTSize[0].second;
          MatsT *oTMO = otherSS.mo[0].pointer() + oOff * nAOOther;
          std::vector<MatsT> actSCR(nAOOther * oNt);
          cqmatrix::Matrix<MatsT> actDen(nAOOther);
          blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::Trans,
                     nAOOther, oNt, oNt, MatsT(1.), oTMO, nAOOther,
                     otherWfn->oneRDMSOI->pointer(), oNt, MatsT(0.), actSCR.data(), nAOOther);
          blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::ConjTrans,
                     nAOOther, nAOOther, oNt, MatsT(1.), actSCR.data(), nAOOther,
                     oTMO, nAOOther, MatsT(0.), actDen.pointer(), nAOOther);
          totOtherDen += actDen;
        }
        otherSS.onePDM->S() = totOtherDen;
        auto interFock = mpss->getInterFockBuilder(subLabel_, otherLabel);
        interFock->formInterParticleCoulomb(mcwfn_.reference(), false);
        otherSS.onePDM->S() = savedOtherDen;

        auto jMat = interFock->getOutMat();
        OnePInts<MatsT> AOJ(jMat->nRows());
        AOJ.matrix() = *jMat;
        mcwfn_.mointsTF->subsetTransformOPI(pq_sizes, AOJ, SCR, deltaPQ);
        blas::axpy(npqDim, MatsT(fcSub * qSub * qOther), SCR, 1, F1, 1);
      }
    }

    CQMemManager::get().free(SCR);

  }; // OrbitalRotation<MatsT>::formGeneralizedFock1

  /* 
   * form generalized Fock matrix 2
   *  
   * F2_tq = \sum_u 1PDM_tu hCore_qu +  \sum_uvw 2PDM_tuvw (qu|vw)
   *
   */
  template <typename MatsT, typename IntsT>
  void OrbitalRotation<MatsT, IntsT>::formGeneralizedFock2(EMPerturbation & pert,
      cqmatrix::Matrix<MatsT> & oneRDM, InCore4indexTPI<MatsT> & twoRDM, MatsT * F2, 
      const std::string & moType) {
    
    // unpack q_size
    auto q_size = mcwfn_.mointsTF->parseMOType(std::string(moType));
    size_t nq   = q_size[0].second;
    size_t nCorrO = mcwfn_.MOPartition.nCorrO;
    size_t nCorrO2 = nCorrO * nCorrO;
    size_t nCorrO3 = nCorrO2 * nCorrO;
    
    MatsT * SCR = CQMemManager::get().malloc<MatsT>(nq * nCorrO3); 
    
    // populate SCR as hCore_qu 
    mcwfn_.mointsTF->transformHCore(pert, SCR, moType + "u", false, 'i');
    
    blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::Trans, 
      nCorrO, nq, nCorrO, MatsT(1.), oneRDM.pointer(), nCorrO,
      SCR, nq, MatsT(0.), F2, nCorrO);

    // populate ERI as (qu|vw)
    mcwfn_.mointsTF->transformTPI(pert, SCR, moType + "uvw", true, false);
    
    blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::Trans, 
      nCorrO, nq, nCorrO3, MatsT(1.), twoRDM.pointer(), nCorrO,
      SCR, nq, MatsT(1.), F2, nCorrO);

    CQMemManager::get().free(SCR);

    // Coupled inter-species Generalized Fock 2 contributions from other NEO subsystems
    if (parentMP_) {
      auto mpss = parentMP_->getMultiParticleSS();
      const double qSub = mcwfn_.getParticleCharge();
      for (const auto &otherLabel : parentMP_->getOrder()) {
        if (otherLabel == subLabel_) continue;
        auto otherWfn = parentMP_->getSubMCWaveFunction(otherLabel);
        auto &otherSS = otherWfn->reference();
        const double qOther = otherWfn->getParticleCharge();
        const double scale = qSub * qOther;

        // 1. Inactive core Coulomb of other species folded onto active sub orbitals
        if (otherWfn->MOPartition.nInact > 0) {
          const double fcOther = (otherSS.nC == 1) ? 2.0 : 1.0;
          cqmatrix::Matrix<MatsT> savedOtherDen(otherSS.onePDM->S());
          auto coreDen = otherWfn->mointsTF->formInactDen('i');
          otherSS.onePDM->S() = MatsT(fcOther) * (*coreDen);
          auto interFock = mpss->getInterFockBuilder(subLabel_, otherLabel);
          interFock->formInterParticleCoulomb(mcwfn_.reference(), false);
          otherSS.onePDM->S() = savedOtherDen;

          auto jMat = interFock->getOutMat();
          OnePInts<MatsT> AOJ(jMat->nRows());
          AOJ.matrix() = *jMat;
          std::vector<MatsT> jMO(nq * nCorrO, MatsT(0.));
          mcwfn_.mointsTF->subsetTransformOPI(
              mcwfn_.mointsTF->parseMOType(moType + "u"), AOJ, jMO.data(), false);
          blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::Trans,
                     nCorrO, nq, nCorrO, MatsT(scale), oneRDM.pointer(), nCorrO,
                     jMO.data(), nq, MatsT(1.), F2, nCorrO);
        }

        // 2. Active-active cross-species pair 2-RDM coupling
        const size_t nActOther = otherWfn->MOPartition.nCorrO;
        if (nActOther == 0 || nCorrO == 0) continue;
        if (auto tfFwd = parentMP_->getInterparticleMOTransformer(subLabel_, otherLabel)) {
          auto gamma12 = parentMP_->getCrossTwoRDMSOI(subLabel_, otherLabel);
          if (!gamma12) continue;
          std::vector<MatsT> motpi(nq * nCorrO * nActOther * nActOther, MatsT(0.));
          tfFwd->transformAsymmTPI(pert, motpi.data(), mcwfn_.mointsTF, otherWfn->mointsTF,
                                   moType + "utt", "ttvw");
          blas::gemm(blas::Layout::ColMajor, blas::Op::NoTrans, blas::Op::Trans,
                     nCorrO, nq, nCorrO * nActOther * nActOther, MatsT(scale),
                     gamma12->pointer(), nCorrO, motpi.data(), nq, MatsT(1.), F2, nCorrO);
        } else if (auto tfRev = parentMP_->getInterparticleMOTransformer(otherLabel, subLabel_)) {
          auto gamma21 = parentMP_->getCrossTwoRDMSOI(otherLabel, subLabel_);
          if (!gamma21) continue;
          std::vector<MatsT> motpi(nActOther * nActOther * nq * nCorrO, MatsT(0.));
          tfRev->transformAsymmTPI(pert, motpi.data(), otherWfn->mointsTF, mcwfn_.mointsTF,
                                   "tutt", "tt" + moType + "u");
          for (size_t u = 0; u < nCorrO; ++u) {
            for (size_t t = 0; t < nCorrO; ++t) {
              for (size_t q = 0; q < nq; ++q) {
                MatsT acc(0.);
                for (size_t v = 0; v < nActOther; ++v) {
                  for (size_t r = 0; r < nActOther; ++r) {
                    const size_t mIdx = r + nActOther * (v + nActOther * (q + nq * u));
                    acc += (*gamma21)(r, v, t, u) * motpi[mIdx];
                  }
                }
                F2[t + q * nCorrO] += MatsT(scale) * acc;
              }
            }
          }
        }
      }
    }
    
  }; // OrbitalRotation<MatsT>::formGeneralizedFock2

}; // namespace ChronusQ
