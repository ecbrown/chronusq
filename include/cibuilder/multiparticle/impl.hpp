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

#include <mcwavefunction.hpp>
#include <cibuilder/multiparticle.hpp>
#include <cibuilder/casci/helper.hpp>
#include <cibuilder/gasci.hpp>
#include <algorithm>
#include <numeric>

#define MULTIPARTICLECI_LOOP_INIT() \
    auto mpmcwfn = dynamic_cast<MultiParticleMCWaveFunction<MatsT,IntsT>*>(&mcwfn);\
    size_t NDet = mcwfn.NDet; \
    std::shared_ptr<MCWaveFunction<MatsT,IntsT>> p1mcwfn; \
    std::shared_ptr<MCWaveFunction<MatsT,IntsT>> p2mcwfn; \
    std::shared_ptr<const ExcitationList> exList_p1_a; \
    std::shared_ptr<const ExcitationList> exList_p1_b; \
    std::shared_ptr<const ExcitationList> exList_p2_a; \
    std::shared_ptr<const ExcitationList> exList_p2_b; \
    std::vector<std::string> subsystems = mpmcwfn->getOrder();\
    std::vector<std::string> CIOrder = mpmcwfn->getCIOrder();\
    size_t nsystems  = subsystems.size();

namespace ChronusQ {

  // SMG 08/06/26
  // Notes on how this code works:
  //
  // The assumption is that our CI Vector is always stored in the order of CIOrder,
  // which is stored in the same order as the order_ class member but expanded to
  // included all alpha & beta pieces more or less as independent wavefunctions 
  // (alpha & beta still often share integral sets, however with this structure it
  // might not be too difficult to do an unrestricted CI calculation if one wanted
  // as a MultiParticleSS calculation)
  //
  // As an example, if MultiParticleSS has E, QP1, QP2, and QP3 in that particular
  // order, then CIOrder will be {EA, EB, QP1, QP2, QP3} (assuming QPN is only alpha)
  // 
  // The general strategy is to make it so one particle and pairwise particle 
  // interactions always operate on the primary one / two indices.  To achieve this,
  // We make use of two primary operations: 
  // Stashing of an index at the back of the CIVector (e.g., |1,2,3,4> -> |2,3,4,1>)
  // Shifting indices up to the second position (e.g., |1,2,3,4> -> |1,3,4,2>)
  // 
  // Any CI operation then is composed of the following stepwise operations:
  // 1) Operate on the particle who's index is currently first
  // 2) Operate on the pairwise interaction between the current first particle and
  //    the current second particle
  // 3) Shift the current second index to the back of the queue of particles which have
  //    yet to be operated on
  // 4) Repeat steps 2-3 for all pairwise interactions which haven't been accounted for
  // 5) Shift the current first index to the back of the CI vector, all of it's 
  //    interactions at this point have been accounted for and so we are essentially
  //    just stashing this index
  // 6) Repeat steps 1-5 until the all interactions have been accounted for
  //
  // Example:
  // For a CI vector with 4 particle types |1,2,3,4> (e.g., for a NEO calculation with two 
  // distinguishable quantum protons we will have EA, EB, QP1, QP2), the state of the CI
  // vector and which operations are done in which state proceeds as follows:
  // 
  // State       |   Hamiltonian Operations
  // |1,2,3,4>   |   1's one and two body Hamiltonian
  // |1,2,3,4>   |   Pairwise interaction between 1 & 2
  // |1,2,3,4>   ->  |1,3,4,2>
  // |1,3,4,2>   |   Pairwise interaction between 1 & 3
  // |1,3,4,2>   ->  |1,4,2,3>
  // |1,4,2,3>   |   Pairwise interaction between 1 & 4
  // |1,4,2,3>   ->  |1,2,3,4>
  // |1,2,3,4>   ->  |2,3,4,1>
  // |2,3,4,1>   |   2's one and two body Hamiltonain
  // |2,3,4,1>   |   Pairwise interaction between 2 & 3
  // |2,3,4,1>   ->  |2,4,3,1>
  // |2,4,3,1>   |   Pairwise interaction between 2 & 4
  // |2,4,3,1>   ->  |2,3,4,1>
  // |2,3,4,1>   ->  |3,4,1,2>
  // |3,4,1,2>   |   3's one and two body Hamiltonian
  // |3,4,1,2>   |   Pairwise interaction between 3 & 4
  // |3.4,1,2>   ->  |4,1,2,3>
  // |4,1,2,3>   |   4's one and two body Hamiltonian
  // |4,1,2,3>   ->  |1,2,3,4>
  //
  // At this point, all terms in the Hamiltonian have been accounted for, and the CIVector
  // has been returned to the standard storage state (which is important for calculating RDM's
  // and printing other properties)
  //
  // For the FullH calcluation, documentation is included within for how the row / column indices
  // are handled (although it is essentially the same procedure twice, once for rows and once for columns)


  namespace {

    template <typename MatsT, typename IntsT>
    struct SubsystemExEntry {
      size_t p = 0;
      size_t q = 0;
      size_t detK = 0;
      size_t detL = 0;
      int sgn = 1;
    };

    template <typename MatsT, typename IntsT>
    std::vector<SubsystemExEntry<MatsT, IntsT>> collectSubsystemSingleExcitations(
        const MCWaveFunction<MatsT, IntsT> &subwfn) {
      std::vector<SubsystemExEntry<MatsT, IntsT>> out;
      if (subwfn.MOPartition.scheme == GAS) {
        GASDetLayout lay = GASCI<MatsT, IntsT>::buildDetLayout(subwfn);
        if (lay.singleSpinSpace) {
          const auto &cats = lay.mgrA->categories();
          for (size_t cL = 0; cL < lay.nCatA; ++cL) {
            for (size_t l = 0; l < cats[cL].nStrings; ++l) {
              size_t detL = cats[cL].offset + l;
              lay.mgrA->visitSingleExcitations(cL, l, false,
                [&](size_t p, size_t q, size_t cK, size_t k, int sgn) {
                  out.push_back({p, q, cats[cK].offset + k, detL, sgn});
                });
            }
          }
        } else {
          for (const auto &blkL : lay.blocks) {
            for (size_t lA = 0; lA < blkL.nStrA; ++lA) {
              lay.mgrA->visitSingleExcitations(blkL.catA, lA, false,
                [&](size_t p, size_t q, size_t cKA, size_t kA, int sgn) {
                  int kBlk = lay.pairToBlock[cKA * lay.nCatB + blkL.catB];
                  if (kBlk < 0) return;
                  const auto &blkK = lay.blocks[kBlk];
                  for (size_t lB = 0; lB < blkL.nStrB; ++lB) {
                    out.push_back({p, q, blkK.offset + kA + blkK.nStrA * lB,
                                   blkL.offset + lA + blkL.nStrA * lB, sgn});
                  }
                });
            }
            for (size_t lB = 0; lB < blkL.nStrB; ++lB) {
              lay.mgrB->visitSingleExcitations(blkL.catB, lB, false,
                [&](size_t p, size_t q, size_t cKB, size_t kB, int sgn) {
                  int kBlk = lay.pairToBlock[blkL.catA * lay.nCatB + cKB];
                  if (kBlk < 0) return;
                  const auto &blkK = lay.blocks[kBlk];
                  for (size_t lA = 0; lA < blkL.nStrA; ++lA) {
                    out.push_back({p, q, blkK.offset + lA + blkK.nStrA * kB,
                                   blkL.offset + lA + blkL.nStrA * lB, sgn});
                  }
                });
            }
          }
        }
        return out;
      }

      // CAS subsystem
      auto exA = std::dynamic_pointer_cast<CASStringManager>(subwfn.detStr)->excitationList();
      if (!exA) CErr("Missing excitationList on CAS subsystem");
      const size_t nStrA = exA->nString();
      const size_t nNZA  = exA->nNonZero();
      if (!subwfn.detStrBeta) {
        for (size_t l = 0; l < nStrA; ++l) {
          const int *ptr = exA->pointerAtDet(l);
          for (size_t e = 0; e < nNZA; ++e, ptr += 4) {
            size_t p = static_cast<size_t>(ptr[0]);
            size_t q = static_cast<size_t>(ptr[1]);
            size_t k = static_cast<size_t>(ptr[2]);
            int sgn  = ptr[3];
            if (sgn != 0) out.push_back({p, q, k, l, sgn});
          }
        }
      } else {
        auto exB = std::dynamic_pointer_cast<CASStringManager>(subwfn.detStrBeta)->excitationList();
        const size_t nStrB = exB->nString();
        const size_t nNZB  = exB->nNonZero();
        for (size_t lA = 0; lA < nStrA; ++lA) {
          const int *ptrA = exA->pointerAtDet(lA);
          for (size_t e = 0; e < nNZA; ++e, ptrA += 4) {
            size_t p = static_cast<size_t>(ptrA[0]);
            size_t q = static_cast<size_t>(ptrA[1]);
            size_t kA = static_cast<size_t>(ptrA[2]);
            int sgn = ptrA[3];
            if (sgn == 0) continue;
            for (size_t lB = 0; lB < nStrB; ++lB)
              out.push_back({p, q, kA + lB * nStrA, lA + lB * nStrA, sgn});
          }
        }
        for (size_t lB = 0; lB < nStrB; ++lB) {
          const int *ptrB = exB->pointerAtDet(lB);
          for (size_t e = 0; e < nNZB; ++e, ptrB += 4) {
            size_t p = static_cast<size_t>(ptrB[0]);
            size_t q = static_cast<size_t>(ptrB[1]);
            size_t kB = static_cast<size_t>(ptrB[2]);
            int sgn = ptrB[3];
            if (sgn == 0) continue;
            for (size_t lA = 0; lA < nStrA; ++lA)
              out.push_back({p, q, lA + kB * nStrA, lA + lB * nStrA, sgn});
          }
        }
      }
      return out;
    }

  } // namespace

  template <typename MatsT, typename IntsT>
  void MultiParticleCASCI<MatsT,IntsT>::buildFullH(MCWaveFunction<MatsT,IntsT> & mcwfn, MatsT * fullH)
  {
    MULTIPARTICLECI_LOOP_INIT();
    if (mpmcwfn->usesGAS()) {
      std::fill_n(fullH, NDet * NDet, MatsT(0.0));
      size_t NDetStashed = 1;
      MatsT *tmpH = CQMemManager::get().template malloc<MatsT>(NDet * NDet);
      for (size_t s1 = 0; s1 < nsystems; ++s1) {
        const auto &l1 = subsystems[s1];
        auto sub1 = mpmcwfn->getSubMCWaveFunction(l1);
        const size_t N1 = sub1->NDet;
        std::fill_n(tmpH, N1 * N1, MatsT(0.0));
        if (sub1->MOPartition.scheme == GAS) {
          auto gasBuilder = std::dynamic_pointer_cast<GASCI<MatsT, IntsT>>(sub1->ciBuilder);
          gasBuilder->buildFullH(*sub1, tmpH,
              l1 + "hCore_Correlated_Space",
              l1 + "hCoreP_Correlated_Space",
              l1 + "ERI_Correlated_Space");
        } else {
          // CAS subsystem fullH via identity sigma
          std::vector<MatsT> eye(N1 * N1, MatsT(0.0));
          for (size_t i = 0; i < N1; ++i) eye[i + i * N1] = MatsT(1.0);
          auto exA = std::dynamic_pointer_cast<CASStringManager>(sub1->detStr)->excitationList();
          if (!sub1->detStrBeta) {
            CASHelper<MatsT, IntsT>::buildFullHOneParticle(*sub1, tmpH, exA,
                l1 + "hCoreP_Correlated_Space", l1 + "ERI_Correlated_Space");
          } else {
            auto exB = std::dynamic_pointer_cast<CASStringManager>(sub1->detStrBeta)->excitationList();
            const size_t nA = exA->nString(), nB = exB->nString();
            std::vector<MatsT> diagA(nA * nA, MatsT(0.)), diagB(nB * nB, MatsT(0.));
            CASHelper<MatsT, IntsT>::buildFullHOneParticle(*sub1, diagA.data(), exA,
                l1 + "hCoreP_Correlated_Space", l1 + "ERI_Correlated_Space");
            CASHelper<MatsT, IntsT>::buildFullHOneParticle(*sub1, diagB.data(), exB,
                l1 + "hCoreP_Correlated_Space", l1 + "ERI_Correlated_Space");
            for (size_t lB = 0; lB < nB; ++lB)
              for (size_t lA = 0; lA < nA; ++lA)
                for (size_t kA = 0; kA < nA; ++kA)
                  tmpH[(kA + lB * nA) + (lA + lB * nA) * N1] += diagA[kA + lA * nA];
            for (size_t lB = 0; lB < nB; ++lB)
              for (size_t kB = 0; kB < nB; ++kB)
                for (size_t lA = 0; lA < nA; ++lA)
                  tmpH[(lA + kB * nA) + (lA + lB * nA) * N1] += diagB[kB + lB * nB];
            CASHelper<MatsT, IntsT>::buildFullHTwoParticle(*sub1, tmpH, exA, exB,
                l1 + "ERI_Correlated_Space");
          }
        }
        CASHelper<MatsT, IntsT>::addBlockToMatrixBlockDiagonal(N1, NDet, MatsT(1.0), tmpH, fullH);

        auto ex1 = collectSubsystemSingleExcitations(*sub1);
        for (size_t s2 = s1 + 1; s2 < nsystems; ++s2) {
          const auto &l2 = subsystems[s2];
          auto sub2 = mpmcwfn->getSubMCWaveFunction(l2);
          const size_t N2 = sub2->NDet;
          const size_t N12 = N1 * N2;
          std::fill_n(tmpH, N12 * N12, MatsT(0.0));
          const auto &moERI = *(mpmcwfn->moints->template getIntegral<InCore4indexTPI, MatsT>(
              l1 + l2 + "ERI_Correlated_Space"));
          auto ex2 = collectSubsystemSingleExcitations(*sub2);
          MatsT q12 = MatsT(sub1->getParticleCharge() * sub2->getParticleCharge());
          for (const auto &e2 : ex2) {
            for (const auto &e1 : ex1) {
              const size_t row = e1.detK + e2.detK * N1;
              const size_t col = e1.detL + e2.detL * N1;
              tmpH[row + col * N12] += MatsT(e1.sgn * e2.sgn) * moERI(e1.p, e1.q, e2.p, e2.q);
            }
          }
          CASHelper<MatsT, IntsT>::addBlockToMatrixBlockDiagonal(N12, NDet, q12, tmpH, fullH);
          shiftSecondIndexFullH(N1, N2, NDetStashed, NDet, fullH);
        }
        shiftFrontIndexToBackFullH(N1, NDet, fullH);
        NDetStashed *= N1;
      }
      CQMemManager::get().free(tmpH);
      return;
    }

    // SMG 07/30/26
    // The storage of the fullH is by default
    // (Lp1, Lp2, Lp3, ... LpN, Rp1, Rp2, Rp3 ... RpN)
    // Where L & R are the row / column indices, respectively (might be the other way but it doesn't really matter tbh)
    // For one particle, the easiest way to handle things is when the indices we care about are either both primary
    // (e.g., Lp1 Rp1 Lp2 Lp3 ....) at which point we simply directly add (continuously in memory!)
    // the Lp1 Rp1 blockwise on diagonal everything else (note diagonal implies \delta LpN RpN for all N)

    // Zero out the Full Matrix
    std::fill_n(fullH,NDet*NDet,MatsT(0.0));

    // We'll stash indices at the back end once we've taken care of all their interactions,
    // so we need to keep track of how many dets are currently stashed
    size_t NDetStashed = 1;

    // Allocate storage space for the temporary matrix
    MatsT * tmpH = CQMemManager::get().template malloc<MatsT>(NDet*NDet);
    std::fill_n(tmpH,NDet*NDet,MatsT(0.0));
    
    size_t NDetp2;
    std::string pilabel, pjlabel;

    for(size_t pi = 0; pi < CIOrder.size(); pi++)
    {
        pilabel = CIOrder[pi];
        std::fill_n(tmpH,NDet*NDet,MatsT(0.0));    
        // Unpack the 1 particle objects
        auto piCIBuilder = mpmcwfn->getOneParticleCIHelper(pilabel);
        std::shared_ptr<MCWaveFunction<MatsT,IntsT>> pimcwfn = std::dynamic_pointer_cast<MCWaveFunction<MatsT,IntsT>>(piCIBuilder.refwfn);
        std::shared_ptr<const ExcitationList> exList_pi = piCIBuilder.exList;
        std::string onePIntsStr = piCIBuilder.oneBodyIntsStr;
        std::string twoPIntsStr = piCIBuilder.twoBodyIntsStr;
        size_t NDetp1 = piCIBuilder.NDet;

        // Build pi's self-Hamiltonian
        CASHelper<MatsT,IntsT>::buildFullHOneParticle(*pimcwfn,tmpH,exList_pi,onePIntsStr,twoPIntsStr);

        // Add this one particle to the full Hamiltonian
        // Note we're assuming the current storage is
        // (Lpi, Lpi+1, ... LpN, Rpi, Rpi+i, ... RpN)
        CASHelper<MatsT,IntsT>::addBlockToMatrixBlockDiagonal(NDetp1,NDet,MatsT(1.0),tmpH,fullH);
        // Now begin building the pairwise interactions
        for(const auto & interaction : mpmcwfn->getTwoParticleCIHelper(pilabel))
        {
            std::fill_n(tmpH,NDet*NDet,MatsT(0.0));
            pjlabel = interaction.labelp2;
            std::shared_ptr<MCWaveFunction<MatsT,IntsT>> pjmcwfn = std::dynamic_pointer_cast<MCWaveFunction<MatsT,IntsT>>(interaction.mcwfnp2);
            std::shared_ptr<const ExcitationList> exList_pj = interaction.exList_p2;
            NDetp2 = interaction.NDetp2;
            std::string twoparticleInts = interaction.twoBodyIntsString;
            CASHelper<MatsT,IntsT>::buildFullHTwoParticle(*pimcwfn,tmpH,exList_pi,exList_pj,twoparticleInts);
            MatsT chargeproduct = (MatsT)interaction.chargeproduct;
            // Add this block to the wavefunction
            CASHelper<MatsT,IntsT>::addBlockToMatrixBlockDiagonal(NDetp1*NDetp2,NDet,chargeproduct,tmpH,fullH);

            // Shift the second index to the back of queue
            shiftSecondIndexFullH(NDetp1,NDetp2,NDetStashed,NDet,fullH);

        }
       
        shiftFrontIndexToBackFullH(NDetp1,NDet,fullH);
        NDetStashed *= NDetp1;

    }
    CQMemManager::get().free(tmpH);
  }

  template <typename MatsT, typename IntsT>
  void MultiParticleCASCI<MatsT,IntsT>::buildDiagH(MCWaveFunction<MatsT,IntsT> & mcwfn,MatsT * diagH)
  {

    MULTIPARTICLECI_LOOP_INIT();
    if (mpmcwfn->usesGAS()) {
      MatsT *SCR = CQMemManager::get().template malloc<MatsT>(NDet);
      size_t NDetStashed = 1;
      std::fill_n(diagH, NDet, MatsT(0.0));
      for (size_t s1 = 0; s1 < nsystems; ++s1) {
        const auto &l1 = subsystems[s1];
        auto sub1 = mpmcwfn->getSubMCWaveFunction(l1);
        const size_t N1 = sub1->NDet;
        std::fill_n(SCR, N1, MatsT(0.0));
        if (sub1->MOPartition.scheme == GAS) {
          auto gasBuilder = std::dynamic_pointer_cast<GASCI<MatsT, IntsT>>(sub1->ciBuilder);
          gasBuilder->buildDiagH(*sub1, SCR,
              l1 + "hCore_Correlated_Space", l1 + "ERI_Correlated_Space");
        } else {
          auto exA = std::dynamic_pointer_cast<CASStringManager>(sub1->detStr)->excitationList();
          if (!sub1->detStrBeta) {
            CASHelper<MatsT, IntsT>::buildDiagHOneParticle(*sub1, SCR, exA,
                l1 + "hCoreP_Correlated_Space", l1 + "ERI_Correlated_Space");
          } else {
            auto exB = std::dynamic_pointer_cast<CASStringManager>(sub1->detStrBeta)->excitationList();
            const size_t nA = exA->nString(), nB = exB->nString();
            std::vector<MatsT> dA(nA, MatsT(0.)), dB(nB, MatsT(0.));
            CASHelper<MatsT, IntsT>::buildDiagHOneParticle(*sub1, dA.data(), exA,
                l1 + "hCoreP_Correlated_Space", l1 + "ERI_Correlated_Space");
            CASHelper<MatsT, IntsT>::buildDiagHOneParticle(*sub1, dB.data(), exB,
                l1 + "hCoreP_Correlated_Space", l1 + "ERI_Correlated_Space");
            for (size_t lB = 0; lB < nB; ++lB)
              for (size_t lA = 0; lA < nA; ++lA)
                SCR[lA + lB * nA] = dA[lA] + dB[lB];
            CASHelper<MatsT, IntsT>::buildDiagHTwoParticle(*sub1, SCR,
                sub1->MOPartition.nCorrEA, sub1->MOPartition.nCorrEB, exA, exB,
                l1 + "ERI_Correlated_Space");
          }
        }
        CASHelper<MatsT, IntsT>::addVecToBlockedVector(N1, NDet, MatsT(1.0), SCR, diagH);

        auto ex1 = collectSubsystemSingleExcitations(*sub1);
        for (size_t s2 = s1 + 1; s2 < nsystems; ++s2) {
          const auto &l2 = subsystems[s2];
          auto sub2 = mpmcwfn->getSubMCWaveFunction(l2);
          const size_t N2 = sub2->NDet;
          const size_t N12 = N1 * N2;
          std::fill_n(SCR, N12, MatsT(0.0));
          const auto &moERI = *(mpmcwfn->moints->template getIntegral<InCore4indexTPI, MatsT>(
              l1 + l2 + "ERI_Correlated_Space"));
          auto ex2 = collectSubsystemSingleExcitations(*sub2);
          MatsT q12 = MatsT(sub1->getParticleCharge() * sub2->getParticleCharge());
          for (const auto &e2 : ex2) {
            if (e2.detK != e2.detL) continue;
            for (const auto &e1 : ex1) {
              if (e1.detK != e1.detL) continue;
              SCR[e1.detL + e2.detL * N1] += MatsT(e1.sgn * e2.sgn) * moERI(e1.p, e1.q, e2.p, e2.q);
            }
          }
          CASHelper<MatsT, IntsT>::addVecToBlockedVector(N12, NDet, q12, SCR, diagH);
          shiftSecondIndex(N1, N2, NDetStashed, NDet, diagH);
        }
        shiftFrontIndexToBack(N1, NDet, diagH);
        NDetStashed *= N1;
      }
      CQMemManager::get().free(SCR);
      return;
    }

    MatsT * SCR = CQMemManager::get().template malloc<MatsT>(NDet);
    size_t NDetStashed = 1;
    std::string pilabel, pjlabel;
    size_t NDetp2;
    std::fill_n(diagH,NDet,MatsT(0.0));    

    for(size_t pi = 0; pi < CIOrder.size(); pi++)
    {
        std::fill_n(SCR,NDet,MatsT(0.0));    
        
        pilabel = CIOrder[pi];
        // Unpack the 1 particle objects
        auto piCIBuilder = mpmcwfn->getOneParticleCIHelper(pilabel);
        std::shared_ptr<MCWaveFunction<MatsT,IntsT>> pimcwfn = std::dynamic_pointer_cast<MCWaveFunction<MatsT,IntsT>>(piCIBuilder.refwfn);
        std::shared_ptr<const ExcitationList> exList_pi = piCIBuilder.exList;
        std::string onePIntsStr = piCIBuilder.oneBodyIntsStr;
        std::string twoPIntsStr = piCIBuilder.twoBodyIntsStr;
        size_t NDetp1 = piCIBuilder.NDet;

        CASHelper<MatsT,IntsT>::buildDiagHOneParticle(*pimcwfn,SCR,exList_pi,onePIntsStr,twoPIntsStr);

        // Add this diagonal to the full Hamiltonian
        CASHelper<MatsT,IntsT>::addVecToBlockedVector(NDetp1,NDet,MatsT(1.0),SCR,diagH);

        // Now begin building the pairwise interactions
        for(const auto & interaction : mpmcwfn->getTwoParticleCIHelper(pilabel))
        {
            std::fill_n(SCR,NDet,MatsT(0.0));
            pjlabel = interaction.labelp2;
            std::shared_ptr<MCWaveFunction<MatsT,IntsT>> pjmcwfn = std::dynamic_pointer_cast<MCWaveFunction<MatsT,IntsT>>(interaction.mcwfnp2);
            std::shared_ptr<const ExcitationList> exList_pj = interaction.exList_p2;
            size_t nActpi = interaction.nCorrp1;
            size_t nActpj = interaction.nCorrp2;
            NDetp2 = interaction.NDetp2;
            std::string twoparticleInts = interaction.twoBodyIntsString;
            CASHelper<MatsT,IntsT>::buildDiagHTwoParticle(*pimcwfn,SCR,nActpi,nActpj,exList_pi,exList_pj,twoparticleInts);
            MatsT chargeproduct = (MatsT)interaction.chargeproduct;
            // Add this block to the wavefunction
            CASHelper<MatsT,IntsT>::addVecToBlockedVector(NDetp1*NDetp2,NDet,chargeproduct,SCR,diagH);

            // Shift the second index to the back of queue
            shiftSecondIndex(NDetp1,NDetp2,NDetStashed,NDet,diagH);
        }

        shiftFrontIndexToBack(NDetp1,NDet,diagH);
        NDetStashed *= NDetp1;
    }

    CQMemManager::get().free(SCR);
  }

  template <typename MatsT, typename IntsT>
  void MultiParticleCASCI<MatsT,IntsT>::buildSigma(MCWaveFunction<MatsT,IntsT> & mcwfn, size_t nVec, MatsT * C, MatsT * Sigma)
  {
    MULTIPARTICLECI_LOOP_INIT();
    if (mpmcwfn->usesGAS()) {
      std::fill_n(Sigma, NDet * nVec, MatsT(0.0));
      size_t NDetStashed = 1;
      std::vector<MatsT> subSig;
      for (size_t s1 = 0; s1 < nsystems; ++s1) {
        const auto &l1 = subsystems[s1];
        auto sub1 = mpmcwfn->getSubMCWaveFunction(l1);
        const size_t N1 = sub1->NDet;
        const size_t nAux1 = NDet / N1;
        subSig.assign(NDet * nVec, MatsT(0.0));
        if (sub1->MOPartition.scheme == GAS) {
          auto gasBuilder = std::dynamic_pointer_cast<GASCI<MatsT, IntsT>>(sub1->ciBuilder);
          gasBuilder->buildSigma(*sub1, nVec * nAux1, C, subSig.data(),
              l1 + "hCoreP_Correlated_Space", l1 + "ERI_Correlated_Space");
          blas::axpy(NDet * nVec, MatsT(1.0), subSig.data(), 1, Sigma, 1);
        } else {
          auto exA = std::dynamic_pointer_cast<CASStringManager>(sub1->detStr)->excitationList();
          if (!sub1->detStrBeta) {
            CASHelper<MatsT, IntsT>::buildSigmaOneParticle(*sub1, C, Sigma, nVec, nAux1, exA,
                l1 + "hCoreP_Correlated_Space", l1 + "ERI_Correlated_Space");
          } else {
            auto exB = std::dynamic_pointer_cast<CASStringManager>(sub1->detStrBeta)->excitationList();
            const size_t nA = exA->nString(), nB = exB->nString();
            CASHelper<MatsT, IntsT>::buildSigmaOneParticle(*sub1, C, Sigma, nVec, nB * nAux1, exA,
                l1 + "hCoreP_Correlated_Space", l1 + "ERI_Correlated_Space");
            CASHelper<MatsT, IntsT>::transposeVectors(nVec * nAux1, nA, nB, Sigma, C);
            CASHelper<MatsT, IntsT>::buildSigmaOneParticle(*sub1, C, Sigma, nVec, nA * nAux1, exB,
                l1 + "hCoreP_Correlated_Space", l1 + "ERI_Correlated_Space");
            CASHelper<MatsT, IntsT>::transposeVectors(nVec * nAux1, nB, nA, Sigma, C);
            CASHelper<MatsT, IntsT>::buildSigmaTwoParticle(*sub1, C, Sigma, nVec, nAux1, exA, exB,
                l1 + "ERI_Correlated_Space");
          }
        }

        auto ex1 = collectSubsystemSingleExcitations(*sub1);
        const size_t nO1 = sub1->MOPartition.nCorrO;
        for (size_t s2 = s1 + 1; s2 < nsystems; ++s2) {
          const auto &l2 = subsystems[s2];
          auto sub2 = mpmcwfn->getSubMCWaveFunction(l2);
          const size_t N2 = sub2->NDet;
          const size_t N12 = N1 * N2;
          const size_t nAux12 = NDet / N12;
          const auto &moERI = *(mpmcwfn->moints->template getIntegral<InCore4indexTPI, MatsT>(
              l1 + l2 + "ERI_Correlated_Space"));
          auto ex2 = collectSubsystemSingleExcitations(*sub2);
          const size_t nO2 = sub2->MOPartition.nCorrO;
          const MatsT q12 = MatsT(sub1->getParticleCharge() * sub2->getParticleCharge());

          // Group excitations by (detL1) and (detK2) for factorized O(N_ex * nO^2) sigma
          std::vector<std::vector<SubsystemExEntry<MatsT, IntsT>>> byK1(N1);
          for (const auto &e1 : ex1) byK1[e1.detK].push_back(e1);
          std::vector<std::vector<SubsystemExEntry<MatsT, IntsT>>> byL2(N2);
          for (const auto &e2 : ex2) byL2[e2.detL].push_back(e2);

          for (size_t iv = 0; iv < nVec; ++iv) {
            MatsT *Cvec = C + iv * NDet;
            MatsT *Svec = Sigma + iv * NDet;
            std::vector<MatsT> D(nO1 * nO1, MatsT(0.)), W(nO2 * nO2, MatsT(0.));
            for (size_t k1 = 0; k1 < N1; ++k1) {
              if (byK1[k1].empty()) continue;
              for (size_t l2 = 0; l2 < N2; ++l2) {
                if (byL2[l2].empty()) continue;
                for (size_t a = 0; a < nAux12; ++a) {
                  std::fill(D.begin(), D.end(), MatsT(0.));
                  for (const auto &e1 : byK1[k1])
                    D[e1.p + e1.q * nO1] += MatsT(e1.sgn) * Cvec[e1.detL + (l2 + a * N2) * N1];
                  std::fill(W.begin(), W.end(), MatsT(0.));
                  for (size_t q = 0; q < nO1; ++q) {
                    for (size_t p = 0; p < nO1; ++p) {
                      const MatsT d = D[p + q * nO1];
                      if (d == MatsT(0.)) continue;
                      for (size_t s = 0; s < nO2; ++s)
                        for (size_t r = 0; r < nO2; ++r)
                          W[r + s * nO2] += q12 * d * moERI(p, q, r, s);
                    }
                  }
                  for (const auto &e2 : byL2[l2])
                    Svec[k1 + (e2.detK + a * N2) * N1] += MatsT(e2.sgn) * W[e2.p + e2.q * nO2];
                }
              }
            }
          }
          for (size_t iv = 0; iv < nVec; ++iv) {
            shiftSecondIndex(N1, N2, NDetStashed, NDet, C + iv * NDet);
            shiftSecondIndex(N1, N2, NDetStashed, NDet, Sigma + iv * NDet);
          }
        }
        for (size_t iv = 0; iv < nVec; ++iv) {
          shiftFrontIndexToBack(N1, NDet, C + iv * NDet);
          shiftFrontIndexToBack(N1, NDet, Sigma + iv * NDet);
        }
        NDetStashed *= N1;
      }
      return;
    }

    std::fill_n(Sigma,NDet*nVec,MatsT(0.0));

    size_t NDetStashed = 1;
    std::string pilabel, pjlabel;
    size_t NDetp2;

    for(size_t pi = 0; pi < CIOrder.size(); pi++)
    {
        pilabel = CIOrder[pi];

        auto piCIBuilder = mpmcwfn->getOneParticleCIHelper(pilabel);
        std::shared_ptr<MCWaveFunction<MatsT,IntsT>> pimcwfn = std::dynamic_pointer_cast<MCWaveFunction<MatsT,IntsT>>(piCIBuilder.refwfn);
        std::shared_ptr<const ExcitationList> exList_pi = piCIBuilder.exList;
        std::string onePIntsStr = piCIBuilder.oneBodyIntsStr;
        std::string twoPIntsStr = piCIBuilder.twoBodyIntsStr;
        size_t NDetp1 = piCIBuilder.NDet;

        CASHelper<MatsT,IntsT>::buildSigmaOneParticle(*pimcwfn,C,Sigma,nVec,NDet/NDetp1,exList_pi,onePIntsStr,twoPIntsStr);

        for(const auto & interaction : mpmcwfn->getTwoParticleCIHelper(pilabel))
        {
            pjlabel = interaction.labelp2;
            std::shared_ptr<MCWaveFunction<MatsT,IntsT>> pjmcwfn = std::dynamic_pointer_cast<MCWaveFunction<MatsT,IntsT>>(interaction.mcwfnp2);
            std::shared_ptr<const ExcitationList> exList_pj = interaction.exList_p2;
            NDetp2 = interaction.NDetp2;
            std::string twoparticleInts = interaction.twoBodyIntsString;

            CASHelper<MatsT,IntsT>::buildSigmaTwoParticle(*pimcwfn,C,Sigma,nVec,NDet/(NDetp1*NDetp2),exList_pi,exList_pj,twoparticleInts,interaction.chargeproduct);
            
            // Shift the second index to the back of queue
            for(size_t iVec = 0; iVec < nVec; iVec++)
            {
                shiftSecondIndex(NDetp1,NDetp2,NDetStashed,NDet,C+iVec*NDet);
                shiftSecondIndex(NDetp1,NDetp2,NDetStashed,NDet,Sigma+iVec*NDet);
            }
        }
        for(size_t iVec = 0; iVec < nVec; iVec++)
        {
            shiftFrontIndexToBack(NDetp1,NDet,C+iVec*NDet);
            shiftFrontIndexToBack(NDetp1,NDet,Sigma+iVec*NDet);
        }
        NDetStashed *= NDetp1;

    }
  }

  
  template <typename MatsT, typename IntsT>
  void MultiParticleCASCI<MatsT,IntsT>::shiftFrontIndexToBackFullH(size_t NDetFront, size_t NDet, MatsT * Mat)
  {
    MatsT * tmp = Mat;
    // First do the L vectors
    for(size_t R = 0; R < NDet; R++, tmp+=NDet)
        shiftFrontIndexToBack(NDetFront,NDet,tmp);
    // Transpose the full matrix to handle R's
    IMatCopy('T',NDet,NDet,MatsT(1.0),Mat,NDet,NDet);
    // Do the R vectors
    tmp = Mat;
    for(size_t L = 0; L < NDet; L++, tmp+=NDet)
        shiftFrontIndexToBack(NDetFront,NDet,tmp);
    // Transpose L's back to front
    IMatCopy('T',NDet,NDet,MatsT(1.0),Mat,NDet,NDet);
  }

  template <typename MatsT, typename IntsT>
  void MultiParticleCASCI<MatsT,IntsT>::shiftFrontIndexToBack(size_t NDetFront, size_t NDet, MatsT * vec)
  {
    CASHelper<MatsT,IntsT>::transposeVectors(1,NDetFront,NDet/NDetFront,vec);
  }

  template <typename MatsT, typename IntsT>
  void MultiParticleCASCI<MatsT,IntsT>::shiftSecondIndexFullH(size_t NDetFront, size_t NDetSecond, size_t NDetAux, size_t NDet, MatsT * Mat)
  {
    MatsT * tmp = Mat;
    // First shift the L second index
    for(size_t R = 0; R < NDet; R++, tmp+=NDet)
    {
        shiftSecondIndex(NDetFront,NDetSecond,NDetAux,NDet,tmp);
    }
    // Transpose the full matrix to handle R's
    IMatCopy('T',NDet,NDet,MatsT(1.0),Mat,NDet,NDet);
    // Do the R vectors
    tmp = Mat;
    for(size_t L = 0; L < NDet; L++, tmp+=NDet)
        shiftSecondIndex(NDetFront,NDetSecond,NDetAux,NDet,tmp);
    // Transpose L's back to front
    IMatCopy('T',NDet,NDet,MatsT(1.0),Mat,NDet,NDet);

  }

  template <typename MatsT, typename IntsT>
  void MultiParticleCASCI<MatsT,IntsT>::shiftSecondIndex(size_t NDetFront, size_t NDetSecond, size_t NDetAux, size_t NDet, MatsT * vec)
  {
    // To shift the second index, we take the follow set of transposes:
    // |1,2,3,4,...,N> -> |2,3,4,...,N,1> -> |3,4,...N,2,1> -> |1,3,4,...,N,2>
    // We also do this loop over nAuxDet which is the number of indicies which 
    // are stashed at the back of the list of indices, e.g.
    // |3,4,...N,1,2> will need to do this over indices 1 & 2, so NDetAux should
    // be NDet1 * NDet2

    size_t NActiveDet = NDet/NDetAux;
    MatsT * auxvec = vec;
    for(size_t nAux = 0; nAux < NDetAux; nAux++, auxvec += NActiveDet)
    {
        CASHelper<MatsT,IntsT>::transposeVectors(1,NDetFront,NActiveDet/NDetFront,auxvec);
        MatsT * tmp = auxvec;
        for(size_t i = 0; i < NDetFront; i++, tmp += NActiveDet/NDetFront)
        {
            CASHelper<MatsT,IntsT>::transposeVectors(1,NDetSecond,NActiveDet/(NDetFront*NDetSecond),tmp);
        }
        CASHelper<MatsT,IntsT>::transposeVectors(1,NActiveDet/NDetFront,NDetFront,auxvec);
    }
  }

  template <typename MatsT, typename IntsT>
  void MultiParticleCASCI<MatsT,IntsT>::computeOneRDM(MCWaveFunction<MatsT,IntsT> & mcwfn, MatsT * C, std::vector<std::reference_wrapper<cqmatrix::Matrix<MatsT>>> rdms)
  {
    computeTDM(mcwfn,C,C,rdms);
  }

  template <typename MatsT, typename IntsT>
  void MultiParticleCASCI<MatsT,IntsT>::computeTDM(MCWaveFunction<MatsT,IntsT> & mcwfn, MatsT* Cm, MatsT* Cn, std::vector<std::reference_wrapper<cqmatrix::Matrix<MatsT>>> tdms)
  {
    MULTIPARTICLECI_LOOP_INIT();
    for(auto & tdm : tdms) tdm.get().clear();
    if (mpmcwfn->usesGAS()) {
      for (size_t s = 0; s < nsystems; ++s) {
        auto sub = mpmcwfn->getSubMCWaveFunction(subsystems[s]);
        const size_t Ns = sub->NDet;
        const size_t nAux = NDet / Ns;
        cqmatrix::Matrix<MatsT> sliceTDM(tdms[s].get().nRows());
        for (size_t a = 0; a < nAux; ++a) {
          sliceTDM.clear();
          sub->ciBuilder->computeTDM(*sub, Cm + a * Ns, Cn + a * Ns, sliceTDM);
          tdms[s].get() += sliceTDM;
        }
        shiftFrontIndexToBack(Ns, NDet, Cm);
        if (Cm != Cn) shiftFrontIndexToBack(Ns, NDet, Cn);
      }
      return;
    }
    std::unordered_map<std::string,size_t> rdmorder = mpmcwfn->getRDMOrder();
    for(size_t i = 0; i < CIOrder.size(); i++)
    {
        std::string pilabel = CIOrder[i];
        auto piCIBuilder = mpmcwfn->getOneParticleCIHelper(pilabel);
        std::shared_ptr<const ExcitationList> exList_pi = piCIBuilder.exList;
        size_t NDetpi = piCIBuilder.NDet;

        size_t whichTDM = rdmorder.at(pilabel);
        cqmatrix::Matrix<MatsT> tempTDM(tdms[whichTDM].get().nRows());
        tempTDM.clear();
        
        CASHelper<MatsT,IntsT>::computeTDM(mcwfn,Cm,Cn,NDet/NDetpi,exList_pi,tempTDM);
        tdms[whichTDM].get() += tempTDM;
        shiftFrontIndexToBack(NDetpi,NDet,Cm);
        if(Cm!=Cn)shiftFrontIndexToBack(NDetpi,NDet,Cn);
    }
 
  }

  template <typename MatsT, typename IntsT>
  void MultiParticleCASCI<MatsT,IntsT>::computeTwoRDM(
      MCWaveFunction<MatsT,IntsT> & mcwfn, MatsT * C,
      std::vector<std::shared_ptr<InCore4indexTPI<MatsT>>> & intraRDMs,
      std::unordered_map<std::string,std::unordered_map<std::string,std::shared_ptr<InCore4indexTPI<MatsT>>>> & crossRDMs)
  {
    MULTIPARTICLECI_LOOP_INIT();
    std::vector<MatsT> Cwork(C, C + NDet);
    size_t NDetStashed = 1;

    for (size_t s1 = 0; s1 < nsystems; ++s1) {
      const auto &l1 = subsystems[s1];
      auto sub1 = mpmcwfn->getSubMCWaveFunction(l1);
      const size_t N1 = sub1->NDet;
      const size_t nAux1 = NDet / N1;
      const size_t nAct1 = sub1->MOPartition.nCorrO;

      // 1. Intra-species active 2-RDM (traced over all other subsystems)
      if (s1 < intraRDMs.size() && intraRDMs[s1]) intraRDMs[s1]->clear();
      if (s1 < intraRDMs.size() && intraRDMs[s1] && sub1->MOPartition.nCorrE >= 2 && nAct1 > 0) {
        InCore4indexTPI<MatsT> slice2RDM(nAct1);
        const size_t n4 = nAct1 * nAct1 * nAct1 * nAct1;
        for (size_t a = 0; a < nAux1; ++a) {
          slice2RDM.clear();
          sub1->ciBuilder->computeTwoRDM(*sub1, Cwork.data() + a * N1, slice2RDM);
          blas::axpy(n4, MatsT(1.0), slice2RDM.pointer(), 1, intraRDMs[s1]->pointer(), 1);
        }
        if (sub1->detStr && sub1->detStr->scheme() == PRECOMPUTED_CONFIGURATION_DRIVEN_LIST) {
          cqmatrix::Matrix<MatsT> rdm1_s1(nAct1), slice1RDM(nAct1);
          rdm1_s1.clear();
          for (size_t a = 0; a < nAux1; ++a) {
            slice1RDM.clear();
            sub1->ciBuilder->computeTDM(*sub1, Cwork.data() + a * N1, Cwork.data() + a * N1, slice1RDM);
            rdm1_s1 += slice1RDM;
          }
          auto &RDM2 = *intraRDMs[s1];
          for (size_t w = 0; w < nAct1; ++w)
            for (size_t u = 0; u < nAct1; ++u)
              for (size_t t = 0; t < nAct1; ++t)
                RDM2(t, u, u, w) -= rdm1_s1(t, w);
        }
      }

      // 2. Cross-species active pair 2-RDM Gamma^{s1, s2}_{pq, rs} = <C| E^{s1}_{pq} E^{s2}_{rs} |C>
      auto ex1 = collectSubsystemSingleExcitations(*sub1);
      for (size_t s2 = s1 + 1; s2 < nsystems; ++s2) {
        const auto &l2 = subsystems[s2];
        auto sub2 = mpmcwfn->getSubMCWaveFunction(l2);
        const size_t N2 = sub2->NDet;
        const size_t nAct2 = sub2->MOPartition.nCorrO;
        if (nAct1 > 0 && nAct2 > 0) {
          auto gamma12 = std::make_shared<InCore4indexTPI<MatsT>>(nAct1, nAct2);
          gamma12->clear();
          auto ex2 = collectSubsystemSingleExcitations(*sub2);
          std::vector<std::vector<SubsystemExEntry<MatsT, IntsT>>> ex2ByRS(nAct2 * nAct2);
          for (const auto &e2 : ex2)
            ex2ByRS[e2.p + e2.q * nAct2].push_back(e2);

          const size_t nAux12 = NDet / (N1 * N2);
          std::vector<MatsT> Drs(NDet);
          for (size_t r = 0; r < nAct2; ++r) {
            for (size_t s = 0; s < nAct2; ++s) {
              const auto &list2 = ex2ByRS[r + s * nAct2];
              if (list2.empty()) continue;
              std::fill(Drs.begin(), Drs.end(), MatsT(0.0));
              for (const auto &e2 : list2) {
                for (size_t a = 0; a < nAux12; ++a) {
                  const MatsT *src = Cwork.data() + (e2.detL + a * N2) * N1;
                  MatsT *dst       = Drs.data()    + (e2.detK + a * N2) * N1;
                  blas::axpy(N1, MatsT(e2.sgn), src, 1, dst, 1);
                }
              }
              const size_t strideTail = N2 * nAux12;
              for (const auto &e1 : ex1) {
                MatsT val(0.0);
                for (size_t m = 0; m < strideTail; ++m)
                  val += SmartConj(Cwork[e1.detK + m * N1]) * Drs[e1.detL + m * N1];
                (*gamma12)(e1.p, e1.q, r, s) += MatsT(e1.sgn) * val;
              }
            }
          }
          crossRDMs[l1][l2] = gamma12;
        }
        shiftSecondIndex(N1, N2, NDetStashed, NDet, Cwork.data());
      }
      shiftFrontIndexToBack(N1, NDet, Cwork.data());
      NDetStashed *= N1;
    }
  }

}; // namespace ChronusQ