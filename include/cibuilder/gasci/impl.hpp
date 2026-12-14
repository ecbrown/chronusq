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
#pragma once

#include <mcwavefunction.hpp>
#include <detstringmanager.hpp>
#include <cibuilder/gasci.hpp>
#include <cqlinalg/blas1.hpp>
#include <util/threads.hpp>

namespace ChronusQ {

  template <typename MatsT, typename IntsT>
  GASDetLayout GASCI<MatsT, IntsT>::buildDetLayout(const MCWaveFunction<MatsT, IntsT> &mcwfn) {
    GASDetLayout lay;
    lay.nC = mcwfn.reference().nC;
    lay.singleSpinSpace = (lay.nC > 1 || !mcwfn.detStrBeta);
    lay.mgrA = std::dynamic_pointer_cast<GASStringManager>(mcwfn.detStr);
    if (!lay.mgrA) CErr("GASCI requires GASStringManager in mcwfn.detStr");
    lay.nCatA = lay.mgrA->nValidCategories();

    if (lay.singleSpinSpace) {
      lay.nDet = lay.mgrA->nString();
      return lay;
    }

    lay.mgrB = std::dynamic_pointer_cast<GASStringManager>(mcwfn.detStrBeta);
    if (!lay.mgrB) CErr("1c GASCI requires GASStringManager in mcwfn.detStrBeta");
    lay.nCatB = lay.mgrB->nValidCategories();

    const auto &spaces = mcwfn.MOPartition.gasSpaces;
    const size_t nG = spaces.size();
    lay.pairToBlock.assign(lay.nCatA * lay.nCatB, -1);

    size_t offset = 0;
    const auto &catsA = lay.mgrA->categories();
    const auto &catsB = lay.mgrB->categories();
    for (size_t cA = 0; cA < lay.nCatA; ++cA) {
      if (catsA[cA].nStrings == 0) continue;
      for (size_t cB = 0; cB < lay.nCatB; ++cB) {
        if (catsB[cB].nStrings == 0) continue;
        bool ok = true;
        for (size_t g = 0; g < nG; ++g) {
          size_t occSum = catsA[cA].occ[g] + catsB[cB].occ[g];
          if (occSum < spaces[g].minElec || occSum > spaces[g].maxElec) {
            ok = false;
            break;
          }
        }
        if (!ok) continue;
        GASDetBlock blk;
        blk.catA   = cA;
        blk.catB   = cB;
        blk.offset = offset;
        blk.nStrA  = catsA[cA].nStrings;
        blk.nStrB  = catsB[cB].nStrings;
        lay.pairToBlock[cA * lay.nCatB + cB] = static_cast<int>(lay.blocks.size());
        lay.blocks.push_back(blk);
        offset += blk.nStrA * blk.nStrB;
      }
    }
    lay.nDet = offset;
    return lay;
  }

  template <typename MatsT, typename IntsT>
  void GASCI<MatsT, IntsT>::buildDiagH(MCWaveFunction<MatsT, IntsT> &mcwfn, MatsT *diagH) {
    buildDiagH(mcwfn, diagH, "hCore_Correlated_Space", "ERI_Correlated_Space");
  }

  template <typename MatsT, typename IntsT>
  void GASCI<MatsT, IntsT>::buildDiagH(
      MCWaveFunction<MatsT, IntsT> &mcwfn, MatsT *diagH,
      const std::string &hCoreKey, const std::string &eriKey) {
    GASDetLayout lay = buildDetLayout(mcwfn);
    const size_t NDet = mcwfn.NDet;
    std::fill_n(diagH, NDet, MatsT(0.));

    const auto &hCore = *(mcwfn.moints->template getIntegral<OnePInts, MatsT>(hCoreKey));
    std::shared_ptr<InCore4indexTPI<MatsT>> ERI = nullptr;
    if (mcwfn.MOPartition.nCorrE > 1)
      ERI = mcwfn.moints->template getIntegral<InCore4indexTPI, MatsT>(eriKey);

    if (lay.singleSpinSpace) {
      const auto &cats = lay.mgrA->categories();
      for (size_t c = 0; c < lay.nCatA; ++c) {
        const size_t off = cats[c].offset;
        const size_t nS  = cats[c].nStrings;
#pragma omp parallel for schedule(static) default(shared)
        for (size_t l = 0; l < nS; ++l) {
          auto occ = lay.mgrA->occupiedOrbitals(c, l);
          MatsT val(0.);
          for (size_t p : occ) val += hCore(p, p);
          if (ERI) {
            for (size_t a = 0; a < occ.size(); ++a) {
              for (size_t b = 0; b < occ.size(); ++b) {
                val += MatsT(0.5) * ((*ERI)(occ[a], occ[a], occ[b], occ[b]) -
                                     (*ERI)(occ[a], occ[b], occ[b], occ[a]));
              }
            }
          }
          diagH[off + l] = val;
        }
      }
      return;
    }

    // 1c spin-summed determinant blocks
    for (const auto &blk : lay.blocks) {
      std::vector<std::vector<size_t>> occAList(blk.nStrA);
      std::vector<std::vector<size_t>> occBList(blk.nStrB);
      std::vector<MatsT> diagA(blk.nStrA, MatsT(0.)), diagB(blk.nStrB, MatsT(0.));

      for (size_t lA = 0; lA < blk.nStrA; ++lA) {
        occAList[lA] = lay.mgrA->occupiedOrbitals(blk.catA, lA);
        MatsT v(0.);
        for (size_t p : occAList[lA]) v += hCore(p, p);
        if (ERI) {
          for (size_t p : occAList[lA])
            for (size_t q : occAList[lA])
              v += MatsT(0.5) * ((*ERI)(p, p, q, q) - (*ERI)(p, q, q, p));
        }
        diagA[lA] = v;
      }
      for (size_t lB = 0; lB < blk.nStrB; ++lB) {
        occBList[lB] = lay.mgrB->occupiedOrbitals(blk.catB, lB);
        MatsT v(0.);
        for (size_t p : occBList[lB]) v += hCore(p, p);
        if (ERI) {
          for (size_t p : occBList[lB])
            for (size_t q : occBList[lB])
              v += MatsT(0.5) * ((*ERI)(p, p, q, q) - (*ERI)(p, q, q, p));
        }
        diagB[lB] = v;
      }

#pragma omp parallel for schedule(static) collapse(2) default(shared)
      for (size_t lB = 0; lB < blk.nStrB; ++lB) {
        for (size_t lA = 0; lA < blk.nStrA; ++lA) {
          MatsT val = diagA[lA] + diagB[lB];
          if (ERI) {
            for (size_t p : occAList[lA])
              for (size_t q : occBList[lB])
                val += (*ERI)(p, p, q, q);
          }
          diagH[blk.offset + lA + blk.nStrA * lB] = val;
        }
      }
    }
  }

  template <typename MatsT, typename IntsT>
  void GASCI<MatsT, IntsT>::buildSigma(
      MCWaveFunction<MatsT, IntsT> &mcwfn, size_t nVec, MatsT *C, MatsT *Sigma) {
    buildSigma(mcwfn, nVec, C, Sigma, "hCoreP_Correlated_Space", "ERI_Correlated_Space");
  }

  template <typename MatsT, typename IntsT>
  void GASCI<MatsT, IntsT>::buildSigma(
      MCWaveFunction<MatsT, IntsT> &mcwfn, size_t nVec, MatsT *C, MatsT *Sigma,
      const std::string &hCorePKey, const std::string &eriKey) {
    GASDetLayout lay = buildDetLayout(mcwfn);
    const size_t NDet   = mcwfn.NDet;
    const size_t nCorrO = mcwfn.MOPartition.nCorrO;
    const size_t nCorrO2 = nCorrO * nCorrO;
    std::fill_n(Sigma, nVec * NDet, MatsT(0.));

    const bool hasTwoE = (mcwfn.MOPartition.nCorrE > 1);
    const auto &h1 = *(mcwfn.moints->template getIntegral<OnePInts, MatsT>(hCorePKey));
    std::shared_ptr<InCore4indexTPI<MatsT>> ERI = nullptr;
    if (hasTwoE)
      ERI = mcwfn.moints->template getIntegral<InCore4indexTPI, MatsT>(eriKey);

    const size_t nThreads = GetNumThreads();
    std::vector<std::vector<MatsT>> sigmaSCR(nThreads, std::vector<MatsT>(nVec * NDet, MatsT(0.)));

    if (lay.singleSpinSpace) {
      const auto &cats = lay.mgrA->categories();

      // 1-electron contribution: <K|h1|L> C[L]
      for (size_t cL = 0; cL < lay.nCatA; ++cL) {
        const size_t offL = cats[cL].offset;
        const size_t nSL  = cats[cL].nStrings;
#pragma omp parallel default(shared)
        {
          size_t tid = GetThreadID();
          MatsT *sLoc = sigmaSCR[tid].data();
#pragma omp for schedule(dynamic, 1)
          for (size_t l = 0; l < nSL; ++l) {
            const size_t detL = offL + l;
            lay.mgrA->visitSingleExcitations(cL, l, false,
              [&](size_t p, size_t q, size_t cK, size_t k, int sgn) {
                const size_t detK = cats[cK].offset + k;
                const MatsT hval = MatsT(sgn) * h1(p, q);
                for (size_t iv = 0; iv < nVec; ++iv)
                  sLoc[detK + iv * NDet] += hval * C[detL + iv * NDet];
              });
          }
        }
      }

      // 2-electron contribution via resolution over valid + 1-hop intermediate strings |J>
      if (ERI) {
        for (size_t cJ = 0; cJ < cats.size(); ++cJ) {
          const size_t nSJ = cats[cJ].nStrings;
#pragma omp parallel default(shared)
          {
            size_t tid = GetThreadID();
            MatsT *sLoc = sigmaSCR[tid].data();
            std::vector<MatsT> D(nCorrO2 * nVec), V(nCorrO2 * nVec);
            struct SpinorEx { size_t a, b, detK; int sgn; };
            std::vector<SpinorEx> exVec;
#pragma omp for schedule(dynamic, 1)
            for (size_t j = 0; j < nSJ; ++j) {
              exVec.clear();
              lay.mgrA->visitSingleExcitations(cJ, j, false,
                [&](size_t a, size_t b, size_t cK, size_t k, int sgn) {
                  exVec.push_back({a, b, cats[cK].offset + k, sgn});
                });
              if (exVec.empty()) continue;

              std::fill(D.begin(), D.end(), MatsT(0.));
              for (const auto &ex : exVec) {
                const size_t ba = ex.b + ex.a * nCorrO;
                const MatsT sc(ex.sgn);
                for (size_t iv = 0; iv < nVec; ++iv)
                  D[ba + iv * nCorrO2] += sc * C[ex.detK + iv * NDet];
              }
              std::fill(V.begin(), V.end(), MatsT(0.));
              for (size_t iv = 0; iv < nVec; ++iv) {
                const MatsT *Di = D.data() + iv * nCorrO2;
                MatsT *Vi = V.data() + iv * nCorrO2;
                for (size_t s = 0; s < nCorrO; ++s) {
                  for (size_t r = 0; r < nCorrO; ++r) {
                    const MatsT d = Di[r + s * nCorrO];
                    if (d == MatsT(0.)) continue;
                    const MatsT hd = MatsT(0.5) * d;
                    for (size_t b = 0; b < nCorrO; ++b)
                      for (size_t a = 0; a < nCorrO; ++a)
                        Vi[a + b * nCorrO] += hd * (*ERI)(a, b, r, s);
                  }
                }
              }
              for (const auto &ex : exVec) {
                const size_t ab = ex.a + ex.b * nCorrO;
                const MatsT sc(ex.sgn);
                for (size_t iv = 0; iv < nVec; ++iv)
                  sLoc[ex.detK + iv * NDet] += sc * V[ab + iv * nCorrO2];
              }
            }
          }
        }
      }

      for (size_t tid = 0; tid < nThreads; ++tid)
        blas::axpy(nVec * NDet, MatsT(1.), sigmaSCR[tid].data(), 1, Sigma, 1);
      return;
    }

    // 1c spin-summed GASCI Sigma
    const auto &catsA = lay.mgrA->categories();
    const auto &catsB = lay.mgrB->categories();

    // 1a. Alpha 1e + Beta 1e
    for (const auto &blkL : lay.blocks) {
#pragma omp parallel default(shared)
      {
        size_t tid = GetThreadID();
        MatsT *sLoc = sigmaSCR[tid].data();
#pragma omp for schedule(dynamic, 1)
        for (size_t lA = 0; lA < blkL.nStrA; ++lA) {
          lay.mgrA->visitSingleExcitations(blkL.catA, lA, false,
            [&](size_t p, size_t q, size_t cKA, size_t kA, int sgn) {
              int kBlkIdx = lay.pairToBlock[cKA * lay.nCatB + blkL.catB];
              if (kBlkIdx < 0) return;
              const auto &blkK = lay.blocks[kBlkIdx];
              const MatsT hval = MatsT(sgn) * h1(p, q);
              for (size_t lB = 0; lB < blkL.nStrB; ++lB) {
                const size_t detL = blkL.offset + lA + blkL.nStrA * lB;
                const size_t detK = blkK.offset + kA + blkK.nStrA * lB;
                for (size_t iv = 0; iv < nVec; ++iv)
                  sLoc[detK + iv * NDet] += hval * C[detL + iv * NDet];
              }
            });
        }
#pragma omp for schedule(dynamic, 1)
        for (size_t lB = 0; lB < blkL.nStrB; ++lB) {
          lay.mgrB->visitSingleExcitations(blkL.catB, lB, false,
            [&](size_t p, size_t q, size_t cKB, size_t kB, int sgn) {
              int kBlkIdx = lay.pairToBlock[blkL.catA * lay.nCatB + cKB];
              if (kBlkIdx < 0) return;
              const auto &blkK = lay.blocks[kBlkIdx];
              const MatsT hval = MatsT(sgn) * h1(p, q);
              for (size_t lA = 0; lA < blkL.nStrA; ++lA) {
                const size_t detL = blkL.offset + lA + blkL.nStrA * lB;
                const size_t detK = blkK.offset + lA + blkK.nStrA * kB;
                for (size_t iv = 0; iv < nVec; ++iv)
                  sLoc[detK + iv * NDet] += hval * C[detL + iv * NDet];
              }
            });
        }
      }
    }

    if (ERI) {
      // 2aa: intermediate J_alpha + fixed L_beta
      for (size_t cJA = 0; cJA < catsA.size(); ++cJA) {
        const size_t nSJA = catsA[cJA].nStrings;
#pragma omp parallel default(shared)
        {
          size_t tid = GetThreadID();
          MatsT *sLoc = sigmaSCR[tid].data();
          std::vector<MatsT> D(nCorrO2 * nVec), V(nCorrO2 * nVec);
          struct Ex1 { size_t a, b, cCat, kLocal; int sgn; };
          std::vector<Ex1> exVec;
#pragma omp for schedule(dynamic, 1)
          for (size_t jA = 0; jA < nSJA; ++jA) {
            exVec.clear();
            lay.mgrA->visitSingleExcitations(cJA, jA, false,
              [&](size_t a, size_t b, size_t cKA, size_t kA, int sgn) {
                exVec.push_back({a, b, cKA, kA, sgn});
              });
            if (exVec.empty()) continue;

            for (size_t cB = 0; cB < lay.nCatB; ++cB) {
              bool anyValid = false;
              for (const auto &ex : exVec) {
                if (lay.pairToBlock[ex.cCat * lay.nCatB + cB] >= 0) { anyValid = true; break; }
              }
              if (!anyValid) continue;
              const size_t nSB = catsB[cB].nStrings;
              for (size_t lB = 0; lB < nSB; ++lB) {
                std::fill(D.begin(), D.end(), MatsT(0.));
                for (const auto &ex : exVec) {
                  int bIdx = lay.pairToBlock[ex.cCat * lay.nCatB + cB];
                  if (bIdx < 0) continue;
                  const auto &blk = lay.blocks[bIdx];
                  const size_t det = blk.offset + ex.kLocal + blk.nStrA * lB;
                  const size_t ba = ex.b + ex.a * nCorrO;
                  const MatsT sc(ex.sgn);
                  for (size_t iv = 0; iv < nVec; ++iv)
                    D[ba + iv * nCorrO2] += sc * C[det + iv * NDet];
                }
                std::fill(V.begin(), V.end(), MatsT(0.));
                for (size_t iv = 0; iv < nVec; ++iv) {
                  const MatsT *Di = D.data() + iv * nCorrO2;
                  MatsT *Vi = V.data() + iv * nCorrO2;
                  for (size_t s = 0; s < nCorrO; ++s) {
                    for (size_t r = 0; r < nCorrO; ++r) {
                      const MatsT d = Di[r + s * nCorrO];
                      if (d == MatsT(0.)) continue;
                      const MatsT hd = MatsT(0.5) * d;
                      for (size_t b = 0; b < nCorrO; ++b)
                        for (size_t a = 0; a < nCorrO; ++a)
                          Vi[a + b * nCorrO] += hd * (*ERI)(a, b, r, s);
                    }
                  }
                }
                for (const auto &ex : exVec) {
                  int bIdx = lay.pairToBlock[ex.cCat * lay.nCatB + cB];
                  if (bIdx < 0) continue;
                  const auto &blk = lay.blocks[bIdx];
                  const size_t det = blk.offset + ex.kLocal + blk.nStrA * lB;
                  const size_t ab = ex.a + ex.b * nCorrO;
                  const MatsT sc(ex.sgn);
                  for (size_t iv = 0; iv < nVec; ++iv)
                    sLoc[det + iv * NDet] += sc * V[ab + iv * nCorrO2];
                }
              }
            }
          }
        }
      }

      // 2bb: intermediate J_beta + fixed L_alpha
      for (size_t cJB = 0; cJB < catsB.size(); ++cJB) {
        const size_t nSJB = catsB[cJB].nStrings;
#pragma omp parallel default(shared)
        {
          size_t tid = GetThreadID();
          MatsT *sLoc = sigmaSCR[tid].data();
          std::vector<MatsT> D(nCorrO2 * nVec), V(nCorrO2 * nVec);
          struct Ex1 { size_t a, b, cCat, kLocal; int sgn; };
          std::vector<Ex1> exVec;
#pragma omp for schedule(dynamic, 1)
          for (size_t jB = 0; jB < nSJB; ++jB) {
            exVec.clear();
            lay.mgrB->visitSingleExcitations(cJB, jB, false,
              [&](size_t a, size_t b, size_t cKB, size_t kB, int sgn) {
                exVec.push_back({a, b, cKB, kB, sgn});
              });
            if (exVec.empty()) continue;

            for (size_t cA = 0; cA < lay.nCatA; ++cA) {
              bool anyValid = false;
              for (const auto &ex : exVec) {
                if (lay.pairToBlock[cA * lay.nCatB + ex.cCat] >= 0) { anyValid = true; break; }
              }
              if (!anyValid) continue;
              const size_t nSA = catsA[cA].nStrings;
              for (size_t lA = 0; lA < nSA; ++lA) {
                std::fill(D.begin(), D.end(), MatsT(0.));
                for (const auto &ex : exVec) {
                  int bIdx = lay.pairToBlock[cA * lay.nCatB + ex.cCat];
                  if (bIdx < 0) continue;
                  const auto &blk = lay.blocks[bIdx];
                  const size_t det = blk.offset + lA + blk.nStrA * ex.kLocal;
                  const size_t ba = ex.b + ex.a * nCorrO;
                  const MatsT sc(ex.sgn);
                  for (size_t iv = 0; iv < nVec; ++iv)
                    D[ba + iv * nCorrO2] += sc * C[det + iv * NDet];
                }
                std::fill(V.begin(), V.end(), MatsT(0.));
                for (size_t iv = 0; iv < nVec; ++iv) {
                  const MatsT *Di = D.data() + iv * nCorrO2;
                  MatsT *Vi = V.data() + iv * nCorrO2;
                  for (size_t s = 0; s < nCorrO; ++s) {
                    for (size_t r = 0; r < nCorrO; ++r) {
                      const MatsT d = Di[r + s * nCorrO];
                      if (d == MatsT(0.)) continue;
                      const MatsT hd = MatsT(0.5) * d;
                      for (size_t b = 0; b < nCorrO; ++b)
                        for (size_t a = 0; a < nCorrO; ++a)
                          Vi[a + b * nCorrO] += hd * (*ERI)(a, b, r, s);
                    }
                  }
                }
                for (const auto &ex : exVec) {
                  int bIdx = lay.pairToBlock[cA * lay.nCatB + ex.cCat];
                  if (bIdx < 0) continue;
                  const auto &blk = lay.blocks[bIdx];
                  const size_t det = blk.offset + lA + blk.nStrA * ex.kLocal;
                  const size_t ab = ex.a + ex.b * nCorrO;
                  const MatsT sc(ex.sgn);
                  for (size_t iv = 0; iv < nVec; ++iv)
                    sLoc[det + iv * NDet] += sc * V[ab + iv * nCorrO2];
                }
              }
            }
          }
        }
      }

      // 2ab+2ba: fixed (cKA, cLB) via <K_a|E^a_{pq}|L_a> (pq|rs) <K_b|E^b_{rs}|L_b>
      for (size_t cKA = 0; cKA < lay.nCatA; ++cKA) {
        for (size_t cLB = 0; cLB < lay.nCatB; ++cLB) {
          const size_t nSKA = catsA[cKA].nStrings;
          const size_t nSLB = catsB[cLB].nStrings;
#pragma omp parallel default(shared)
          {
            size_t tid = GetThreadID();
            MatsT *sLoc = sigmaSCR[tid].data();
            std::vector<MatsT> D(nCorrO2 * nVec), W(nCorrO2 * nVec);
            struct ExA { size_t p, q, cLA, lA; int sgn; };
            struct ExB { size_t r, s, kB, kBlk; int sgn; };
            std::vector<ExA> exAVec;
            std::vector<ExB> exBVec;
#pragma omp for schedule(dynamic, 1) collapse(2)
            for (size_t kA = 0; kA < nSKA; ++kA) {
              for (size_t lB = 0; lB < nSLB; ++lB) {
                exAVec.clear();
                lay.mgrA->visitSingleExcitations(cKA, kA, false,
                  [&](size_t qOrb, size_t pOrb, size_t cLA, size_t lA, int sgn) {
                    if (lay.pairToBlock[cLA * lay.nCatB + cLB] >= 0)
                      exAVec.push_back({pOrb, qOrb, cLA, lA, sgn});
                  });
                if (exAVec.empty()) continue;

                exBVec.clear();
                lay.mgrB->visitSingleExcitations(cLB, lB, false,
                  [&](size_t rOrb, size_t sOrb, size_t cKB, size_t kB, int sgn) {
                    int bIdx = lay.pairToBlock[cKA * lay.nCatB + cKB];
                    if (bIdx >= 0)
                      exBVec.push_back({rOrb, sOrb, kB, static_cast<size_t>(bIdx), sgn});
                  });
                if (exBVec.empty()) continue;

                std::fill(D.begin(), D.end(), MatsT(0.));
                for (const auto &exA : exAVec) {
                  const auto &blkL = lay.blocks[lay.pairToBlock[exA.cLA * lay.nCatB + cLB]];
                  const size_t detL = blkL.offset + exA.lA + blkL.nStrA * lB;
                  const size_t pq = exA.p + exA.q * nCorrO;
                  const MatsT sc(exA.sgn);
                  for (size_t iv = 0; iv < nVec; ++iv)
                    D[pq + iv * nCorrO2] += sc * C[detL + iv * NDet];
                }
                std::fill(W.begin(), W.end(), MatsT(0.));
                for (size_t iv = 0; iv < nVec; ++iv) {
                  const MatsT *Di = D.data() + iv * nCorrO2;
                  MatsT *Wi = W.data() + iv * nCorrO2;
                  for (size_t q = 0; q < nCorrO; ++q) {
                    for (size_t p = 0; p < nCorrO; ++p) {
                      const MatsT d = Di[p + q * nCorrO];
                      if (d == MatsT(0.)) continue;
                      for (size_t s = 0; s < nCorrO; ++s)
                        for (size_t r = 0; r < nCorrO; ++r)
                          Wi[r + s * nCorrO] += d * (*ERI)(p, q, r, s);
                    }
                  }
                }
                for (const auto &exB : exBVec) {
                  const auto &blkK = lay.blocks[exB.kBlk];
                  const size_t detK = blkK.offset + kA + blkK.nStrA * exB.kB;
                  const size_t rs = exB.r + exB.s * nCorrO;
                  const MatsT sc(exB.sgn);
                  for (size_t iv = 0; iv < nVec; ++iv)
                    sLoc[detK + iv * NDet] += sc * W[rs + iv * nCorrO2];
                }
              }
            }
          }
        }
      }
    }

    for (size_t tid = 0; tid < nThreads; ++tid)
      blas::axpy(nVec * NDet, MatsT(1.), sigmaSCR[tid].data(), 1, Sigma, 1);
  }

  template <typename MatsT, typename IntsT>
  void GASCI<MatsT, IntsT>::buildFullH(MCWaveFunction<MatsT, IntsT> &mcwfn, MatsT *fullH) {
    buildFullH(mcwfn, fullH, "hCore_Correlated_Space", "hCoreP_Correlated_Space", "ERI_Correlated_Space");
  }

  template <typename MatsT, typename IntsT>
  void GASCI<MatsT, IntsT>::buildFullH(
      MCWaveFunction<MatsT, IntsT> &mcwfn, MatsT *fullH,
      const std::string &, const std::string &hCorePKey, const std::string &eriKey) {
    const size_t NDet = mcwfn.NDet;
    std::vector<MatsT> eye(NDet * NDet, MatsT(0.));
    for (size_t i = 0; i < NDet; ++i) eye[i + i * NDet] = MatsT(1.);
    buildSigma(mcwfn, NDet, eye.data(), fullH, hCorePKey, eriKey);
  }

  template <typename MatsT, typename IntsT>
  void GASCI<MatsT, IntsT>::buildMu(
      MCWaveFunction<MatsT, IntsT> &mcwfn, size_t nVec, MatsT *C, MatsT *Mu, EMPerturbation &pert) {
    GASDetLayout lay = buildDetLayout(mcwfn);
    const size_t NDet   = mcwfn.NDet;
    const size_t nCorrO = mcwfn.MOPartition.nCorrO;
    std::fill_n(Mu, nVec * NDet, MatsT(0.));

    auto MOdipole = mcwfn.moints->template getIntegral<VectorInts, MatsT>("MOdipole");
    if (!MOdipole) {
      size_t nAO = mcwfn.reference().nAlphaOrbital() * mcwfn.reference().nC;
      size_t fourCompOffset = (mcwfn.reference().nC == 4) ? mcwfn.reference().nAlphaOrbital() * 2 : 0;
      size_t nI = mcwfn.MOPartition.nFCore + mcwfn.MOPartition.nInact;
      auto AOdipole = std::make_shared<VectorInts<IntsT>>(nAO, 1, true);
      auto MOdipole_scr = std::make_shared<VectorInts<MatsT>>(nCorrO, 1, true);
      std::vector<std::pair<size_t, size_t>> active(2, {fourCompOffset + nI, nCorrO});
      for (int iXYZ = 0; iXYZ < 3; ++iXYZ) {
        if (mcwfn.getnC() == 1)
          (*AOdipole)[iXYZ] = std::make_shared<OnePInts<IntsT>>(*((*mcwfn.reference().aoints_->lenElectric)[iXYZ]));
        else if (mcwfn.getnC() == 2)
          (*AOdipole)[iXYZ] = std::make_shared<OnePInts<IntsT>>((*mcwfn.reference().aoints_->lenElectric)[iXYZ]->template spatialToSpinBlock<IntsT>());
        else
          (*AOdipole)[iXYZ] = std::make_shared<OnePInts<IntsT>>(nAO);
        (*AOdipole)[iXYZ]->subsetTransform('N', mcwfn.reference().mo[0].pointer(),
                                           nAO, active, (*MOdipole_scr)[iXYZ]->pointer(), false);
      }
      mcwfn.moints->addIntegral("MOdipole", MOdipole_scr);
      MOdipole = mcwfn.moints->template getIntegral<VectorInts, MatsT>("MOdipole");
    }

    auto dipAmp = pert.getDipoleAmp(Electric);
    OnePInts<MatsT> muEff(nCorrO);
    muEff.clear();
    for (int iXYZ = 0; iXYZ < 3; ++iXYZ) {
      if (dipAmp[iXYZ] == 0.0) continue;
      for (size_t q = 0; q < nCorrO; ++q)
        for (size_t p = 0; p < nCorrO; ++p)
          muEff(p, q) += MatsT(-dipAmp[iXYZ]) * (*MOdipole)[iXYZ]->pointer()[p + q * nCorrO];
    }

    if (lay.singleSpinSpace) {
      const auto &cats = lay.mgrA->categories();
      for (size_t cL = 0; cL < lay.nCatA; ++cL) {
        for (size_t l = 0; l < cats[cL].nStrings; ++l) {
          const size_t detL = cats[cL].offset + l;
          lay.mgrA->visitSingleExcitations(cL, l, false,
            [&](size_t p, size_t q, size_t cK, size_t k, int sgn) {
              const size_t detK = cats[cK].offset + k;
              const MatsT val = MatsT(sgn) * muEff(p, q);
              for (size_t iv = 0; iv < nVec; ++iv)
                Mu[detK + iv * NDet] += val * C[detL + iv * NDet];
            });
        }
      }
      return;
    }

    for (const auto &blkL : lay.blocks) {
      for (size_t lA = 0; lA < blkL.nStrA; ++lA) {
        lay.mgrA->visitSingleExcitations(blkL.catA, lA, false,
          [&](size_t p, size_t q, size_t cKA, size_t kA, int sgn) {
            int kBlkIdx = lay.pairToBlock[cKA * lay.nCatB + blkL.catB];
            if (kBlkIdx < 0) return;
            const auto &blkK = lay.blocks[kBlkIdx];
            const MatsT val = MatsT(sgn) * muEff(p, q);
            for (size_t lB = 0; lB < blkL.nStrB; ++lB) {
              const size_t detL = blkL.offset + lA + blkL.nStrA * lB;
              const size_t detK = blkK.offset + kA + blkK.nStrA * lB;
              for (size_t iv = 0; iv < nVec; ++iv)
                Mu[detK + iv * NDet] += val * C[detL + iv * NDet];
            }
          });
      }
      for (size_t lB = 0; lB < blkL.nStrB; ++lB) {
        lay.mgrB->visitSingleExcitations(blkL.catB, lB, false,
          [&](size_t p, size_t q, size_t cKB, size_t kB, int sgn) {
            int kBlkIdx = lay.pairToBlock[blkL.catA * lay.nCatB + cKB];
            if (kBlkIdx < 0) return;
            const auto &blkK = lay.blocks[kBlkIdx];
            const MatsT val = MatsT(sgn) * muEff(p, q);
            for (size_t lA = 0; lA < blkL.nStrA; ++lA) {
              const size_t detL = blkL.offset + lA + blkL.nStrA * lB;
              const size_t detK = blkK.offset + lA + blkK.nStrA * kB;
              for (size_t iv = 0; iv < nVec; ++iv)
                Mu[detK + iv * NDet] += val * C[detL + iv * NDet];
            }
          });
      }
    }
  }

  template <typename MatsT, typename IntsT>
  void GASCI<MatsT, IntsT>::computeTDM(
      MCWaveFunction<MatsT, IntsT> &mcwfn, MatsT *Cm, MatsT *Cn, cqmatrix::Matrix<MatsT> &TDM) {
    GASDetLayout lay = buildDetLayout(mcwfn);
    TDM.clear();
    const size_t nThreads = GetNumThreads();
    std::vector<cqmatrix::Matrix<MatsT>> scr;
    for (size_t t = 0; t < nThreads; ++t) {
      scr.emplace_back(TDM.dimension());
      scr.back().clear();
    }

    if (lay.singleSpinSpace) {
      const auto &cats = lay.mgrA->categories();
      for (size_t cL = 0; cL < lay.nCatA; ++cL) {
        const size_t offL = cats[cL].offset;
        const size_t nSL  = cats[cL].nStrings;
#pragma omp parallel default(shared)
        {
          auto &tLoc = scr[GetThreadID()];
#pragma omp for schedule(dynamic, 1)
          for (size_t l = 0; l < nSL; ++l) {
            const size_t detL = offL + l;
            lay.mgrA->visitSingleExcitations(cL, l, false,
              [&](size_t p, size_t q, size_t cK, size_t k, int sgn) {
                const size_t detK = cats[cK].offset + k;
                tLoc(p, q) += MatsT(sgn) * SmartConj(Cm[detK]) * Cn[detL];
              });
          }
        }
      }
      for (const auto &m : scr) TDM += m;
      return;
    }

    for (const auto &blkL : lay.blocks) {
#pragma omp parallel default(shared)
      {
        auto &tLoc = scr[GetThreadID()];
#pragma omp for schedule(dynamic, 1)
        for (size_t lA = 0; lA < blkL.nStrA; ++lA) {
          lay.mgrA->visitSingleExcitations(blkL.catA, lA, false,
            [&](size_t p, size_t q, size_t cKA, size_t kA, int sgn) {
              int kBlkIdx = lay.pairToBlock[cKA * lay.nCatB + blkL.catB];
              if (kBlkIdx < 0) return;
              const auto &blkK = lay.blocks[kBlkIdx];
              MatsT sum(0.);
              for (size_t lB = 0; lB < blkL.nStrB; ++lB) {
                const size_t detL = blkL.offset + lA + blkL.nStrA * lB;
                const size_t detK = blkK.offset + kA + blkK.nStrA * lB;
                sum += SmartConj(Cm[detK]) * Cn[detL];
              }
              tLoc(p, q) += MatsT(sgn) * sum;
            });
        }
#pragma omp for schedule(dynamic, 1)
        for (size_t lB = 0; lB < blkL.nStrB; ++lB) {
          lay.mgrB->visitSingleExcitations(blkL.catB, lB, false,
            [&](size_t p, size_t q, size_t cKB, size_t kB, int sgn) {
              int kBlkIdx = lay.pairToBlock[blkL.catA * lay.nCatB + cKB];
              if (kBlkIdx < 0) return;
              const auto &blkK = lay.blocks[kBlkIdx];
              MatsT sum(0.);
              for (size_t lA = 0; lA < blkL.nStrA; ++lA) {
                const size_t detL = blkL.offset + lA + blkL.nStrA * lB;
                const size_t detK = blkK.offset + lA + blkK.nStrA * kB;
                sum += SmartConj(Cm[detK]) * Cn[detL];
              }
              tLoc(p, q) += MatsT(sgn) * sum;
            });
        }
      }
    }
    for (const auto &m : scr) TDM += m;
  }

  template <typename MatsT, typename IntsT>
  void GASCI<MatsT, IntsT>::computeOneRDM(
      MCWaveFunction<MatsT, IntsT> &mcwfn, MatsT *C, cqmatrix::Matrix<MatsT> &oneRDM) {
    computeTDM(mcwfn, C, C, oneRDM);
  }

  template <typename MatsT, typename IntsT>
  void GASCI<MatsT, IntsT>::computeTwoRDM(
      MCWaveFunction<MatsT, IntsT> &mcwfn, MatsT *C, InCore4indexTPI<MatsT> &twoRDM) {
    GASDetLayout lay = buildDetLayout(mcwfn);
    const size_t nCorrO  = mcwfn.MOPartition.nCorrO;
    const size_t nCorrO2 = nCorrO * nCorrO;
    const size_t nCorrO4 = nCorrO2 * nCorrO2;
    twoRDM.clear();

    const size_t nThreads = GetNumThreads();
    std::vector<InCore4indexTPI<MatsT>> scr;
    for (size_t t = 0; t < nThreads; ++t) {
      scr.emplace_back(nCorrO);
      scr.back().clear();
    }

    auto accumulatePair = [](InCore4indexTPI<MatsT> &out, size_t nO,
                             const std::vector<MatsT> &D) {
      std::vector<std::pair<size_t, MatsT>> nz;
      for (size_t s = 0; s < nO; ++s)
        for (size_t r = 0; r < nO; ++r) {
          MatsT val = D[r + s * nO];
          if (val != MatsT(0.)) nz.emplace_back(r + s * nO, val);
        }
      for (const auto &left : nz) {
        const size_t q = left.first % nO;
        const size_t p = left.first / nO;
        const MatsT bra = SmartConj(left.second);
        for (const auto &right : nz) {
          const size_t r = right.first % nO;
          const size_t s = right.first / nO;
          out(p, q, r, s) += bra * right.second;
        }
      }
    };

    if (lay.singleSpinSpace) {
      const auto &cats = lay.mgrA->categories();
      for (size_t cJ = 0; cJ < cats.size(); ++cJ) {
        const size_t nSJ = cats[cJ].nStrings;
#pragma omp parallel default(shared)
        {
          auto &r2Loc = scr[GetThreadID()];
          std::vector<MatsT> D(nCorrO2);
#pragma omp for schedule(dynamic, 1)
          for (size_t j = 0; j < nSJ; ++j) {
            std::fill(D.begin(), D.end(), MatsT(0.));
            lay.mgrA->visitSingleExcitations(cJ, j, false,
              [&](size_t sOrb, size_t rOrb, size_t cK, size_t k, int sgn) {
                const size_t detK = cats[cK].offset + k;
                D[rOrb + sOrb * nCorrO] += MatsT(sgn) * C[detK];
              });
            accumulatePair(r2Loc, nCorrO, D);
          }
        }
      }
      for (size_t t = 0; t < nThreads; ++t)
        blas::axpy(nCorrO4, MatsT(1.), scr[t].pointer(), 1, twoRDM.pointer(), 1);
      return;
    }

    const auto &catsA = lay.mgrA->categories();
    const auto &catsB = lay.mgrB->categories();

    // 1c aa part
    for (size_t cJA = 0; cJA < catsA.size(); ++cJA) {
      const size_t nSJA = catsA[cJA].nStrings;
#pragma omp parallel default(shared)
      {
        auto &r2Loc = scr[GetThreadID()];
        std::vector<MatsT> D(nCorrO2);
        struct Ex1 { size_t sOrb, rOrb, cCat, kLocal; int sgn; };
        std::vector<Ex1> exVec;
#pragma omp for schedule(dynamic, 1)
        for (size_t jA = 0; jA < nSJA; ++jA) {
          exVec.clear();
          lay.mgrA->visitSingleExcitations(cJA, jA, false,
            [&](size_t sOrb, size_t rOrb, size_t cKA, size_t kA, int sgn) {
              exVec.push_back({sOrb, rOrb, cKA, kA, sgn});
            });
          if (exVec.empty()) continue;
          for (size_t cB = 0; cB < lay.nCatB; ++cB) {
            bool anyValid = false;
            for (const auto &ex : exVec)
              if (lay.pairToBlock[ex.cCat * lay.nCatB + cB] >= 0) { anyValid = true; break; }
            if (!anyValid) continue;
            const size_t nSB = catsB[cB].nStrings;
            for (size_t lB = 0; lB < nSB; ++lB) {
              std::fill(D.begin(), D.end(), MatsT(0.));
              for (const auto &ex : exVec) {
                int bIdx = lay.pairToBlock[ex.cCat * lay.nCatB + cB];
                if (bIdx < 0) continue;
                const auto &blk = lay.blocks[bIdx];
                const size_t det = blk.offset + ex.kLocal + blk.nStrA * lB;
                D[ex.rOrb + ex.sOrb * nCorrO] += MatsT(ex.sgn) * C[det];
              }
              accumulatePair(r2Loc, nCorrO, D);
            }
          }
        }
      }
    }

    // 1c bb part
    for (size_t cJB = 0; cJB < catsB.size(); ++cJB) {
      const size_t nSJB = catsB[cJB].nStrings;
#pragma omp parallel default(shared)
      {
        auto &r2Loc = scr[GetThreadID()];
        std::vector<MatsT> D(nCorrO2);
        struct Ex1 { size_t sOrb, rOrb, cCat, kLocal; int sgn; };
        std::vector<Ex1> exVec;
#pragma omp for schedule(dynamic, 1)
        for (size_t jB = 0; jB < nSJB; ++jB) {
          exVec.clear();
          lay.mgrB->visitSingleExcitations(cJB, jB, false,
            [&](size_t sOrb, size_t rOrb, size_t cKB, size_t kB, int sgn) {
              exVec.push_back({sOrb, rOrb, cKB, kB, sgn});
            });
          if (exVec.empty()) continue;
          for (size_t cA = 0; cA < lay.nCatA; ++cA) {
            bool anyValid = false;
            for (const auto &ex : exVec)
              if (lay.pairToBlock[cA * lay.nCatB + ex.cCat] >= 0) { anyValid = true; break; }
            if (!anyValid) continue;
            const size_t nSA = catsA[cA].nStrings;
            for (size_t lA = 0; lA < nSA; ++lA) {
              std::fill(D.begin(), D.end(), MatsT(0.));
              for (const auto &ex : exVec) {
                int bIdx = lay.pairToBlock[cA * lay.nCatB + ex.cCat];
                if (bIdx < 0) continue;
                const auto &blk = lay.blocks[bIdx];
                const size_t det = blk.offset + lA + blk.nStrA * ex.kLocal;
                D[ex.rOrb + ex.sOrb * nCorrO] += MatsT(ex.sgn) * C[det];
              }
              accumulatePair(r2Loc, nCorrO, D);
            }
          }
        }
      }
    }

    // 1c ab + ba part (symmetric in (p,q) <-> (r,s))
    for (size_t cKA = 0; cKA < lay.nCatA; ++cKA) {
      for (size_t cLB = 0; cLB < lay.nCatB; ++cLB) {
        const size_t nSKA = catsA[cKA].nStrings;
        const size_t nSLB = catsB[cLB].nStrings;
#pragma omp parallel default(shared)
        {
          auto &r2Loc = scr[GetThreadID()];
          std::vector<MatsT> Da(nCorrO2), Db(nCorrO2);
          struct ExA { size_t p, q, detL; int sgn; };
          struct ExB { size_t r, s, detK; int sgn; };
          std::vector<ExA> exAVec;
          std::vector<ExB> exBVec;
#pragma omp for schedule(dynamic, 1) collapse(2)
          for (size_t kA = 0; kA < nSKA; ++kA) {
            for (size_t lB = 0; lB < nSLB; ++lB) {
              exAVec.clear();
              lay.mgrA->visitSingleExcitations(cKA, kA, false,
                [&](size_t qOrb, size_t pOrb, size_t cLA, size_t lA, int sgn) {
                  int bIdx = lay.pairToBlock[cLA * lay.nCatB + cLB];
                  if (bIdx < 0) return;
                  const auto &blkL = lay.blocks[bIdx];
                  exAVec.push_back({pOrb, qOrb, blkL.offset + lA + blkL.nStrA * lB, sgn});
                });
              if (exAVec.empty()) continue;

              exBVec.clear();
              lay.mgrB->visitSingleExcitations(cLB, lB, false,
                [&](size_t rOrb, size_t sOrb, size_t cKB, size_t kB, int sgn) {
                  int bIdx = lay.pairToBlock[cKA * lay.nCatB + cKB];
                  if (bIdx < 0) return;
                  const auto &blkK = lay.blocks[bIdx];
                  exBVec.push_back({rOrb, sOrb, blkK.offset + kA + blkK.nStrA * kB, sgn});
                });
              if (exBVec.empty()) continue;

              std::fill(Da.begin(), Da.end(), MatsT(0.));
              for (const auto &exA : exAVec)
                Da[exA.p + exA.q * nCorrO] += MatsT(exA.sgn) * C[exA.detL];

              std::fill(Db.begin(), Db.end(), MatsT(0.));
              for (const auto &exB : exBVec)
                Db[exB.r + exB.s * nCorrO] += MatsT(exB.sgn) * SmartConj(C[exB.detK]);

              for (size_t q = 0; q < nCorrO; ++q) {
                for (size_t p = 0; p < nCorrO; ++p) {
                  const MatsT va = Da[p + q * nCorrO];
                  if (va == MatsT(0.)) continue;
                  for (size_t s = 0; s < nCorrO; ++s) {
                    for (size_t r = 0; r < nCorrO; ++r) {
                      const MatsT vb = Db[r + s * nCorrO];
                      if (vb == MatsT(0.)) continue;
                      const MatsT val = vb * va;
                      r2Loc(p, q, r, s) += val;
                      r2Loc(r, s, p, q) += val;
                    }
                  }
                }
              }
            }
          }
        }
      }
    }

    for (size_t t = 0; t < nThreads; ++t)
      blas::axpy(nCorrO4, MatsT(1.), scr[t].pointer(), 1, twoRDM.pointer(), 1);
  }

} // namespace ChronusQ
