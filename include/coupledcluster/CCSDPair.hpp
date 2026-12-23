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
#include <chronusq_sys.hpp>
#ifdef CQ_HAS_TA

#include <aim/aim_cc_pair.hpp>
#include <tiledarray.h>

namespace ChronusQ {

  /**
   *  \brief Unrelaxed two-particle density of a coupled-cluster state (CCSD ground state with Lambda, EOM-CCSD root).
   *
   *  The density is the expectation value of the Lagrangian of the state,
   *
   *      Gamma^{pq}_{rs} = < 0 | (l0 + L1 + L2) exp(-T) a_p^+ a_q^+ a_s a_r exp(T) (r0 + R1 + R2) | 0 >
   *
   *  with T = T1 + T2 and the spin-orbital amplitudes of ChronusQ (t1("a,i"), t2("a,b,i,j"): virtual first), L1 and
   *  L2 stored like T1 and T2, and the right vector (r0, R1, R2) = (1, 0, 0) for the ground state, whose left vector is
   *  (1, Lambda1, Lambda2). The gamma of the same construction is < a_p^+ a_q >.
   *
   *  Construction (checked against exact Fock-space matrices for arbitrary complex amplitudes, and for converged
   *  amplitudes against PySCF gccsd_rdm, whose Hermitian parts it reproduces):
   *
   *   1. T1 enters only through the similarity transformation of the operator string, an exact orbital
   *      transformation:  exp(-T1) a_p^+ exp(T1) = sum_P X_pP a_P^+ and exp(-T1) a_r exp(T1) = sum_R Y_rR a_R, with
   *      X = 1 - t1^T (occupied row, virtual column) and Y = 1 + t1 (virtual row, occupied column), so that
   *      Gamma = (X x X x Y x Y) G and gamma = X g Y^T, where G and g are the densities of the T2-only operator.
   *   2. G is bilinear in the bra (l0 - 1/4 L2.T2, L1, L2) and the ket (1, T2, 1/2 T2^2) of the T2-only wave function. Its
   *      nine independent blocks (the others follow from the antisymmetry of the creators and of the annihilators)
   *      are single contractions of L1 or L2 with T2 through a handful of intermediates; vvov vanishes, vvoo is L2
   *      itself, and vvvv is 1/2 L2.T2.
   *   3. An EOM root is the same expression with a right vector (r0 + R1 + R2): since T and R commute, the
   *      polynomial of degree four in the amplitudes that the Lagrangian density is gives the R-linear part as its
   *      exact directional derivative, which the four-point stencil returns without error:
   *        Gamma_EOM = r0 F(0) + dF/de + <L|R'> Gamma_1 + Gamma_S[L2.R1],    F(e) = Gamma(T + e R'; l0, L1, L2).
   *
   *  Every tensor is dense over the active orbitals (n = nO + nV spin orbitals): the vvvv block alone takes nV^4
   *  elements, 16 bytes each for complex amplitudes, and the whole density n^4. The functions estimate that
   *  memory before they allocate and refuse (unavailableReason "cc_pair_density_too_large: ...") when it exceeds the
   *  budget given. All MPI ranks take part and every rank returns the dense tensors.
   *
   *  Cost: the vvvv block is one contraction of cost nV^4 nO^2, the T1 dressing four mode products of cost 4 n^5, and the
   *  gather, the frozen-orbital embedding and the checks O(n^4). Measured on four cores (CHRONUSQ_AIM_CC_PAIR_TIMING=1
   *  prints these per stage): water cc-pVDZ with a generalized reference, n = 48, nO = 10, nV = 38, complex: the vvvv block
   *  holds 0.03 GiB and takes 0.12 s, the dressing 0.40 s, the whole construction under one second and 0.25 GiB of peak
   *  resident memory beyond the job's own; the export of the 5.3e6 complex elements as text (0.8 GB of WFX) is what takes
   *  the time of such a job. The estimate that decides the refusal is 4 (6 for a root) n^4 sizeof(element) for the blocks,
   *  the dressing and the accumulators, plus 16 n_total^4 bytes for the dense gather (and 16 (n_total/2)^4 more for a
   *  closed-shell reference, whose spin-orbital expansion is the documented choice); CHRONUSQ_AIM_CC_PAIR_MEMORY_GB
   *  (default 4) is the budget per rank and CHRONUSQ_AIM_CC_PAIR=0 turns the construction off.
   *
   *  `...ClosedShell` takes the spin-adapted amplitudes of a closed-shell RHF reference (the alpha-beta amplitude
   *  t2("a,b,i,j") of one spin case, as ChronusQ stores them), expands them to spin orbitals, forms the density and
   *  returns the spin sum over spatial orbitals (the spin-orbital expansion costs 16 times the memory of a
   *  spin-adapted pair density and is the documented choice for the closed-shell reference).
   *
   *  The frozen core orbitals hold one electron each (two per spatial orbital in the closed-shell case) and take
   *  no part in the correlation: every element with a frozen-core index is the product of the one-particle densities
   *  (an uncorrelated determinant factor), every element with a frozen-virtual index vanishes.
   */
  namespace ccpair {

    /** Dense bytes the construction holds per rank at its peak, for `nActive` active and `nTotal` all orbitals. */
    size_t denseBytesEstimate(size_t nActive, size_t nTotal, size_t elementBytes, bool eom, bool closedShell);

    template <typename MatsT>
    aim::CoupledClusterPairExport lambdaGroundState(
        const TA::TArray<MatsT> &t1, const TA::TArray<MatsT> &t2,
        const TA::TArray<MatsT> &l1, const TA::TArray<MatsT> &l2,
        size_t nFrozenCore, size_t nFrozenVirtual, size_t budgetBytes);

    template <typename MatsT>
    aim::CoupledClusterPairExport lambdaGroundStateClosedShell(
        const TA::TArray<MatsT> &t1, const TA::TArray<MatsT> &t2,
        const TA::TArray<MatsT> &l1, const TA::TArray<MatsT> &l2,
        size_t nFrozenCore, size_t nFrozenVirtual, size_t budgetBytes);

    template <typename MatsT>
    aim::CoupledClusterPairExport eomState(
        const TA::TArray<MatsT> &t1, const TA::TArray<MatsT> &t2,
        MatsT r0, const TA::TArray<MatsT> &r1, const TA::TArray<MatsT> &r2,
        MatsT l0, const TA::TArray<MatsT> &l1, const TA::TArray<MatsT> &l2,
        size_t nFrozenCore, size_t nFrozenVirtual, size_t budgetBytes);

    template <typename MatsT>
    aim::CoupledClusterPairExport eomStateClosedShell(
        const TA::TArray<MatsT> &t1, const TA::TArray<MatsT> &t2,
        MatsT r0, const TA::TArray<MatsT> &r1, const TA::TArray<MatsT> &r2,
        MatsT l0, const TA::TArray<MatsT> &l1, const TA::TArray<MatsT> &l2,
        size_t nFrozenCore, size_t nFrozenVirtual, size_t budgetBytes);

    /**
     *  The calls of the coupled-cluster code that forms the one-particle density of a state: they build the pair density
     *  of the same state when the AIM export asks for it (aim::coupledClusterPairRequested), check its one-particle
     *  density against `gamma1` (the dense matrix the one-particle code formed, same orbital order), and store the
     *  result, or the reason for its absence, for the exporter (aim::storeCoupledClusterPair). `closedShell` selects the
     *  spin-adapted amplitudes of a closed-shell RHF reference.
     */
    template <typename MatsT>
    void storeGroundStatePair(const TA::TArray<MatsT> &t1, const TA::TArray<MatsT> &t2,
                              const TA::TArray<MatsT> &l1, const TA::TArray<MatsT> &l2,
                              size_t nFrozenCore, size_t nFrozenVirtual, bool closedShell,
                              const std::vector<dcomplex> &gamma1);

    template <typename MatsT>
    void storeEomStatePair(int64_t root, const TA::TArray<MatsT> &t1, const TA::TArray<MatsT> &t2,
                           MatsT r0, const TA::TArray<MatsT> &r1, const TA::TArray<MatsT> &r2,
                           MatsT l0, const TA::TArray<MatsT> &l1, const TA::TArray<MatsT> &l2,
                           size_t nFrozenCore, size_t nFrozenVirtual, bool closedShell,
                           const std::vector<dcomplex> &gamma1);

    /** The pair density of a state is not formed: the reason, which starts with a stable code. */
    void storePairUnavailable(int64_t root, const std::string &reason);

  } // namespace ccpair
} // namespace ChronusQ

#endif // CQ_HAS_TA
