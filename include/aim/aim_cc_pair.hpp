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

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ChronusQ {
namespace aim {

  /**
   *  \brief The two-particle density of one coupled-cluster state, as the coupled-cluster code forms it.
   *
   *  The unrelaxed density of the state (no orbital response) over all its orbitals, frozen ones included, in the
   *  order frozen core, active occupied, active virtual, frozen virtual:
   *
   *    gamma[p*n + q]                  = < a_p^+ a_q >
   *    pair[((p*n + q)*n + r)*n + s]   = < a_p^+ a_r^+ a_s a_q >                  (chemist order, n^4 values)
   *
   *  with < . > = <L| exp(-T) . exp(T) |R> (the Lambda amplitudes and the T amplitudes of the ground state, the
   *  left and right vectors of an EOM root). Neither is Hermitian: the left and the right amplitudes differ, so that
   *  pair[p,q,r,s] and conj(pair[q,p,s,r]) are not equal. Both arrays are the raw density; the Hermitian part is
   *  formed by the exporter, which also states how large the part it drops is.
   *
   *  A closed-shell reference (restricted) gives spatial orbitals and the spin sum
   *    gamma = sum_sigma < a_p,sigma^+ a_q,sigma >,  pair = sum_{sigma,tau} < a_p,sigma^+ a_r,tau^+ a_s,tau a_q,sigma >.
   *  Any other reference gives spin orbitals (the spinors of a two-component reference).
   *
   *  The coupled-cluster code of ChronusQ writes the dense tensors on every MPI rank. When it cannot form the density
   *  of a state, `pair` is empty and `unavailableReason` holds a stable code followed by the explanation
   *  ("cc_pair_density_too_large: ..."), which the exporter writes into the coverage of the rank-two density.
   */
  struct CoupledClusterPairExport {
    int64_t nativeRoot = -1;               // -1: the ground state, else the 0-based EOM root
    bool restricted = false;               // spin-summed spatial orbitals (closed-shell RHF reference)
    size_t n = 0;                          // orbitals of gamma and pair
    size_t nFrozenCore = 0;                // orbitals (of this index space) that are frozen occupied
    size_t nFrozenVirtual = 0;             // orbitals (of this index space) that are frozen virtual
    std::vector<dcomplex> gamma;           // [n*n]
    std::vector<dcomplex> pair;            // [n^4]
    std::string unavailableReason;         // empty when the pair was formed
    /* Facts of the construction, for the record of the export. */
    double selfCheckPartialTrace = 0.0;    // max |sum_q pair[p,q,r,q] ... - (N-1) gamma| of the raw density
    double selfCheckGammaDifference = 0.0; // max |gamma - the density the one-particle code formed|
    size_t denseBytes = 0;                 // the bytes of the dense tensors the construction held at its peak, per rank
  };

  /**
   *  The pair densities formed during a coupled-cluster job, in the order the states were formed. The coupled-cluster
   *  code stores them as it forms the one-particle densities of its states; the exporter that follows the job takes
   *  them (one per state, found by nativeRoot) and empties the store. The AIM exporter is the only reader.
   */
  void storeCoupledClusterPair(CoupledClusterPairExport &&pair);
  const CoupledClusterPairExport *findCoupledClusterPair(int64_t nativeRoot);
  void clearCoupledClusterPairs();

  /** Whether the job is to form the pair densities (CHRONUSQ_AIM_CC_PAIR is not "0"; on by default with the export). */
  bool coupledClusterPairRequested();

  /** The byte budget of the dense tensors of one pair density per rank (CHRONUSQ_AIM_CC_PAIR_MEMORY_GB, default 4). */
  size_t coupledClusterPairBudgetBytes();

} // namespace aim
} // namespace ChronusQ
