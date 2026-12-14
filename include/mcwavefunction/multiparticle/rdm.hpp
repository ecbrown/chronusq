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

#include <mcscf.hpp>
#include <mcwavefunction.hpp>

namespace ChronusQ {

  template <typename MatsT, typename IntsT>
  void MultiParticleMCWaveFunction<MatsT,IntsT>::computeOneRDM(size_t i)
  {
    // Build the vector of reference wrappers for the RDMs
    std::vector<std::reference_wrapper<cqmatrix::Matrix<MatsT>>> rdmRefs;
    ApplyToEach([&rdmRefs,i](SubMCWfnPtr & mcwfn){rdmRefs.emplace_back(mcwfn->oneRDM[i]);});

    multiparticleciBuilder->computeOneRDM(*this,this->CIVecs[i],rdmRefs);
  }

  template <typename MatsT, typename IntsT>
  void MultiParticleMCWaveFunction<MatsT,IntsT>::computeOneRDM()
  {
    for(size_t i = 0; i < this->NStates; i++)
    {
        computeOneRDM(i);
    }
    if (this->StateAverage && this->SAWeight.size() == this->NStates) {
      for (const auto &label : order_) {
        auto sub = subsystems.at(label);
        const size_t nCorrO = sub->MOPartition.nCorrO;
        if (nCorrO == 0) continue;
        if (!sub->oneRDMSOI) sub->oneRDMSOI = std::make_shared<cqmatrix::Matrix<MatsT>>(nCorrO);
        sub->oneRDMSOI->clear();
        for (size_t i = 0; i < this->NStates; i++)
          *sub->oneRDMSOI += this->SAWeight[i] * sub->oneRDM[i];
      }
    } else if (this->NStates > 0) {
      const size_t st = this->NStates - 1;
      for (const auto &label : order_) {
        auto sub = subsystems.at(label);
        const size_t nCorrO = sub->MOPartition.nCorrO;
        if (nCorrO == 0) continue;
        if (!sub->oneRDMSOI) sub->oneRDMSOI = std::make_shared<cqmatrix::Matrix<MatsT>>(nCorrO);
        *sub->oneRDMSOI = sub->oneRDM[st];
      }
    }
  }

  template <typename MatsT, typename IntsT>
  void MultiParticleMCWaveFunction<MatsT,IntsT>::computeCrossTwoRDM(size_t i)
  {
    if (crossTwoRDMs.size() != this->NStates) crossTwoRDMs.resize(this->NStates);
    std::vector<std::shared_ptr<InCore4indexTPI<MatsT>>> intraRefs;
    for (const auto &label : order_) {
      auto sub = subsystems.at(label);
      if (sub->twoRDMs.size() != this->NStates) sub->twoRDMs.resize(this->NStates, nullptr);
      const size_t nCorrO = sub->MOPartition.nCorrO;
      if (!sub->twoRDMs[i] && nCorrO > 0)
        sub->twoRDMs[i] = std::make_shared<InCore4indexTPI<MatsT>>(nCorrO);
      intraRefs.push_back(sub->twoRDMs[i]);
    }
    multiparticleciBuilder->computeTwoRDM(*this, this->CIVecs[i], intraRefs, crossTwoRDMs[i]);
  }

  template <typename MatsT, typename IntsT>
  void MultiParticleMCWaveFunction<MatsT,IntsT>::computeTwoRDM(
      size_t i, InCore4indexTPI<MatsT> &)
  {
    computeCrossTwoRDM(i);
  }

  template <typename MatsT, typename IntsT>
  void MultiParticleMCWaveFunction<MatsT,IntsT>::computeTwoRDM()
  {
    for (size_t i = 0; i < this->NStates; i++)
      computeCrossTwoRDM(i);

    const bool useSA = (this->StateAverage && this->SAWeight.size() == this->NStates);
    for (const auto &label : order_) {
      auto sub = subsystems.at(label);
      const size_t nCorrO = sub->MOPartition.nCorrO;
      if (nCorrO == 0) continue;
      if (!sub->twoRDMSOI) sub->twoRDMSOI = std::make_shared<InCore4indexTPI<MatsT>>(nCorrO);
      sub->twoRDMSOI->clear();
      const size_t nCorrO2 = nCorrO * nCorrO;
      if (useSA) {
        for (size_t i = 0; i < this->NStates; i++) {
          if (i < sub->twoRDMs.size() && sub->twoRDMs[i]) {
            MatAdd('N', 'N', nCorrO2, nCorrO2,
                   MatsT(this->SAWeight[i]), sub->twoRDMs[i]->pointer(), nCorrO2,
                   MatsT(1.), sub->twoRDMSOI->pointer(), nCorrO2,
                   sub->twoRDMSOI->pointer(), nCorrO2);
          }
        }
      } else if (this->NStates > 0) {
        size_t st = this->NStates - 1;
        if (st < sub->twoRDMs.size() && sub->twoRDMs[st])
          *sub->twoRDMSOI = *sub->twoRDMs[st];
      }
    }

    crossTwoRDMSOI.clear();
    for (size_t a = 0; a < order_.size(); ++a) {
      for (size_t b = a + 1; b < order_.size(); ++b) {
        const auto &l1 = order_[a];
        const auto &l2 = order_[b];
        const size_t n1 = subsystems.at(l1)->MOPartition.nCorrO;
        const size_t n2 = subsystems.at(l2)->MOPartition.nCorrO;
        if (n1 == 0 || n2 == 0) continue;
        auto avg = std::make_shared<InCore4indexTPI<MatsT>>(n1, n2);
        avg->clear();
        const size_t len = n1 * n1 * n2 * n2;
        if (useSA) {
          for (size_t i = 0; i < this->NStates; i++) {
            auto cr = getCrossTwoRDM(i, l1, l2);
            if (cr) blas::axpy(len, MatsT(this->SAWeight[i]), cr->pointer(), 1, avg->pointer(), 1);
          }
        } else if (this->NStates > 0) {
          auto cr = getCrossTwoRDM(this->NStates - 1, l1, l2);
          if (cr) *avg = *cr;
        }
        crossTwoRDMSOI[l1][l2] = avg;
      }
    }
  }

  template <typename MatsT, typename IntsT>
  void MultiParticleMCWaveFunction<MatsT,IntsT>::computeTDMs()
  {
    CErr("TDMs for MultiParticleMCWaveFunction NYI!");    
  }

}; // namespace ChronusQ
