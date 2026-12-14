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
#include <cibuilder.hpp>

namespace ChronusQ {

  struct GASDetBlock {
    size_t catA = 0;
    size_t catB = 0;
    size_t offset = 0;
    size_t nStrA = 0;
    size_t nStrB = 0;
  };

  struct GASDetLayout {
    size_t nC = 1;
    bool singleSpinSpace = false;
    size_t nDet = 0;
    size_t nCatA = 0;
    size_t nCatB = 0;
    std::shared_ptr<const GASStringManager> mgrA;
    std::shared_ptr<const GASStringManager> mgrB;
    std::vector<GASDetBlock> blocks;
    std::vector<int> pairToBlock; // [catA * nCatB + catB] -> block index or -1
  };

  /**
   *  \brief General Active Space CI Builder for 1c, 2c, and 4c (N_GAS = 1..8).
   */
  template <typename MatsT, typename IntsT>
  class GASCI : public CIBuilder<MatsT, IntsT> {
  public:
    GASCI() = default;

    template <typename MatsU>
    GASCI(const GASCI<MatsU, IntsT> &other) : CIBuilder<MatsT, IntsT>(other) {}

    template <typename MatsU>
    GASCI(GASCI<MatsU, IntsT> &&other) : CIBuilder<MatsT, IntsT>(other) {}

    ~GASCI() = default;

    static GASDetLayout buildDetLayout(const MCWaveFunction<MatsT, IntsT> &mcwfn);

    void buildFullH(MCWaveFunction<MatsT, IntsT> &, MatsT *) override;
    void buildDiagH(MCWaveFunction<MatsT, IntsT> &, MatsT *) override;
    void buildSigma(MCWaveFunction<MatsT, IntsT> &, size_t, MatsT *, MatsT *) override;
    void buildMu(MCWaveFunction<MatsT, IntsT> &, size_t, MatsT *, MatsT *, EMPerturbation &) override;

    void buildFullH(MCWaveFunction<MatsT, IntsT> &, MatsT *,
                    const std::string &hCoreKey, const std::string &hCorePKey,
                    const std::string &eriKey);
    void buildDiagH(MCWaveFunction<MatsT, IntsT> &, MatsT *,
                    const std::string &hCoreKey, const std::string &eriKey);
    void buildSigma(MCWaveFunction<MatsT, IntsT> &, size_t, MatsT *, MatsT *,
                    const std::string &hCorePKey, const std::string &eriKey);

    void computeOneRDM(MCWaveFunction<MatsT, IntsT> &, MatsT *, cqmatrix::Matrix<MatsT> &) override;
    void computeTwoRDM(MCWaveFunction<MatsT, IntsT> &, MatsT *, InCore4indexTPI<MatsT> &) override;
    void computeTDM(MCWaveFunction<MatsT, IntsT> &, MatsT *, MatsT *, cqmatrix::Matrix<MatsT> &) override;
  };

} // namespace ChronusQ
