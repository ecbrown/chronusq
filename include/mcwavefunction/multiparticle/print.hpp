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
#include <util/matout.hpp>
#include <util/print.hpp>
#include <cxxapi/output.hpp>
#include <mointstransformer/moranges.hpp>
#include <mcwavefunction.hpp>

namespace ChronusQ {

    template <typename MatsT, typename IntsT>
    void MultiParticleMCWaveFunction<MatsT,IntsT>::printMOSpacePartition(std::string)
    {
        ApplyToEachLabeled([&](SubMCWfnPtr & mcwfn, std::string label){mcwfn->printMOSpacePartition(label);});
    }

    template <typename MatsT, typename IntsT>
    void MultiParticleMCWaveFunction<MatsT,IntsT>::print1RDMs()
    {
        ApplyToEachLabeled([](SubMCWfnPtr & mcwfn, std::string label){
            std::cout << "\n--- Quantum Subsystem " << label << " ---" << std::endl;
            mcwfn->print1RDMs();
        });
    }

    template <typename MatsT, typename IntsT>
    void MultiParticleMCWaveFunction<MatsT,IntsT>::printMOInfo(std::ostream &out, size_t printMOLevel)
    {
        ApplyToEachLabeled([&](SubMCWfnPtr & mcwfn, std::string label){
            out << "\n--- Quantum Subsystem " << label << " MOs ---" << std::endl;
            mcwfn->printMOInfo(out, printMOLevel);
        });
    }

}; // namespace ChronusQ