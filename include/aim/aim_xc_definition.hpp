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

/*
 * The exchange-correlation functional definition of a Kohn-Sham state in the vocabulary of the
 * AIM-WFX-3.0 record <AIM Exchange-Correlation Functional Definition> and the AIM-H5 group
 * /system/xc_definition: the leaf functionals (libxc numbers) with their coefficients, the
 * exact-exchange operator [alpha + beta erfc(omega r12)] / r12 and the way the energy terms are
 * split. The record is derived from the objects that evaluated the energy and is checked against
 * them before it is written.
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ChronusQ {

  class DFTFunctional;
  class GauXCUtils;

  namespace aim {

    /* At most this many COMPONENT lines are written (the reader refuses more). */
    inline constexpr std::size_t kXCDefinitionMaxComponents = 16;
    /* Longest component name; the AIM-H5 string array has this width, terminator included. */
    inline constexpr std::size_t kXCDefinitionNameWidth = 48;

    struct XCDefinitionComponent {
      int32_t libxcNumber = 0;  // libxc functional number; 0: a host kernel without a verified libxc number
      double coefficient = 0.0; // multiplies the energy per particle of the component
      std::string name;         // XC_<LIBXC NAME> or the host kernel name; no blanks
    };

    struct XCFunctionalDefinition {
      bool present = false;
      std::string withheldReason; // why no record is exported (reported, not written)
      int32_t version = 1;
      std::string name;           // the host's keyword for the functional, informational
      std::string evaluator;      // what evaluated the energy density
      std::string spinForm = "collinear"; // "collinear" or "noncollinear"
      std::array<double, 3> exactExchange{0.0, 0.0, 0.0}; // alpha, beta, omega (libxc convention)
      int32_t exchangeInTwoElectron = 1; // the host's two_electron term holds the exact exchange
      std::string quadrature;     // the host's grid, in words; optional
      std::vector<XCDefinitionComponent> components;
    };

    /* What the builder reads from a Kohn-Sham object. The in-house engine supplies its list of libxc
     * functionals, the GauXC engine its stored description (GauXCUtils). */
    struct XCDefinitionSource {
      bool useGauXC = false;
      bool collinear = true;         // false: generalized, two- or four-component Kohn-Sham
      std::string shortName;         // the SCF reference name, e.g. RB3LYP
      const std::vector<std::shared_ptr<DFTFunctional>> *functionals = nullptr; // in-house engine
      const GauXCUtils *gauxc = nullptr;                                         // GauXC engine
      std::size_t nRad = 0, nAng = 0; // in-house grid
      double epsilon = 0.0;           // in-house screening
    };

    /* The definition of the functional that produced the energy. present is false, with the reason,
     * when it cannot be described or when the description does not reproduce the host's evaluator at
     * the probe points (relative difference above kXCDefinitionProbeTolerance). Never throws. */
    XCFunctionalDefinition buildXCFunctionalDefinition(const XCDefinitionSource &source);

    /* Why a state gets no record because of its one-electron operator, empty when it gets one.
     * nonStandardOperator names an operator that is not T + V_ne (X2C, perturbative corrections), empty for the
     * standard one. The file declares such an operator only for a noncollinear state, through
     * <Relativistic Hamiltonian>; a collinear state declares it nowhere, so a reader would take its orbitals and
     * its functional for a nonrelativistic calculation, and the record is withheld. */
    inline std::string xcDefinitionOperatorWithholdReason(bool collinear, const std::string &nonStandardOperator) {
      if (!collinear || nonStandardOperator.empty()) return {};
      return "non-standard one-electron operator not declared in the file";
    }

    inline constexpr double kXCDefinitionProbeTolerance = 1.0e-10;

  } // namespace aim
} // namespace ChronusQ
