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
#include <aim/aim_h5_writer.h>

#include <filesystem>
#include <vector>

namespace ChronusQ {
namespace aim {

bool writeH5File(const std::string &path, const WavefunctionSnapshot &snap) {
  std::error_code ec;
  auto parent = std::filesystem::path(path).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent, ec);

  cq_aimh5_data d{};
  d.title = snap.title.c_str();
  d.source_format = snap.sourceFormat.c_str();
  d.keywords = snap.keywords.c_str();
  d.model = snap.methodName.c_str();
  d.rel_hamiltonian = snap.relHamiltonian.c_str();
  d.c_au = snap.speedOfLightAU;
  d.is_spinor = snap.isSpinor ? 1 : 0;
  d.is_four_component = snap.isFourComp ? 1 : 0;
  d.is_spin_free = (snap.relHamiltonian == "SF-DYALL") ? 1 : 0;
  d.pair_density_unavailable = snap.pairUnavailable ? 1 : 0;

  d.n_atoms = snap.nAtoms;
  d.net_charge = static_cast<double>(snap.netCharge);
  d.n_electrons = static_cast<double>(snap.nElectrons);
  d.n_alpha = snap.nAlpha;
  d.n_beta = snap.nBeta;
  d.multiplicity = snap.multiplicity;

  std::vector<double> atNumsD(snap.atomicNumbers.size());
  for (size_t i = 0; i < snap.atomicNumbers.size(); ++i)
    atNumsD[i] = static_cast<double>(snap.atomicNumbers[i]);

  d.atomic_numbers = atNumsD.empty() ? nullptr : atNumsD.data();
  d.nuclear_charges = snap.nuclearCharges.empty() ? nullptr : snap.nuclearCharges.data();
  d.coords_bohr = snap.coordsBohr.empty() ? nullptr : snap.coordsBohr.data();
  d.nuclear_charge_model = snap.nuclearChargeModel.c_str();
  d.nuclear_gaussian_exponents = snap.nuclearGaussianExp.empty() ? nullptr : snap.nuclearGaussianExp.data();
  d.nuclear_velocities_au = snap.nuclearVelocitiesAU.empty() ? nullptr : snap.nuclearVelocitiesAU.data();

  auto splitLxyz = [](const UnrolledPrimitives &pr,
                      std::vector<int32_t> &lx,
                      std::vector<int32_t> &ly,
                      std::vector<int32_t> &lz) {
    lx.resize(pr.nPrimitives);
    ly.resize(pr.nPrimitives);
    lz.resize(pr.nPrimitives);
    for (int32_t i = 0; i < pr.nPrimitives; ++i) {
      lx[i] = pr.lxyz[3 * i + 0];
      ly[i] = pr.lxyz[3 * i + 1];
      lz[i] = pr.lxyz[3 * i + 2];
    }
  };

  std::vector<int32_t> llx, lly, llz, slx, sly, slz;
  splitLxyz(snap.largePrims, llx, lly, llz);
  d.n_prim_l = snap.largePrims.nPrimitives;
  d.l_center0 = snap.largePrims.centerIndex0.empty() ? nullptr : snap.largePrims.centerIndex0.data();
  d.l_lx = llx.empty() ? nullptr : llx.data();
  d.l_ly = lly.empty() ? nullptr : lly.data();
  d.l_lz = llz.empty() ? nullptr : llz.data();
  d.l_exponents = snap.largePrims.exponents.empty() ? nullptr : snap.largePrims.exponents.data();

  if (snap.smallPrims.nPrimitives > 0) {
    splitLxyz(snap.smallPrims, slx, sly, slz);
    d.n_prim_s = snap.smallPrims.nPrimitives;
    d.s_center0 = snap.smallPrims.centerIndex0.data();
    d.s_lx = slx.data();
    d.s_ly = sly.data();
    d.s_lz = slz.data();
    d.s_exponents = snap.smallPrims.exponents.data();
  }

  std::vector<const char *> spinPtrs;
  if (snap.nMO > 0) {
    d.n_mo = snap.nMO;
    d.mo_occ = snap.moOcc.empty() ? nullptr : snap.moOcc.data();
    d.mo_energies = snap.moEnergies.empty() ? nullptr : snap.moEnergies.data();
    d.mo_prim_re = snap.moPrimRe.empty() ? nullptr : snap.moPrimRe.data();
    d.mo_prim_im = snap.moPrimIm.empty() ? nullptr : snap.moPrimIm.data();
    if (!snap.moSpin.empty()) {
      spinPtrs.resize(snap.moSpin.size());
      for (size_t i = 0; i < snap.moSpin.size(); ++i) spinPtrs[i] = snap.moSpin[i].c_str();
      d.mo_spin_types = spinPtrs.data();
    }
    d.n_ext_mo = snap.nExtMO;
    d.ext_mo_prim_re = snap.extMoPrimRe.empty() ? nullptr : snap.extMoPrimRe.data();
  }
  if (snap.isSpinor) {
    d.n_spinors = snap.nSpinors;
    d.n_kramers_pairs = snap.nKramersPairs;
    d.pair_index = snap.pairIndex0.empty() ? nullptr : snap.pairIndex0.data();
    d.kramers_partner = snap.kramersPartner.empty() ? nullptr : snap.kramersPartner.data();
    d.spinor_energies = snap.spinorEnergies.empty() ? nullptr : snap.spinorEnergies.data();
    d.spinor_occ = snap.spinorOcc.empty() ? nullptr : snap.spinorOcc.data();
    d.shell_class = snap.shellClass.empty() ? nullptr : snap.shellClass.data();
    d.large_alpha_beta_re_im = snap.largeAlphaBetaReIm.empty() ? nullptr : snap.largeAlphaBetaReIm.data();
    d.small_alpha_beta_re_im = snap.smallAlphaBetaReIm.empty() ? nullptr : snap.smallAlphaBetaReIm.data();
  }

  std::vector<cq_aimh5_rdm1_block> r1Blks(snap.oneRDMs.size());
  for (size_t i = 0; i < snap.oneRDMs.size(); ++i) {
    r1Blks[i].state_index = snap.oneRDMs[i].stateIndex0;
    r1Blks[i].kind = snap.oneRDMs[i].kind.c_str();
    r1Blks[i].dimension = snap.oneRDMs[i].dimension;
    r1Blks[i].re = snap.oneRDMs[i].re.data();
    r1Blks[i].im = snap.oneRDMs[i].im.empty() ? nullptr : snap.oneRDMs[i].im.data();
  }
  d.n_rdm1_blocks = static_cast<int32_t>(r1Blks.size());
  d.rdm1_blocks = r1Blks.empty() ? nullptr : r1Blks.data();

  std::vector<cq_aimh5_rdm2_block> r2Blks(snap.twoRDMs.size());
  for (size_t i = 0; i < snap.twoRDMs.size(); ++i) {
    r2Blks[i].state_index = snap.twoRDMs[i].stateIndex0;
    r2Blks[i].kind = snap.twoRDMs[i].kind.c_str();
    r2Blks[i].n_active = snap.twoRDMs[i].nActive;
    r2Blks[i].re = snap.twoRDMs[i].re.data();
    r2Blks[i].im = snap.twoRDMs[i].im.empty() ? nullptr : snap.twoRDMs[i].im.data();
  }
  d.n_roots = snap.nRoots;
  d.n_active = snap.nActive;
  d.active_indices0 = snap.activeIndices0.empty() ? nullptr : snap.activeIndices0.data();
  d.n_rdm2_blocks = static_cast<int32_t>(r2Blks.size());
  d.rdm2_blocks = r2Blks.empty() ? nullptr : r2Blks.data();

  std::vector<int32_t> gOrb, gMin, gMax;
  if (!snap.gasSpaces.empty()) {
    gOrb.resize(snap.gasSpaces.size());
    gMin.resize(snap.gasSpaces.size());
    gMax.resize(snap.gasSpaces.size());
    for (size_t i = 0; i < snap.gasSpaces.size(); ++i) {
      gOrb[i] = snap.gasSpaces[i].nOrbitals;
      gMin[i] = snap.gasSpaces[i].minElec;
      gMax[i] = snap.gasSpaces[i].maxElec;
    }
    d.n_gas = static_cast<int32_t>(snap.gasSpaces.size());
    d.gas_n_orb = gOrb.data();
    d.gas_min_e = gMin.data();
    d.gas_max_e = gMax.data();
  }

  d.has_ext_field_frame = snap.hasExtFieldFrame ? 1 : 0;
  for (int k = 0; k < 3; ++k) {
    d.ext_efield_au[k] = snap.eFieldAU[k];
    d.ext_bfield_au[k] = snap.bFieldAU[k];
    d.gauge_origin_bohr[k] = snap.gaugeOriginBohr[k];
    d.vector_potential_au[k] = snap.vectorPotentialAU[k];
  }
  d.has_gauge_origin = snap.hasGaugeOrigin ? 1 : 0;
  d.has_vector_potential = snap.hasVectorPotential ? 1 : 0;
  d.london_giao = snap.londonGIAO ? 1 : 0;
  d.time_au = snap.timeAU;
  d.time_step_index = snap.timeStepIndex;
  d.is_td_frame = snap.isTDFrame ? 1 : 0;

  std::vector<cq_aimh5_mc_species> mcSp;
  std::vector<std::vector<int32_t>> mcLx, mcLy, mcLz;
  if (!snap.quantumSpecies.empty()) {
    const size_t nSp = snap.quantumSpecies.size();
    mcSp.resize(nSp);
    mcLx.resize(nSp);
    mcLy.resize(nSp);
    mcLz.resize(nSp);
    for (size_t s = 0; s < nSp; ++s) {
      const auto &src = snap.quantumSpecies[s];
      splitLxyz(src.prims, mcLx[s], mcLy[s], mcLz[s]);
      auto &dst = mcSp[s];
      dst.symbol = src.symbol.c_str();
      dst.mass_me = src.massMe;
      dst.charge = src.charge;
      dst.spin = src.spin;
      dst.statistics = src.statistics.c_str();
      dst.n_particles = src.nParticles;
      dst.n_prims = src.prims.nPrimitives;
      dst.coordinates_bohr = src.primCentersBohr.empty() ? nullptr : src.primCentersBohr.data();
      dst.lx = mcLx[s].empty() ? nullptr : mcLx[s].data();
      dst.ly = mcLy[s].empty() ? nullptr : mcLy[s].data();
      dst.lz = mcLz[s].empty() ? nullptr : mcLz[s].data();
      dst.exponents = src.prims.exponents.empty() ? nullptr : src.prims.exponents.data();
      dst.n_orb = src.nOrb;
      dst.occ = src.orbOcc.empty() ? nullptr : src.orbOcc.data();
      dst.orb_coeffs = src.orbCoeffs.empty() ? nullptr : src.orbCoeffs.data();
      dst.prim_rdm1 = src.primRDM1.empty() ? nullptr : src.primRDM1.data();
      dst.has_ea_2rdm = src.hasEa2RDM ? 1 : 0;
      dst.ea_n_e_orb = src.eaNEOrb;
      dst.ea_n_sp_orb = src.eaNSpOrb;
      dst.gamma_ea = src.gammaEa.empty() ? nullptr : src.gammaEa.data();
    }
    d.mc_coordinate_frame = snap.mcCoordinateFrame.c_str();
    d.mc_rdm_norm = (snap.mcRdmNorm == "UNIT") ? 2 : 1;
    d.n_mc_species = static_cast<int32_t>(nSp);
    d.mc_species = mcSp.data();
  }

  return cq_aimh5_write_file(path.c_str(), &d) == 0;
}

} // namespace aim
} // namespace ChronusQ
