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
#include "aim_pair_reconstruction.hpp"

#include <array>
#include <cmath>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace ChronusQ {
namespace aim {

bool writeH5File(const std::string &path, const WavefunctionSnapshot &snap) {
  if (!snap.basisExportValid) return false;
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
  const bool pairDataExpected = !snap.pairNotApplicable && (snap.nActive > 0 || !snap.twoRDMs.empty());
  const bool selectedPairCertified = hasCertifiedSelectedFullPair(snap);
  d.pair_density_unavailable =
      (snap.pairUnavailable || (pairDataExpected && !selectedPairCertified)) ? 1 : 0;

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
  d.small_basis_provenance = snap.smallBasisProvenance.empty()
      ? nullptr : snap.smallBasisProvenance.c_str();

  if (double stateEnergy = 0.0; exportedStateEnergy(snap, stateEnergy)) {
    d.has_system_energy = 1;
    d.system_energy_hartree = stateEnergy;
  }
  if (snap.hasScfDensityConvergence) {
    if (!std::isfinite(snap.scfDensityConvergence) || !(snap.scfDensityConvergence > 0.0)) return false;
    d.has_system_scf_density_convergence = 1;
    d.system_scf_density_convergence = snap.scfDensityConvergence;
  }

  // Native two-electron operator and energy manifest
  if (snap.nativeOperator.present && snap.isFourComp) {
    d.has_two_electron_integral_classes = 1;
    for (size_t k = 0; k < 4; ++k) d.two_electron_integral_classes[k] = snap.nativeOperator.classes[k];
    d.small_small_model = snap.nativeOperator.smallSmallModel.c_str();
  }
  std::vector<const char *> nativeTermNames;
  std::vector<double> nativeTermValues;
  if (snap.nativeEnergy.present && !snap.nativeEnergy.terms.empty()) {
    for (const auto &term : snap.nativeEnergy.terms) {
      nativeTermNames.push_back(term.name.c_str());
      nativeTermValues.push_back(term.value);
    }
    d.n_native_energy_terms = static_cast<int32_t>(nativeTermNames.size());
    d.native_energy_state = snap.nativeEnergy.state.c_str();
    d.native_energy_identity = snap.nativeEnergy.identity.c_str();
    d.native_energy_term_names = nativeTermNames.data();
    d.native_energy_term_values = nativeTermValues.data();
  }
  std::vector<const char *> approximationComponents;
  std::vector<const char *> approximationMethods;
  std::vector<const char *> approximationAuxiliaryBases;
  std::vector<int32_t> approximationRobust;
  std::vector<const char *> approximationAuxiliaryKinds;
  std::vector<int32_t> approximationAuxiliaryCounts;
  std::vector<double> approximationThresholds;
  if (!snap.twoElectronApproximations.empty()) {
    if (snap.twoElectronApproximations.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
      return false;
    approximationComponents.reserve(snap.twoElectronApproximations.size());
    approximationMethods.reserve(snap.twoElectronApproximations.size());
    approximationAuxiliaryBases.reserve(snap.twoElectronApproximations.size());
    approximationRobust.reserve(snap.twoElectronApproximations.size());
    bool anyRuntimeFact = false;
    for (const auto &record : snap.twoElectronApproximations) {
      approximationComponents.push_back(record.component.c_str());
      approximationMethods.push_back(record.method.c_str());
      approximationAuxiliaryBases.push_back(record.auxiliaryBasis.c_str());
      approximationRobust.push_back(record.robust);
      approximationAuxiliaryKinds.push_back(record.auxiliaryKind.c_str());
      const bool countKnown = record.auxiliaryCount > 0 &&
          record.auxiliaryCount <= static_cast<int64_t>(std::numeric_limits<int32_t>::max());
      approximationAuxiliaryCounts.push_back(countKnown ? static_cast<int32_t>(record.auxiliaryCount) : -1);
      const bool thresholdKnown = std::isfinite(record.threshold) && record.threshold > 0.0;
      approximationThresholds.push_back(thresholdKnown ? record.threshold : -1.0);
      anyRuntimeFact = anyRuntimeFact || !record.auxiliaryKind.empty() || countKnown || thresholdKnown;
    }
    d.n_two_electron_approximations = static_cast<int32_t>(approximationMethods.size());
    d.two_electron_approximation_components = approximationComponents.data();
    d.two_electron_approximation_methods = approximationMethods.data();
    d.two_electron_approximation_auxiliary_bases = approximationAuxiliaryBases.data();
    d.two_electron_approximation_robust = approximationRobust.data();
    if (anyRuntimeFact) {
      d.two_electron_approximation_auxiliary_kinds = approximationAuxiliaryKinds.data();
      d.two_electron_approximation_auxiliary_counts = approximationAuxiliaryCounts.data();
      d.two_electron_approximation_thresholds = approximationThresholds.data();
    }
  }
  // Exchange-correlation functional definition of a Kohn-Sham state
  std::vector<int32_t> xcComponentNumbers;
  std::vector<double> xcComponentCoefficients;
  std::vector<const char *> xcComponentNames;
  if (snap.xcDefinition.present && !snap.xcDefinition.components.empty()) {
    if (snap.xcDefinition.components.size() > kXCDefinitionMaxComponents) return false;
    for (const auto &component : snap.xcDefinition.components) {
      if (component.name.empty() || component.name.size() >= kXCDefinitionNameWidth) return false;
      xcComponentNumbers.push_back(component.libxcNumber);
      xcComponentCoefficients.push_back(component.coefficient);
      xcComponentNames.push_back(component.name.c_str());
    }
    d.has_xc_definition = 1;
    d.xc_definition_version = snap.xcDefinition.version;
    d.xc_definition_name = snap.xcDefinition.name.c_str();
    d.xc_definition_evaluator = snap.xcDefinition.evaluator.c_str();
    d.xc_definition_spin_form = snap.xcDefinition.spinForm.c_str();
    d.xc_definition_quadrature = snap.xcDefinition.quadrature.empty() ? nullptr : snap.xcDefinition.quadrature.c_str();
    for (size_t k = 0; k < 3; ++k) d.xc_definition_exact_exchange[k] = snap.xcDefinition.exactExchange[k];
    d.xc_definition_exchange_in_two_electron = snap.xcDefinition.exchangeInTwoElectron;
    d.n_xc_definition_components = static_cast<int32_t>(xcComponentNumbers.size());
    d.xc_definition_component_libxc_id = xcComponentNumbers.data();
    d.xc_definition_component_coefficient = xcComponentCoefficients.data();
    d.xc_definition_component_name = xcComponentNames.data();
  }
  d.one_electron_operator = snap.oneElectronOperator.present && !snap.oneElectronOperator.body.empty()
      ? snap.oneElectronOperator.body.c_str() : nullptr;
  d.native_4c_operator_metadata = snap.native4cOperatorMetadata.empty()
      ? nullptr : snap.native4cOperatorMetadata.c_str();
  splitLxyz(snap.largePrims, llx, lly, llz);
  d.n_prim_l = snap.largePrims.nPrimitives;
  d.l_center0 = snap.largePrims.centerIndex0.empty() ? nullptr : snap.largePrims.centerIndex0.data();
  d.l_lx = llx.empty() ? nullptr : llx.data();
  d.l_ly = lly.empty() ? nullptr : lly.data();
  d.l_lz = llz.empty() ? nullptr : llz.data();
  d.l_exponents = snap.largePrims.exponents.empty() ? nullptr : snap.largePrims.exponents.data();

  d.n_basis_shells = snap.largeShells.nShells;
  d.n_basis_shell_primitives = snap.largeShells.nPrimitives;
  d.basis_shell_center0 = snap.largeShells.centerIndex0.empty() ? nullptr : snap.largeShells.centerIndex0.data();
  d.basis_shell_l = snap.largeShells.angularMomentum.empty() ? nullptr : snap.largeShells.angularMomentum.data();
  d.basis_shell_is_cartesian = snap.largeShells.isCartesian.empty() ? nullptr : snap.largeShells.isCartesian.data();
  d.basis_shell_group = snap.largeShells.groupIndex.empty() ? nullptr : snap.largeShells.groupIndex.data();
  d.basis_shell_coefficients_normalized = snap.largeShells.coefficientsAreNormalized.empty()
      ? nullptr : snap.largeShells.coefficientsAreNormalized.data();
  d.basis_shell_primitive_offsets = snap.largeShells.primitiveOffsets.empty()
      ? nullptr : snap.largeShells.primitiveOffsets.data();
  d.basis_shell_exponents = snap.largeShells.exponents.empty() ? nullptr : snap.largeShells.exponents.data();
  d.basis_shell_contraction_coefficients = snap.largeShells.contractionCoefficients.empty()
      ? nullptr : snap.largeShells.contractionCoefficients.data();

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

  /* The spin-free scalar image of a two-component state is a companion of the WFX legacy blocks; the AIM-H5 file holds the
   * spinor blocks of the state only. */
  std::vector<size_t> keepOne, keepTwo;
  for (size_t i = 0; i < snap.oneRDMs.size(); ++i)
    if (!isSpinFreeImage(snap.oneRDMs[i].spinComponent)) keepOne.push_back(i);
  for (size_t i = 0; i < snap.twoRDMs.size(); ++i)
    if (!isSpinFreeImage(snap.twoRDMs[i].spinComponent)) keepTwo.push_back(i);

  std::vector<cq_aimh5_rdm1_block> r1Blks(keepOne.size());
  for (size_t k = 0; k < keepOne.size(); ++k) {
    const size_t i = keepOne[k];
    r1Blks[k].state_index = snap.oneRDMs[i].stateIndex0;
    r1Blks[k].state_id = snap.oneRDMs[i].stateId;
    r1Blks[k].record_id = snap.oneRDMs[i].recordId;
    r1Blks[k].kind = snap.oneRDMs[i].kind.c_str();
    r1Blks[k].spin_component = snap.oneRDMs[i].spinComponent.empty()
        ? nullptr : snap.oneRDMs[i].spinComponent.c_str();
    r1Blks[k].dimension = snap.oneRDMs[i].dimension;
    r1Blks[k].re = snap.oneRDMs[i].re.data();
    r1Blks[k].im = snap.oneRDMs[i].im.empty() ? nullptr : snap.oneRDMs[i].im.data();
  }
  d.n_rdm1_blocks = static_cast<int32_t>(r1Blks.size());
  d.rdm1_blocks = r1Blks.empty() ? nullptr : r1Blks.data();

  std::vector<cq_aimh5_rdm2_block> r2Blks(keepTwo.size());
  for (size_t k = 0; k < keepTwo.size(); ++k) {
    const size_t i = keepTwo[k];
    r2Blks[k].state_index = snap.twoRDMs[i].stateIndex0;
    r2Blks[k].state_id = snap.twoRDMs[i].stateId;
    r2Blks[k].record_id = snap.twoRDMs[i].recordId;
    r2Blks[k].kind = snap.twoRDMs[i].kind.c_str();
    r2Blks[k].spin_component = snap.twoRDMs[i].spinComponent.empty()
        ? nullptr : snap.twoRDMs[i].spinComponent.c_str();
    r2Blks[k].n_active = snap.twoRDMs[i].nActive;
    r2Blks[k].basis_scope = snap.twoRDMs[i].basisScope.c_str();
    r2Blks[k].full_space_reconstruction_supported =
        hasCertifiedFullPair(snap, snap.twoRDMs[i]) ? 1 : 0;
    r2Blks[k].re = snap.twoRDMs[i].re.data();
    r2Blks[k].im = snap.twoRDMs[i].im.empty() ? nullptr : snap.twoRDMs[i].im.data();
  }
  d.n_roots = snap.nRoots;
  d.n_active = snap.nActive;
  d.active_indices0 = snap.activeIndices0.empty() ? nullptr : snap.activeIndices0.data();
  d.n_rdm2_blocks = static_cast<int32_t>(r2Blks.size());
  d.rdm2_blocks = r2Blks.empty() ? nullptr : r2Blks.data();

  /* The declared spin-free image of a two-component state: the scalar blocks of the file, kept next to the spinor ones. The
   * image is the one block of its kind of each rank; its ordinal in the file is one. */
  std::vector<cq_aimh5_rdm1_block> imageR1;
  std::vector<cq_aimh5_rdm2_block> imageR2;
  std::vector<int32_t> imageActive;
  std::string imageKind;
  for (size_t i = 0; i < snap.oneRDMs.size(); ++i) {
    if (!isSpinFreeImage(snap.oneRDMs[i].spinComponent)) continue;
    cq_aimh5_rdm1_block b{};
    b.state_index = 0;
    b.state_id = snap.oneRDMs[i].stateId;
    b.record_id = snap.oneRDMs[i].recordId;
    b.kind = snap.oneRDMs[i].kind.c_str();
    b.spin_component = nullptr;
    b.dimension = snap.oneRDMs[i].dimension;
    b.re = snap.oneRDMs[i].re.data();
    b.im = nullptr;
    imageR1.push_back(b);
    imageKind = snap.oneRDMs[i].kind;
  }
  for (size_t i = 0; i < snap.twoRDMs.size(); ++i) {
    if (!isSpinFreeImage(snap.twoRDMs[i].spinComponent)) continue;
    cq_aimh5_rdm2_block b{};
    b.state_index = 0;
    b.state_id = snap.twoRDMs[i].stateId;
    b.record_id = snap.twoRDMs[i].recordId;
    b.kind = snap.twoRDMs[i].kind.c_str();
    b.spin_component = nullptr;
    b.n_active = snap.twoRDMs[i].nActive;
    b.basis_scope = snap.twoRDMs[i].basisScope.c_str();
    b.full_space_reconstruction_supported = 0;
    b.re = snap.twoRDMs[i].re.data();
    b.im = nullptr;
    imageR2.push_back(b);
    imageActive.resize(static_cast<size_t>(snap.twoRDMs[i].nActive));
    for (size_t k = 0; k < imageActive.size(); ++k) imageActive[k] = static_cast<int32_t>(k);
  }
  if (imageR1.size() == 1u && imageR2.size() == 1u && !imageKind.empty()) {
    d.spin_free_image_kind = imageKind.c_str();
    d.spin_free_image_ordinal = 1;
    d.n_image_rdm1_blocks = 1;
    d.image_rdm1_blocks = imageR1.data();
    d.n_image_rdm2_blocks = 1;
    d.image_rdm2_blocks = imageR2.data();
    d.image_n_active = static_cast<int32_t>(imageActive.size());
    d.image_active_indices0 = imageActive.data();
  }

  std::vector<std::vector<cq_aimh5_rdm_link>> stateLinks(snap.stateIdentities.size());
  std::vector<cq_aimh5_state_identity> stateIdentities(snap.stateIdentities.size());
  /* AIM refuses a state record whose free text exceeds its field capacity; write bounded copies. */
  std::vector<std::array<std::string, 7>> stateText(snap.stateIdentities.size());
  for (size_t i = 0; i < snap.stateIdentities.size(); ++i) {
    const auto &src = snap.stateIdentities[i];
    auto &dst = stateIdentities[i];
    stateLinks[i].resize(src.links.size());
    for (size_t j = 0; j < src.links.size(); ++j) {
      const auto &sourceLink = src.links[j];
      auto &link = stateLinks[i][j];
      link.record_id = sourceLink.recordId;
      link.rank = sourceLink.rank;
      link.wfx_ordinal = sourceLink.wfxOrdinal;
      link.density_kind = sourceLink.densityKind.c_str();
      link.storage = sourceLink.storage.c_str();
    }
    dst.state_id = src.stateId;
    stateText[i] = {boundedStateText(src.producer), boundedStateText(src.method),
                    boundedStateText(src.symmetry), boundedStateText(src.spinSector),
                    boundedStateText(src.label), boundedStateText(src.ensembleLabel),
                    boundedStateText(src.dataStatus)};
    dst.producer = stateText[i][0].c_str();
    dst.method = stateText[i][1].c_str();
    dst.symmetry = stateText[i][2].c_str();
    dst.spin_sector = stateText[i][3].c_str();
    dst.label = stateText[i][4].c_str();
    dst.ensemble_label = stateText[i][5].c_str();
    dst.data_status = stateText[i][6].c_str();
    dst.has_native_root = src.hasNativeRoot ? 1 : 0;
    dst.native_root = src.nativeRoot;
    dst.native_root_index_base = src.nativeRootIndexBase;
    dst.native_root_resolved = src.nativeRootResolved ? 1 : 0;
    dst.has_multiplicity = src.hasMultiplicity ? 1 : 0;
    dst.multiplicity = src.multiplicity;
    dst.has_spin_projection = src.hasSpinProjection ? 1 : 0;
    dst.spin_projection = src.spinProjection;
    dst.has_energy = src.hasEnergy ? 1 : 0;
    dst.energy_hartree = src.energyHartree;
    dst.has_ensemble_id = src.hasEnsembleId ? 1 : 0;
    dst.ensemble_id = src.ensembleId;
    dst.has_ensemble_member = src.hasEnsembleMember ? 1 : 0;
    dst.ensemble_member = src.ensembleMember ? 1 : 0;
    dst.has_ensemble_weight = src.hasEnsembleWeight ? 1 : 0;
    dst.ensemble_weight = src.ensembleWeight;
    dst.solved = src.solved ? 1 : 0;
    dst.converged = src.converged ? 1 : 0;
    dst.selected = src.selected ? 1 : 0;
    dst.n_links = static_cast<int32_t>(stateLinks[i].size());
    dst.links = stateLinks[i].empty() ? nullptr : stateLinks[i].data();
  }
  d.n_state_identities = static_cast<int32_t>(stateIdentities.size());
  d.state_identities = stateIdentities.empty() ? nullptr : stateIdentities.data();

  std::vector<cq_aimh5_rdm_basis_root> basisRoots(snap.rdmBasisRoots.size());
  for (size_t i = 0; i < snap.rdmBasisRoots.size(); ++i) {
    basisRoots[i].basis_id = snap.rdmBasisRoots[i].basisId.c_str();
    basisRoots[i].n_functions = snap.rdmBasisRoots[i].nFunctions;
  }
  d.rdm_wfx_orbital_basis_id = snap.rdmWfxOrbitalBasisId.empty()
      ? nullptr : snap.rdmWfxOrbitalBasisId.c_str();
  d.n_rdm_basis_roots = static_cast<int32_t>(basisRoots.size());
  d.rdm_basis_roots = basisRoots.empty() ? nullptr : basisRoots.data();

  std::vector<cq_aimh5_rdm_basis_map> basisMaps(snap.rdmBasisMaps.size());
  for (size_t i = 0; i < snap.rdmBasisMaps.size(); ++i) {
    const auto &src = snap.rdmBasisMaps[i];
    basisMaps[i].basis_id = src.basisId.c_str();
    basisMaps[i].parent_basis_id = src.parentBasisId.c_str();
    basisMaps[i].state_id = src.stateId;
    basisMaps[i].n_parent_functions = src.nParentFunctions;
    basisMaps[i].n_functions = src.nFunctions;
    basisMaps[i].coefficients_real = src.coefficientsReal.empty() ? nullptr : src.coefficientsReal.data();
    basisMaps[i].active_to_parent = src.activeToParent.empty() ? nullptr : src.activeToParent.data();
  }
  d.n_rdm_basis_maps = static_cast<int32_t>(basisMaps.size());
  d.rdm_basis_maps = basisMaps.empty() ? nullptr : basisMaps.data();

  std::vector<std::vector<const char *>> coverageSpecies(snap.rdmCoverage.size());
  std::vector<cq_aimh5_rdm_coverage> coverage(snap.rdmCoverage.size());
  for (size_t i = 0; i < snap.rdmCoverage.size(); ++i) {
    const auto &src = snap.rdmCoverage[i];
    coverageSpecies[i].resize(src.speciesByLeg.size());
    for (size_t leg = 0; leg < src.speciesByLeg.size(); ++leg)
      coverageSpecies[i][leg] = src.speciesByLeg[leg].c_str();
    coverage[i].state_id = src.stateId;
    coverage[i].rank = src.rank;
    coverage[i].species_count = static_cast<int32_t>(coverageSpecies[i].size());
    coverage[i].species_by_leg = coverageSpecies[i].empty() ? nullptr : coverageSpecies[i].data();
    coverage[i].density_kind = src.densityKind.c_str();
    coverage[i].status = src.status.c_str();
    coverage[i].reason = src.reason.c_str();
  }
  d.n_rdm_coverage = static_cast<int32_t>(coverage.size());
  d.rdm_coverage = coverage.empty() ? nullptr : coverage.data();

  d.state_average = snap.stateAverage ? 1 : 0;
  d.n_sa_weights = static_cast<int32_t>(snap.saWeights.size());
  d.sa_weights = snap.saWeights.empty() ? nullptr : snap.saWeights.data();
  std::vector<int64_t> saStateIds;
  if (snap.stateAverage && snap.saWeights.size() == static_cast<size_t>(snap.nRoots)) {
    saStateIds.resize(snap.saWeights.size());
    for (size_t i = 0; i < saStateIds.size(); ++i) saStateIds[i] = static_cast<int64_t>(i);
  }
  d.sa_state_ids = saStateIds.empty() ? nullptr : saStateIds.data();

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
      dst.state_id = src.stateId;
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
