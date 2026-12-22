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
#include <chronusq_config.hpp>
#include "aim_pair_reconstruction.hpp"

#ifdef CQ_ENABLE_AIM_DIRECT
#include <aim.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <system_error>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
static_assert(ChronusQ::aim::kStateTextCap == AIM_WFX_STATE_TEXT_CAP,
              "state identity text bound must match the vendored AIM header");
#endif

namespace ChronusQ {
namespace aim {

bool runDirectAimAnalysis(
    const std::string &inH5Path,
    const std::string &outH5Path,
    const std::string &outWfxPath,
    int32_t bieMode,
    int32_t populateInts,
    int32_t nThreads) {
#ifdef CQ_ENABLE_AIM_DIRECT
  std::error_code ec;
  if (inH5Path != outH5Path) {
    std::filesystem::copy_file(
        inH5Path, outH5Path, std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) return false;
  }

  int32_t requestedThreads = nThreads;
#ifdef _OPENMP
  if (requestedThreads <= 0) requestedThreads = omp_get_max_threads();
#endif
  aim_ctx *ctx = aim_ctx_create(AIM_EXEC_OSTHREAD, requestedThreads);
  if (!ctx) return false;

  int32_t nCps = 0, nAtoms = 0;
  aim_h5_project_options opt{};
  opt.compute_bie = bieMode;
  opt.populate_integrals = populateInts;
  opt.scale_factor = 1.0;
  int32_t rc = aim_h5_run_project_selected(
      ctx, outH5Path.c_str(), &opt, nullptr, nullptr, &nCps, &nAtoms);
  aim_ctx_destroy(ctx);
  if (rc != AIM_OK) return false;

  if (!outWfxPath.empty()) {
    if (aim_h5_to_wfx(outH5Path.c_str(), outWfxPath.c_str()) != AIM_OK)
      return false;
  }
  return true;
#else
  (void)inH5Path;
  (void)outH5Path;
  (void)outWfxPath;
  (void)bieMode;
  (void)populateInts;
  (void)nThreads;
  return false;
#endif
}

bool readDirectAimRefusal(
    const std::string &h5Path,
    std::string &codeOut,
    std::string &reasonOut,
    int32_t &nDegenerateOut) {
  codeOut.clear();
  reasonOut.clear();
  nDegenerateOut = 0;
#ifdef CQ_ENABLE_AIM_DIRECT
  char code[64]{};
  char reason[256]{};
  int32_t nDeg = 0;
  if (aim_h5_read_project_refusal(
          h5Path.c_str(), code, sizeof(code), reason, sizeof(reason), &nDeg) != AIM_OK)
    return false;
  codeOut = code;
  reasonOut = reason;
  nDegenerateOut = nDeg;
  return true;
#else
  (void)h5Path;
  return false;
#endif
}

bool runDirectMcAimAnalysis(
    const WavefunctionSnapshot &snap,
    int32_t nThreads,
    DirectMcReport *reportOut,
    const std::string &wfxPath4c) {
#ifdef CQ_ENABLE_AIM_DIRECT
  if (snap.quantumSpecies.empty() && snap.nElectrons <= 0) return false;
  if (snap.selectedStateId < 0) return false;
  const auto selectedState = std::find_if(
      snap.stateIdentities.begin(), snap.stateIdentities.end(),
      [&snap](const StateIdentityRecord &state) {
        return state.stateId == snap.selectedStateId && state.selected;
      });
  if (selectedState == snap.stateIdentities.end() || !selectedState->solved) return false;
  for (const auto &species : snap.quantumSpecies)
    if (species.stateId != snap.selectedStateId) return false;

  int32_t requestedThreads = nThreads;
#ifdef _OPENMP
  if (requestedThreads <= 0) requestedThreads = omp_get_max_threads();
#endif
  aim_ctx *ctx = aim_ctx_create(AIM_EXEC_OSTHREAD, requestedThreads);
  if (!ctx) return false;

  const char *frame =
      snap.mcCoordinateFrame.empty() ? "body_frame" : snap.mcCoordinateFrame.c_str();
  int32_t rdmNorm = (snap.mcRdmNorm == "UNIT") ? AIM_MC_NORM_UNIT : AIM_MC_NORM_PARTICLE_COUNTING;
  int32_t status = AIM_OK;
  aim_mc_state *mc = aim_mc_state_create(frame, rdmNorm, &status);
  if (!mc || status != AIM_OK) {
    if (mc) aim_mc_state_destroy(mc);
    aim_ctx_destroy(ctx);
    return false;
  }

  aim_wfn *ewfn = nullptr;
  aim_wfx_4c_density *edens4c = nullptr;
  bool ok = true;

  if (snap.isFourComp && !wfxPath4c.empty()) {
    const auto rdm1Link = std::find_if(
        selectedState->links.begin(), selectedState->links.end(),
        [](const RDMBlockLink &link) {
          return link.rank == 1u && link.storage == "RDM_BLOCK" &&
              (link.densityKind == "CI_UNRELAXED" || link.densityKind == "ZVEC_RELAXED");
        });
    const auto rdm2Link = rdm1Link == selectedState->links.end()
        ? selectedState->links.end()
        : std::find_if(selectedState->links.begin(), selectedState->links.end(),
              [&rdm1Link](const RDMBlockLink &link) {
                return link.rank == 2u && link.storage == "RDM_BLOCK" &&
                    link.densityKind == rdm1Link->densityKind;
              });
    if (rdm1Link == selectedState->links.end() || rdm1Link->wfxOrdinal < 1 ||
        rdm1Link->densityKind.empty() ||
        (rdm2Link != selectedState->links.end() && rdm2Link->wfxOrdinal < 1)) {
      ok = false;
    } else {
      const auto pairBlock = std::find_if(
          snap.twoRDMs.begin(), snap.twoRDMs.end(),
          [&snap, &rdm1Link](const RDM2Block &block) {
            return block.stateId == snap.selectedStateId &&
                block.kind == rdm1Link->densityKind &&
                hasCertifiedFullPair(snap, block);
          });
      const bool pairCertified = !snap.pairUnavailable &&
          snap.fullPairReconstructionSupported &&
          rdm2Link != selectedState->links.end() &&
          pairBlock != snap.twoRDMs.end() &&
          pairBlock->recordId == rdm2Link->recordId;
      const int32_t pairOrdinal = pairCertified ? rdm2Link->wfxOrdinal : 0;
      edens4c = aim_wfx_4c_density_load_state_pair(
          wfxPath4c.c_str(), rdm1Link->wfxOrdinal, rdm1Link->densityKind.c_str(),
          pairOrdinal, &status);
    }
    if (!edens4c || status != AIM_OK) {
      ok = false;
    } else {
      aim_density_source dsrc{};
      aim_kinetic_eval_fn keval = nullptr;
      aim_int kscratch = 0;
      if (aim_wfx_4c_density_as_source(edens4c, &dsrc) != AIM_OK ||
          aim_wfx_4c_density_as_kinetic_source(edens4c, &keval, &kscratch) != AIM_OK ||
          aim_mc_state_attach_electrons_source(
              mc, &dsrc, keval, const_cast<aim_wfx_4c_density *>(edens4c),
              kscratch, static_cast<double>(snap.nElectrons)) != AIM_OK) {
        ok = false;
      }
    }
  } else if (!snap.isFourComp && snap.nElectrons > 0 && snap.nMO > 0 &&
             snap.largePrims.nPrimitives > 0) {
    const bool hasCertifiedHfDeterminantPair = std::any_of(
        snap.twoRDMs.begin(), snap.twoRDMs.end(),
        [&snap](const RDM2Block &block) {
          return block.stateId == snap.selectedStateId &&
              block.kind == "HF_DETERMINANT" && block.basisScope == "full_space" &&
              hasCertifiedScalarFullPair(snap, block);
        });
    const bool hasDeterminantPair = !snap.isSpinor && !snap.isKSDFT &&
        !snap.pairUnavailable &&
        (snap.twoRDMs.empty() || hasCertifiedHfDeterminantPair);
    const bool loadDeterminantFromWfx =
        hasDeterminantPair && !wfxPath4c.empty();
    bool closedShellDeterminant = hasDeterminantPair && !snap.moOcc.empty();
    for (double occ : snap.moOcc) {
      if (!std::isfinite(occ) ||
          (std::abs(occ) > 1.0e-6 && std::abs(occ - 2.0) > 1.0e-6)) {
        closedShellDeterminant = false;
        break;
      }
    }

    const auto pairIt = std::find_if(
        snap.twoRDMs.begin(), snap.twoRDMs.end(),
        [&snap](const RDM2Block &block) {
          return block.stateId == snap.selectedStateId && block.kind == "CI_UNRELAXED";
        });
    auto oneIt = std::find_if(
        snap.oneRDMs.begin(), snap.oneRDMs.end(),
        [&snap, &selectedState](const RDM1Block &block) {
          return block.stateId == snap.selectedStateId &&
              block.kind == selectedState->densityKind;
        });
    if (oneIt == snap.oneRDMs.end())
      oneIt = std::find_if(
          snap.oneRDMs.begin(), snap.oneRDMs.end(),
          [&snap](const RDM1Block &block) {
            return block.stateId == snap.selectedStateId && !block.kind.empty();
          });
    const RDM1Block *selectedRdm1 = oneIt == snap.oneRDMs.end() ? nullptr : &*oneIt;
    const auto pairOneIt = pairIt == snap.twoRDMs.end()
        ? snap.oneRDMs.end()
        : std::find_if(snap.oneRDMs.begin(), snap.oneRDMs.end(),
              [&snap, &pairIt](const RDM1Block &block) {
                return block.stateId == snap.selectedStateId &&
                    block.kind == pairIt->kind;
              });
    const RDM1Block *pairRdm1 = pairOneIt == snap.oneRDMs.end() ? nullptr : &*pairOneIt;
    auto hasRdmLink = [&selectedState](const RDM1Block *one, const RDM2Block *two,
                                       uint64_t rank) {
      if (rank == 1u && !one) return false;
      if (rank == 2u && !two) return false;
      const int64_t recordId = rank == 1u ? one->recordId : two->recordId;
      const std::string &kind = rank == 1u ? one->kind : two->kind;
      if (recordId < 0 || kind.empty()) return false;
      return std::any_of(selectedState->links.begin(), selectedState->links.end(),
          [recordId, rank, &kind](const RDMBlockLink &link) {
            return link.recordId == recordId && link.rank == rank &&
                link.storage == "RDM_BLOCK" && link.densityKind == kind &&
                link.wfxOrdinal > 0;
          });
    };
    const bool attachActivePair = pairIt != snap.twoRDMs.end() && pairRdm1 &&
        hasCertifiedSelectedScalarFullPair(snap) &&
        hasRdmLink(pairRdm1, nullptr, 1u) && hasRdmLink(nullptr, &*pairIt, 2u);
    const RDM1Block *basisRdm1 = attachActivePair ? pairRdm1 : selectedRdm1;

    if (loadDeterminantFromWfx) {
      /* The WFX carries Alpha/Beta orbital labels that the raw-primitive
       * constructor does not. Its loader builds exact RHF and UHF determinant
       * pairs. */
      ewfn = aim_wfn_load_wfx(wfxPath4c.c_str(), &status);
      int32_t xcTier = AIM_XC_UNAVAILABLE;
      if (!ewfn || status != AIM_OK ||
          aim_wfn_xc_info(ewfn, &xcTier, nullptr, nullptr) != AIM_OK ||
          !(xcTier == AIM_XC_HF_EXCHANGE ||
            (snap.nElectrons == 1 && (xcTier == AIM_XC_NONE || xcTier == AIM_XC_EXACT_2RDM)))) {
        ok = false;
      }
    } else {
      const double *rdm1Opt = nullptr;
      int32_t directNMO = snap.nMO;
      const double *directMOPrimRe = snap.moPrimRe.empty() ? nullptr : snap.moPrimRe.data();
      std::vector<double> directMOOcc;
      size_t nMO2 = 0;
      if (basisRdm1 && basisRdm1->dimension > 0) {
        int32_t rdmNMO = basisRdm1->dimension;
        bool useExtendedBasis = attachActivePair || rdmNMO != snap.nMO;
        if (useExtendedBasis && snap.nExtMO == rdmNMO && snap.nExtMO > 0 &&
            static_cast<size_t>(snap.nExtMO) <=
                std::numeric_limits<size_t>::max() /
                    static_cast<size_t>(snap.largePrims.nPrimitives) &&
            snap.extMoPrimRe.size() == static_cast<size_t>(snap.nExtMO) *
                    static_cast<size_t>(snap.largePrims.nPrimitives) &&
            (snap.extMoPrimIm.empty() ||
             std::all_of(snap.extMoPrimIm.begin(), snap.extMoPrimIm.end(),
                         [](double x) { return std::isfinite(x) && std::abs(x) <= 1.0e-13; }))) {
          directNMO = snap.nExtMO;
          directMOPrimRe = snap.extMoPrimRe.data();
          directMOOcc.assign(static_cast<size_t>(directNMO), 0.0);
          const size_t copied = std::min(directMOOcc.size(), snap.moOcc.size());
          std::copy_n(snap.moOcc.begin(), copied, directMOOcc.begin());
        } else if (useExtendedBasis) {
          /* The standard MO payload still defines a usable 1-RDM topology
           * fallback when the extended state-specific map is unavailable. */
          basisRdm1 = nullptr;
        }
        if (basisRdm1 && directNMO == rdmNMO && directNMO > 0 &&
            static_cast<size_t>(directNMO) <=
                std::numeric_limits<size_t>::max() / static_cast<size_t>(directNMO)) {
          nMO2 = static_cast<size_t>(directNMO) * static_cast<size_t>(directNMO);
          if (basisRdm1->re.size() == nMO2 &&
              (basisRdm1->im.empty() || basisRdm1->im.size() == nMO2)) {
            bool validRdm1 = true;
            for (double x : basisRdm1->re) {
              if (!std::isfinite(x)) { validRdm1 = false; break; }
            }
            for (double x : basisRdm1->im) {
              if (!std::isfinite(x) || std::abs(x) > 1.0e-13) {
                validRdm1 = false;
                break;
              }
            }
            if (validRdm1) rdm1Opt = basisRdm1->re.data();
          }
        }
      }
      double orthoErr = 0.0;
      int32_t permRepaired = 0;
      ewfn = aim_wfn_create_raw_prims(
          snap.nAtoms,
          snap.nuclearCharges.empty() ? nullptr : snap.nuclearCharges.data(),
          snap.coordsBohr.empty() ? nullptr : snap.coordsBohr.data(),
          snap.largePrims.nPrimitives, snap.largePrims.centerIndex0.data(),
          nullptr, snap.largePrims.lxyz.data(),
          snap.largePrims.exponents.data(), directNMO,
          directMOOcc.empty() ? (snap.moOcc.empty() ? nullptr : snap.moOcc.data()) : directMOOcc.data(),
          directMOPrimRe, rdm1Opt,
          closedShellDeterminant ? 1 : 0, &orthoErr, &permRepaired, &status);
      if (!ewfn || status != AIM_OK) {
        ok = false;
      } else {
        if (attachActivePair) {
          const size_t nActSize = snap.activeIndices0.size();
          const auto r2It = pairIt;
          size_t nAct2 = 0;
          size_t nAct4 = 0;
          bool rdm2ImagIsZero = true;
          if (r2It != snap.twoRDMs.end()) {
            for (double x : r2It->im) {
              if (!std::isfinite(x) || std::abs(x) > 1.0e-13) {
                rdm2ImagIsZero = false;
                break;
              }
            }
          }
          bool pairOk =
              nActSize > 0 &&
              nActSize <=
                  static_cast<size_t>(std::numeric_limits<int32_t>::max()) &&
              nActSize == static_cast<size_t>(snap.nActive) &&
              nActSize <= std::numeric_limits<size_t>::max() / nActSize;
          if (pairOk) {
            nAct2 = nActSize * nActSize;
            pairOk = nAct2 <= std::numeric_limits<size_t>::max() / nAct2;
          }
          if (pairOk)
            nAct4 = nAct2 * nAct2;
          if (!pairOk ||
              r2It->nActive != static_cast<int32_t>(nActSize) ||
              r2It->re.size() != nAct4 ||
              (!r2It->im.empty() && r2It->im.size() != nAct4) ||
              !rdm2ImagIsZero || !rdm1Opt || nMO2 == 0 ||
              pairRdm1->dimension != directNMO) {
            pairOk = false;
          } else {
            const int32_t nAct = static_cast<int32_t>(nActSize);
            std::vector<int32_t> inactIdx;
            std::vector<uint8_t> seen(static_cast<size_t>(directNMO), 0u);
            for (int32_t mo : snap.activeIndices0) {
              if (mo < 0 || mo >= directNMO ||
                  seen[static_cast<size_t>(mo)] != 0u) {
                pairOk = false;
                break;
              }
              seen[static_cast<size_t>(mo)] = 1u;
            }
            for (int32_t p = 0; pairOk && p < directNMO; ++p) {
              if (seen[static_cast<size_t>(p)] == 0u &&
                  p < static_cast<int32_t>(snap.moOcc.size()) &&
                  snap.moOcc[p] > 1.5)
                inactIdx.push_back(p);
            }
            std::vector<double> rdm1Act(nAct2, 0.0);
            if (pairOk) {
              for (int32_t i = 0; i < nAct; ++i) {
                for (int32_t j = 0; j < nAct; ++j) {
                  const size_t row =
                      static_cast<size_t>(snap.activeIndices0[i]);
                  const size_t col =
                      static_cast<size_t>(snap.activeIndices0[j]);
                  rdm1Act[static_cast<size_t>(i) * nAct + j] =
                      pairRdm1->re[row * directNMO + col];
                }
              }
              for (double x : r2It->re) {
                if (!std::isfinite(x)) {
                  pairOk = false;
                  break;
                }
              }
            }
            if (pairOk) {
              /* Pair construction can be unsupported while the selected
               * one-RDM remains valid for topology and basin integration. */
              (void)aim_wfn_set_active_2rdm(
                  ewfn, static_cast<int32_t>(inactIdx.size()),
                  inactIdx.empty() ? nullptr : inactIdx.data(), nAct,
                  snap.activeIndices0.data(), directMOPrimRe,
                  rdm1Act.data(), r2It->re.data());
            }
          }
        }
      }
    }
    if (ok && ewfn && hasDeterminantPair && !loadDeterminantFromWfx) {
      int32_t xcTier = AIM_XC_UNAVAILABLE;
      if (aim_wfn_xc_info(ewfn, &xcTier, nullptr, nullptr) != AIM_OK ||
          !((snap.nElectrons == 1 && (xcTier == AIM_XC_NONE || xcTier == AIM_XC_EXACT_2RDM)) ||
            (closedShellDeterminant && xcTier == AIM_XC_HF_EXCHANGE))) {
        ok = false;
      }
    }
    if (ok && ewfn && aim_mc_state_attach_electrons_wfn(mc, ewfn) != AIM_OK)
      ok = false;
  }

  for (size_t sIdx = 0; ok && sIdx < snap.quantumSpecies.size(); ++sIdx) {
    const auto &sp = snap.quantumSpecies[sIdx];
    int32_t stats = AIM_MC_FERMION;
    if (sp.statistics == "BOSON")
      stats = AIM_MC_BOSON;
    else if (sp.statistics == "DISTINGUISHABLE") stats = AIM_MC_DISTINGUISHABLE;

    std::vector<int32_t> primTypes(static_cast<size_t>(sp.prims.nPrimitives), 1);
    for (int32_t k = 0; k < sp.prims.nPrimitives; ++k) {
      primTypes[k] = lxyzToKeithType(
          sp.prims.lxyz[3 * k + 0],
          sp.prims.lxyz[3 * k + 1],
          sp.prims.lxyz[3 * k + 2]);
    }

    int32_t addRc = aim_mc_state_add_species_gto(
        mc,
        sp.symbol.c_str(),
        sp.massMe,
        sp.charge,
        sp.spin,
        stats,
        sp.nParticles,
        sp.prims.nPrimitives,
        sp.primCentersBohr.data(),
        primTypes.data(),
        sp.prims.exponents.data(),
        sp.nOrb,
        sp.nOrb > 0 ? sp.orbOcc.data() : nullptr,
        sp.nOrb > 0 ? sp.orbCoeffs.data() : nullptr,
        (sp.nOrb == 0 && !sp.primRDM1.empty()) ? sp.primRDM1.data() : nullptr);
    if (addRc != AIM_OK) {
      ok = false;
      break;
    }

    if (sp.hasEa2RDM && !sp.gammaEa.empty()) {
      int32_t eaRc = aim_mc_state_set_species_ea_2rdm(
          mc, static_cast<int32_t>(sIdx), sp.eaNEOrb, sp.eaNSpOrb, sp.gammaEa.data());
      if (eaRc != AIM_OK) {
        ok = false;
        break;
      }
    }
  }

  if (ok) {
    aim_cp_search_options cpOpts{};
    aim_basin_flow_options flowOpts{};
    int32_t maxBasins = std::max<int32_t>(32, snap.nAtoms * 4 + 8);
    std::vector<aim_mc_basin_result> basins(static_cast<size_t>(maxBasins));
    aim_mc_report mcRep{};
    int32_t intRc = aim_mc_integrate_basins(
        ctx, mc, &cpOpts, &flowOpts, maxBasins, basins.data(), &mcRep);
    if (intRc != AIM_OK && intRc != AIM_ERR_CONVERGE) {
      ok = false;
    } else if (reportOut) {
      reportOut->nBasins = mcRep.n_basins;
      reportOut->nUnconvergedBasins = mcRep.n_unconverged_basins;
      reportOut->nSpecies = mcRep.n_species;
      reportOut->sumGammaN = mcRep.sum_Gamma_N;
      reportOut->refGammaN = mcRep.ref_Gamma_N;
      reportOut->closureResidualGammaN = mcRep.closure_residual_Gamma_N;
      reportOut->basins.clear();
      int32_t nOut = std::min(mcRep.n_basins, maxBasins);
      reportOut->basins.reserve(static_cast<size_t>(nOut));
      for (int32_t b = 0; b < nOut; ++b) {
        DirectMcBasinSummary bs;
        bs.attractorIndex = basins[b].attractor_index;
        bs.atomIndex = basins[b].atom_index;
        bs.converged = (basins[b].converged != 0);
        bs.attractorXYZ = {basins[b].attractor_xyz[0],
                           basins[b].attractor_xyz[1],
                           basins[b].attractor_xyz[2]};
        bs.gammaN = basins[b].Gamma_N;
        bs.volume = basins[b].volume;
        bs.gMc = basins[b].G_mc;
        bs.kMc = basins[b].K_mc;
        bs.lMc = basins[b].L_mc;
        for (int32_t s = 0; s < basins[b].n_species && s < AIM_MC_MAX_SPECIES; ++s) {
          DirectMcSpeciesSummary ss;
          ss.symbol = basins[b].species[s].symbol;
          ss.integratedN = basins[b].species[s].N_s;
          ss.integratedG = basins[b].species[s].G_s;
          ss.integratedK = basins[b].species[s].K_s;
          ss.integratedL = basins[b].species[s].L_s;
          bs.species.push_back(std::move(ss));
        }
        reportOut->basins.push_back(std::move(bs));
      }
    }
  }

  aim_mc_state_destroy(mc);
  if (ewfn) aim_wfn_destroy(ewfn);
  if (edens4c) aim_wfx_4c_density_destroy(edens4c);
  aim_ctx_destroy(ctx);
  return ok;
#else
  (void)snap;
  (void)nThreads;
  (void)reportOut;
  (void)wfxPath4c;
  return false;
#endif
}

} // namespace aim
} // namespace ChronusQ
