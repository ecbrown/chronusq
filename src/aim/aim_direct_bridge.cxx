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

#ifdef CQ_ENABLE_AIM_DIRECT
#include "aim.h"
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
#endif

namespace ChronusQ {
namespace aim {

bool runDirectAimAnalysis(
    const std::string &inH5Path,
    const std::string &outH5Path,
    const std::string &outWfxPath,
    int32_t iqaMode,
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
  int32_t rc = aim_h5_run_project(
      ctx, outH5Path.c_str(), iqaMode, populateInts, &nCps, &nAtoms);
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
  (void)iqaMode;
  (void)populateInts;
  (void)nThreads;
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
    edens4c = aim_wfx_4c_density_load_state(wfxPath4c.c_str(), 1, "SCF", &status);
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
    const bool hasDeterminantPair = !snap.isSpinor && !snap.isKSDFT &&
                                    !snap.pairUnavailable &&
                                    snap.twoRDMs.empty();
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

    if (loadDeterminantFromWfx) {
      /* The WFX carries Alpha/Beta orbital labels that the raw-primitive
       * constructor does not. Its loader builds exact RHF and UHF determinant
       * pairs. */
      ewfn = aim_wfn_load_wfx(wfxPath4c.c_str(), &status);
      int32_t xcTier = AIM_XC_UNAVAILABLE;
      if (!ewfn || status != AIM_OK ||
          aim_wfn_xc_info(ewfn, &xcTier, nullptr, nullptr) != AIM_OK ||
          xcTier != AIM_XC_HF_EXCHANGE) {
        ok = false;
      }
    } else {
      const double *rdm1Opt = nullptr;
      size_t nMO2 = 0;
      if (static_cast<size_t>(snap.nMO) <=
          std::numeric_limits<size_t>::max() / static_cast<size_t>(snap.nMO)) {
        nMO2 = static_cast<size_t>(snap.nMO) * static_cast<size_t>(snap.nMO);
        const auto r1It = std::find_if(
            snap.oneRDMs.begin(), snap.oneRDMs.end(),
            [](const RDM1Block &block) { return block.stateIndex0 == 0; });
        if (r1It != snap.oneRDMs.end() && r1It->dimension == snap.nMO &&
            r1It->re.size() == nMO2) {
          bool validRdm1 = r1It->im.empty() || r1It->im.size() == nMO2;
          for (double x : r1It->re) {
            if (!std::isfinite(x)) {
              validRdm1 = false;
              break;
            }
          }
          for (double x : r1It->im) {
            if (!std::isfinite(x) || std::abs(x) > 1.0e-13) {
              validRdm1 = false;
              break;
            }
          }
          if (validRdm1)
            rdm1Opt = r1It->re.data();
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
          snap.largePrims.exponents.data(), snap.nMO,
          snap.moOcc.empty() ? nullptr : snap.moOcc.data(),
          snap.moPrimRe.empty() ? nullptr : snap.moPrimRe.data(), rdm1Opt,
          closedShellDeterminant ? 1 : 0, &orthoErr, &permRepaired, &status);
      if (!ewfn || status != AIM_OK) {
        ok = false;
      } else {
        if (!snap.twoRDMs.empty()) {
          const size_t nActSize = snap.activeIndices0.size();
          const auto r2It = std::find_if(
              snap.twoRDMs.begin(), snap.twoRDMs.end(),
              [](const RDM2Block &block) { return block.stateIndex0 == 0; });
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
          bool validActive =
              nActSize > 0 &&
              nActSize <=
                  static_cast<size_t>(std::numeric_limits<int32_t>::max()) &&
              nActSize == static_cast<size_t>(snap.nActive) &&
              nActSize <= std::numeric_limits<size_t>::max() / nActSize;
          if (validActive) {
            nAct2 = nActSize * nActSize;
            validActive = nAct2 <= std::numeric_limits<size_t>::max() / nAct2;
          }
          if (validActive)
            nAct4 = nAct2 * nAct2;
          if (!validActive || r2It == snap.twoRDMs.end() ||
              r2It->nActive != static_cast<int32_t>(nActSize) ||
              r2It->re.size() != nAct4 ||
              (!r2It->im.empty() && r2It->im.size() != nAct4) ||
              !rdm2ImagIsZero || !rdm1Opt || nMO2 == 0) {
            ok = false;
          } else {
            const int32_t nAct = static_cast<int32_t>(nActSize);
            std::vector<int32_t> inactIdx;
            std::vector<uint8_t> seen(static_cast<size_t>(snap.nMO), 0u);
            for (int32_t mo : snap.activeIndices0) {
              if (mo < 0 || mo >= snap.nMO ||
                  seen[static_cast<size_t>(mo)] != 0u) {
                ok = false;
                break;
              }
              seen[static_cast<size_t>(mo)] = 1u;
            }
            for (int32_t p = 0; ok && p < snap.nMO; ++p) {
              if (seen[static_cast<size_t>(p)] == 0u &&
                  p < static_cast<int32_t>(snap.moOcc.size()) &&
                  snap.moOcc[p] > 1.5)
                inactIdx.push_back(p);
            }
            std::vector<double> rdm1Act(nAct2, 0.0);
            if (ok) {
              for (int32_t i = 0; i < nAct; ++i) {
                for (int32_t j = 0; j < nAct; ++j) {
                  const size_t row =
                      static_cast<size_t>(snap.activeIndices0[i]);
                  const size_t col =
                      static_cast<size_t>(snap.activeIndices0[j]);
                  rdm1Act[static_cast<size_t>(i) * nAct + j] =
                      rdm1Opt[row * snap.nMO + col];
                }
              }
              for (double x : r2It->re) {
                if (!std::isfinite(x)) {
                  ok = false;
                  break;
                }
              }
            }
            if (ok) {
              const int32_t rdmRc = aim_wfn_set_active_2rdm(
                  ewfn, static_cast<int32_t>(inactIdx.size()),
                  inactIdx.empty() ? nullptr : inactIdx.data(), nAct,
                  snap.activeIndices0.data(), snap.moPrimRe.data(),
                  rdm1Act.data(), r2It->re.data());
              if (rdmRc != AIM_OK)
                ok = false;
            }
          }
        }
      }
    }
    if (ok && ewfn && hasDeterminantPair && !loadDeterminantFromWfx) {
      int32_t xcTier = AIM_XC_UNAVAILABLE;
      if (!closedShellDeterminant ||
          aim_wfn_xc_info(ewfn, &xcTier, nullptr, nullptr) != AIM_OK ||
          xcTier != AIM_XC_HF_EXCHANGE) {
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
