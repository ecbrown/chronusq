/*
 *  This file is part of the Chronus Quantum (ChronusQ) software package
 *
 *  Copyright (C) 2014-2026 Li Research Group (University of Washington)
 *  Copyright (C) 2026 Eric C. Brown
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
 */
#pragma once

/*
 * Description of the native two-electron operator, its approximation, and the native energy of an
 * exported state, in the terms AIM-WFX-3.0 uses. A consumer that evaluates "the same operator"
 * needs the integral classes, any approximation used to construct them, and the reported energy
 * decomposition when that decomposition is established.
 */

#include <aim/aim_export.hpp>
#include <basisset/basisset_def.hpp>
#include <hamiltonianoptions.hpp>
#include <particleintegrals/twopints.hpp>
#include <particleintegrals/twopints/incore4indexreleri.hpp>
#include <particleintegrals/twopints/incoreritpi.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ChronusQ::aim {

/* Label written to <Relativistic Hamiltonian>, and the integral-class record that goes with it. */
struct FourComponentOperator {
  std::string label;
  NativeOperatorRecord record;
};

/* The label ChronusQ has always written: it looks at the Gaunt and gauge terms only. */
inline std::string legacyFourComponentLabel(const HamiltonianOptions &h) {
  if (h.SpinFree && !h.BareCoulomb &&
      (h.DiracCoulomb || h.DiracCoulombSSSS || h.Gaunt || h.Gauge))
    return "SF-DYALL";
  if (h.Gaunt && h.Gauge) return "4C-DCB";
  if (h.Gaunt) return "4C-DCG";
  return "4C-DC";
}

/* True when the one-electron operator of a four-component reference is the spin-free Dirac operator:
 * scalar-relativistic terms without the one-electron spin-orbit term. X2CTYPE=SPINFREE of a
 * four-component reference does exactly this (the parser keeps OneEScalarRelativity and clears
 * OneESpinOrbit, and then resets x2cType to OFF for every four-component reference, so no
 * x2cType test can see it). A nonrelativistic one-component deck has both flags clear and is not
 * this operator; call this for four-component references only. */
inline bool spinFreeFourComponentOneElectronOperator(const HamiltonianOptions &h) {
  return h.OneEScalarRelativity && !h.OneESpinOrbit;
}

/* Classify the two-electron operator of a four-component SCF.
 *
 * The record is exported only when the operator is exactly a union of the four classes AIM can
 * evaluate: (LL|LL) bare Coulomb always, (LL|SS) when Dirac-Coulomb is on, (SS|SS) when SSSS is on,
 * Gaunt when Gaunt is on (with the gauge term, Breit: label 4C-DCB), each in full (type All, no
 * three/two/one-center or atomic-mean-field approximation, unit scale), and the one-electron operator
 * is the full Dirac operator. Any other choice (a spin-free or spin-dependent part only, an
 * approximation, a scaled Gaunt or gauge term, a gauge term without Gaunt, no bare (LL|LL) term, a
 * non-default kinetic balance, one-center exchange, a spin-free one-electron operator) is not
 * expressible in the four flags, so no record is written and the label becomes 4C-OTHER (SF-DYALL for
 * the spin-free Dyall form): a consumer must not evaluate it as Dirac-Coulomb. Kohn-Sham states keep
 * the legacy label and carry no record because the exchange-correlation functional is not an integral
 * class, unless their one-electron operator is spin-free, which the legacy label cannot say. */
inline FourComponentOperator describeFourComponentOperator(const HamiltonianOptions &h) {
  FourComponentOperator op;
  op.label = legacyFourComponentLabel(h);

  if (h.dksType != DKS_TYPE::OFF) {
    op.record.withheldReason = "Kohn-Sham state: the exchange-correlation functional is not an integral class";
    if (spinFreeFourComponentOneElectronOperator(h)) {
      if (op.label != "SF-DYALL") op.label = "4C-OTHER";
      op.record.withheldReason += "; spin-free one-electron operator";
    }
    return op;
  }

  std::vector<std::string> inexact;
  auto partial = [](bool on, TYPE_4C type, APPROXIMATION_TYPE_4C approx, double scale) {
    return on && (type != TYPE_4C::All || approx != APPROXIMATION_TYPE_4C::None || scale != 1.0);
  };
  // ChronusQ derives SpinFree from the terms (all active two-electron terms are spin-free); with only
  // the bare Coulomb term it is true and the operator is still exact. A spin-free flag next to terms
  // that were not reduced to their spin-free part cannot come from an input deck and is not trusted.
  if (h.SpinFree && (h.DiracCoulomb || h.DiracCoulombSSSS || h.Gaunt || h.Gauge))
    inexact.push_back("spin-free option");
  // The one-electron operator is not an integral class of the pair interaction, but it is part of what
  // the label claims: a deck with X2CTYPE=SPINFREE and full two-electron terms is not Dirac-Coulomb.
  if (spinFreeFourComponentOneElectronOperator(h)) inexact.push_back("spin-free one-electron operator");
  if (!h.BareCoulomb) inexact.push_back("no bare (LL|LL) term");
  if (partial(h.DiracCoulomb, h.DiracCoulombType, h.DiracCoulombApproximationType, 1.0))
    inexact.push_back("partial or approximated (LL|SS)");
  if (partial(h.DiracCoulombSSSS, h.SSSSType, h.SSSSApproximationType, 1.0))
    inexact.push_back("partial or approximated (SS|SS)");
  if (partial(h.Gaunt, h.GauntType, h.GauntApproximationType, h.GauntScale))
    inexact.push_back("partial, approximated or scaled Gaunt");
  if (partial(h.Gauge, h.GaugeType, h.GaugeApproximationType, h.GaugeScale))
    inexact.push_back("partial, approximated or scaled gauge");
  if (h.Gauge && !h.Gaunt) inexact.push_back("gauge term without Gaunt");
  if (h.kineticBalance != RKBPauli) inexact.push_back("kinetic balance other than RKB-Pauli");
  if (h.oneCenterK) inexact.push_back("one-center exchange");

  if (!inexact.empty()) {
    if (op.label != "SF-DYALL") op.label = "4C-OTHER";
    for (size_t i = 0; i < inexact.size(); ++i) {
      if (i) op.record.withheldReason += "; ";
      op.record.withheldReason += inexact[i];
    }
    return op;
  }

  op.record.present = true;
  op.record.classes = {1, h.DiracCoulomb ? 1 : 0, h.DiracCoulombSSSS ? 1 : 0, h.Gaunt ? 1 : 0};
  op.record.smallSmallModel = "NONE";
  return op;
}

void attachNative4cOperatorMetadata(WavefunctionSnapshot &snap);

/* True when the two-electron integrals the SCF contracted are resolution-of-identity or Cholesky
 * approximations, so that an evaluation with exact integrals cannot reproduce the native energy.
 * For the four-component integral set the (LL|LL), (LL|SS) and (SS|SS) classes are looked at
 * separately. Complex integrals (GIAO) have no approximate form. */
template <typename IntsT>
bool usesApproximateTwoElectronIntegrals(const std::shared_ptr<TwoPInts<IntsT>> &tpi) {
  if constexpr (std::is_same_v<IntsT, double>) {
    if (!tpi) return false;
    if (std::dynamic_pointer_cast<InCoreRITPI<double>>(tpi)) return true;
    if (const auto rel = std::dynamic_pointer_cast<InCoreRelERI<double>>(tpi)) {
      if (std::dynamic_pointer_cast<InCoreRITPI<double>>(rel->LLLL_term())) return true;
      if (std::dynamic_pointer_cast<IncoreDCRITPIList<double>>(rel->DC_terms())) return true;
      if (std::dynamic_pointer_cast<IncoreSSSSRITPIList<double>>(rel->SSSS_terms())) return true;
    }
  }
  return false;
}

inline std::string choleskyApproximationMethod(CHOLESKY_ALG algorithm) {
  switch (algorithm) {
    case CHOLESKY_ALG::TRADITIONAL: return "CD_TRADITIONAL";
    case CHOLESKY_ALG::DYNAMIC_ALL: return "CD_DYNAMIC_ALL";
    case CHOLESKY_ALG::SPAN_FACTOR: return "CD_SPAN_FACTOR";
    case CHOLESKY_ALG::SPAN_FACTOR_REUSE: return "CD_SPAN_FACTOR_REUSE";
    case CHOLESKY_ALG::DYNAMIC_ERI: return "CD_DYNAMIC_ERI";
    case CHOLESKY_ALG::READ_PIVOTS: return "CD_READ_PIVOTS";
  }
  return {};
}

inline void appendTwoElectronApproximation(
    const std::shared_ptr<TwoPInts<double>> &tpi,
    std::vector<TwoElectronApproximationRecord> &records,
    std::vector<const void *> &seen) {
  if (!tpi || std::find(seen.begin(), seen.end(), tpi.get()) != seen.end()) return;

  TwoElectronApproximationRecord record;
  if (const auto cd = std::dynamic_pointer_cast<InCoreCholeskyRIERI<double>>(tpi)) {
    record.method = choleskyApproximationMethod(cd->algorithm());
    record.auxiliaryBasis = "NONE";
    /* The decomposition threshold (RI/THRESHOLD) and the pivot pair functions it kept are what
     * define this operator; both are facts of the object. */
    record.auxiliaryKind = "PAIR_PRODUCTS";
    if (std::isfinite(cd->tau()) && cd->tau() > 0.0) record.threshold = cd->tau();
    if (cd->nRIBasis() > 0u) record.auxiliaryCount = static_cast<int64_t>(cd->nRIBasis());
    seen.push_back(tpi.get());
    records.push_back(std::move(record));
    return;
  }
  if (const auto df = std::dynamic_pointer_cast<InCoreAuxBasisRIERI<double>>(tpi)) {
    record.method = "DF";
    record.robust = 1; // InCoreAuxBasisRIERI constructs the Coulomb two-center metric.
    if (const auto basis = df->auxbasisSet()) {
      const std::string &name = basis->basisName;
      if (name.size() < 96u && name.find_first_of("\r\n") == std::string::npos)
        record.auxiliaryBasis = name;
    }
    record.auxiliaryKind = "SHELLS";
    if (df->nRIBasis() > 0u) record.auxiliaryCount = static_cast<int64_t>(df->nRIBasis());
    seen.push_back(tpi.get());
    records.push_back(std::move(record));
    return;
  }
  if (std::dynamic_pointer_cast<InCoreRITPI<double>>(tpi)) {
    // The RI base class proves an approximation but does not establish its variant or auxiliary set.
    seen.push_back(tpi.get());
    records.push_back(std::move(record));
  }
}

/* Describe only runtime facts carried by the concrete integral object: the method, the auxiliary
 * basis, the auxiliary functions kept and the decomposition threshold. The one tensor serves the
 * Coulomb and the exchange contraction, so there is one record and no Coulomb/exchange split. */
template <typename IntsT>
std::vector<TwoElectronApproximationRecord> describeTwoElectronApproximations(
    const std::shared_ptr<TwoPInts<IntsT>> &tpi) {
  std::vector<TwoElectronApproximationRecord> records;
  if constexpr (std::is_same_v<IntsT, double>) {
    std::vector<const void *> seen;
    if (const auto rel = std::dynamic_pointer_cast<InCoreRelERI<double>>(tpi)) {
      appendTwoElectronApproximation(rel->LLLL_term(), records, seen);
      if (const auto dc = std::dynamic_pointer_cast<IncoreDCRITPIList<double>>(rel->DC_terms()))
        appendTwoElectronApproximation(dc->LLLL_term(), records, seen);
      if (const auto ssss = std::dynamic_pointer_cast<IncoreSSSSRITPIList<double>>(rel->SSSS_terms()))
        if (const auto dc = ssss->DC_term()) appendTwoElectronApproximation(dc->LLLL_term(), records, seen);
    } else {
      appendTwoElectronApproximation(tpi, records, seen);
    }
    // Keep an empty declaration if a runtime RI subclass is detected by the boolean guard above
    // but does not expose a concrete method or auxiliary basis through the current schema.
    if (records.empty() && usesApproximateTwoElectronIntegrals(tpi)) {
      TwoElectronApproximationRecord record;
      records.push_back(std::move(record));
    }
  }
  return records;
}

/* Refresh the state-level provenance from the TPI object that supplies the exported state's
 * reference operator. Correlated exporters call this at their own manifest boundary instead of
 * relying on the preceding reference-SCF export having populated the snapshot as a side effect. */
template <typename IntsT>
void recordTwoElectronApproximationProvenance(
    WavefunctionSnapshot &snap, const std::shared_ptr<TwoPInts<IntsT>> &tpi) {
  snap.twoElectronApproximations = describeTwoElectronApproximations(tpi);
}

template <typename IntsT>
void withholdCorrelatedEnergyManifest(
    WavefunctionSnapshot &snap, const std::shared_ptr<TwoPInts<IntsT>> &tpi,
    const std::string &reason) {
  recordTwoElectronApproximationProvenance(snap, tpi);
  snap.nativeEnergy = NativeEnergyManifest{};
  snap.nativeEnergy.withheldReason = reason;
}

/* Why the one-electron operator of this SCF is not kinetic energy plus nuclear attraction (what a
 * consumer evaluating the one-electron energy assumes), or an empty string when it is. An X2C operator
 * that the export names (<AIM One-Electron Operator>) is not a reason to withhold the manifest: the
 * consumer reads the operator and leaves the one-electron term it cannot evaluate unresolved by name. */
inline std::string nonStandardOneElectronOperator(const HamiltonianOptions &h, bool x2cDeclared = false) {
  if (h.x2cType != X2C_TYPE::OFF && !x2cDeclared) return "X2C one-electron operator";
  if (h.PerturbativeScalarRelativity) return "perturbative scalar-relativistic one-electron correction";
  if (h.PerturbativeSpinOrbit) return "perturbative spin-orbit one-electron correction";
  return {};
}

inline const char *snsoDeclarationToken(SNSO_TYPE type) {
  switch (type) {
    case SNSO_TYPE::BOETTGER: return "SNSO_BOETTGER";
    case SNSO_TYPE::DC: return "SNSO_DC";
    case SNSO_TYPE::DCB: return "SNSO_DCB";
    case SNSO_TYPE::ROW_DEP_DCB: return "SNSO_ROW_DEP_DCB";
  }
  return nullptr;
}

/* <AIM One-Electron Operator> (CONVENTIONS 4.11.15): the X2C one-electron operator of a two-component
 * SCF, named by what the SCF used. X2CTYPE=ONEE decouples the one-electron Dirac matrix (no
 * two-electron picture change: the two-electron operator is the bare Coulomb operator over the
 * large-component AO basis) and the rest mass is subtracted (X2C::computeOneEX2C removes 2 m c^2
 * from the small-small block). The decoupling is one global picture change (FULL) or atom-local
 * corrections added to the nonrelativistic molecular Hamiltonian (ALH, ALU, DLH, DLU), which have no
 * global picture-change matrix. The spin-orbit part is screened by SNSO (an empirical, non-unitary
 * scaling of its matrix elements) or kept in full. GLOBAL_PICTURE_CHANGE is 1 only when one global
 * pair of picture-change matrices reproduces the operator: neither an atom-local scheme nor an SNSO
 * scaling does.
 *
 * Variants this declaration cannot state completely are not declared, with the reason: the
 * mean-field X2C of X2CTYPE=FOCK, a spin-free operator (no spin-orbit term to screen or keep), and
 * the X2C operator of a one-component reference, whose export carries no Hamiltonian label for a
 * reader to find the operator by. */
inline OneElectronOperatorRecord describeX2COneElectronOperator(
    const HamiltonianOptions &h, int nC, const std::string &nuclearChargeModel, double speedOfLight) {
  OneElectronOperatorRecord record;
  auto withhold = [&record](const std::string &why) {
    record.present = false;
    record.body.clear();
    record.withheldReason = why;
    return record;
  };
  if (h.x2cType == X2C_TYPE::OFF) return record;
  if (nC != 2)
    return withhold("X2C one-electron operator of a one-component reference: no declaration a reader can find");
  if (h.x2cType != X2C_TYPE::ONEE)
    return withhold("X2C variant other than the one-electron decoupling (X2CTYPE=FOCK): not declared");
  if (!h.OneEScalarRelativity || !h.OneESpinOrbit)
    return withhold("spin-free X2C one-electron operator: not declared");
  if (h.AtomicMeanField) return withhold("atomic mean-field spin-orbit scaling: not declared");
  if (nuclearChargeModel != "POINT" && nuclearChargeModel != "GAUSSIAN")
    return withhold("nuclear charge model not established");
  if (!std::isfinite(speedOfLight) || !(speedOfLight > 0.0)) return withhold("speed of light not established");
  const char *screening = h.SNSO ? snsoDeclarationToken(h.snsoType) : "NONE";
  if (!screening) return withhold("spin-orbit screening not established");

  const std::string decoupling = h.AtomicX2C ? h.AtomicX2CType.toString() : "FULL";
  const bool globalPictureChange = !h.AtomicX2C && !h.SNSO;
  char c[64];
  std::snprintf(c, sizeof(c), "%.17e", speedOfLight);
  record.present = true;
  record.body = "VERSION 1\nKIND X2C_ONE_ELECTRON\nDECOUPLING " + decoupling +
      "\nGLOBAL_PICTURE_CHANGE " + (globalPictureChange ? "1" : "0") +
      "\nSPIN_ORBIT_SCREENING " + screening + "\nNUCLEAR_MODEL " + nuclearChargeModel +
      "\nC_AU " + c + "\nREST_MASS_SUBTRACTED 1\nTWO_ELECTRON_OPERATOR NONRELATIVISTIC_COULOMB"
      "\nTWO_ELECTRON_PICTURE_CHANGE NONE\nOPERATOR_MATCH HOST_DECLARED\nCOMPLETE 1";
  return record;
}

/* Why the one-electron energy of a four-component state cannot be checked against the Dirac one-electron
 * operator AIM evaluates, or an empty string when it can. Not part of nonStandardOneElectronOperator,
 * whose reason is worded for the nonrelativistic kinetic plus nuclear-attraction operator and which
 * has no way to tell a one-component deck from a four-component one. */
inline std::string nonStandardFourComponentOneElectronOperator(const HamiltonianOptions &h) {
  if (spinFreeFourComponentOneElectronOperator(h))
    return "spin-free one-electron operator (X2CTYPE=SPINFREE): not the full Dirac one-electron operator";
  return {};
}

/* Longest names and texts AIM-WFX-3.0 readers keep. */
inline constexpr size_t kNativeTermNameMax = 31;
inline constexpr size_t kNativeStateMax = 31;
inline constexpr size_t kNativeIdentityMax = 255;
inline constexpr size_t kNativeTermsMax = 32;

/* Build the manifest of a state from its terms (everything but the total). The manifest is present
 * only if the terms are finite, correctly named, fit AIM's limits and add up to the reported total;
 * otherwise withheldReason says what failed, and nothing is written. */
inline NativeEnergyManifest makeNativeEnergyManifest(
    const std::string &state, const std::vector<NativeEnergyTerm> &parts, double reportedTotal) {
  NativeEnergyManifest m;
  auto fail = [&m](const std::string &why) { m.present = false; m.withheldReason = why; return m; };

  if (state.empty() || state.size() > kNativeStateMax ||
      std::any_of(state.begin(), state.end(), [](unsigned char c) { return std::isspace(c); }))
    return fail("invalid state label");
  if (!std::isfinite(reportedTotal)) return fail("reported total energy is not finite");
  if (parts.empty() || parts.size() + 1u > kNativeTermsMax) return fail("unsupported number of energy terms");

  double sum = 0.0;
  std::string identity = "total = ";
  for (size_t i = 0; i < parts.size(); ++i) {
    const auto &t = parts[i];
    if (t.name.empty() || t.name.size() > kNativeTermNameMax || t.name == "total" ||
        t.name == "STATE" || t.name == "IDENTITY" ||
        std::any_of(t.name.begin(), t.name.end(), [](unsigned char c) { return std::isspace(c); }))
      return fail("invalid energy term name '" + t.name + "'");
    if (!std::isfinite(t.value)) return fail("energy term " + t.name + " is not finite");
    sum += t.value;
    if (i) identity += " + ";
    identity += t.name;
  }
  if (identity.size() > kNativeIdentityMax) return fail("energy identity is too long");
  if (std::abs(sum - reportedTotal) > 1.0e-10 * std::max(1.0, std::abs(reportedTotal)))
    return fail("the energy terms do not add up to the reported total energy");

  m.present = true;
  m.state = state;
  m.identity = identity;
  m.terms.push_back({"total", reportedTotal});
  for (const auto &t : parts) m.terms.push_back(t);
  return m;
}

} // namespace ChronusQ::aim
