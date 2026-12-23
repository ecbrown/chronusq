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
#include <aim/aim_xc_definition.hpp>

#include <dft.hpp>
#include <gauxcutils.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <sstream>

namespace ChronusQ {
namespace aim {

namespace {

/* ---------------------------------------------------------------------------------------------
 * Probe points: (rho_alpha, rho_beta, sigma_aa, sigma_ab, sigma_bb) built from gradient vectors, so
 * that sigma_ab^2 <= sigma_aa sigma_bb holds. All densities lie far above the screening thresholds of
 * libxc and of the builtin kernels; the set has closed-shell and spin-polarised points, small and
 * large densities and gradients.
 * ------------------------------------------------------------------------------------------- */
struct Probes {
  std::vector<double> rho;   // [2 n]
  std::vector<double> sigma; // [3 n]
  std::vector<char> closedShell;
  std::size_t n = 0;
};

Probes makeProbes() {
  struct G { double ra, rb; double ga[3], gb[3]; };
  static const G table[] = {
    {0.300, 0.300, { 0.120, -0.050,  0.200}, { 0.120, -0.050,  0.200}},
    {0.450, 0.120, { 0.200,  0.050, -0.100}, {-0.040,  0.080,  0.010}},
    {0.040, 0.025, { 0.010,  0.020,  0.000}, { 0.010, -0.010,  0.000}},
    {1.200, 1.200, { 0.300,  0.000,  0.100}, { 0.300,  0.000,  0.100}},
    {0.900, 0.350, { 0.500, -0.300,  0.200}, { 0.100,  0.100, -0.200}},
    {0.070, 0.070, { 0.002,  0.000,  0.000}, { 0.002,  0.000,  0.000}},
    {0.180, 0.020, { 0.050,  0.000,  0.000}, { 0.000,  0.003,  0.000}},
    {0.008, 0.006, { 0.004,  0.001,  0.000}, { 0.003, -0.002,  0.001}},
  };
  Probes p;
  p.n = sizeof(table) / sizeof(table[0]);
  for (const G &g : table) {
    p.rho.push_back(g.ra);
    p.rho.push_back(g.rb);
    double saa = 0.0, sab = 0.0, sbb = 0.0;
    for (int k = 0; k < 3; ++k) {
      saa += g.ga[k] * g.ga[k];
      sab += g.ga[k] * g.gb[k];
      sbb += g.gb[k] * g.gb[k];
    }
    p.sigma.push_back(saa);
    p.sigma.push_back(sab);
    p.sigma.push_back(sbb);
    p.closedShell.push_back(g.ra == g.rb && saa == sbb && saa == sab ? 1 : 0);
  }
  return p;
}

/* relative difference with a floor against a vanishing denominator */
double relDiff(double a, double b) {
  const double scale = std::max(std::max(std::fabs(a), std::fabs(b)), 1.0e-300);
  return std::fabs(a - b) / scale;
}

/* worst relative difference of two energy-per-particle arrays */
double worstRelDiff(const std::vector<double> &a, const std::vector<double> &b,
                    const std::vector<char> *mask = nullptr) {
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
    if (mask && !(*mask)[i]) continue;
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
    worst = std::max(worst, relDiff(a[i], b[i]));
  }
  return worst;
}

std::string sci(double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.3e", v);
  return buf;
}

/* Text for a one-line field: no markup characters, no line break, no control character, bounded. */
std::string cleanText(const std::string &in, std::size_t cap) {
  std::string out;
  for (unsigned char c : in) {
    if (c == '<' || c == '>' || c == '\n' || c == '\r' || c == '\t' || c < 0x20 || c >= 0x7f) c = ' ';
    if (c == ' ' && (out.empty() || out.back() == ' ')) continue;
    out.push_back(static_cast<char>(c));
  }
  while (!out.empty() && out.back() == ' ') out.pop_back();
  if (out.size() > cap) out.resize(cap);
  return out;
}

/* ---------------------------------------------------------------------------------------------
 * libxc: expansion of a functional number into leaf functionals and evaluation of a leaf.
 * ------------------------------------------------------------------------------------------- */
struct Leaf {
  int number = 0;
  double coefficient = 0.0;
};

/* RAII around an initialised polarised libxc functional */
class LibxcHandle {
 public:
  LibxcHandle() = default;
  LibxcHandle(const LibxcHandle &) = delete;
  LibxcHandle &operator=(const LibxcHandle &) = delete;
  ~LibxcHandle() { if (ok_) xc_func_end(&f_); }
  bool init(int number) { ok_ = xc_func_init(&f_, number, XC_POLARIZED) == 0; return ok_; }
  const xc_func_type *get() const { return &f_; }
  xc_func_type *get() { return &f_; }
 private:
  xc_func_type f_{};
  bool ok_ = false;
};

/* Expands a libxc functional into its leaves (xc_aux_func_ids / xc_aux_func_weights, recursively) with
 * the weights multiplied. A mixture is never evaluated as a mixture here. */
bool expandLibxc(int number, double scale, std::vector<Leaf> &leaves, std::string &why, int depth = 0) {
  if (depth > 4) { why = "libxc functional mixtures nested too deeply"; return false; }
  LibxcHandle h;
  if (!h.init(number)) { why = "libxc does not know functional number " + std::to_string(number); return false; }
  const int naux = xc_num_aux_funcs(h.get());
  if (naux <= 0) {
    leaves.push_back({number, scale});
    return true;
  }
  std::vector<int> ids(static_cast<std::size_t>(naux));
  std::vector<double> weights(static_cast<std::size_t>(naux));
  xc_aux_func_ids(h.get(), ids.data());
  xc_aux_func_weights(h.get(), weights.data());
  for (int i = 0; i < naux; ++i)
    if (!expandLibxc(ids[static_cast<std::size_t>(i)], scale * weights[static_cast<std::size_t>(i)], leaves, why, depth + 1))
      return false;
  return true;
}

/* energy per particle of one libxc leaf at the probes (polarised input) */
bool libxcEps(int number, const Probes &p, std::vector<double> &eps, std::string &why) {
  LibxcHandle h;
  if (!h.init(number)) { why = "libxc does not know functional number " + std::to_string(number); return false; }
  eps.assign(p.n, 0.0);
  const int family = xc_func_info_get_family(h.get()->info);
  if (family == XC_FAMILY_LDA || family == XC_FAMILY_HYB_LDA) {
    xc_lda_exc(h.get(), p.n, p.rho.data(), eps.data());
  } else if (family == XC_FAMILY_GGA || family == XC_FAMILY_HYB_GGA) {
    xc_gga_exc(h.get(), p.n, p.rho.data(), p.sigma.data(), eps.data());
  } else {
    why = "libxc functional " + std::to_string(number) + " is not an LDA or GGA";
    return false;
  }
  return true;
}

/* "XC_" + the libxc name in upper case, for example XC_GGA_X_B88 */
std::string libxcDisplayName(int number) {
  char *raw = xc_functional_get_name(number);
  std::string name = raw ? raw : "";
  std::free(raw);
  if (name.empty()) return {};
  for (char &c : name) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return "XC_" + name;
}

/* The keyword of the functional inside a SCF reference name such as RB3LYP, UBLYP or X2C-B3LYP: the
 * longest input keyword that ends the name; the whole name when none does. */
std::string keywordOf(const std::string &shortName) {
  static const char *const keywords[] = {
    "SLATER", "B88", "LSDA", "SVWN5", "BLYP", "PBEXPBEC", "PBE", "B3LYP", "B3PW91", "PBE0",
    "BHANDHLYP", "BHANDH", "CAMB3LYP", "HSE06", "LRCWPBE", "LCWPBE", "WB97", "WB97X", "LDA", "PW91",
    "CUSTOM"};
  std::string best;
  for (const char *k : keywords) {
    const std::string kw = k;
    if (shortName.size() >= kw.size() &&
        shortName.compare(shortName.size() - kw.size(), kw.size(), kw) == 0 && kw.size() > best.size())
      best = kw;
  }
  return best.empty() ? shortName : best;
}

/* ---------------------------------------------------------------------------------------------
 * In-house engine: the libxc functionals of ks->functionals.
 * ------------------------------------------------------------------------------------------- */
XCFunctionalDefinition describeInHouse(const XCDefinitionSource &src) {
  XCFunctionalDefinition def;
  const auto &functionals = *src.functionals;
  if (functionals.empty()) {
    def.withheldReason = "the Kohn-Sham object holds no libxc functional";
    return def;
  }
  def.evaluator = std::string("libxc ") + xc_version_string();
  def.name = keywordOf(src.shortName);

  std::vector<Leaf> leaves;
  std::string why;
  for (const auto &fn : functionals) {
    if (!fn) { def.withheldReason = "a null functional object in the Kohn-Sham list"; return def; }
    const int number = fn->libxcNumber();
    if (number <= 0) {
      def.withheldReason = "a functional object that wraps no libxc functional (an EPC kernel)";
      return def;
    }
    if (!expandLibxc(number, 1.0, leaves, why)) { def.withheldReason = why; return def; }
  }
  // the exact-exchange fraction exactly as KohnSham::formFock takes it, and no range separation
  def.exactExchange = {functionals.back()->xHFX, 0.0, 0.0};
  {
    LibxcHandle last;
    if (!last.init(functionals.back()->libxcNumber())) {
      def.withheldReason = "libxc cannot re-initialise the last functional";
      return def;
    }
    double omega = 0.0, alpha = 0.0, beta = 0.0;
    xc_hyb_cam_coef(last.get(), &omega, &alpha, &beta);
    if (omega != 0.0 || beta != 0.0) {
      def.withheldReason = "a range-separated libxc functional in the in-house engine, which uses only its global coefficient";
      return def;
    }
    if (relDiff(alpha, functionals.back()->xHFX) > 1.0e-14 && !(alpha == 0.0 && functionals.back()->xHFX == 0.0)) {
      def.withheldReason = "the exact-exchange coefficient of the host object differs from libxc";
      return def;
    }
  }

  if (leaves.empty() || leaves.size() > kXCDefinitionMaxComponents) {
    def.withheldReason = "the functional expands to " + std::to_string(leaves.size()) + " components";
    return def;
  }

  // the check: the expansion against the live objects the SCF evaluated, at the probe points
  const Probes probes = makeProbes();
  std::vector<double> host(probes.n, 0.0), tmp(probes.n), vr(2 * probes.n), vs(3 * probes.n);
  for (const auto &fn : functionals) {
    if (fn->isGGA())
      fn->evalEXC_VXC(probes.n, const_cast<double *>(probes.rho.data()), const_cast<double *>(probes.sigma.data()),
                      tmp.data(), vr.data(), vs.data());
    else
      fn->evalEXC_VXC(probes.n, const_cast<double *>(probes.rho.data()), tmp.data(), vr.data());
    for (std::size_t i = 0; i < probes.n; ++i) host[i] += tmp[i];
  }
  std::vector<double> expanded(probes.n, 0.0), leaf;
  for (const Leaf &l : leaves) {
    if (!libxcEps(l.number, probes, leaf, why)) { def.withheldReason = why; return def; }
    for (std::size_t i = 0; i < probes.n; ++i) expanded[i] += l.coefficient * leaf[i];
  }
  const double worst = worstRelDiff(host, expanded);
  if (!(worst <= kXCDefinitionProbeTolerance)) {
    def.withheldReason = "the expanded definition differs from the evaluated functionals by " + sci(worst) +
                         " (relative) at the probe points";
    return def;
  }

  for (const Leaf &l : leaves) {
    XCDefinitionComponent c;
    c.libxcNumber = l.number;
    c.coefficient = l.coefficient;
    c.name = libxcDisplayName(l.number);
    if (c.name.empty() || c.name.find(' ') != std::string::npos) {
      def.withheldReason = "libxc gives no usable name for functional number " + std::to_string(l.number);
      return def;
    }
    def.components.push_back(std::move(c));
  }
  char grid[160];
  std::snprintf(grid, sizeof(grid),
                "in-house Becke-partitioned Euler-Maclaurin x Lebedev grid, %zu radial x %zu angular points per atom, screening %.1e",
                src.nRad, src.nAng, src.epsilon);
  def.quadrature = grid;
  def.present = true;
  return def;
}

/* ---------------------------------------------------------------------------------------------
 * GauXC engine: ExchCXX kernels. The integrator keeps no list of them, so the table below mirrors
 * ExchCXX functional_factory (src/xc_functional.cxx) for the functionals ChronusQ builds, and the
 * result is checked against an ExchCXX functional built the same way the SCF built its own.
 * ------------------------------------------------------------------------------------------- */
struct KernelTerm {
  ExchCXX::Kernel kernel;
  double weight;
};

struct KernelInfo {
  const char *hostName;    // ExchCXX kernel name
  const char *libxcName;   // libxc name of the kernel in the ExchCXX libxc backend; nullptr: none
};

/* ExchCXX Kernel -> name, and the libxc functional it stands for in the libxc backend of ExchCXX
 * (libxc_kernel_map in ExchCXX src/libxc.cxx) */
bool kernelInfo(ExchCXX::Kernel k, KernelInfo &out) {
  using K = ExchCXX::Kernel;
  switch (k) {
    case K::SlaterExchange:     out = {"SlaterExchange", "lda_x"}; return true;
    case K::VWN3:               out = {"VWN3", "lda_c_vwn_3"}; return true;
    case K::VWN5:               out = {"VWN5", "lda_c_vwn_rpa"}; return true;
    case K::VWN:                out = {"VWN", "lda_c_vwn"}; return true;
    case K::PW91_LDA:           out = {"PW91_LDA", "lda_c_pw"}; return true;
    case K::PZ81:               out = {"PZ81", "lda_c_pz"}; return true;
    case K::PBE_X:              out = {"PBE_X", "gga_x_pbe"}; return true;
    case K::PBE_C:              out = {"PBE_C", "gga_c_pbe"}; return true;
    case K::revPBE_X:           out = {"revPBE_X", "gga_x_pbe_r"}; return true;
    case K::B88:                out = {"B88", "gga_x_b88"}; return true;
    case K::LYP:                out = {"LYP", "gga_c_lyp"}; return true;
    case K::PW91_X:             out = {"PW91_X", "gga_x_pw91"}; return true;
    case K::PW91_C:             out = {"PW91_C", "gga_c_pw91"}; return true;
    case K::OPTX_X:             out = {"OPTX_X", "gga_x_optx"}; return true;
    case K::P86_C:              out = {"P86_C", "gga_c_p86"}; return true;
    case K::B97_D:              out = {"B97_D", "gga_xc_b97_d"}; return true;
    case K::ITYH_X:             out = {"ITYH_X", "gga_x_ityh"}; return true;
    case K::wPBEh_X_default0:   out = {"wPBEh_X_default0", "gga_x_wpbeh"}; return true;
    case K::wB97_XC:            out = {"wB97_XC", "hyb_gga_xc_wb97"}; return true;
    case K::wB97X_XC:           out = {"wB97X_XC", "hyb_gga_xc_wb97x"}; return true;
    // kernels of the builtin backend that the libxc backend does not have
    case K::ITYH_X_033:         out = {"ITYH_X_033", nullptr}; return true;
    case K::ITYH_X_015:         out = {"ITYH_X_015", nullptr}; return true;
    case K::HSE06_wPBEh_X:      out = {"HSE06_wPBEh_X", nullptr}; return true;
    case K::LCwPBE_wPBEh_X:     out = {"LCwPBE_wPBEh_X", nullptr}; return true;
    case K::LRCwPBE_HJS_PBE_X:  out = {"LRCwPBE_HJS_PBE_X", nullptr}; return true;
    default: return false;
  }
}

/* The kernel names of GAUXC/FUNCTIONAL (GauXCUtils::get_xckernel) */
bool customKernel(const std::string &name, ExchCXX::Kernel &out) {
  using K = ExchCXX::Kernel;
  if (name == "PBE_X") out = K::PBE_X;
  else if (name == "PBE_C") out = K::PBE_C;
  else if (name == "B88") out = K::B88;
  else if (name == "LYP") out = K::LYP;
  else if (name == "SLATEREXCHANGE") out = K::SlaterExchange;
  else if (name == "VWN3") out = K::VWN3;
  else if (name == "VWN5") out = K::VWN5;
  else if (name == "VWN") out = K::VWN;
  else if (name == "REVPBE_X") out = K::revPBE_X;
  else if (name == "OPTX_X") out = K::OPTX_X;
  else if (name == "PW91_X") out = K::PW91_X;
  else if (name == "PW91_C") out = K::PW91_C;
  else if (name == "PW91_LDA") out = K::PW91_LDA;
  else if (name == "PZ81") out = K::PZ81;
  else if (name == "ITYH_X") out = K::ITYH_X;
  else if (name == "P86_C") out = K::P86_C;
  else if (name == "B97_D") out = K::B97_D;
  else return false;
  return true;
}

/* The functionals of GauXCUtils::get_functional (the name is the input keyword, upper case) */
bool exchcxxFunctional(const std::string &name, ExchCXX::Functional &f,
                       std::vector<KernelTerm> &terms, ExchCXX::HybCoeffs &hyb) {
  using K = ExchCXX::Kernel;
  using F = ExchCXX::Functional;
  hyb = {0.0, 0.0, 0.0};
  if (name == "BLYP") { f = F::BLYP; terms = {{K::B88, 1.0}, {K::LYP, 1.0}}; }
  else if (name == "B3LYP") {
    f = F::B3LYP; hyb = {0.2, 0.0, 0.0};
    terms = {{K::SlaterExchange, 0.08}, {K::B88, 0.72}, {K::VWN5, 0.19}, {K::LYP, 0.81}};
  }
  else if (name == "PBEXPBEC" || name == "PBE") { f = F::PBE; terms = {{K::PBE_X, 1.0}, {K::PBE_C, 1.0}}; }
  else if (name == "revPBE") { f = F::revPBE; terms = {{K::revPBE_X, 1.0}, {K::PBE_C, 1.0}}; }
  else if (name == "PBE0") { f = F::PBE0; hyb = {0.25, 0.0, 0.0}; terms = {{K::PBE_X, 0.75}, {K::PBE_C, 1.0}}; }
  else if (name == "SVWN5") { f = F::SVWN5; terms = {{K::SlaterExchange, 1.0}, {K::VWN5, 1.0}}; }
  else if (name == "SVWN3") { f = F::SVWN3; terms = {{K::SlaterExchange, 1.0}, {K::VWN3, 1.0}}; }
  else if (name == "LDA") { f = F::LDA; terms = {{K::SlaterExchange, 1.0}}; }
  else if (name == "BHANDH") { f = F::BHANDH; hyb = {0.5, 0.0, 0.0}; terms = {{K::SlaterExchange, 0.5}, {K::LYP, 1.0}}; }
  else if (name == "CAMB3LYP") {
    f = F::CAMB3LYP; hyb = {0.65, -0.46, 0.33};
    terms = {{K::B88, 0.35}, {K::ITYH_X_033, 0.46}, {K::VWN, 0.19}, {K::LYP, 0.81}};
  }
  else if (name == "HSE06") {
    f = F::HSE06; hyb = {0.0, 0.25, 0.11};
    terms = {{K::wPBEh_X_default0, 1.0}, {K::HSE06_wPBEh_X, -0.25}, {K::PBE_C, 1.0}};
  }
  else if (name == "LRCWPBE") {
    f = F::LRCwPBE; hyb = {1.0, -1.0, 0.3};
    terms = {{K::LRCwPBE_HJS_PBE_X, 1.0}, {K::PBE_C, 1.0}};
  }
  else if (name == "LCWPBE") {
    f = F::LCwPBE; hyb = {1.0, -1.0, 0.4};
    terms = {{K::LCwPBE_wPBEh_X, 1.0}, {K::PBE_C, 1.0}};
  }
  else if (name == "WB97") { f = F::wB97; hyb = {1.0, -1.0, 0.4}; terms = {{K::wB97_XC, 1.0}}; }
  else if (name == "WB97X") { f = F::wB97X; hyb = {1.0, -0.842294, 0.3}; terms = {{K::wB97X_XC, 1.0}}; }
  else if (name == "PW91") { f = F::PW91; terms = {{K::PW91_X, 1.0}, {K::PW91_C, 1.0}}; }
  else return false;
  return true;
}

/* eps of an ExchCXX kernel or functional at the probes, polarised (closedOnly false) or unpolarised at the
 * closed-shell probes (closedOnly true, the result is indexed like the probes with other entries 0) */
template <typename Object>
bool exchcxxEps(const Object &obj, bool unpolarised, const Probes &p, std::vector<double> &eps, std::string &why) {
  eps.assign(p.n, 0.0);
  const bool lda = obj.is_lda();
  const bool gga = obj.is_gga();
  if (!lda && !gga) { why = "a meta-GGA kernel"; return false; }
  if (!unpolarised) {
    if (lda) obj.eval_exc(static_cast<int>(p.n), p.rho.data(), eps.data());
    else obj.eval_exc(static_cast<int>(p.n), p.rho.data(), p.sigma.data(), eps.data());
    return true;
  }
  std::vector<double> rho(p.n), sigma(p.n), e(p.n, 0.0);
  for (std::size_t i = 0; i < p.n; ++i) {
    rho[i] = p.rho[2 * i] + p.rho[2 * i + 1];
    sigma[i] = p.sigma[3 * i] + 2.0 * p.sigma[3 * i + 1] + p.sigma[3 * i + 2];
  }
  if (lda) obj.eval_exc(static_cast<int>(p.n), rho.data(), e.data());
  else obj.eval_exc(static_cast<int>(p.n), rho.data(), sigma.data(), e.data());
  for (std::size_t i = 0; i < p.n; ++i) eps[i] = p.closedShell[i] ? e[i] : 0.0;
  return true;
}

XCFunctionalDefinition describeGauXC(const XCDefinitionSource &src) {
  XCFunctionalDefinition def;
  const GauXCUtils &g = *src.gauxc;
  if (!g.xcDescribed) {
    def.withheldReason = "the GauXC integrator was built without a functional description (multi-particle setup)";
    return def;
  }
  const bool builtin = g.xcBackend == ExchCXX::Backend::builtin;
  def.evaluator = builtin ? std::string("exchcxx-builtin")
                          : std::string("exchcxx-libxc libxc ") + xc_version_string();
  def.exactExchange = {g.hybridCoefficients.alpha, g.hybridCoefficients.beta, g.hybridCoefficients.omega};
  def.quadrature = g.xcQuadrature;
  def.name = g.xcFunctionalName;

  // the kernel list, with the hybrid coefficients the table assumes
  std::vector<KernelTerm> terms;
  ExchCXX::HybCoeffs tableHyb{0.0, 0.0, 0.0};
  ExchCXX::Functional functionalEnum = ExchCXX::Functional::LDA;
  const bool custom = g.xcFunctionalName == "CUSTOM";
  if (custom) {
    std::stringstream ss(g.xcCustomKernels);
    std::string kernel;
    double scale = 0.0;
    while (ss >> kernel >> scale) {
      ExchCXX::Kernel k;
      if (!customKernel(kernel, k)) {
        def.withheldReason = "the custom functional uses the kernel " + cleanText(kernel, 40) + ", which the export does not know";
        return def;
      }
      terms.push_back({k, scale});
    }
    tableHyb = g.hybridCoefficients; // the user supplies the coefficients of a custom functional
    if (terms.empty()) { def.withheldReason = "the custom functional has no kernel"; return def; }
  } else if (!exchcxxFunctional(g.xcFunctionalName, functionalEnum, terms, tableHyb)) {
    def.withheldReason = "the GauXC functional " + cleanText(g.xcFunctionalName, 40) + " has no entry in the export table";
    return def;
  }
  if (terms.size() > kXCDefinitionMaxComponents) {
    def.withheldReason = "the functional expands to " + std::to_string(terms.size()) + " components";
    return def;
  }
  if (!(tableHyb == g.hybridCoefficients)) {
    def.withheldReason = "the exact-exchange coefficients of the export table differ from those of the integrator";
    return def;
  }

  const Probes probes = makeProbes();
  std::string why;
  try {
    // the functional as the SCF built it (the same constructor path), polarised and with the run's spin
    std::vector<double> liveRun, livePol, tablePol(probes.n, 0.0), kernelEps, libxcEpsv;
    std::unique_ptr<ExchCXX::XCFunctional> livePolFn, liveRunFn;
    if (custom) {
      std::vector<std::pair<double, ExchCXX::XCKernel>> kl, kr;
      for (const KernelTerm &t : terms) {
        kl.emplace_back(t.weight, ExchCXX::XCKernel(g.xcBackend, t.kernel, ExchCXX::Spin::Polarized));
        kr.emplace_back(t.weight, ExchCXX::XCKernel(g.xcBackend, t.kernel, g.xcSpin));
      }
      livePolFn = std::make_unique<ExchCXX::XCFunctional>(kl, g.hybridCoefficients);
      liveRunFn = std::make_unique<ExchCXX::XCFunctional>(kr, g.hybridCoefficients);
    } else {
      livePolFn = std::make_unique<ExchCXX::XCFunctional>(g.xcBackend, functionalEnum, ExchCXX::Spin::Polarized);
      liveRunFn = std::make_unique<ExchCXX::XCFunctional>(g.xcBackend, functionalEnum, g.xcSpin);
      if (!(livePolFn->hyb_exx() == g.hybridCoefficients)) {
        def.withheldReason = "ExchCXX reports other exact-exchange coefficients than the integrator uses";
        return def;
      }
    }
    if (!exchcxxEps(*livePolFn, false, probes, livePol, why)) { def.withheldReason = why; return def; }

    // the table: sum of weight * kernel at the probes, and for each kernel the libxc leaf it stands for
    std::vector<XCDefinitionComponent> components;
    for (const KernelTerm &t : terms) {
      KernelInfo info{};
      if (!kernelInfo(t.kernel, info)) { def.withheldReason = "a kernel without an entry in the export table"; return def; }
      ExchCXX::XCKernel kern(g.xcBackend, t.kernel, ExchCXX::Spin::Polarized);
      if (!exchcxxEps(kern, false, probes, kernelEps, why)) { def.withheldReason = why; return def; }
      for (std::size_t i = 0; i < probes.n; ++i) tablePol[i] += t.weight * kernelEps[i];

      XCDefinitionComponent c;
      c.coefficient = t.weight;
      c.name = info.hostName;
      if (info.libxcName) {
        const int number = xc_functional_get_number(info.libxcName);
        std::vector<Leaf> leaves;
        std::string reason;
        // a number is written only for a kernel that reproduces its libxc functional at the probes
        if (number > 0 && expandLibxc(number, 1.0, leaves, reason) && leaves.size() == 1 &&
            libxcEps(number, probes, libxcEpsv, reason) &&
            worstRelDiff(kernelEps, libxcEpsv) <= kXCDefinitionProbeTolerance) {
          c.libxcNumber = number;
          c.name = libxcDisplayName(number);
        }
      }
      if (c.name.empty() || c.name.find(' ') != std::string::npos) {
        def.withheldReason = "a component without a usable name";
        return def;
      }
      components.push_back(std::move(c));
    }
    const double worstTable = worstRelDiff(livePol, tablePol);
    if (!(worstTable <= kXCDefinitionProbeTolerance)) {
      def.withheldReason = "the expanded definition differs from the ExchCXX functional by " + sci(worstTable) +
                           " (relative) at the polarised probe points";
      return def;
    }
    if (g.xcSpin == ExchCXX::Spin::Unpolarized) {
      if (!exchcxxEps(*liveRunFn, true, probes, liveRun, why)) { def.withheldReason = why; return def; }
      const double worstRun = worstRelDiff(liveRun, tablePol, &probes.closedShell);
      if (!(worstRun <= kXCDefinitionProbeTolerance)) {
        def.withheldReason = "the unpolarised ExchCXX functional differs from the expanded definition by " +
                             sci(worstRun) + " (relative) at the closed-shell probe points";
        return def;
      }
    }
    def.components = std::move(components);
  } catch (const std::exception &e) {
    def.withheldReason = std::string("ExchCXX raised an exception while the definition was checked: ") +
                         cleanText(e.what(), 120);
    return def;
  } catch (...) {
    def.withheldReason = "ExchCXX raised an exception while the definition was checked";
    return def;
  }
  def.present = true;
  return def;
}

} // namespace

XCFunctionalDefinition buildXCFunctionalDefinition(const XCDefinitionSource &source) {
  XCFunctionalDefinition def;
  try {
    if (source.useGauXC) {
      if (!source.gauxc) { def.withheldReason = "no GauXC description is available"; return def; }
      def = describeGauXC(source);
    } else {
      if (!source.functionals) { def.withheldReason = "no libxc functional list is available"; return def; }
      def = describeInHouse(source);
    }
  } catch (const std::exception &e) {
    def = XCFunctionalDefinition{};
    def.withheldReason = std::string("an exception while the functional definition was built: ") + cleanText(e.what(), 120);
    return def;
  } catch (...) {
    def = XCFunctionalDefinition{};
    def.withheldReason = "an exception while the functional definition was built";
    return def;
  }
  def.name = cleanText(def.name, 95);
  def.evaluator = cleanText(def.evaluator, 95);
  def.quadrature = cleanText(def.quadrature, 240);
  def.spinForm = source.collinear ? "collinear" : "noncollinear";
  if (def.present && (def.name.empty() || def.evaluator.empty())) {
    def.present = false;
    def.withheldReason = "the definition has no name or evaluator";
  }
  if (def.present) {
    for (double v : def.exactExchange)
      if (!std::isfinite(v)) { def.present = false; def.withheldReason = "a non-finite exact-exchange coefficient"; }
    for (const auto &c : def.components)
      if (!std::isfinite(c.coefficient) || c.name.size() >= kXCDefinitionNameWidth) {
        def.present = false;
        def.withheldReason = "a component with a non-finite coefficient or a name that is too long";
      }
  }
  if (!def.present) def.components.clear();
  return def;
}

} // namespace aim
} // namespace ChronusQ
