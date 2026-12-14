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

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace ChronusQ {
namespace aim {

namespace {

void writeRealArray(std::ostringstream &os, const char *tag, const std::vector<double> &arr, size_t perLine = 5) {
  os << "<" << tag << ">\n" << std::setprecision(16) << std::scientific;
  for (size_t i = 0; i < arr.size(); ++i) {
    os << " " << std::setw(23) << arr[i];
    if ((i + 1) % perLine == 0 || i + 1 == arr.size()) os << "\n";
  }
  os << "</" << tag << ">\n";
}

void writeIntArray(std::ostringstream &os, const char *tag, const std::vector<int32_t> &arr, int32_t shift, size_t perLine = 10) {
  os << "<" << tag << ">\n";
  for (size_t i = 0; i < arr.size(); ++i) {
    os << " " << (arr[i] + shift);
    if ((i + 1) % perLine == 0 || i + 1 == arr.size()) os << "\n";
  }
  os << "</" << tag << ">\n";
}

void emitEMBlocks(std::ostringstream &os, const WavefunctionSnapshot &snap) {
  if (!snap.hasExtFieldFrame) return;
  os << "<External Electromagnetic Fields>\n" << std::setprecision(16) << std::scientific
     << " " << snap.eFieldAU[0] << " " << snap.eFieldAU[1] << " " << snap.eFieldAU[2] << "\n"
     << " " << snap.bFieldAU[0] << " " << snap.bFieldAU[1] << " " << snap.bFieldAU[2] << "\n"
     << "</External Electromagnetic Fields>\n";
  if (snap.hasGaugeOrigin) {
    os << "<Field Gauge Origin>\n " << snap.gaugeOriginBohr[0] << " "
       << snap.gaugeOriginBohr[1] << " " << snap.gaugeOriginBohr[2]
       << "\n</Field Gauge Origin>\n";
  }
  if (snap.londonGIAO)
    os << "<London GIAO Flag>\n 1\n</London GIAO Flag>\n";
  if (!snap.nuclearVelocitiesAU.empty())
    writeRealArray(os, "Nuclear Velocities AU", snap.nuclearVelocitiesAU, 3);
}

std::string formatSingleWfxBody(const WavefunctionSnapshot &snap) {
  std::ostringstream os;
  if (snap.isSpinor) {
    os << "<PGA Extended WFX Version>\n PGA-WFX-2.0  ChronusQ\n</PGA Extended WFX Version>\n";
  } else {
    os << "<AIM Extended WFX Version>\n AIM-WFX-3.0  ChronusQ\n</AIM Extended WFX Version>\n";
  }
  os << "<Title>\n " << snap.title << "\n</Title>\n";
  os << "<Keywords>\n " << snap.keywords << "\n</Keywords>\n";
  os << "<Number of Nuclei>\n " << snap.nAtoms << "\n</Number of Nuclei>\n";
  os << "<Number of Primitives>\n " << snap.largePrims.nPrimitives << "\n</Number of Primitives>\n";
  if (!snap.isSpinor || snap.nMO > 0) {
    os << "<Number of Occupied Molecular Orbitals>\n " << snap.nMO << "\n</Number of Occupied Molecular Orbitals>\n";
  }
  os << "<Number of Perturbations>\n " << (snap.hasExtFieldFrame ? 1 : 0) << "\n</Number of Perturbations>\n";
  os << "<Net Charge>\n " << snap.netCharge << "\n</Net Charge>\n";
  os << "<Spin Multiplicity>\n " << snap.multiplicity << "\n</Spin Multiplicity>\n";
  os << "<Number of Electrons>\n " << snap.nElectrons << "\n</Number of Electrons>\n";
  if (!snap.isSpinor) {
    os << "<Number of Alpha Electrons>\n " << snap.nAlpha << "\n</Number of Alpha Electrons>\n";
    os << "<Number of Beta Electrons>\n " << snap.nBeta << "\n</Number of Beta Electrons>\n";
  }
  os << "<Electronic Spin Multiplicity>\n " << snap.multiplicity << "\n</Electronic Spin Multiplicity>\n";

  os << "<Nuclear Names>\n";
  for (int32_t a = 0; a < snap.nAtoms; ++a) os << " " << snap.nuclearNames[a] << "\n";
  os << "</Nuclear Names>\n";
  writeIntArray(os, "Atomic Numbers", snap.atomicNumbers, 0, 10);
  writeRealArray(os, "Nuclear Charges", snap.nuclearCharges, 5);
  writeRealArray(os, "Nuclear Cartesian Coordinates", snap.coordsBohr, 3);

  writeIntArray(os, "Primitive Centers", snap.largePrims.centerIndex0, 1, 10);
  writeIntArray(os, "Primitive Types", snap.largePrims.keithType, 0, 10);
  writeRealArray(os, "Primitive Exponents", snap.largePrims.exponents, 5);
  int32_t maxL = 0;
  for (size_t i = 0; i < snap.largePrims.lxyz.size(); i += 3)
    maxL = std::max(maxL, snap.largePrims.lxyz[i] + snap.largePrims.lxyz[i + 1] + snap.largePrims.lxyz[i + 2]);
  if (maxL >= 5)
    writeIntArray(os, "Primitive Exponents Lx Ly Lz", snap.largePrims.lxyz, 0, 9);

  if (snap.nMO > 0) {
    writeRealArray(os, "Molecular Orbital Occupation Numbers", snap.moOcc, 5);
    os << "<Molecular Orbital Spin Types>\n";
    for (const auto &sp : snap.moSpin) os << " " << sp << "\n";
    os << "</Molecular Orbital Spin Types>\n";
    if (!snap.moEnergies.empty()) writeRealArray(os, "Molecular Orbital Energies", snap.moEnergies, 5);

    auto emitMOCoeffs = [&](const char *outerTag, int32_t count, const std::vector<double> &coeffs) {
      const int32_t nP = snap.largePrims.nPrimitives;
      os << "<" << outerTag << ">\n" << std::setprecision(16) << std::scientific;
      for (int32_t m = 0; m < count; ++m) {
        os << "<MO Number>\n " << (m + 1) << "\n</MO Number>\n";
        for (int32_t p = 0; p < nP; ++p) {
          os << " " << std::setw(23) << coeffs[static_cast<size_t>(m) * nP + p];
          if ((p + 1) % 5 == 0 || p + 1 == nP) os << "\n";
        }
      }
      os << "</" << outerTag << ">\n";
    };
    emitMOCoeffs("Molecular Orbital Primitive Coefficients", snap.nMO, snap.moPrimRe);
    if (!snap.moPrimIm.empty())
      emitMOCoeffs("Molecular Orbital Primitive Coefficients Imag", snap.nMO, snap.moPrimIm);

    if (!snap.isSpinor && !snap.oneRDMs.empty() && !snap.extMoPrimRe.empty()) {
      os << "<Extended MO Count>\n " << snap.nExtMO << "\n</Extended MO Count>\n";
      emitMOCoeffs("Extended MO Primitive Coefficients", snap.nExtMO, snap.extMoPrimRe);
      os << "<State Specific 1-RDMs>\n";
      for (const auto &blk : snap.oneRDMs) {
        os << "<RDM Block>\n " << (blk.stateIndex0 + 1) << " " << blk.kind << "\n";
        os << std::setprecision(16) << std::scientific;
        for (size_t i = 0; i < blk.re.size(); ++i) {
          os << " " << std::setw(23) << blk.re[i];
          if ((i + 1) % 5 == 0 || i + 1 == blk.re.size()) os << "\n";
        }
        os << "</RDM Block>\n";
      }
      os << "</State Specific 1-RDMs>\n";
    }
    if (!snap.isSpinor && !snap.twoRDMs.empty() && snap.nActive > 0) {
      os << "<Active 2-RDMs>\n " << snap.nActive << "\n";
      for (int32_t idx0 : snap.activeIndices0) os << " " << (idx0 + 1);
      os << "\n";
      for (const auto &blk : snap.twoRDMs) {
        os << "<2RDM Block>\n " << (blk.stateIndex0 + 1) << "\n";
        os << std::setprecision(16) << std::scientific;
        for (size_t i = 0; i < blk.re.size(); ++i) {
          os << " " << std::setw(23) << blk.re[i];
          if ((i + 1) % 5 == 0 || i + 1 == blk.re.size()) os << "\n";
        }
        os << "</2RDM Block>\n";
      }
      os << "</Active 2-RDMs>\n";
    }
  }
  if (snap.isSpinor) {
    os << "<Relativistic 4c and X2C Spinor Blocks>\n</Relativistic 4c and X2C Spinor Blocks>\n";
    os << "<Relativistic Hamiltonian>\n " << snap.relHamiltonian << "\n</Relativistic Hamiltonian>\n";
    os << "<Speed of Light au>\n " << std::setprecision(16) << std::scientific
       << snap.speedOfLightAU << "\n</Speed of Light au>\n";
    os << "<Nuclear Charge Distribution>\n " << snap.nuclearChargeModel << "\n</Nuclear Charge Distribution>\n";
    if (!snap.nuclearGaussianExp.empty())
      writeRealArray(os, "Nuclear Gaussian Exponents", snap.nuclearGaussianExp, 5);

    const int32_t nPrimL = snap.largePrims.nPrimitives;
    const int32_t nPrimS = snap.smallPrims.nPrimitives;
    os << "<Small Component Primitive Count>\n " << nPrimS << "\n</Small Component Primitive Count>\n";
    if (nPrimS > 0) {
      writeIntArray(os, "Small Component Primitive Centers", snap.smallPrims.centerIndex0, 1, 10);
      writeIntArray(os, "Small Component Primitive Types", snap.smallPrims.keithType, 0, 10);
      writeRealArray(os, "Small Component Primitive Exponents", snap.smallPrims.exponents, 5);
      int32_t maxLS = 0;
      for (size_t i = 0; i < snap.smallPrims.lxyz.size(); i += 3)
        maxLS = std::max(maxLS, snap.smallPrims.lxyz[i] + snap.smallPrims.lxyz[i + 1] + snap.smallPrims.lxyz[i + 2]);
      if (maxLS >= 5)
        writeIntArray(os, "Small Component Primitive Exponents Lx Ly Lz", snap.smallPrims.lxyz, 0, 9);
    }

    os << "<Kramers Spinor Count>\n " << snap.nSpinors << "\n</Kramers Spinor Count>\n";
    os << "<Kramers Pair Spinor Count>\n " << snap.nKramersPairs << "\n</Kramers Pair Spinor Count>\n";
    os << "<Quaternion Kramers Spinor Basis>\n" << std::setprecision(16) << std::scientific;
    for (int32_t s = 0; s < snap.nSpinors; ++s) {
      os << "<Spinor Number>\n " << (s + 1) << "\n</Spinor Number>\n";
      os << " " << (snap.pairIndex0[s] + 1) << " " << snap.kramersPartner[s] << " "
         << snap.spinorEnergies[s] << " " << snap.spinorOcc[s] << " " << snap.shellClass[s] << "\n";
      os << "<Large Spinor AlphaRe AlphaIm BetaRe BetaIm>\n";
      const double *lp = &snap.largeAlphaBetaReIm[static_cast<size_t>(s) * nPrimL * 4];
      for (int32_t ip = 0; ip < nPrimL; ++ip)
        os << " " << lp[4 * ip + 0] << " " << lp[4 * ip + 1] << " "
           << lp[4 * ip + 2] << " " << lp[4 * ip + 3] << "\n";
      os << "</Large Spinor AlphaRe AlphaIm BetaRe BetaIm>\n";
      if (nPrimS > 0 && !snap.smallAlphaBetaReIm.empty()) {
        os << "<Small Spinor AlphaRe AlphaIm BetaRe BetaIm>\n";
        const double *sp = &snap.smallAlphaBetaReIm[static_cast<size_t>(s) * nPrimS * 4];
        for (int32_t ip = 0; ip < nPrimS; ++ip)
          os << " " << sp[4 * ip + 0] << " " << sp[4 * ip + 1] << " "
             << sp[4 * ip + 2] << " " << sp[4 * ip + 3] << "\n";
        os << "</Small Spinor AlphaRe AlphaIm BetaRe BetaIm>\n";
      }
    }
    os << "</Quaternion Kramers Spinor Basis>\n";

    if (!snap.oneRDMs.empty()) {
      os << "<Kramers State Specific Spinor 1-RDMs>\n";
      for (const auto &blk : snap.oneRDMs) {
        os << "<KRDM Block>\n " << (blk.stateIndex0 + 1) << " " << blk.kind << " " << blk.dimension << "\n";
        writeRealArray(os, "Real Part", blk.re, 5);
        writeRealArray(os, "Imag Part", blk.im, 5);
        os << "</KRDM Block>\n";
      }
      os << "</Kramers State Specific Spinor 1-RDMs>\n";
    }
    if (!snap.twoRDMs.empty() && snap.nActive > 0) {
      os << "<Kramers State Specific Active 2-RDMs>\n " << snap.nRoots << " "
         << snap.nActive << " " << snap.nSpinors << "\n";
      os << "<Active Spinor Map>\n";
      for (int32_t idx0 : snap.activeIndices0) os << " " << (idx0 + 1);
      os << "\n</Active Spinor Map>\n";
      for (const auto &blk : snap.twoRDMs) {
        os << "<K2RDM Block>\n " << (blk.stateIndex0 + 1) << " " << blk.kind << " " << blk.nActive << "\n";
        writeRealArray(os, "Real Part", blk.re, 5);
        writeRealArray(os, "Imag Part", blk.im, 5);
        os << "</K2RDM Block>\n";
      }
      os << "</Kramers State Specific Active 2-RDMs>\n";
    }
  }

  if (!snap.gasSpaces.empty()) {
    os << "<GAS Subspace Specification>\n " << snap.gasSpaces.size() << "\n";
    for (const auto &g : snap.gasSpaces)
      os << " " << g.nOrbitals << " " << g.minElec << " " << g.maxElec << "\n";
    os << "</GAS Subspace Specification>\n";
  }

  if (snap.pairUnavailable) {
    os << "<AIM Pair Density Unavailable>\n AIM PAIR_DENSITY UNAVAILABLE\n</AIM Pair Density Unavailable>\n";
    if (snap.isKSDFT)
      os << "<AIM XC Tier>\n KS_SCF_UNAVAILABLE\n</AIM XC Tier>\n";
  }

  if (!snap.quantumSpecies.empty()) {
    os << "<Non-BO Quantum Species>\n";
    os << "<Number of Quantum Species>\n " << snap.quantumSpecies.size() << "\n</Number of Quantum Species>\n";
    os << "<Coordinate Frame>\n " << snap.mcCoordinateFrame << "\n</Coordinate Frame>\n";
    os << "<RDM Normalization>\n " << snap.mcRdmNorm << "\n</RDM Normalization>\n";
    for (const auto &sp : snap.quantumSpecies) {
      os << "<Quantum Species>\n";
      os << "<Species Symbol>\n " << sp.symbol << "\n</Species Symbol>\n";
      os << std::setprecision(16) << std::scientific;
      os << "<Species Mass Me>\n " << sp.massMe << "\n</Species Mass Me>\n";
      os << "<Species Charge>\n " << sp.charge << "\n</Species Charge>\n";
      os << "<Species Spin>\n " << sp.spin << "\n</Species Spin>\n";
      os << "<Species Statistics>\n " << sp.statistics << "\n</Species Statistics>\n";
      os << "<Species Particle Count>\n " << sp.nParticles << "\n</Species Particle Count>\n";
      os << "<Species Number of Primitives>\n " << sp.prims.nPrimitives << "\n</Species Number of Primitives>\n";
      writeRealArray(os, "Species Primitive Centers", sp.primCentersBohr, 3);
      writeIntArray(os, "Species Primitive Types", sp.prims.keithType, 0, 10);
      writeRealArray(os, "Species Primitive Exponents", sp.prims.exponents, 5);
      writeIntArray(os, "Species Primitive Exponents Lx Ly Lz", sp.prims.lxyz, 0, 9);
      if (sp.nOrb > 0) {
        os << "<Species Natural Orbitals Count>\n " << sp.nOrb << "\n</Species Natural Orbitals Count>\n";
        writeRealArray(os, "Species Natural Orbital Occupations", sp.orbOcc, 5);
        writeRealArray(os, "Species Natural Orbital Coefficients", sp.orbCoeffs, 5);
      } else if (!sp.primRDM1.empty()) {
        writeRealArray(os, "Species Primitive 1-RDM", sp.primRDM1, 5);
      }
      if (sp.hasEa2RDM && sp.eaNEOrb > 0 && sp.eaNSpOrb > 0 && !sp.gammaEa.empty()) {
        os << "<Species Electron-Nucleus Pair 2-RDM>\n "
           << sp.eaNEOrb << " " << sp.eaNSpOrb << "\n"
           << std::setprecision(16) << std::scientific;
        for (size_t i = 0; i < sp.gammaEa.size(); ++i) {
          os << " " << std::setw(23) << sp.gammaEa[i];
          if ((i + 1) % 5 == 0 || i + 1 == sp.gammaEa.size()) os << "\n";
        }
        os << "</Species Electron-Nucleus Pair 2-RDM>\n";
      }
      os << "</Quantum Species>\n";
    }
    os << "</Non-BO Quantum Species>\n";
  }

  emitEMBlocks(os, snap);
  os << "<End of WFX File>\n";
  return os.str();
}

} // namespace

int32_t lxyzToKeithType(int32_t lx, int32_t ly, int32_t lz) {
  static const int32_t tab35[35][3] = {
    {0,0,0},
    {1,0,0}, {0,1,0}, {0,0,1},
    {2,0,0}, {0,2,0}, {0,0,2}, {1,1,0}, {1,0,1}, {0,1,1},
    {3,0,0}, {0,3,0}, {0,0,3}, {2,1,0}, {2,0,1}, {0,2,1}, {1,2,0}, {1,0,2}, {0,1,2}, {1,1,1},
    {4,0,0}, {0,4,0}, {0,0,4}, {3,1,0}, {3,0,1}, {1,3,0}, {0,3,1}, {1,0,3}, {0,1,3},
    {2,2,0}, {2,0,2}, {0,2,2}, {2,1,1}, {1,2,1}, {1,1,2}
  };
  if (lx < 0 || ly < 0 || lz < 0) return -1;
  int32_t L = lx + ly + lz;
  if (L <= 4) {
    for (int32_t t = 0; t < 35; ++t) {
      if (tab35[t][0] == lx && tab35[t][1] == ly && tab35[t][2] == lz) return t + 1;
    }
    return -1;
  }
  if (L == 5) return 36 + (lx * (13 - lx)) / 2 + ly;
  if (L == 6) return 57 + (lx * (15 - lx)) / 2 + ly;
  return 1 + (L * (L + 1) * (L + 2)) / 6 + (lx * (2 * L + 3 - lx)) / 2 + ly;
}

std::string formatWfxString(const WavefunctionSnapshot &snap) {
  if (!snap.isTDFrame) return formatSingleWfxBody(snap);
  std::ostringstream os;
  os << "<Time-Dependent Wavefunction Frames>\n"
     << "<Number of Frames>\n 1\n</Number of Frames>\n"
     << "<Frame>\n"
     << "<Time Step Index>\n " << snap.timeStepIndex << "\n</Time Step Index>\n"
     << "<Time Units>\n AU\n</Time Units>\n"
     << "<Time>\n " << std::setprecision(16) << std::scientific << snap.timeAU << "\n</Time>\n"
     << formatSingleWfxBody(snap)
     << "</Frame>\n"
     << "</Time-Dependent Wavefunction Frames>\n"
     << "<End of WFX File>\n";
  return os.str();
}

bool writeWfxFile(const std::string &path, const WavefunctionSnapshot &snap) {
  std::error_code ec;
  auto parent = std::filesystem::path(path).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent, ec);
  std::ofstream out(path);
  if (!out) return false;
  out << formatWfxString(snap);
  return static_cast<bool>(out);
}

bool appendTdWfxFrame(const std::string &path, const WavefunctionSnapshot &snap) {
  std::ifstream in(path);
  if (!in) {
    WavefunctionSnapshot td = snap;
    td.isTDFrame = true;
    return writeWfxFile(path, td);
  }
  std::ostringstream buf;
  buf << in.rdbuf();
  std::string content = buf.str();
  in.close();

  const std::string closeTag = "</Time-Dependent Wavefunction Frames>";
  size_t pos = content.rfind(closeTag);
  if (pos == std::string::npos) {
    WavefunctionSnapshot td = snap;
    td.isTDFrame = true;
    return writeWfxFile(path, td);
  }

  const std::string numOpen = "<Number of Frames>";
  const std::string numClose = "</Number of Frames>";
  size_t no = content.find(numOpen);
  size_t nc = (no != std::string::npos) ? content.find(numClose, no) : std::string::npos;
  int count = 0;
  if (no != std::string::npos && nc != std::string::npos) {
    count = std::atoi(content.substr(no + numOpen.size(), nc - no - numOpen.size()).c_str());
    std::string repl = numOpen + "\n " + std::to_string(count + 1) + "\n";
    content.replace(no, nc - no, repl);
    pos = content.rfind(closeTag);
  }

  std::ostringstream frame;
  frame << "<Frame>\n"
        << "<Time Step Index>\n " << snap.timeStepIndex << "\n</Time Step Index>\n"
        << "<Time Units>\n AU\n</Time Units>\n"
        << "<Time>\n " << std::setprecision(16) << std::scientific << snap.timeAU << "\n</Time>\n"
        << formatSingleWfxBody(snap)
        << "</Frame>\n";
  content.insert(pos, frame.str());

  std::ofstream out(path, std::ios::trunc);
  if (!out) return false;
  out << content;
  return static_cast<bool>(out);
}

} // namespace aim
} // namespace ChronusQ
