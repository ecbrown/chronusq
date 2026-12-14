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

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ChronusQ {

  class SingleSlaterBase;
  class MCWaveFunctionBase;
  class PostHartreeFockBase;
  struct EMPerturbation;

  namespace aim {

    struct UnrolledPrimitives {
      int32_t nPrimitives = 0;
      std::vector<int32_t> centerIndex0; // 0-based atom index
      std::vector<int32_t> keithType;    // 1..84+ Keith Cartesian primitive type
      std::vector<int32_t> lxyz;         // [3 * nPrimitives]
      std::vector<double> exponents;     // [nPrimitives]
    };

    struct RDM1Block {
      int32_t stateIndex0 = 0;
      std::string kind = "SCF";
      int32_t dimension = 0;
      std::vector<double> re; // row-major [dim * dim]
      std::vector<double> im; // optional [dim * dim]
    };

    struct RDM2Block {
      int32_t stateIndex0 = 0;
      std::string kind = "MCSCF";
      int32_t nActive = 0;
      std::vector<double> re; // row-major [n_act^4]
      std::vector<double> im; // optional [n_act^4]
    };

    struct GASSubspaceExport {
      int32_t nOrbitals = 0;
      int32_t minElec   = 0;
      int32_t maxElec   = 0;
    };

    struct WavefunctionSnapshot {
      std::string title = "ChronusQ Calculation";
      std::string sourceFormat = "AIM-WFX-3.0";
      std::string keywords = "GTO";
      std::string methodName = "SCF";
      int32_t nC = 1;
      bool isSpinor = false;      // 2c or 4c relativistic/spinor
      bool isFourComp = false;    // nC == 4 (has small component)
      bool isClosedShell = true;
      bool isKSDFT = false;
      bool pairUnavailable = false;
      bool isComplex = false;

      // Relativistic / Hamiltonian metadata
      std::string relHamiltonian = "NONE";
      double speedOfLightAU = 137.035999074;

      // Geometry
      int32_t nAtoms = 0;
      int32_t netCharge = 0;
      int32_t multiplicity = 1;
      int32_t nElectrons = 0;
      int32_t nAlpha = 0;
      int32_t nBeta = 0;
      std::string nuclearChargeModel = "POINT";
      std::vector<std::string> nuclearNames;
      std::vector<int32_t> atomicNumbers;
      std::vector<double> nuclearCharges;
      std::vector<double> coordsBohr;          // [3 * nAtoms]
      std::vector<double> nuclearGaussianExp;  // [nAtoms] if GAUSSIAN
      std::vector<double> nuclearVelocitiesAU; // optional [3 * nAtoms]

      // Primitives
      UnrolledPrimitives largePrims;
      UnrolledPrimitives smallPrims;

      // 1c MO representation
      int32_t nMO = 0;
      int32_t nExtMO = 0;
      std::vector<double> moOcc;         // [nMO]
      std::vector<double> moEnergies;    // [nMO]
      std::vector<std::string> moSpin;   // "Alpha and Beta" / "Alpha" / "Beta"
      std::vector<double> moPrimRe;      // [nMO * nPrimL]
      std::vector<double> moPrimIm;      // optional [nMO * nPrimL]
      std::vector<double> extMoPrimRe;   // optional [nExtMO * nPrimL]
      std::vector<double> extMoPrimIm;   // optional [nExtMO * nPrimL]

      // 2c / 4c spinor representation (electronic spinors only)
      int32_t nSpinors = 0;
      int32_t nKramersPairs = 0;
      std::vector<int32_t> pairIndex0;       // [nSpinors]
      std::vector<int32_t> kramersPartner;   // [nSpinors] (+1 / -1)
      std::vector<double> spinorEnergies;    // [nSpinors]
      std::vector<double> spinorOcc;         // [nSpinors]
      std::vector<int32_t> shellClass;       // [nSpinors]
      std::vector<double> largeAlphaBetaReIm; // [nSpinors * nPrimL * 4]
      std::vector<double> smallAlphaBetaReIm; // [nSpinors * nPrimS * 4]

      // State-specific & state-averaged RDMs
      std::vector<RDM1Block> oneRDMs;
      int32_t nRoots = 1;
      int32_t nActive = 0;
      std::vector<int32_t> activeIndices0; // [nActive] (0-based into MO/spinor space)
      std::vector<RDM2Block> twoRDMs;
      bool stateAverage = false;
      std::vector<double> saWeights;

      // GAS metadata
      std::vector<GASSubspaceExport> gasSpaces;

      // Multicomponent Non-BO Quantum Species (NEO-HF / NEO-DFT / RT-NEO / NEO-SA-GASSCF)
      std::string mcCoordinateFrame = "body_frame";
      std::string mcRdmNorm = "PARTICLE_COUNTING";
      struct QuantumSpeciesExport {
        std::string symbol = "H";
        double massMe = 1836.152673426;
        double charge = 1.0;
        double spin = 0.5;
        std::string statistics = "FERMION"; // FERMION | BOSON | DISTINGUISHABLE
        double nParticles = 1.0;
        UnrolledPrimitives prims;
        std::vector<double> primCentersBohr; // [3 * prims.nPrimitives]
        int32_t nOrb = 0;
        std::vector<double> orbOcc;       // [nOrb]
        std::vector<double> orbCoeffs;    // [nOrb * prims.nPrimitives]
        std::vector<double> primRDM1;     // [prims.nPrimitives^2] when nOrb == 0
        bool hasEa2RDM = false;
        int32_t eaNEOrb = 0;
        int32_t eaNSpOrb = 0;
        std::vector<double> gammaEa;      // [(eaNEOrb * eaNSpOrb)^2]
      };
      std::vector<QuantumSpeciesExport> quantumSpecies;

      // EM fields & time-dependent metadata
      bool hasExtFieldFrame = false;
      std::array<double, 3> eFieldAU{0.0, 0.0, 0.0};
      std::array<double, 3> bFieldAU{0.0, 0.0, 0.0};
      bool hasGaugeOrigin = false;
      std::array<double, 3> gaugeOriginBohr{0.0, 0.0, 0.0};
      bool hasVectorPotential = false;
      std::array<double, 3> vectorPotentialAU{0.0, 0.0, 0.0};
      bool londonGIAO = false;
      double timeAU = 0.0;
      int32_t timeStepIndex = 0;
      bool isTDFrame = false;
    };

    struct ExportMetadata {
      std::string outputDir;
      std::string stem = "chronusq";
      std::string title;
      std::string methodName;
      std::string densityKind;
      double timeAU = 0.0;
      int32_t timeStepIndex = 0;
      bool isTDFrame = false;
    };

    int32_t lxyzToKeithType(int32_t lx, int32_t ly, int32_t lz);

    WavefunctionSnapshot extractSnapshotFromSingleSlater(
        SingleSlaterBase &ss, const EMPerturbation &pert, const ExportMetadata &meta = {});

    WavefunctionSnapshot extractSnapshotFromMCWaveFunction(
        MCWaveFunctionBase &mcwfn, const EMPerturbation &pert, const ExportMetadata &meta = {});

    WavefunctionSnapshot extractSnapshotFromPostHartreeFock(
        PostHartreeFockBase &posthf, const EMPerturbation &pert, const ExportMetadata &meta = {});

    std::string formatWfxString(const WavefunctionSnapshot &snap);
    bool writeWfxFile(const std::string &path, const WavefunctionSnapshot &snap);
    bool appendTdWfxFrame(const std::string &path, const WavefunctionSnapshot &snap);
    bool writeH5File(const std::string &path, const WavefunctionSnapshot &snap);
    struct DirectMcSpeciesSummary {
      std::string symbol;
      double massMe = 0.0;
      double charge = 0.0;
      double nParticles = 0.0;
      double integratedN = 0.0;
      double integratedG = 0.0;
      double integratedK = 0.0;
      double integratedL = 0.0;
    };

    struct DirectMcBasinSummary {
      int32_t attractorIndex = 0;
      int32_t atomIndex = -1;
      bool converged = false;
      std::array<double, 3> attractorXYZ{0.0, 0.0, 0.0};
      double gammaN = 0.0;
      double volume = 0.0;
      double gMc = 0.0;
      double kMc = 0.0;
      double lMc = 0.0;
      std::vector<DirectMcSpeciesSummary> species;
    };

    struct DirectMcReport {
      int32_t nBasins = 0;
      int32_t nUnconvergedBasins = 0;
      int32_t nSpecies = 0;
      double sumGammaN = 0.0;
      double refGammaN = 0.0;
      double closureResidualGammaN = 0.0;
      std::vector<DirectMcBasinSummary> basins;
    };

    bool runDirectAimAnalysis(const std::string &inH5Path, const std::string &outH5Path,
                              const std::string &outWfxPath, int32_t iqaMode = 2,
                              int32_t populateInts = 1, int32_t nThreads = 0);

    bool runDirectMcAimAnalysis(const WavefunctionSnapshot &snap,
                                int32_t nThreads = 0,
                                DirectMcReport *reportOut = nullptr,
                                const std::string &wfxPath4c = "");

    void autoExportSingleSlater(SingleSlaterBase &ss, const EMPerturbation &pert,
                                const std::string &stem, bool isTDFrame = false,
                                double timeAU = 0.0, int32_t timeStepIndex = 0);

    void autoExportMCWaveFunction(MCWaveFunctionBase &mcwfn, const EMPerturbation &pert,
                                  const std::string &stem, const std::string &densityKind = "");

    void autoExportPostHartreeFock(PostHartreeFockBase &posthf, const EMPerturbation &pert,
                                   const std::string &stem, const std::string &densityKind = "");

  } // namespace aim
} // namespace ChronusQ
