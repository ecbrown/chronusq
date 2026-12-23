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

#include <chronusq_sys.hpp>

#include <array>
#include <cstddef>
#include <complex>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <aim/aim_xc_definition.hpp>

namespace ChronusQ {

  class SingleSlaterBase;
  class MCWaveFunctionBase;
  class PostHartreeFockBase;
  struct EMPerturbation;

  namespace aim {

    /* Capacity, including the terminator, of each free-text field of an AIM state identity
     * (AIM_WFX_STATE_TEXT_CAP). AIM refuses the whole file when one field is longer, so every
     * such field is bounded to kStateTextCap - 1 bytes. aim_direct_bridge.cxx checks the value
     * against the vendored AIM header. */
    inline constexpr std::size_t kStateTextCap = 128;

    /* The text as AIM will accept it: truncated to kStateTextCap - 1 bytes. */
    inline std::string boundedStateText(const std::string &text) {
      return text.size() < kStateTextCap ? text : text.substr(0, kStateTextCap - 1u);
    }

    struct UnrolledPrimitives {
      int32_t nPrimitives = 0;
      std::vector<int32_t> centerIndex0; // 0-based atom index
      std::vector<int32_t> keithType;    // 1..84+ Keith Cartesian primitive type
      std::vector<int32_t> lxyz;         // [3 * nPrimitives]
      std::vector<double> exponents;     // [nPrimitives]
    };

    struct ContractedShellArchive {
      int32_t nShells = 0;
      int32_t nPrimitives = 0;
      std::vector<int32_t> centerIndex0;            // [nShells]
      std::vector<int32_t> angularMomentum;         // [nShells]
      std::vector<int32_t> isCartesian;             // [nShells], 0 spherical, 1 Cartesian
      std::vector<int32_t> groupIndex;              // [nShells], repeated per native general contraction
      std::vector<int32_t> coefficientsAreNormalized; // [nShells], zero: Libint2 coeffs already include primitive norms
      std::vector<int32_t> primitiveOffsets;        // [nShells + 1]
      std::vector<double> exponents;                // [nPrimitives]
      std::vector<double> contractionCoefficients;  // [nPrimitives]
    };

    struct RDM1Block {
      int32_t stateIndex0 = 0;
      int64_t stateId = -1;
      int64_t recordId = -1;
      std::string kind = "SCF";
      int32_t dimension = 0;
      std::vector<double> re; // row-major [dim * dim]
      std::vector<double> im; // optional [dim * dim]
      std::string spinComponent;
    };

    struct RDM2Block {
      int32_t stateIndex0 = 0;
      int64_t stateId = -1;
      int64_t recordId = -1;
      std::string kind = "CI_UNRELAXED";
      std::string basisScope = "active_space";
      bool fullSpaceReconstructionSupported = false;
      int32_t nActive = 0;
      std::vector<double> re; // row-major [n_act^4]
      std::vector<double> im; // optional [n_act^4]
      std::string spinComponent;
    };

    struct RDMBlockLink {
      int64_t recordId = -1;
      uint64_t rank = 0;
      int32_t wfxOrdinal = 0; // one-based ordinal within this rank's WFX block sequence
      std::string densityKind;
      std::string storage = "RDM_BLOCK";
    };

    struct StateIdentityRecord {
      int64_t stateId = -1; // stable, file-local, zero-based ID
      std::string producer = "ChronusQ";
      std::string method;
      std::string densityKind;
      bool hasNativeRoot = false;
      int64_t nativeRoot = -1;
      int32_t nativeRootIndexBase = -1;
      bool nativeRootResolved = false;
      std::string symmetry; // "UNKNOWN" when ChronusQ supplies no irrep label
      std::string spinSector;
      bool hasMultiplicity = false;
      int32_t multiplicity = 0;
      bool hasSpinProjection = false;
      double spinProjection = 0.0;
      std::string label;
      bool hasEnergy = false;
      double energyHartree = 0.0;
      bool hasEnsembleId = false;
      int64_t ensembleId = -1;
      std::string ensembleLabel;
      bool hasEnsembleMember = false;
      bool ensembleMember = false;
      bool hasEnsembleWeight = false;
      double ensembleWeight = 0.0;
      bool solved = false;
      bool converged = false;
      bool selected = false;
      /* The primary orbital payload of the file holds this state's own natural orbitals (as for a
       * coupled-cluster state), not the reference determinant's orbitals. */
      bool primaryPayloadIsStateDensity = false;
      std::string dataStatus;
      std::vector<RDMBlockLink> links;
    };

    struct RDMBasisRoot {
      std::string basisId;
      uint64_t nFunctions = 0;
    };

    struct RDMBasisMap {
      std::string basisId;
      std::string parentBasisId;
      int64_t stateId = -1; // -1 only for an exactly shared map
      uint64_t nParentFunctions = 0;
      uint64_t nFunctions = 0;
      std::vector<double> coefficientsReal; // [nParentFunctions * nFunctions]
      std::vector<uint64_t> activeToParent;
    };

    struct RDMCoverage {
      int64_t stateId = -1;
      uint64_t rank = 0;
      std::vector<std::string> speciesByLeg;
      std::string densityKind;
      std::string status;
      std::string reason;
    };

    struct GASSubspaceExport {
      int32_t nOrbitals = 0;
      int32_t minElec   = 0;
      int32_t maxElec   = 0;
    };

    /* Two-electron operator of a four-component SCF in the vocabulary of AIM-WFX-3.0
     * <AIM Two-Electron Integral Classes> and <AIM Small-Small Model>. The classes are the
     * integral classes the SCF kept: (LL|LL), the cross class (LL|SS) ("SL"), (SS|SS), and the
     * Gaunt interaction. ChronusQ never replaces dropped (SS|SS) integrals by a model. */
    struct NativeOperatorRecord {
      bool present = false;                       // a description is exported
      std::array<int32_t, 4> classes{1, 0, 0, 0}; // LL, SL, SS, Gaunt (each 0 or 1)
      std::string smallSmallModel = "NONE";
      std::string withheldReason;                 // why no description is exported (not written)
    };

    struct NativeEnergyTerm {
      std::string name;   // at most 31 bytes, no blanks
      double value = 0.0; // hartree
    };

    /* The host's own decomposition of the total energy of the exported state
     * (<AIM Native Energy Terms>): total = sum of the other terms. Present only for the state the
     * energy belongs to and only when the terms add up to the reported total. */
    struct NativeEnergyManifest {
      bool present = false;
      std::string state;                   // one token of at most 31 bytes
      std::string identity;                // "total = a + b + ...", at most 255 bytes
      std::vector<NativeEnergyTerm> terms; // "total" first
      std::string withheldReason;          // why no manifest is exported (not written)
    };

    /* Approximation used to construct the host's two-electron operator
     * (<AIM Two-Electron Approximation>, /system/two_electron_approximation).
     * Empty component means the approximation is known at operator level but its Coulomb/exchange
     * split is not established. robust = -1 means the schema does not describe it. */
    struct TwoElectronApproximationRecord {
      std::string component;
      std::string method;
      std::string auxiliaryBasis;
      int32_t robust = -1;
      /* Runtime facts of the approximation, each written only when known (AUX_KIND, AUX_COUNT and
       * THRESHOLD of the declaration): PAIR_PRODUCTS for the pivot pair functions of a Cholesky
       * decomposition, SHELLS for an auxiliary basis; the number of auxiliary functions; the
       * decomposition threshold. An unknown fact is the empty string, -1 and a negative number. */
      std::string auxiliaryKind;
      int64_t auxiliaryCount = -1;
      double threshold = -1.0;
    };

    /* The one-electron operator of an SCF that is not the nonrelativistic kinetic energy plus nuclear
     * attraction, in the vocabulary of <AIM One-Electron Operator>: KEY value lines of the host's own
     * settings, separated by newlines and not ended by one. Present only when every key is established from the
     * Hamiltonian the SCF used; withheldReason says what is not (not written). */
    struct OneElectronOperatorRecord {
      bool present = false;
      std::string body;
      std::string withheldReason;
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
      bool basisExportValid = true;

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
      ContractedShellArchive largeShells;
      std::string smallBasisProvenance;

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
      std::vector<StateIdentityRecord> stateIdentities;
      bool hasScfDensityConvergence = false;
      double scfDensityConvergence = 0.0;
      std::vector<RDMBasisRoot> rdmBasisRoots;
      std::vector<RDMBasisMap> rdmBasisMaps;
      std::vector<RDMCoverage> rdmCoverage;
      /* Coverage the producer states itself, by (state, rank): finalizeStateRdmLinks keeps its status
       * and reason in place of the generic text, for a rank that has no tensor (an unavailable pair
       * density) and for the reason of a rank that has one. */
      std::vector<RDMCoverage> presetCoverage;
      std::string rdmWfxOrbitalBasisId;
      int64_t selectedStateId = -1;
      int32_t nRoots = 1;
      int32_t nActive = 0;
      std::vector<int32_t> activeIndices0; // [nActive] (0-based into MO/spinor space)
      std::vector<RDM2Block> twoRDMs;
      bool stateAverage = false;
      std::vector<double> saWeights;
      int32_t nFixedInactiveOrbitals = -1;
      bool fullPairReconstructionSupported = false;
      std::string rhfDeterminant1RdmUnavailableReason;
      std::string rhfDeterminant2RdmUnavailableReason;
      // One electron: there is no electron pair, so no 2-RDM is exported and the rank-2 coverage is
      // NOT_APPLICABLE (AIM infers the exact zero pair density from that record).
      bool pairNotApplicable = false;

      // Native two-electron operator (four-component only), approximation, and energy manifest
      NativeOperatorRecord nativeOperator;
      NativeEnergyManifest nativeEnergy;
      std::vector<TwoElectronApproximationRecord> twoElectronApproximations;
      OneElectronOperatorRecord oneElectronOperator;
      std::string native4cOperatorMetadata; // exact v1 WFX metadata body, when state-bound and complete or explicitly incomplete

      // GAS metadata
      std::vector<GASSubspaceExport> gasSpaces;

      // Multicomponent Non-BO Quantum Species (NEO-HF / NEO-DFT / RT-NEO / NEO-SA-GASSCF)
      std::string mcCoordinateFrame = "body_frame";
      std::string mcRdmNorm = "PARTICLE_COUNTING";
      struct QuantumSpeciesExport {
        int64_t stateId = -1;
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

      // Exchange-correlation functional of a Kohn-Sham state (<AIM Exchange-Correlation Functional
      // Definition>, /system/xc_definition); appended last, absent unless present is set
      XCFunctionalDefinition xcDefinition;
    };

    struct ExportMetadata {
      std::string outputDir;
      std::string stem = "chronusq";
      std::string title;
      std::string methodName;
      std::string densityKind;
      int64_t selectedRoot = 0;
      double timeAU = 0.0;
      int32_t timeStepIndex = 0;
      bool isTDFrame = false;
      /* Direct snapshot callers must assert solver completion explicitly.
       * Auto-export entry points set completed after their driver returns;
       * convergence stays false unless the host reports it. */
      bool sourceCalculationCompleted = false;
      bool sourceCalculationConverged = false;
      /* True when SCF/ALG=SKIP kept a density guess (see singleSlaterScfSkippedOnDensityGuess): the
       * exported state is that density, not a solution. The SCF entry points set it; a snapshot
       * extracted without it is exported as a solved state. */
      bool sourceCalculationSkipped = false;
    };

    /* How far each iterative solve behind the states of a coupled-cluster job had converged when it stopped,
     * as the solver measured it in its last iteration, with the criteria of the run. A negative iteration
     * count or residual says that the solve did not run in this job (its result was read from a restart
     * file), so that nothing is known about how far it had converged. */
    struct CoupledClusterConvergence {
      double energyCriterion = 0.0;        // eConv of the run
      double amplitudeCriterion = 0.0;     // tConv of the run
      double davidsonCriterion = 0.0;      // davidson_residual_conv of the run
      int64_t tIterations = -1;            // last iteration of the T-amplitude solve
      double tEnergyChange = 0.0;          // |change of the correlation energy| in that iteration
      double tAmplitudeChange = 0.0;       // norm of the change of the amplitudes in that iteration
      int64_t lambdaIterations = -1;       // last iteration of the ground-state Lambda solve
      double lambdaEnergyChange = 0.0;     // |change of the pseudo energy|
      double lambdaAmplitudeChange = 0.0;  // norm of the change of the Lambda amplitudes
      std::vector<double> rightResidual;   // last residual norm of each root of the right Davidson solve (-1: none)
      std::vector<double> leftResidual;    // the same for the left solve

      void recordT(int64_t iteration, double energyChange, double amplitudeChange) {
        tIterations = iteration;
        tEnergyChange = energyChange;
        tAmplitudeChange = amplitudeChange;
      }
      void recordLambda(int64_t iteration, double energyChange, double amplitudeChange) {
        lambdaIterations = iteration;
        lambdaEnergyChange = energyChange;
        lambdaAmplitudeChange = amplitudeChange;
      }
    };

    /* One state of a coupled-cluster calculation, as the coupled-cluster code forms it. */
    struct CoupledClusterStateExport {
      std::string method;                 // "CCSD", "EOM-CCSD"
      int64_t nativeRoot = -1;            // 0-based EOM root in the order the solver reports them; -1 for the CC ground state
      bool hasEnergy = false;
      double energyHartree = 0.0;         // real part of the total energy of the state
      double energyImagHartree = 0.0;     // imaginary part, kept for the record
      /* The one-particle density <a_p^+ a_q> in the orbital order of the coupled-cluster calculation
       * (frozen core, active occupied, active virtual, frozen virtual), row-major: gamma[p*nMO+q].
       * It is not Hermitian: the left (Lambda or L) and right (T or R) amplitudes differ. The spin-orbital
       * density of a spinor reference, the spin-summed density <E_pq> of a closed-shell RHF reference.
       * Empty when the code forms no density for this state; densityUnavailableReason says why. */
      std::vector<dcomplex> gamma;
      std::string densityUnavailableReason;
      /* The electronic dipole moment (no nuclear part) that the coupled-cluster code itself contracts
       * from the same density, the independent check on the dense matrix. */
      bool hasNativeDipole = false;
      std::array<double, 3> nativeDipoleAU{0.0, 0.0, 0.0};
      std::array<double, 3> nativeDipoleImagAU{0.0, 0.0, 0.0};
    };

    struct CoupledClusterExport {
      std::string method;                 // method of the run: "CCSD", "CCSDT", "DF-CCSD", ...
      std::string eomType;                // "" for a ground-state job, else "EE", "IP", "EA", "DIP"
      bool restricted = false;            // closed-shell RHF reference: the density is spin-summed over spatial orbitals
      size_t nMO = 0;                     // orbitals of the density: spinors for a two-component reference
      size_t nRows = 0;                   // rows of the orbital matrix: AOs, or 2 x AOs
      size_t nFrozenCore = 0;
      size_t nFrozenVirtual = 0;
      std::vector<dcomplex> moCoefficients; // column-major [nRows x nMO]: the orbitals in the order of the density
      bool hasReferenceEnergy = false;
      double referenceEnergyHartree = 0.0;
      bool hasCorrelationEnergy = false;
      double correlationEnergyHartree = 0.0;
      bool sourceSkippedScf = false;      // the reference orbitals were read, not computed
      int64_t electronShift = 0;          // electrons the calculation adds to the reference (NEVARIATION); the densities have N + shift electrons
      std::string note;                   // run-level facts, for example a correction the density does not contain
      CoupledClusterConvergence convergence;
      std::vector<CoupledClusterStateExport> states;
    };

    int32_t lxyzToKeithType(int32_t lx, int32_t ly, int32_t lz);

    WavefunctionSnapshot extractSnapshotFromSingleSlater(
        SingleSlaterBase &ss, const EMPerturbation &pert, const ExportMetadata &meta = {});

    WavefunctionSnapshot extractSnapshotFromMCWaveFunction(
        MCWaveFunctionBase &mcwfn, const EMPerturbation &pert, const ExportMetadata &meta = {});

    WavefunctionSnapshot extractSnapshotFromPostHartreeFock(
        PostHartreeFockBase &posthf, const EMPerturbation &pert, const ExportMetadata &meta = {});

    /* A coupled-cluster calculation on the reference determinant `reference`: the states of `cc` that
     * carry a one-particle density, with their natural orbitals; the reference state when none does.
     * The density is not Hermitian; its Hermitian part is exported. */
    WavefunctionSnapshot extractSnapshotFromCoupledCluster(
        SingleSlaterBase &reference, const EMPerturbation &pert, const CoupledClusterExport &cc,
        const ExportMetadata &meta = {});

    /* Total energy of the exported state, the one the selected state record carries: the producer
     * total that AIM compares native energy terms against (<Energy = T + Vne + Vee + Vnn>,
     * /system/energy_hartree). Absent for multicomponent states, whose subsystem energy is not the
     * total, and for states without a reported energy. */
    bool exportedStateEnergy(const WavefunctionSnapshot &snap, double &energyHartree);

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
                              const std::string &outWfxPath, int32_t bieMode = 2,
                              int32_t populateInts = -1, int32_t nThreads = 0);

    bool readDirectAimRefusal(const std::string &h5Path, std::string &codeOut,
                              std::string &reasonOut, int32_t &nDegenerateOut);

    bool runDirectMcAimAnalysis(const WavefunctionSnapshot &snap,
                                int32_t nThreads = 0,
                                DirectMcReport *reportOut = nullptr,
                                const std::string &wfxPath4c = "");

    void autoExportSingleSlater(SingleSlaterBase &ss, const EMPerturbation &pert,
                                const std::string &stem, bool isTDFrame = false,
                                double timeAU = 0.0, int32_t timeStepIndex = 0,
                                bool sourceCalculationConverged = false);

    /* A skipped SCF produces a usable initial guess, not a stationary converged state. */
    inline constexpr bool singleSlaterExportConverged(bool driverReportedConverged,
                                                       bool scfWasSkipped) noexcept {
      return driverReportedConverged && !scfWasSkipped;
    }

    /* True when SCF/ALG=SKIP kept a density guess (SCF/GUESS=READDEN): the run evaluated the energy of
     * the density it read, formed no orbitals and iterated nothing. The input parser expresses ALG=SKIP
     * as energyOnly (the enumerator _SKIP_SCF is never assigned), and energyOnly alone does not mean
     * skipped: the final step of a stepwise NEO optimization and X2C.FOCK set it as well, so the guess
     * decides and the multicomponent states, which form their orbitals in every step, are left out. */
    bool singleSlaterScfSkippedOnDensityGuess(const SingleSlaterBase &ss);

    void autoExportMCWaveFunction(MCWaveFunctionBase &mcwfn, const EMPerturbation &pert,
                                  const std::string &stem, const std::string &densityKind = "");

    void autoExportPostHartreeFock(PostHartreeFockBase &posthf, const EMPerturbation &pert,
                                   const std::string &stem, const std::string &densityKind = "");

    /* True when CHRONUSQ_AIM_EXPORT_DIR names a directory: the coupled-cluster code then forms the
     * densities it exports (every rank must take part in that; only rank 0 writes). */
    bool coupledClusterExportRequested();

    void autoExportCoupledCluster(SingleSlaterBase &reference, const EMPerturbation &pert,
                                  const std::string &stem, const CoupledClusterExport &cc);

  } // namespace aim
} // namespace ChronusQ
