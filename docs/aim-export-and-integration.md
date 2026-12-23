<!-- Copyright (C) 2026 Eric C. Brown -->

# AIM wavefunction export and optional in-process analysis

This page separates three ChronusQ integration routes: portable WFX files
(`AIM-WFX-3.0`, plus `PGA-WFX-2.0` spinor metadata), structured `.aimh5`
files, and the optional in-process AIM library (`CQ_ENABLE_AIM_DIRECT`). The
current AIM 1.1.0 integration pins the hosted `libaim` bundle tracked in
`src/aim/aim.manifest` and verified via `vendor_hosted_aim.sh --verify src/aim`.
Live Rolling Zoo qualification results and test-inventory coverage are published
at <https://ftp.ericcbrown.com/pub/aim/zoo/rolling/#chronusq> and
<https://ftp.ericcbrown.com/pub/aim/zoo/rolling/test-inventory/>.

## Choose an interchange route

| Route | What ChronusQ does | What it does not establish |
| --- | --- | --- |
| WFX file | Writes a standalone AIM-WFX-3.0 file, or PGA-WFX-2.0 metadata for spinor states. A separate program can read the file. | ChronusQ does not launch an external AIM or QTAIM program. A WFX file is not proof that every consumer accepts every extension or state record. |
| `.aimh5` file | Writes the structured AIM HDF5 schema, including geometry, basis, orbitals, RDM records, and explicit coverage metadata. This gives HDF5-aware programs direct access to arrays without parsing a WFX text stream. | Exporting `.aimh5` does not run AIM or certify that a pair density is present. It contains one snapshot per file write, not an HDF5 time series. |
| In-process AIM | When separately enabled, compiles the bundled AIM C library into ChronusQ and calls it from the host process. | This path is optional and is not qualified merely because a file exporter is enabled or an export unit test passes. |

WFX is the portable route for workflows that exchange wavefunctions among AIM
and other compatible analysis programs. The receiver must support the WFX
version and extensions present in the file. PGA spinor and AIM state/RDM
records should be checked by that receiver; interoperability with a particular
external program remains a separate qualification item.

Use `.aimh5` when the receiving program implements the AIM HDF5 schema and
needs efficient access to structured data. ChronusQ writes fourteen root
groups: `geometry`, `system`, `basis`, `orbitals`, `rdm`, `fields`,
`multicomponent`, `integrals`, `approx_density`, `aim`, `metadata`,
`trajectory`, `response`, and `wfx_passthrough`. The file carries schema and
source-format attributes. Names ending in `.aimh5` distinguish this handoff
from ChronusQ restart/checkpoint `.h5` files.

## Configure file export

The CMake options `CQ_ENABLE_AIM_WFX` and `CQ_ENABLE_AIM_H5` are enabled by
default. WFX export requires the WFX sources; `.aimh5` export requires the C
interface to HDF5. At runtime, set `CHRONUSQ_AIM_EXPORT_DIR` to a directory
before starting ChronusQ. If the variable is unset or empty, these automatic
exports do not run. Create the directory before launching when WFX output is
enabled. Output names use the sanitized input stem and the `.wfx` and
`.aimh5` suffixes, so use a separate export directory per calculation when
inputs share a stem or when preserving prior results matters.

The current automatic call sites export:

- a conventional SCF state after the SCF driver returns successfully;
- single-Slater real-time states at saved frames and at the final time;
- an MCSCF state after its run; and
- the state available from the CI post-Hartree-Fock path.

The export snapshot is not necessarily the final state of every ChronusQ job.
The source has no corresponding post-result export call for MP2, response,
CC/EOM-CC, or multiconfigurational real-time propagation. A preceding SCF
snapshot in a multi-step job must not be labelled as the correlated or
response result.

WFX time-dependent export appends frames to its WFX file. Each HDF5 writer call
uses `H5F_ACC_TRUNC` and writes frame metadata for that snapshot, so repeated
real-time saves to the same `.aimh5` path replace its previous contents. Keep
WFX or archive snapshots separately when a full time series is required.

## State, operator, and density limits

WFX and `.aimh5` preserve state identity, geometry, basis information, orbital
or spinor data, and available one- and two-particle RDM records, with explicit
basis scope, state links, trace checks, and coverage reasons. A missing or
uncertified 2-RDM is represented as unavailable; a 1-RDM that supports topology
or one-body integration does not make the pair density exact.

- **One-component open-shell determinants (`UHF`, `ROHF`):** Exact determinant
  exchange is carried natively by the spin-labeled `Alpha`/`Beta` primary
  orbitals rather than a fabricated spin-summed rank-2 archive tensor.
  An unconverged SCF, and a skipped SCF on a density guess (`SCF/ALG=SKIP` with
  `SCF/GUESS=READDEN`, below), mark `pairUnavailable = true`.
- **A density read with `SCF/ALG=SKIP` (`SCF/GUESS=READDEN`):** The run evaluates
  the energy of the density it read and forms no orbitals, so the orbital arrays
  of the wavefunction are never filled. The exporter writes the natural orbitals
  of that density, with the eigenvalues of the density as occupations (at most 2
  for a restricted state, at most 1 per spin channel or spinor otherwise; nothing
  is scaled to the electron count), no orbital energies and no pair density
  (`pairUnavailable = true`). The state is solved, not converged, and carries the
  data status `SCF skipped; exported density is an initial guess, not a
  stationary state`. The natural orbitals reproduce the density, and with it the
  one-electron energy ChronusQ evaluated from it, to `1e-13` Eh for one component
  and to about `3e-9` Eh for four components (occupations above 1 by `1e-10`, left
  by the stored density, are clamped to 1); spinor files carry zero spinor energies.
  A density that does not hold the electron count of the molecule (a density
  projected from another basis, or converted from another reference) is withheld,
  with the reason on standard error: AIM refuses a scalar file whose occupations
  differ from `<Number of Electrons>` by more than `1e-3` and a spinor file
  whose 1-RDM trace differs by `1e-8` relative or more, and a projected
  four-component density can have negative occupations. Only a density guess is
  marked as skipped: `SCF/ALG=SKIP` with `GUESS=READMO`, `FCHKMO` or `CORE` still
  exports its orbitals as a solved, converged state.
- **Four-component states with `X2CTYPE=SPINFREE`:** The parser keeps scalar
  relativity, clears the one-electron spin-orbit term and resets `x2cType` to
  `OFF` for every four-component reference, so the one-electron operator is the
  spin-free Dirac operator while `x2cType` shows nothing. The operator is labelled
  `4C-OTHER` (a deck with full two-electron terms is no longer `4C-DC`), carries
  no integral-class record, and the native energy manifest is withheld with the
  reason `spin-free one-electron operator (X2CTYPE=SPINFREE): not the full Dirac
  one-electron operator`: its one-electron energy is not the one AIM evaluates.
- **Four-component states (`4C-DC`, `4C-DCG`, `4C-DCB`):** The native two-electron
  integral-class record is emitted only when ChronusQ's operator matches the
  four exact classes representable by AIM (`(LL|LL)`, `(LL|SS)`, `(SS|SS)`,
  and Gaunt/Breit at unit scale without approximations). `<AIM Native 4C
  Operator Metadata>` is emitted exclusively for exact `4C-DCB` states (both
  SCF/DHF and correlated `CI_UNRELAXED`/`ZVEC_RELAXED` roots with complete
  energy manifests), never for `4C-DC`, `4C-DCG`, or approximated operators.
  Under `aim run --bie auto`, exact 4c DHF runs `punctured_maxwell_field`;
  correlated 4c `CASSCF`/`CASCI` records `bie_status="unavailable"`,
  `bie_reason="field_pair_density_unsupported"` while preserving topology,
  populations, and 1e/`Vnn` audits, and closes under the explicitly labeled
  comparison mode `--bie on --bie-partition topological_component_sum`.
- **Multicomponent (`NEO`) states (`NEOSS`, `MultiParticleMCWaveFunction`):**
  Stationary real `MultiParticleMCWaveFunction` exports emit species natural
  orbitals (`n_orb > 0`, `occ`, `orb_coeffs`) and, when ChronusQ provides the
  cross-species 2-RDM (`getCrossTwoRDM`), reconstruct and validate the
  full-orbital `(ea_n_e_orb, ea_n_sp_orb)` cross-species `gamma_ea` matching
  `libaim`'s loaded electronic natural-orbital dimension (including the
  extended reference MO diagonalization basis up to the 128-orbital
  provider-independent eigensolver cutoff). Missing or 2c complex cross-species
  RDMs are withheld with an explicit reason rather than synthesized.
- **Kohn-Sham DFT and RI/Cholesky states:** KS-DFT does not receive an exact
  integral-class record because exchange-correlation is not an integral class,
  and its pair density stays declared unavailable. A converged Kohn-Sham state
  (restricted, unrestricted, generalized, two- or four-component) also exports
  the functional that produced its exchange-correlation term:
  `<AIM Exchange-Correlation Functional Definition>` in the WFX and
  `/system/xc_definition` in the `.aimh5` (see `HOST_SYNC_SPEC.md` of AIM, section
  "Kohn-Sham exchange-correlation definition"). The record lists the leaf libxc
  functionals with their coefficients, the exact-exchange operator
  `[alpha + beta erfc(omega r)]/r` and the energy-term convention (the manifest's
  `two_electron` holds the Coulomb and exact-exchange energies, its
  `exchange_correlation` the semilocal part). It is read from the objects that
  evaluated the energy: the libxc functionals of the in-house engine, or the
  ExchCXX kernel table that `GauXCOptions::buildGauXCUtils` stores for the GauXC
  engine. Before it is written the expanded definition is evaluated at a probe set
  of spin-resolved densities and compared with the functional ChronusQ evaluated
  (relative difference at most 1e-10); a definition that does not reproduce it is
  withheld and the reason is printed with the `[AIM]` prefix. Generalized,
  two-component and four-component Kohn-Sham states export `SPIN_FORM
  noncollinear`. NEO subsystems, correlated references, Hartree-Fock states,
  time-dependent frames and unconverged or skipped (energy-only) SCF export no
  record. The record does not depend on the energy manifest: a Kohn-Sham state with an
  X2C or other one-electron operator, an applied magnetic field, a GIAO basis or
  RI/Cholesky integrals carries it too, even where its manifest is withheld; the
  operator, field and approximation are declared by their own records, not by this one.
  The exception is a collinear state with a non-standard one-electron operator (spin-free
  X2C, perturbative corrections): no record declares that operator for a one-component
  state, so the record is withheld and the reason is printed with the `[AIM]` prefix.
  Kernels of the
  ExchCXX builtin backend that have no libxc number (the screened and
  long-range-corrected exchange kernels of CAM-B3LYP, HSE06, LC-wPBE, LRC-wPBE)
  are written with number 0 and their ExchCXX name.
  A Kohn-Sham RI/Cholesky state exports its manifest and its functional record:
  `two_electron` (Coulomb plus exact exchange) is evaluated with the approximated
  integrals, and the declared approximation keeps that term unresolved in the audit
  instead of failing it. A Hartree-Fock RI/Cholesky state is described in the next
  bullet.
- **RI/Cholesky and density-fitted states (one and two components, Hartree-Fock
  and Kohn-Sham):** The export carries the native energy manifest of the energy
  the approximated integrals gave, and the declaration of the approximation:
  the method (`DF`, or the Cholesky algorithm, `CD_DYNAMIC_ALL`, ...), the
  auxiliary basis (`NONE` for Cholesky), `AUX_KIND` (`PAIR_PRODUCTS` for the pivot pair
  functions of a Cholesky decomposition, `SHELLS` for an auxiliary basis),
  `AUX_COUNT` (the auxiliary functions kept) and, for a Cholesky decomposition,
  its `THRESHOLD`. The manifest holds the terms ChronusQ added up
  (`nuclear_repulsion`, `one_electron`, `two_electron`, `exchange_correlation`
  and the field terms); the `two_electron` term is not re-evaluated with exact
  integrals, which would be the energy of another Hamiltonian. The exact-minus-
  approximated difference is measured by AIM, with its own exact integrals and
  the exported density, and stays one unpartitioned molecular line. The
  four-component integral lists (`(LL|SS)`, `(SS|SS)` with RI) of a
  Hartree-Fock state keep the manifest withheld, as do the roots of a
  correlated calculation on an RI/Cholesky reference.
- **X2C one-electron operator (two components):** `X2CTYPE=ONEE` is exported
  with its operator named in `<AIM One-Electron Operator>` (`DECOUPLING` `FULL`,
  `ALH`, `ALU`, `DLH` or `DLU`; `GLOBAL_PICTURE_CHANGE`; the `SPIN_ORBIT_SCREENING`
  of SNSO; the nuclear charge model; the speed of light), because the `2C-X2C`
  label covers operators that differ, and the native energy manifest is
  written. AIM does not evaluate this one-electron operator: it names the
  variant, leaves `one_electron` unresolved and compares the repulsion of the
  nuclei. The mean-field `X2CTYPE=FOCK`, a spin-free operator, and the X2C
  operator of a one-component reference are not declared and keep the manifest
  withheld, with the reason on standard error.
- **Real-time frames (one component):** A frame is exported with the energy of
  its own density: the exporter re-forms the Fock matrix of the density it
  writes and evaluates the energy with the field of the frame's time (the
  single-slater object otherwise carries the energy of its last Fock build,
  which is the previous step's for the frame after the last step), and, when
  the export is active (`CHRONUSQ_AIM_EXPORT_DIR` is set), the driver puts the
  density of the step back before a Magnus2 step's trial density is read as
  the frame's. The propagation itself is not changed: the energies and dipoles
  of a run are bit-identical with and without the export. A restricted frame is written as the natural
  orbitals of its complex density (the imaginary part, the induced current,
  is in their complex coefficients), with the occupations of that density; a
  frame whose occupied natural orbitals are not at 2 is not a determinant and
  carries no pair density. The manifest of a frame has the state `TD_FRAME_<step>`
  and the terms of the energy of that density, including the field terms. The
  energy cannot be recomputed under MPI, where the manifest and the state
  energy of a frame are withheld.

## Optional in-process AIM route

`CQ_ENABLE_AIM_DIRECT` is off by default. When enabled, the build includes the
bundled `aim.c`/`aim.h` and `aim_direct_bridge.cxx`, links HDF5 and either the
selected ChronusQ BLAS/LAPACK provider with a checked integer ABI or AIM's
internal C17 math kernels when `CQ_AIM_FORCE_INTERNAL_LINALG=ON` is explicitly
selected. At runtime:

- `CHRONUSQ_AIM_EXPORT_DIR` enables export (must exist and be writable).
- `CHRONUSQ_AIM_DIRECT` (nonempty, not `"0"`) enables in-process analysis.
- `CHRONUSQ_AIM_DIRECT_BIE` selects the direct BIE mode: `off`/`0`
  (topology and populations only), `on`/`1` (require canonical BIE), or `auto`
  (default: run canonical BIE when supported, record unavailability otherwise).

For a non-multicomponent wavefunction, the bridge copies `<stem>.aimh5` to
`<stem>_aim.aimh5`, calls `aim_h5_run_project_selected` with
`populate_integrals = -1` (auto: `1` for scalar/2c, `0` for `dirac_4c`), and
writes `<stem>_aim.wfx`. Documented scientific refusals (such as
`no_isolated_attractor` on a `U91+` p-only shell) are read via
`aim_h5_read_project_refusal` and logged explicitly. For multicomponent states,
the bridge constructs `aim_mc_state` from the selected, solved snapshot (accepting
both `AIM_XC_HF_EXCHANGE` and 1-electron `AIM_XC_EXACT_2RDM`) and reports
basin/species summaries to standard error.

## Five-pillar showcase examples (`examples/aim/`)

Runnable reference decks and `examples/aim/run_aim_showcase.sh` cover all five
qualification pillars:

1. `01_h2o_1c_casscf_bie.inp`: water 1c SA-CASSCF(2,2)/6-31G(d) natural orbitals and BIE closure.
2. `02a_h2o_4c_dcb_dhf.inp` & `02b_h2o_4c_dcb_casci.inp`: compact finite-Gaussian 4C-DCB water (exact geometry of AIM's installed `h2o.wfx`; `02a` produces `share/aim/examples/h2o_4c_dcb.wfx`).
3. `03a_hdp_neoss.inp`, `03b_hdp_neo_fci.inp`, `03c_hcn_neo_casci.inp`: mean-field `NEOSS`, 2c `NEO-FCI`, and 1c `NEO-CASCI` with species natural orbitals and validated `ea_2rdm`.
4. `04_h2o_rt_tdhf.inp`: laser-driven water `RT-TDHF/6-31G(d)` frames with non-stationary BIE refusal.
5. `05a`–`05d`: honest refusals (`KS-DFT`, dynamic-all Cholesky `RI`, `2C-X2C`, and `U91+` p-only shell `no_isolated_attractor`).

All multicomponent, relativistic, and time-dependent analyses follow the 4-part
reporting discipline: (a) 3D `(n,b,r,c)` vs. 4D spacetime critical points
(`rank4 = 3` ridge vs. `rank4 = 4, sig4 = -2` event), (b) joint-manifold
mass-conormal zero-flux integration ($\sum_A N_A^{\mathrm{joint}} = 1$),
(c) classical comparator line $\mathcal{C}_{\mathrm{cl}}(R_{\mathrm{cl}})$
slices, and (d) explicit expectation-value definitions (full joint,
comparator-line conditional, 3D one-body marginal, or 4D worldtube action).

## Qualification boundary

The exporter tests in `tests/mcscf/aim_export.cxx` exercise serialization from
constructed snapshots, including state/RDM links, operator metadata, energy
manifests, and SCF convergence metadata. Commit `97a96c9` adds
`AIM_EXPORT_STATE_CATALOG.scalar_natural_orbitals_reconstruct_the_selected_rdm_at_probes`,
a constructed-matrix check of the natural-orbital AO density and a probe. That
test source has not been built or run here, and it does not read a written WFX
or `.aimh5` file. These tests do not test external WFX consumers or the
optional direct bridge end to end. The natural-orbital change remains
unqualified until the main build/run and file-reader checks pass; source
presence and test source alone are not qualification evidence.

For the AIM 0.0.4 release, keep ChronusQ comparisons to a small representative
set of genuinely matched controls: one scalar HF control and a relativistic
control only where both solvers implement the same Hamiltonian. Match the
geometry, basis functions and contractions, charge, spin/multiplicity, state,
and operator. Compare energies, RDMs, spin and symmetry, and applicable
one-body observables. Compare BIE only when both sides expose the same usable
pair density. Label all such work by the exact host and AIM commits; a planned
case or serialized export is not a comparison result.

The broader ChronusQ integration gate belongs to AIM 0.0.5. It should inventory
the supported host methods and input decks, test WFX and `.aimh5` consumers,
exercise direct scalar and multicomponent paths, check time-dependent file
semantics, and record explicit unsupported or refused cases. Keep the three
routes independently reviewable so a failure or limitation in one route does
not get hidden by success in another.

## Source and distribution notices

ChronusQ remains under the terms and notices in the repository's root
`LICENSE`. The separately bundled AIM source retains `src/aim/aim.LICENSE`
and its MIT notice; distributions that include those sources must retain the
MIT license text. Keep `src/aim/aim.manifest` with the vendored sources for
source and version provenance. This page does not replace either license or
notice.

Implementation references: [`CMakeLists.txt`](../CMakeLists.txt),
[`src/aim/CMakeLists.txt`](../src/aim/CMakeLists.txt),
[`src/aim/aim_wfx_export.cxx`](../src/aim/aim_wfx_export.cxx),
[`src/aim/aim_h5_writer.c`](../src/aim/aim_h5_writer.c),
[`src/aim/aim_direct_bridge.cxx`](../src/aim/aim_direct_bridge.cxx),
[`src/cxxapi/procedural.cxx`](../src/cxxapi/procedural.cxx),
[`src/aim/aim.manifest`](../src/aim/aim.manifest), and
[`tests/mcscf/aim_export.cxx`](../tests/mcscf/aim_export.cxx).
