<!-- Copyright (C) 2026 Eric C. Brown -->

# AIM wavefunction export and optional in-process analysis

This page separates three ChronusQ integration routes: portable WFX files,
structured `.aimh5` files, and an optional in-process AIM library. The source
facts below were reviewed at ChronusQ commit `8b9b95b`; the correlated
orbital follow-up below records the later source correction in commit
`97a96c987bb7d218b35779cfe26ec7e5a5ac7ad1`. These statements describe code
paths and build options; they do not certify a build, a downstream reader, or
scientific agreement for every exported state.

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

## State and density limits

WFX and `.aimh5` can preserve state identity, geometry, basis information,
orbital or spinor data, and available one- and two-particle RDM records. The
exporter records RDM basis scope, state links, trace checks, and coverage
reasons when available. A missing or uncertified 2-RDM is represented as
unavailable; a 1-RDM that supports topology or one-body integration does not
make the pair density exact. Do not claim exact basin interaction energies
(BIE) or other pair-density observables unless the consumer confirms a
matching, usable full-space pair density for that state.

For four-component SCF states, the native two-electron integral-class record
is emitted only when ChronusQ's operator matches the classes representable by
the AIM record. Approximated or partial integral classes, a scaled Gaunt or
gauge term, a non-default kinetic balance, and several other operator choices
are withheld with a reason. Kohn-Sham states do not get an integral-class
record because exchange-correlation is not represented by those four flags.
The host may still export the wavefunction, but a consumer must not treat an
absent record as a Dirac-Coulomb declaration.

## Correlated primary orbitals and archived RDMs

The source correction in commit `97a96c9` changes the standard orbital payload
for a completed, selected one-component closed-shell MCSCF/CI root when its
state-specific active 1-RDM passes validation. The standard `moOcc` and
`moPrim*` fields in WFX and `.aimh5` then contain the natural occupations and
natural orbitals of that selected active 1-RDM: inactive orbitals retain
occupation 2, and active occupations are in descending order. `moEnergies`
is omitted because these natural orbitals are not the reference Fock
eigenvectors.

The implementation is in `src/aim/aim_wfx_export.cxx` and
`src/aim/aim_wfx_natural_orbitals.hpp` at source commit
`97a96c987bb7d218b35779cfe26ec7e5a5ac7ad1`.

The extended orbital data stay in ChronusQ's reference basis. `nExtMO` and
`extMoPrim*` retain the reference electronic MOs, the archived full-space 1-RDM
retains the inactive block and selected active 1-RDM in that basis, and the
2-RDM remains in the active space with its explicit basis map to the reference
orbitals. The natural-orbital rotation changes the standard orbital payload;
it does not relabel the archived RDM tensors.

Before exporting the natural-orbital payload, the helper checks that the
selected active 1-RDM is finite and Hermitian, that its trace matches the
active electron count, that its occupations are in range, and that its
eigenvectors reconstruct the RDM. It also compares the reference and natural
orbital AO density matrices to a `1e-10` tolerance. If a selected RDM is
present but malformed or unreconstructible, `basisExportValid` is cleared and
both WFX and HDF5 writers refuse the export.

## Optional in-process AIM route

`CQ_ENABLE_AIM_DIRECT` is off by default. When enabled, the build includes the
bundled `aim.c`/`aim.h` and `aim_direct_bridge.cxx`, links HDF5 and either the
selected ChronusQ BLAS/LAPACK provider with a checked integer ABI or AIM's
internal C17 math kernels when `CQ_AIM_FORCE_INTERNAL_LINALG=ON` is explicitly
selected. At runtime, `CHRONUSQ_AIM_DIRECT` must be set to a nonempty value
other than `0`, and `CHRONUSQ_AIM_EXPORT_DIR` must also be set.

For a non-multicomponent wavefunction, the bridge copies the just-written
`.aimh5` file to `<stem>_aim.aimh5`, calls AIM's HDF5 project routine on that
copy, and can write `<stem>_aim.wfx`. Consequently the direct
non-multicomponent path needs `CQ_ENABLE_AIM_H5` as well as
`CQ_ENABLE_AIM_DIRECT`. For multicomponent states,
the bridge constructs the AIM multicomponent state from the selected, solved
ChronusQ snapshot and reports basin/species summary values to standard error.
The current bridge does not persist that detailed multicomponent result as an
AIM HDF5 analysis file. Its four-component multicomponent branch loads
electron density from the exported WFX state, so that path also depends on
WFX export.

The direct build option's current help string says `libaim 0.0.1`, while
`src/aim/AIM_BUNDLE.txt` identifies a pinned AIM 0.0.4 development candidate
and source commit. These are inconsistent version labels. The option text and
bundle provenance need reconciliation before the direct route is presented as
a versioned, qualified host feature.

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
`LICENSE`. The separately bundled AIM source retains `src/aim/LICENSE.aim`
and its MIT notice; distributions that include those sources must retain the
MIT license text. Keep `src/aim/AIM_BUNDLE.txt` with the vendored sources for
source and version provenance. This page does not replace either license or
notice.

Implementation references: [`CMakeLists.txt`](../CMakeLists.txt),
[`src/aim/CMakeLists.txt`](../src/aim/CMakeLists.txt),
[`src/aim/aim_wfx_export.cxx`](../src/aim/aim_wfx_export.cxx),
[`src/aim/aim_h5_writer.c`](../src/aim/aim_h5_writer.c),
[`src/aim/aim_direct_bridge.cxx`](../src/aim/aim_direct_bridge.cxx),
[`src/cxxapi/procedural.cxx`](../src/cxxapi/procedural.cxx),
[`src/aim/AIM_BUNDLE.txt`](../src/aim/AIM_BUNDLE.txt), and
[`tests/mcscf/aim_export.cxx`](../tests/mcscf/aim_export.cxx).
