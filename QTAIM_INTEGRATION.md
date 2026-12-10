# QTAIM integration plan

Status: planning only. This file records the validation and adapter path; it does not add an exporter or claim that ChronusQ density output is already QTAIM-ready.

Coordinate this work with the [QTAIM integration roadmap](https://github.com/ecbrown/QTAIM/blob/qtaim/QC_INTEGRATION_ROADMAP.md) and the [WFX 3.0 extended-tag contract](https://github.com/ecbrown/QTAIM/blob/master/CONVENTIONS.md#44-qtaim-wfx-30-extended-tags).

## Native state route

ChronusQ's `-b <restart-file>` (default: `<input-stem>.bin`) is an HDF5 `SafeFile`. A converged `SingleSlater` state saves `SCF/1PDM`; `SafeFile` writes its scalar and any Pauli blocks as `SCF/1PDM_SCALAR`, `_MZ`, `_MY`, and `_MX`. When MOs are saved, `SCF/MO1` and `SCF/EPS1` are also available. The file stores molecule charge, multiplicity, electron count, nuclear charges and coordinates, plus basis data. Preserve the input and output that record the Hamiltonian controls, state, convergence, and occupations.

FCHK is only an initial-orbital guess route here: `fchkToCQMO` rejects `nC == 4`, and `FchkGuessMO` reports 4c as not implemented. Cube density output consumes `onePDM`, but the 4c large/small orbital cube path is explicitly unfinished; do not treat cube output as a complete four-component interchange until its density is checked against the full spinor state.

## First acceptance case: exact four-component state

Use a converged `reference = 4CHF` state with the exact Hamiltonian recorded, including Dirac-Coulomb/SSSS, Gaunt and Gauge choices, finite-nucleus model, kinetic balance, geometry, charge, multiplicity, basis, positive-energy occupations, and convergence. Compare with DIRAC using the same Hamiltonian and state. Retain the large and small components and document the AO index mapping for all stored density blocks. Check the full overlap-weighted trace against the electron count and compare the pointwise ρ = ψ†ψ values on identical coordinates with an independent DIRAC density.

After the file route is validated, add a same-state in-process call through the QTAIM C17 ABI as an optional direct path and compare it with the file-based result. Do not label a WFX path complete for 4c until its component content and the QTAIM reader mapping satisfy the referenced contract.
