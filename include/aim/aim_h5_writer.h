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
#ifndef CHRONUSQ_AIM_H5_WRITER_H
#define CHRONUSQ_AIM_H5_WRITER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct cq_aimh5_rdm1_block {
    int32_t state_index;
    int64_t state_id;
    int64_t record_id;
    const char *kind;
    const char *spin_component;
    int32_t dimension;
    const double *re;
    const double *im; /* nullable for 1c */
} cq_aimh5_rdm1_block;

typedef struct cq_aimh5_rdm2_block {
    int32_t state_index;
    int64_t state_id;
    int64_t record_id;
    const char *kind;
    const char *spin_component;
    int32_t n_active;
    const char *basis_scope;
    int32_t full_space_reconstruction_supported;
    const double *re;
    const double *im; /* nullable for 1c */
} cq_aimh5_rdm2_block;

typedef struct cq_aimh5_rdm_link {
    int64_t record_id;
    uint64_t rank;
    int32_t wfx_ordinal;
    const char *density_kind;
    const char *storage;
} cq_aimh5_rdm_link;

typedef struct cq_aimh5_state_identity {
    int64_t state_id;
    const char *producer;
    const char *method;
    const char *symmetry;
    const char *spin_sector;
    const char *label;
    const char *ensemble_label;
    const char *data_status;
    int32_t has_native_root;
    int64_t native_root;
    int32_t native_root_index_base;
    int32_t native_root_resolved;
    int32_t has_multiplicity;
    int32_t multiplicity;
    int32_t has_spin_projection;
    double spin_projection;
    int32_t has_energy;
    double energy_hartree;
    int32_t has_ensemble_id;
    int64_t ensemble_id;
    int32_t has_ensemble_member;
    int32_t ensemble_member;
    int32_t has_ensemble_weight;
    double ensemble_weight;
    int32_t solved;
    int32_t converged;
    int32_t selected;
    int32_t n_links;
    const cq_aimh5_rdm_link *links;
} cq_aimh5_state_identity;

typedef struct cq_aimh5_rdm_basis_root {
    const char *basis_id;
    uint64_t n_functions;
} cq_aimh5_rdm_basis_root;

typedef struct cq_aimh5_rdm_basis_map {
    const char *basis_id;
    const char *parent_basis_id;
    int64_t state_id;
    uint64_t n_parent_functions;
    uint64_t n_functions;
    const double *coefficients_real;
    const uint64_t *active_to_parent;
} cq_aimh5_rdm_basis_map;

typedef struct cq_aimh5_rdm_coverage {
    int64_t state_id;
    uint64_t rank;
    int32_t species_count;
    const char *const *species_by_leg;
    const char *density_kind;
    const char *status;
    const char *reason;
} cq_aimh5_rdm_coverage;

typedef struct cq_aimh5_mc_species {
    int64_t state_id;
    const char *symbol;
    double mass_me;
    double charge;
    double spin;
    const char *statistics; /* "FERMION", "BOSON", or "DISTINGUISHABLE" */
    double n_particles;
    int32_t n_prims;
    const double *coordinates_bohr; /* [n_prims * 3] */
    const int32_t *lx;              /* [n_prims] */
    const int32_t *ly;              /* [n_prims] */
    const int32_t *lz;              /* [n_prims] */
    const double *exponents;        /* [n_prims] */
    int32_t n_orb;                  /* >0 => occ + orb_coeffs; 0 => prim_rdm1 */
    const double *occ;              /* nullable [n_orb] */
    const double *orb_coeffs;       /* nullable [n_orb * n_prims] */
    const double *prim_rdm1;        /* nullable [n_prims * n_prims] */
    int32_t has_ea_2rdm;
    int32_t ea_n_e_orb;
    int32_t ea_n_sp_orb;
    const double *gamma_ea;         /* nullable [(ea_n_e_orb * ea_n_sp_orb)^2] */
} cq_aimh5_mc_species;

typedef struct cq_aimh5_data {
    const char *title;
    const char *source_format; /* "AIM-WFX-3.0" or "PGA-WFX-2.0" */
    const char *keywords;
    const char *model;
    const char *rel_hamiltonian;
    double c_au;
    int32_t is_spinor;
    int32_t is_four_component;
    int32_t is_spin_free;
    int32_t pair_density_unavailable;

    /* geometry */
    int32_t n_atoms;
    double net_charge;
    double n_electrons;
    int32_t n_alpha;
    int32_t n_beta;
    int32_t multiplicity;
    const double *atomic_numbers; /* [n_atoms] */
    const double *nuclear_charges; /* [n_atoms] */
    const double *coords_bohr; /* [n_atoms * 3] */
    const char *nuclear_charge_model; /* "POINT" or "GAUSSIAN" */
    const double *nuclear_gaussian_exponents; /* nullable [n_atoms] */
    const double *nuclear_velocities_au; /* nullable [n_atoms * 3] */

    /* large / scalar primitives */
    int32_t n_prim_l;
    const int32_t *l_center0;
    const int32_t *l_lx;
    const int32_t *l_ly;
    const int32_t *l_lz;
    const double *l_exponents;

    /* Optional native contracted-shell archive, independent of unrolled data. */
    int32_t n_basis_shells;
    int32_t n_basis_shell_primitives;
    const int32_t *basis_shell_center0; /* [n_basis_shells] */
    const int32_t *basis_shell_l; /* [n_basis_shells] */
    const int32_t *basis_shell_is_cartesian; /* [n_basis_shells] */
    const int32_t *basis_shell_group; /* [n_basis_shells] */
    const int32_t *basis_shell_coefficients_normalized; /* [n_basis_shells] */
    const int32_t *basis_shell_primitive_offsets; /* [n_basis_shells + 1] */
    const double *basis_shell_exponents; /* [n_basis_shell_primitives] */
    const double *basis_shell_contraction_coefficients; /* [n_basis_shell_primitives] */

    /* small primitives (4c only) */
    int32_t n_prim_s;
    const int32_t *s_center0;
    const int32_t *s_lx;
    const int32_t *s_ly;
    const int32_t *s_lz;
    const double *s_exponents;

    /* 1c orbitals */
    int32_t n_mo;
    const double *mo_occ;
    const double *mo_energies;
    const double *mo_prim_re; /* [n_mo * n_prim_l] */
    const double *mo_prim_im; /* nullable */
    const char *const *mo_spin_types; /* nullable [n_mo] */
    int32_t n_ext_mo;
    const double *ext_mo_prim_re; /* nullable [n_ext_mo * n_prim_l] */

    /* 2c / 4c spinor basis */
    int32_t n_spinors;
    int32_t n_kramers_pairs;
    const int32_t *pair_index; /* [n_spinors] */
    const int32_t *kramers_partner; /* [n_spinors] */
    const double *spinor_energies; /* [n_spinors] */
    const double *spinor_occ; /* [n_spinors] */
    const int32_t *shell_class; /* [n_spinors] */
    const double *large_alpha_beta_re_im; /* [n_spinors * n_prim_l * 4] */
    const double *small_alpha_beta_re_im; /* [n_spinors * n_prim_s * 4] */

    /* RDMs */
    int32_t n_rdm1_blocks;
    const cq_aimh5_rdm1_block *rdm1_blocks;
    int32_t n_roots;
    int32_t n_active;
    const int32_t *active_indices0; /* [n_active] */
    int32_t n_rdm2_blocks;
    const cq_aimh5_rdm2_block *rdm2_blocks;

    /* The spin-free image of a two-component state that the host declares (WFX <AIM Spin-Free Image>): the spin-summed
     * 1-RDM and pair in the real natural orbitals of the charge density, kept in the scalar groups of the file next to
     * the spinor blocks, with the kind and the one-based ordinal of its 1-RDM block. kind NULL: no image. */
    const char *spin_free_image_kind;
    int32_t spin_free_image_ordinal;
    int32_t n_image_rdm1_blocks;
    const cq_aimh5_rdm1_block *image_rdm1_blocks;
    int32_t n_image_rdm2_blocks;
    const cq_aimh5_rdm2_block *image_rdm2_blocks;
    int32_t image_n_active;
    const int32_t *image_active_indices0; /* [image_n_active] */

    /* State identity and state-average provenance. */
    int32_t n_state_identities;
    const cq_aimh5_state_identity *state_identities;
    const char *rdm_wfx_orbital_basis_id;
    int32_t n_rdm_basis_roots;
    const cq_aimh5_rdm_basis_root *rdm_basis_roots;
    int32_t n_rdm_basis_maps;
    const cq_aimh5_rdm_basis_map *rdm_basis_maps;
    int32_t n_rdm_coverage;
    const cq_aimh5_rdm_coverage *rdm_coverage;
    int32_t state_average;
    int32_t n_sa_weights;
    const double *sa_weights;
    const int64_t *sa_state_ids;
    const char *small_basis_provenance;

    /* Total energy of the exported state (/system/energy_hartree), written when set. */
    int32_t has_system_energy;
    double system_energy_hartree;

    /* Producer-declared density convergence criterion (/system/scf_density_convergence), written when set. */
    int32_t has_system_scf_density_convergence;
    double system_scf_density_convergence;

    /* Native two-electron operator of a four-component SCF (/system): integral classes
     * LL, SL, SS, Gaunt (each 0 or 1) and the small-small model; written only when set. */
    int32_t has_two_electron_integral_classes;
    int32_t two_electron_integral_classes[4];
    const char *small_small_model; /* NONE for ChronusQ */

    /* Native energy manifest (/system/native_energy_terms): STATE, IDENTITY and the terms,
     * "total" first; written only when n_native_energy_terms > 0. */
    int32_t n_native_energy_terms;
    const char *native_energy_state;
    const char *native_energy_identity;
    const char *const *native_energy_term_names; /* [n_native_energy_terms], at most 31 bytes each */
    const double *native_energy_term_values;     /* [n_native_energy_terms], hartree */
    const char *native_4c_operator_metadata; /* optional raw body for /system/native_4c_operator_metadata */

    /* GAS metadata */
    int32_t n_gas;
    const int32_t *gas_n_orb; /* [n_gas] */
    const int32_t *gas_min_e; /* [n_gas] */
    const int32_t *gas_max_e; /* [n_gas] */

    /* multicomponent Non-BO quantum species */
    const char *mc_coordinate_frame;
    int32_t mc_rdm_norm; /* 1 = PARTICLE_COUNTING, 2 = UNIT */
    int32_t n_mc_species;
    const struct cq_aimh5_mc_species *mc_species;

    /* fields & trajectory */
    int32_t has_ext_field_frame;
    double ext_efield_au[3];
    double ext_bfield_au[3];
    int32_t has_gauge_origin;
    double gauge_origin_bohr[3];
    int32_t has_vector_potential;
    double vector_potential_au[3];
    int32_t london_giao;
    double time_au;
    int32_t time_step_index;
    int32_t is_td_frame;

    /* optional raw WFX provenance for wfx_passthrough */
    const char *raw_wfx_buf;
    size_t raw_wfx_len;

    /* Native two-electron approximation records (/system/two_electron_approximation), matching
     * AIM-WFX-3.0 <AIM Two-Electron Approximation>. Empty component and robust=-1 are unknown. */
    int32_t n_two_electron_approximations;
    const char *const *two_electron_approximation_components;
    const char *const *two_electron_approximation_methods;
    const char *const *two_electron_approximation_auxiliary_bases;
    const int32_t *two_electron_approximation_robust;

    /* Exchange-correlation functional definition of a Kohn-Sham state (/system/xc_definition), matching
     * AIM-WFX-3.0 <AIM Exchange-Correlation Functional Definition>; written only when has_xc_definition
     * is set. Each component is a libxc functional number (0: a host kernel without one), its
     * coefficient and its name (at most 47 bytes, no blanks). New members stay last. */
    int32_t has_xc_definition;
    int32_t xc_definition_version;
    const char *xc_definition_name;
    const char *xc_definition_evaluator;
    const char *xc_definition_spin_form;  /* "collinear" or "noncollinear" */
    const char *xc_definition_quadrature; /* nullable */
    double xc_definition_exact_exchange[3]; /* alpha, beta, omega: [alpha + beta erfc(omega r)] / r */
    int32_t xc_definition_exchange_in_two_electron;
    int32_t n_xc_definition_components;
    const int32_t *xc_definition_component_libxc_id;     /* [n_xc_definition_components] */
    const double *xc_definition_component_coefficient;   /* [n_xc_definition_components] */
    const char *const *xc_definition_component_name;     /* [n_xc_definition_components] */

    /* optional raw body of <AIM One-Electron Operator> for /system/one_electron_operator */
    const char *one_electron_operator;
    /* Optional runtime facts of each record (AUX_KIND, AUX_COUNT, THRESHOLD of the declaration): the
     * three arrays are written together when any is given; "" , -1 and a negative number are unknown. */
    const char *const *two_electron_approximation_auxiliary_kinds;
    const int32_t *two_electron_approximation_auxiliary_counts;
    const double *two_electron_approximation_thresholds;
} cq_aimh5_data;

/* Returns 0 on success, non-zero on HDF5 or argument error. */
int32_t cq_aimh5_write_file(const char *h5_path, const cq_aimh5_data *data);

#ifdef __cplusplus
}
#endif

#endif
