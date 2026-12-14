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
    const char *kind;
    int32_t dimension;
    const double *re;
    const double *im; /* nullable for 1c */
} cq_aimh5_rdm1_block;

typedef struct cq_aimh5_rdm2_block {
    int32_t state_index;
    const char *kind;
    int32_t n_active;
    const double *re;
    const double *im; /* nullable for 1c */
} cq_aimh5_rdm2_block;

typedef struct cq_aimh5_mc_species {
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
} cq_aimh5_data;

/* Returns 0 on success, non-zero on HDF5 or argument error. */
int32_t cq_aimh5_write_file(const char *h5_path, const cq_aimh5_data *data);

#ifdef __cplusplus
}
#endif

#endif
