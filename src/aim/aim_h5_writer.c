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

#include <aim/aim_h5_writer.h>

#include <hdf5.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static pthread_mutex_t g_cq_aimh5_mutex = PTHREAD_MUTEX_INITIALIZER;

static int h5_put_str_attr(hid_t obj, const char *name, const char *val) {
    if (!val) val = "";
    size_t slen = strlen(val);
    hid_t tid = H5Tcopy(H5T_C_S1);
    if (tid < 0) return 0;
    H5Tset_size(tid, slen > 0 ? slen : 1);
    H5Tset_strpad(tid, H5T_STR_NULLTERM);
    hid_t sid = H5Screate(H5S_SCALAR);
    int ok = 0;
    if (sid >= 0) {
        hid_t aid = H5Acreate2(obj, name, tid, sid, H5P_DEFAULT, H5P_DEFAULT);
        if (aid >= 0) {
            const char *buf = slen > 0 ? val : "";
            ok = (H5Awrite(aid, tid, buf) >= 0);
            H5Aclose(aid);
        }
        H5Sclose(sid);
    }
    H5Tclose(tid);
    return ok;
}

static int h5_put_i32_attr(hid_t obj, const char *name, int32_t val) {
    hid_t sid = H5Screate(H5S_SCALAR);
    int ok = 0;
    if (sid >= 0) {
        hid_t aid = H5Acreate2(obj, name, H5T_NATIVE_INT32, sid, H5P_DEFAULT, H5P_DEFAULT);
        if (aid >= 0) {
            ok = (H5Awrite(aid, H5T_NATIVE_INT32, &val) >= 0);
            H5Aclose(aid);
        }
        H5Sclose(sid);
    }
    return ok;
}

static int h5_put_i64_attr(hid_t obj, const char *name, int64_t val) {
    hid_t sid = H5Screate(H5S_SCALAR);
    int ok = 0;
    if (sid >= 0) {
        hid_t aid = H5Acreate2(obj, name, H5T_NATIVE_INT64, sid, H5P_DEFAULT, H5P_DEFAULT);
        if (aid >= 0) {
            ok = (H5Awrite(aid, H5T_NATIVE_INT64, &val) >= 0);
            H5Aclose(aid);
        }
        H5Sclose(sid);
    }
    return ok;
}

/* The raw (unsymmetrised) coupled-cluster pair densities carry the kind of their state with a suffix _RAW: they are
 * archive records only, never an entry of the legacy active-2RDM datasets, which AIM matches to the state by kind. */
static int cq_h5_kind_is_raw(const char *kind) {
    size_t n = kind ? strlen(kind) : 0u;
    return n > 4u && strcmp(kind + n - 4u, "_RAW") == 0;
}

static int cq_h5_kind_is_cc(const char *kind) {
    if (!kind) return 0;
    if (strcmp(kind, "CC_LAMBDA_UNRELAXED") == 0 || strcmp(kind, "EOM_CC_UNRELAXED") == 0) return 1;
    if (!cq_h5_kind_is_raw(kind)) return 0;
    return strncmp(kind, "CC_LAMBDA_UNRELAXED", 19u) == 0 || strncmp(kind, "EOM_CC_UNRELAXED", 16u) == 0;
}


static int h5_put_str_scalar(hid_t grp, const char *name, const char *val) {
    if (!val) val = "";
    size_t slen = strlen(val);
    hid_t tid = H5Tcopy(H5T_C_S1);
    if (tid < 0) return 0;
    H5Tset_size(tid, slen > 0 ? slen : 1);
    H5Tset_strpad(tid, H5T_STR_NULLTERM);
    hid_t sid = H5Screate(H5S_SCALAR);
    int ok = 0;
    if (sid >= 0) {
        hid_t did = H5Dcreate2(grp, name, tid, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (did >= 0) {
            const char *buf = slen > 0 ? val : "";
            ok = (H5Dwrite(did, tid, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf) >= 0);
            H5Dclose(did);
        }
        H5Sclose(sid);
    }
    H5Tclose(tid);
    return ok;
}

static int h5_put_i32_scalar(hid_t grp, const char *name, int32_t val) {
    hid_t sid = H5Screate(H5S_SCALAR);
    int ok = 0;
    if (sid >= 0) {
        hid_t did = H5Dcreate2(grp, name, H5T_NATIVE_INT32, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (did >= 0) {
            ok = (H5Dwrite(did, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, &val) >= 0);
            H5Dclose(did);
        }
        H5Sclose(sid);
    }
    return ok;
}

static int h5_put_i64_scalar(hid_t grp, const char *name, int64_t val) {
    hid_t sid = H5Screate(H5S_SCALAR);
    int ok = 0;
    if (sid >= 0) {
        hid_t did = H5Dcreate2(grp, name, H5T_NATIVE_INT64, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (did >= 0) {
            ok = (H5Dwrite(did, H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, &val) >= 0);
            H5Dclose(did);
        }
        H5Sclose(sid);
    }
    return ok;
}

static int h5_put_f64_scalar(hid_t grp, const char *name, double val) {
    hid_t sid = H5Screate(H5S_SCALAR);
    int ok = 0;
    if (sid >= 0) {
        hid_t did = H5Dcreate2(grp, name, H5T_NATIVE_DOUBLE, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (did >= 0) {
            ok = (H5Dwrite(did, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, &val) >= 0);
            H5Dclose(did);
        }
        H5Sclose(sid);
    }
    return ok;
}

static int h5_put_i32_arr(hid_t grp, const char *name, int rank, const hsize_t *dims, const int32_t *buf) {
    hid_t sid = H5Screate_simple(rank, dims, NULL);
    int ok = 0;
    if (sid >= 0) {
        hid_t did = H5Dcreate2(grp, name, H5T_NATIVE_INT32, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (did >= 0) {
            ok = (H5Dwrite(did, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf) >= 0);
            H5Dclose(did);
        }
        H5Sclose(sid);
    }
    return ok;
}

static int h5_put_i64_arr(hid_t grp, const char *name, int rank, const hsize_t *dims, const int64_t *buf) {
    hid_t sid = H5Screate_simple(rank, dims, NULL);
    int ok = 0;
    if (sid >= 0) {
        hid_t did = H5Dcreate2(grp, name, H5T_NATIVE_INT64, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (did >= 0) {
            ok = (H5Dwrite(did, H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf) >= 0);
            H5Dclose(did);
        }
        H5Sclose(sid);
    }
    return ok;
}

static int h5_put_f64_arr(hid_t grp, const char *name, int rank, const hsize_t *dims, const double *buf) {
    hid_t sid = H5Screate_simple(rank, dims, NULL);
    int ok = 0;
    if (sid >= 0) {
        hid_t did = H5Dcreate2(grp, name, H5T_NATIVE_DOUBLE, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (did >= 0) {
            ok = (H5Dwrite(did, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf) >= 0);
            H5Dclose(did);
        }
        H5Sclose(sid);
    }
    return ok;
}

static int h5_put_u8_arr(hid_t grp, const char *name, int rank, const hsize_t *dims, const uint8_t *buf) {
    hid_t sid = H5Screate_simple(rank, dims, NULL);
    int ok = 0;
    if (sid >= 0) {
        hid_t did = H5Dcreate2(grp, name, H5T_NATIVE_UINT8, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (did >= 0) {
            ok = (H5Dwrite(did, H5T_NATIVE_UINT8, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf) >= 0);
            H5Dclose(did);
        }
        H5Sclose(sid);
    }
    return ok;
}

static int h5_put_str_arr(hid_t grp, const char *name, size_t count, size_t width, const char *buf) {
    hid_t tid = H5Tcopy(H5T_C_S1);
    if (tid < 0) return 0;
    H5Tset_size(tid, width);
    H5Tset_strpad(tid, H5T_STR_NULLTERM);
    hsize_t dims[1] = {(hsize_t)count};
    hid_t sid = H5Screate_simple(1, dims, NULL);
    int ok = 0;
    if (sid >= 0) {
        hid_t did = H5Dcreate2(grp, name, tid, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (did >= 0) {
            ok = (H5Dwrite(did, tid, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf) >= 0);
            H5Dclose(did);
        }
        H5Sclose(sid);
    }
    H5Tclose(tid);
    return ok;
}

static int h5_u64_to_i64(uint64_t value, int64_t *out) {
    if (!out || value > (uint64_t)INT64_MAX) return 0;
    *out = (int64_t)value;
    return 1;
}

static int h5_rdm_name(char *name, size_t capacity, const char *prefix, size_t ordinal) {
    int n;
    if (!name || capacity == 0u || !prefix) return 0;
    n = snprintf(name, capacity, "%s_%020zu", prefix, ordinal);
    return n > 0 && (size_t)n < capacity;
}

static int write_rdm_catalog(hid_t g_rdm, const cq_aimh5_data *d) {
    int ok = 1;
    hid_t gs = -1, gt = -1, gr = -1, gm = -1, gc = -1;
    size_t nrecords;
    int64_t counts[5];
    if (!d) return 0;
    if (d->n_state_identities < 0 || d->n_rdm_basis_roots < 0 ||
        d->n_rdm_basis_maps < 0 || d->n_rdm_coverage < 0 ||
        d->n_rdm1_blocks < 0 || d->n_rdm2_blocks < 0 ||
        (d->n_state_identities > 0 && !d->state_identities) ||
        (d->n_rdm_basis_roots > 0 && !d->rdm_basis_roots) ||
        (d->n_rdm_basis_maps > 0 && !d->rdm_basis_maps) ||
        (d->n_rdm_coverage > 0 && !d->rdm_coverage) ||
        (d->n_rdm1_blocks > 0 && !d->rdm1_blocks) ||
        (d->n_rdm2_blocks > 0 && !d->rdm2_blocks) ||
        (size_t)d->n_rdm1_blocks > SIZE_MAX - (size_t)d->n_rdm2_blocks ||
        !h5_u64_to_i64((uint64_t)d->n_state_identities, &counts[0]) ||
        !h5_u64_to_i64((uint64_t)d->n_rdm_basis_roots, &counts[2]) ||
        !h5_u64_to_i64((uint64_t)d->n_rdm_basis_maps, &counts[3]) ||
        !h5_u64_to_i64((uint64_t)d->n_rdm_coverage, &counts[4])) return 0;
    nrecords = (size_t)d->n_rdm1_blocks + (size_t)d->n_rdm2_blocks;
    if (!h5_u64_to_i64((uint64_t)nrecords, &counts[1])) return 0;

    if (!h5_put_i32_scalar(g_rdm, "schema_version", 1)) return 0;
    gs = H5Gcreate2(g_rdm, "state_catalog", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    gt = H5Gcreate2(g_rdm, "tensors", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    gr = H5Gcreate2(g_rdm, "basis_roots", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    gm = H5Gcreate2(g_rdm, "basis_maps", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    gc = H5Gcreate2(g_rdm, "coverage", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (gs < 0 || gt < 0 || gr < 0 || gm < 0 || gc < 0) ok = 0;
    if (ok) ok = h5_put_i64_attr(gs, "record_count", counts[0]) &&
                 h5_put_i64_attr(gt, "record_count", counts[1]) &&
                 h5_put_i64_attr(gr, "record_count", counts[2]) &&
                 h5_put_i64_attr(gm, "record_count", counts[3]) &&
                 h5_put_i64_attr(gc, "record_count", counts[4]);

    for (int32_t i = 0; ok && i < d->n_state_identities; ++i) {
        const cq_aimh5_state_identity *src = &d->state_identities[i];
        char name[40];
        if (src->n_links < 0 || (src->n_links > 0 && !src->links) ||
            !h5_rdm_name(name, sizeof(name), "state", (size_t)i)) { ok = 0; break; }
        hid_t g = H5Gcreate2(gs, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (g < 0) { ok = 0; break; }
        ok = h5_put_i64_scalar(g, "state_id", src->state_id) &&
             h5_put_i32_scalar(g, "has_native_root", src->has_native_root ? 1 : 0) &&
             h5_put_i32_scalar(g, "has_ensemble_id", src->has_ensemble_id ? 1 : 0) &&
             h5_put_i32_scalar(g, "has_ensemble_member", src->has_ensemble_member ? 1 : 0) &&
             h5_put_i32_scalar(g, "has_multiplicity", src->has_multiplicity ? 1 : 0) &&
             h5_put_i32_scalar(g, "has_spin_projection", src->has_spin_projection ? 1 : 0) &&
             h5_put_i32_scalar(g, "has_energy", src->has_energy ? 1 : 0) &&
             h5_put_i32_scalar(g, "has_ensemble_weight", src->has_ensemble_weight ? 1 : 0) &&
             h5_put_i32_scalar(g, "solved", src->solved ? 1 : 0) &&
             h5_put_i32_scalar(g, "converged", src->converged ? 1 : 0) &&
             h5_put_i32_scalar(g, "selected", src->selected ? 1 : 0);
        if (ok && src->producer && src->producer[0]) ok = h5_put_str_scalar(g, "producer", src->producer);
        if (ok && src->method && src->method[0]) ok = h5_put_str_scalar(g, "method", src->method);
        if (ok && src->spin_sector && src->spin_sector[0]) ok = h5_put_str_scalar(g, "spin_sector", src->spin_sector);
        if (ok && src->label && src->label[0]) ok = h5_put_str_scalar(g, "label", src->label);
        if (ok && src->ensemble_label && src->ensemble_label[0])
            ok = h5_put_str_scalar(g, "ensemble_label", src->ensemble_label);
        if (ok && src->data_status && src->data_status[0]) ok = h5_put_str_scalar(g, "data_status", src->data_status);
        if (ok && src->symmetry && src->symmetry[0])
            ok = h5_put_str_scalar(g, "symmetry", src->symmetry);
        if (ok && src->has_native_root)
            ok = h5_put_i64_scalar(g, "native_root", src->native_root) &&
                 h5_put_i32_scalar(g, "root_index_base", src->native_root_index_base) &&
                 h5_put_i32_scalar(g, "root_resolved", src->native_root_resolved ? 1 : 0);
        if (ok && src->has_ensemble_id) ok = h5_put_i64_scalar(g, "ensemble_id", src->ensemble_id);
        if (ok && src->has_multiplicity) ok = h5_put_i32_scalar(g, "multiplicity", src->multiplicity);
        if (ok && src->has_spin_projection) ok = h5_put_f64_scalar(g, "spin_projection", src->spin_projection);
        if (ok && src->has_energy) ok = h5_put_f64_scalar(g, "energy_hartree", src->energy_hartree);
        if (ok && src->has_ensemble_weight) ok = h5_put_f64_scalar(g, "ensemble_weight", src->ensemble_weight);
        if (ok && src->has_ensemble_member)
            ok = h5_put_i32_scalar(g, "ensemble_member", src->ensemble_member ? 1 : 0);
        hid_t gl = ok ? H5Gcreate2(g, "links", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT) : -1;
        if (ok && gl < 0) ok = 0;
        if (ok) ok = h5_put_i64_attr(gl, "record_count", (int64_t)src->n_links);
        for (int32_t j = 0; ok && j < src->n_links; ++j) {
            const cq_aimh5_rdm_link *link = &src->links[j];
            char lname[40];
            int64_t rank = 0;
            if (!h5_rdm_name(lname, sizeof(lname), "link", (size_t)j) ||
                !h5_u64_to_i64(link->rank, &rank)) { ok = 0; break; }
            hid_t lg = H5Gcreate2(gl, lname, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            if (lg < 0) { ok = 0; break; }
            ok = h5_put_i64_scalar(lg, "state_id", src->state_id) &&
                 h5_put_i64_scalar(lg, "record_id", link->record_id) &&
                 h5_put_i64_scalar(lg, "rank", rank) &&
                 h5_put_i32_scalar(lg, "wfx_ordinal", link->wfx_ordinal) &&
                 h5_put_str_scalar(lg, "density_kind", link->density_kind) &&
                 h5_put_str_scalar(lg, "storage", link->storage);
            H5Gclose(lg);
        }
        if (gl >= 0) H5Gclose(gl);
        H5Gclose(g);
    }

    for (int32_t i = 0; ok && i < d->n_rdm_basis_roots; ++i) {
        const cq_aimh5_rdm_basis_root *root = &d->rdm_basis_roots[i];
        char name[40];
        int64_t nfunctions = 0;
        if (!h5_rdm_name(name, sizeof(name), "root", (size_t)i) ||
            !h5_u64_to_i64(root->n_functions, &nfunctions)) { ok = 0; break; }
        hid_t g = H5Gcreate2(gr, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (g < 0) { ok = 0; break; }
        ok = h5_put_str_scalar(g, "basis_id", root->basis_id) &&
             h5_put_i64_scalar(g, "n_functions", nfunctions);
        H5Gclose(g);
    }

    if (ok && d->rdm_wfx_orbital_basis_id && d->rdm_wfx_orbital_basis_id[0])
        ok = h5_put_str_scalar(gm, "wfx_orbital_basis_id", d->rdm_wfx_orbital_basis_id);
    for (int32_t i = 0; ok && i < d->n_rdm_basis_maps; ++i) {
        const cq_aimh5_rdm_basis_map *map = &d->rdm_basis_maps[i];
        char name[40];
        int64_t np = 0, nf = 0;
        if (!h5_rdm_name(name, sizeof(name), "map", (size_t)i) ||
            !h5_u64_to_i64(map->n_parent_functions, &np) ||
            !h5_u64_to_i64(map->n_functions, &nf) ||
            map->n_parent_functions == 0u || map->n_functions == 0u ||
            map->n_parent_functions > (uint64_t)(SIZE_MAX / (size_t)map->n_functions)) { ok = 0; break; }
        size_t nvalues = (size_t)map->n_parent_functions * (size_t)map->n_functions;
        if (!map->coefficients_real || nvalues > SIZE_MAX / sizeof(double)) { ok = 0; break; }
        int64_t *active = NULL;
        if (map->active_to_parent) {
            if (map->n_functions > (uint64_t)(SIZE_MAX / sizeof(int64_t))) { ok = 0; break; }
            active = (int64_t *)malloc((size_t)map->n_functions * sizeof(int64_t));
            if (!active) { ok = 0; break; }
            for (size_t j = 0u; j < (size_t)map->n_functions; ++j)
                if (!h5_u64_to_i64(map->active_to_parent[j], &active[j])) { ok = 0; break; }
        }
        hid_t g = ok ? H5Gcreate2(gm, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT) : -1;
        if (g < 0) ok = 0;
        if (ok) {
            hsize_t shape[2] = {(hsize_t)map->n_parent_functions, (hsize_t)map->n_functions};
            hsize_t activeShape[1] = {(hsize_t)map->n_functions};
            if ((uint64_t)shape[0] != map->n_parent_functions || (uint64_t)shape[1] != map->n_functions) ok = 0;
            else ok = h5_put_str_scalar(g, "basis_id", map->basis_id) &&
                h5_put_str_scalar(g, "parent_basis_id", map->parent_basis_id) &&
                h5_put_i64_scalar(g, "state_id", map->state_id) &&
                h5_put_i64_scalar(g, "n_parent_functions", np) &&
                h5_put_i64_scalar(g, "n_functions", nf) &&
                h5_put_i32_scalar(g, "has_imag", 0) &&
                h5_put_i32_scalar(g, "has_active_to_parent", map->active_to_parent ? 1 : 0) &&
                h5_put_f64_arr(g, "coefficients_real", 2, shape, map->coefficients_real);
            if (ok && map->active_to_parent) ok = h5_put_i64_arr(g, "active_to_parent", 1, activeShape, active);
        }
        free(active);
        if (g >= 0) H5Gclose(g);
    }

    for (int32_t i = 0; ok && i < d->n_rdm_coverage; ++i) {
        const cq_aimh5_rdm_coverage *coverage = &d->rdm_coverage[i];
        char name[40];
        int64_t rank = 0;
        if (coverage->species_count < 0 || !coverage->species_by_leg ||
            !h5_rdm_name(name, sizeof(name), "coverage", (size_t)i) ||
            !h5_u64_to_i64(coverage->rank, &rank) || coverage->species_count != rank) { ok = 0; break; }
        hid_t g = H5Gcreate2(gc, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (g < 0) { ok = 0; break; }
        ok = h5_put_i64_scalar(g, "state_id", coverage->state_id) &&
             h5_put_i64_scalar(g, "rank", rank) &&
             h5_put_i64_scalar(g, "species_count", coverage->species_count) &&
             h5_put_str_scalar(g, "density_kind", coverage->density_kind) &&
             h5_put_str_scalar(g, "status", coverage->status) &&
             h5_put_str_scalar(g, "reason", coverage->reason);
        for (int32_t leg = 0; ok && leg < coverage->species_count; ++leg) {
            char lname[40];
            if (!h5_rdm_name(lname, sizeof(lname), "species_leg", (size_t)leg)) { ok = 0; break; }
            hid_t lg = H5Gcreate2(g, lname, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            if (lg < 0) { ok = 0; break; }
            ok = h5_put_i32_scalar(lg, "leg_ordinal", leg) &&
                 h5_put_str_scalar(lg, "species", coverage->species_by_leg[leg]);
            H5Gclose(lg);
        }
        H5Gclose(g);
    }

    /* Each exported state-specific tensor is also written as a canonical
     * archive record so that the catalog links resolve in AIM-H5. */
    size_t ordinal = 0u;
    for (int32_t blockIndex = 0; ok && blockIndex < d->n_rdm1_blocks; ++blockIndex, ++ordinal) {
        const cq_aimh5_rdm1_block *block = &d->rdm1_blocks[blockIndex];
        char name[40];
        int64_t nAxes = 2, valueCount = 0;
        if (block->dimension <= 0 || (size_t)block->dimension > SIZE_MAX / (size_t)block->dimension ||
            !h5_rdm_name(name, sizeof(name), "record", ordinal)) { ok = 0; break; }
        size_t n2 = (size_t)block->dimension * (size_t)block->dimension;
        if (!h5_u64_to_i64((uint64_t)n2, &valueCount) || !block->re || block->record_id < 0) { ok = 0; break; }
        double traceReal = 0.0, traceImag = 0.0;
        for (int32_t diagonal = 0; diagonal < block->dimension; ++diagonal) {
            size_t index = (size_t)diagonal * (size_t)block->dimension + (size_t)diagonal;
            traceReal += block->re[index];
            if (block->im) traceImag += block->im[index];
        }
        double expectedTraceReal = d->n_electrons;
        int traceVerified = isfinite(traceReal) && isfinite(traceImag) &&
            isfinite(expectedTraceReal) &&
            fabs(traceReal - expectedTraceReal) <= 1.0e-8 * (1.0 + fabs(expectedTraceReal)) &&
            fabs(traceImag) <= 1.0e-8;
        hid_t g = H5Gcreate2(gt, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (g < 0) { ok = 0; break; }
        int64_t dims[2] = {block->dimension, block->dimension};
        const char *species[2] = {"electron", "electron"};
        const char *basis = d->is_spinor ? "chronusq_electron_spinors" :
            (d->rdm_wfx_orbital_basis_id && d->rdm_wfx_orbital_basis_id[0]
                 ? d->rdm_wfx_orbital_basis_id : "chronusq_electron_orbitals");
        hsize_t dimsH5[1] = {2u}, valueH5[1] = {(hsize_t)n2};
        ok = h5_put_i64_scalar(g, "record_id", block->record_id) &&
             h5_put_i64_scalar(g, "bra_state_id", block->state_id) &&
             h5_put_i64_scalar(g, "ket_state_id", block->state_id) &&
             h5_put_i64_scalar(g, "rank", 1) && h5_put_i64_scalar(g, "n_axes", nAxes) &&
             h5_put_i64_scalar(g, "value_count", valueCount) &&
             h5_put_str_scalar(g, "density_kind", block->kind) &&
             h5_put_str_scalar(g, "normalization", "PARTICLE_COUNTING") &&
             h5_put_str_scalar(g, "basis_scope", "full_space") &&
             h5_put_str_scalar(g, "representation", block->im ? "COMPLEX" : "REAL") &&
             h5_put_str_scalar(g, "index_convention", "aim.rdm.normal_ordered.v1") &&
             h5_put_str_scalar(g, "metric_convention", "orthonormal_delta") &&
             h5_put_str_scalar(g, "label", "ChronusQ state-specific 1-RDM") &&
             h5_put_i32_scalar(g, "has_source_axis_permutation", 0) &&
             h5_put_i32_scalar(g, "has_imag", block->im ? 1 : 0) &&
             h5_put_i32_scalar(g, "has_trace", 1) && h5_put_i32_scalar(g, "has_expected_trace", 1) &&
             h5_put_i32_scalar(g, "trace_verified", traceVerified) && h5_put_f64_scalar(g, "trace_tolerance", 1.0e-8) &&
             h5_put_f64_scalar(g, "trace_real", traceReal) && h5_put_f64_scalar(g, "trace_imag", traceImag) &&
             h5_put_f64_scalar(g, "expected_trace_real", expectedTraceReal) && h5_put_f64_scalar(g, "expected_trace_imag", 0.0) &&
             h5_put_i64_arr(g, "dimensions", 1, dimsH5, dims);
        for (int32_t axis = 0; ok && axis < 2; ++axis) {
            char aname[40];
            if (!h5_rdm_name(aname, sizeof(aname), "axis", (size_t)axis)) { ok = 0; break; }
            hid_t ga = H5Gcreate2(g, aname, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            if (ga < 0) { ok = 0; break; }
            ok = h5_put_i32_scalar(ga, "axis_ordinal", axis) &&
                 h5_put_i64_scalar(ga, "dimension", dims[axis]) &&
                 h5_put_str_scalar(ga, "species", species[axis]) &&
                 h5_put_str_scalar(ga, "basis_id", basis);
            if (ok && block->spin_component && block->spin_component[0])
                ok = h5_put_str_scalar(ga, "spin_component", block->spin_component);
            H5Gclose(ga);
        }
        if (ok) ok = h5_put_f64_arr(g, "real_values", 1, valueH5, block->re);
        if (ok && block->im) ok = h5_put_f64_arr(g, "imag_values", 1, valueH5, block->im);
        H5Gclose(g);
    }
    for (int32_t blockIndex = 0; ok && blockIndex < d->n_rdm2_blocks; ++blockIndex, ++ordinal) {
        const cq_aimh5_rdm2_block *block = &d->rdm2_blocks[blockIndex];
        char name[40];
        if (block->n_active <= 0 || (size_t)block->n_active > SIZE_MAX / (size_t)block->n_active) { ok = 0; break; }
        size_t n2 = (size_t)block->n_active * (size_t)block->n_active;
        if (n2 > SIZE_MAX / n2 || !h5_rdm_name(name, sizeof(name), "record", ordinal)) { ok = 0; break; }
        size_t n4 = n2 * n2;
        int64_t valueCount = 0;
        if (!h5_u64_to_i64((uint64_t)n4, &valueCount) || !block->re || block->record_id < 0) { ok = 0; break; }
        double *canonicalRe = (double *)malloc(n4 * sizeof(double));
        double *canonicalIm = block->im ? (double *)malloc(n4 * sizeof(double)) : NULL;
        if (!canonicalRe || (block->im && !canonicalIm)) { free(canonicalRe); free(canonicalIm); ok = 0; break; }
        size_t n = (size_t)block->n_active;
        for (size_t p = 0; p < n; ++p)
            for (size_t q = 0; q < n; ++q)
                for (size_t r = 0; r < n; ++r)
                    for (size_t s = 0; s < n; ++s) {
                        size_t source = (((p * n + q) * n + r) * n) + s;
                        size_t canonical = (((p * n + r) * n + q) * n) + s;
                        canonicalRe[canonical] = block->re[source];
                        if (canonicalIm) canonicalIm[canonical] = block->im[source];
                    }
        double traceReal = 0.0, traceImag = 0.0;
        for (size_t p = 0; p < n; ++p)
            for (size_t r = 0; r < n; ++r) {
                /* Canonical axes are [p,r,q,s]; trace over [p,r,p,r],
                 * equivalent to source chemist-order P2[p,p,r,r]. */
                size_t traceIndex = (((p * n + r) * n + p) * n) + r;
                traceReal += canonicalRe[traceIndex];
                if (canonicalIm) traceImag += canonicalIm[traceIndex];
            }
        int32_t hasExpectedTrace = 0, traceVerified = 0;
        double expectedTraceReal = 0.0;
        const int fullSpace = block->basis_scope &&
            strcmp(block->basis_scope, "full_space") == 0;
        const int ccPair = cq_h5_kind_is_cc(block->kind);
        const int rawPair = cq_h5_kind_is_raw(block->kind);
        const cq_aimh5_rdm1_block *one = NULL;
        if (fullSpace && ccPair) {
            /* the density of a coupled-cluster state, Hermitian part or raw: the particle-counting trace is N(N-1) */
            expectedTraceReal = d->n_electrons * (d->n_electrons - 1.0);
            hasExpectedTrace = isfinite(expectedTraceReal) ? 1 : 0;
            traceVerified = hasExpectedTrace && isfinite(traceReal) && isfinite(traceImag) &&
                fabs(traceReal - expectedTraceReal) <= 1.0e-8 * (1.0 + fabs(expectedTraceReal)) &&
                fabs(traceImag) <= 1.0e-8;
        } else if (fullSpace && block->kind && strcmp(block->kind, "HF_DETERMINANT") == 0 &&
            d->rdm1_blocks && d->n_rdm1_blocks > 0) {
            for (int32_t i = 0; i < d->n_rdm1_blocks; ++i) {
                const cq_aimh5_rdm1_block *candidate = &d->rdm1_blocks[i];
                if (candidate->state_id == block->state_id && candidate->kind &&
                    strcmp(candidate->kind, block->kind) == 0 &&
                    candidate->dimension == block->n_active && candidate->re) {
                    one = candidate;
                    break;
                }
            }
            if (one) {
                expectedTraceReal = d->n_electrons * (d->n_electrons - 1.0);
                hasExpectedTrace = isfinite(expectedTraceReal) ? 1 : 0;
            }
            traceVerified = hasExpectedTrace && block->full_space_reconstruction_supported &&
                isfinite(traceReal) && isfinite(traceImag) &&
                fabs(traceReal - expectedTraceReal) <= 1.0e-8 * (1.0 + fabs(expectedTraceReal)) &&
                fabs(traceImag) <= 1.0e-8;
        } else if (!fullSpace && d->active_indices0 && d->rdm1_blocks && d->n_rdm1_blocks > 0 &&
            d->n_active == block->n_active && d->n_active > 0) {
            for (int32_t i = 0; i < d->n_rdm1_blocks; ++i) {
                const cq_aimh5_rdm1_block *candidate = &d->rdm1_blocks[i];
                if (candidate->state_id == block->state_id && candidate->kind && block->kind &&
                    strcmp(candidate->kind, block->kind) == 0 && candidate->dimension > 0 && candidate->re) {
                    one = candidate;
                    break;
                }
            }
            if (one && (size_t)one->dimension <= SIZE_MAX / (size_t)one->dimension &&
                d->n_active <= one->dimension) {
                double activeElectrons = 0.0;
                int validActiveMap = 1;
                for (int32_t a = 0; a < d->n_active; ++a) {
                    int32_t orbital = d->active_indices0[a];
                    if (orbital < 0 || orbital >= one->dimension) {
                        validActiveMap = 0;
                        break;
                    }
                    activeElectrons += one->re[(size_t)orbital * (size_t)one->dimension + (size_t)orbital];
                }
                if (validActiveMap && isfinite(activeElectrons)) {
                    expectedTraceReal = activeElectrons * (activeElectrons - 1.0);
                    hasExpectedTrace = isfinite(expectedTraceReal) ? 1 : 0;
                    traceVerified = hasExpectedTrace && isfinite(traceReal) && isfinite(traceImag) &&
                        fabs(traceReal - expectedTraceReal) <= 1.0e-8 * (1.0 + fabs(expectedTraceReal)) &&
                        fabs(traceImag) <= 1.0e-8;
                }
            }
        }
        hid_t g = H5Gcreate2(gt, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (g < 0) { free(canonicalRe); free(canonicalIm); ok = 0; break; }
        int64_t nAxes = 4;
        int64_t dims[4] = {block->n_active, block->n_active, block->n_active, block->n_active};
        int64_t permutation[4] = {0, 2, 1, 3};
        const char *basis = fullSpace ? (d->is_spinor ? "chronusq_electron_spinors" : "chronusq_electron_orbitals")
                                      : "chronusq_electron_active_orbitals";
        hsize_t dimsH5[1] = {4u}, permH5[1] = {4u}, valueH5[1] = {(hsize_t)n4};
        ok = h5_put_i64_scalar(g, "record_id", block->record_id) &&
             h5_put_i64_scalar(g, "bra_state_id", block->state_id) &&
             h5_put_i64_scalar(g, "ket_state_id", block->state_id) &&
             h5_put_i64_scalar(g, "rank", 2) && h5_put_i64_scalar(g, "n_axes", nAxes) &&
             h5_put_i64_scalar(g, "value_count", valueCount) &&
             h5_put_str_scalar(g, "density_kind", block->kind) &&
             h5_put_str_scalar(g, "normalization", "PARTICLE_COUNTING") &&
             h5_put_str_scalar(g, "basis_scope", fullSpace ? "full_space" : "active_space") &&
             h5_put_str_scalar(g, "representation", block->im ? "COMPLEX" : "REAL") &&
             h5_put_str_scalar(g, "index_convention", "aim.rdm.normal_ordered.v1") &&
             h5_put_str_scalar(g, "source_index_convention", "chronusq.chemist_p2.p_q_r_s") &&
             h5_put_str_scalar(g, "metric_convention", "orthonormal_delta") &&
             h5_put_str_scalar(g, "label", ccPair
                 ? (rawPair ? "ChronusQ unrelaxed coupled-cluster pair density, raw (not Hermitian; not used by AIM)"
                            : "ChronusQ unrelaxed coupled-cluster pair density, Hermitian part (the density AIM uses)")
                 : fullSpace
                 ? "ChronusQ RHF determinant-factorized full-space 2-RDM"
                 : "ChronusQ state-specific active 2-RDM") &&
             h5_put_i32_scalar(g, "full_space_reconstruction_supported",
                 block->full_space_reconstruction_supported ? 1 : 0) &&
             h5_put_i32_scalar(g, "has_source_axis_permutation", 1) &&
             h5_put_i32_scalar(g, "has_imag", block->im ? 1 : 0) &&
             h5_put_i32_scalar(g, "has_trace", 1) && h5_put_i32_scalar(g, "has_expected_trace", hasExpectedTrace) &&
             h5_put_i32_scalar(g, "trace_verified", traceVerified) && h5_put_f64_scalar(g, "trace_tolerance", 1.0e-8) &&
             h5_put_f64_scalar(g, "trace_real", traceReal) && h5_put_f64_scalar(g, "trace_imag", traceImag) &&
             h5_put_f64_scalar(g, "expected_trace_real", expectedTraceReal) &&
             h5_put_f64_scalar(g, "expected_trace_imag", 0.0) &&
             h5_put_i64_arr(g, "dimensions", 1, dimsH5, dims) &&
             h5_put_i64_arr(g, "source_axis_permutation", 1, permH5, permutation);
        for (int32_t axis = 0; ok && axis < 4; ++axis) {
            char aname[40];
            if (!h5_rdm_name(aname, sizeof(aname), "axis", (size_t)axis)) { ok = 0; break; }
            hid_t ga = H5Gcreate2(g, aname, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            if (ga < 0) { ok = 0; break; }
            ok = h5_put_i32_scalar(ga, "axis_ordinal", axis) &&
                 h5_put_i64_scalar(ga, "dimension", dims[axis]) &&
                 h5_put_str_scalar(ga, "species", "electron") &&
                 h5_put_str_scalar(ga, "basis_id", basis);
            if (ok && block->spin_component && block->spin_component[0])
                ok = h5_put_str_scalar(ga, "spin_component", block->spin_component);
            H5Gclose(ga);
        }
        if (ok) ok = h5_put_f64_arr(g, "real_values", 1, valueH5, canonicalRe);
        if (ok && canonicalIm) ok = h5_put_f64_arr(g, "imag_values", 1, valueH5, canonicalIm);
        free(canonicalRe);
        free(canonicalIm);
        H5Gclose(g);
    }

    if (gc >= 0) H5Gclose(gc);
    if (gm >= 0) H5Gclose(gm);
    if (gr >= 0) H5Gclose(gr);
    if (gt >= 0) H5Gclose(gt);
    if (gs >= 0) H5Gclose(gs);
    return ok;
}

/* /system/native_energy_terms: the host's decomposition of the exported state's total energy. */
/* /rdm/state_specific_1rdm from the scalar 1-RDM blocks (the spin-free image of a two-component state included) */
static int cq_h5_put_state_specific_1rdm(hid_t g_rdm, int32_t n_blocks, const cq_aimh5_rdm1_block *blocks)
{
    int ok = 1;
    if (ok && n_blocks > 0 && blocks) {
        hid_t gss = H5Gcreate2(g_rdm, "state_specific_1rdm", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (gss < 0) ok = 0;
        else {
            int32_t nblk = n_blocks;
            int32_t dim = blocks[0].dimension;
            size_t n2 = (size_t)dim * (size_t)dim;
            int32_t *st_idx = (int32_t *)calloc((size_t)nblk, sizeof(int32_t));
            int64_t *st_id = (int64_t *)calloc((size_t)nblk, sizeof(int64_t));
            char *kbuf = (char *)calloc((size_t)nblk * 32u, 1u);
            double *mats = (double *)calloc((size_t)nblk * n2, sizeof(double));
            if (!st_idx || !st_id || !kbuf || !mats) ok = 0;
            else {
                for (int32_t b = 0; b < nblk; ++b) {
                    st_idx[b] = blocks[b].state_index;
                    st_id[b] = blocks[b].state_id;
                    snprintf(kbuf + (size_t)b * 32u, 32u, "%s",
                             blocks[b].kind ? blocks[b].kind : "MCSCF");
                    memcpy(mats + (size_t)b * n2, blocks[b].re, n2 * sizeof(double));
                }
                hsize_t db1[1] = {(hsize_t)nblk};
                hsize_t dm3[3] = {(hsize_t)nblk, (hsize_t)dim, (hsize_t)dim};
                ok = h5_put_i32_scalar(gss, "block_count", nblk) &&
                     h5_put_i32_scalar(gss, "dimension", dim) &&
                     h5_put_i32_arr(gss, "state_index", 1, db1, st_idx) &&
                     h5_put_i64_arr(gss, "state_id", 1, db1, st_id) &&
                     h5_put_str_arr(gss, "kind", (size_t)nblk, 32u, kbuf) &&
                     h5_put_f64_arr(gss, "matrices", 3, dm3, mats);
            }
            free(st_idx); free(st_id); free(kbuf); free(mats);
            H5Gclose(gss);
        }
    }
    return ok;
}

/* /rdm/active_2rdm from the scalar pair blocks, the raw records of a coupled-cluster state left out */
static int cq_h5_put_active_2rdm(hid_t g_rdm, int32_t n_blocks, const cq_aimh5_rdm2_block *blocks, int32_t n_active,
                                 const int32_t *active_indices0)
{
    int ok = 1;
    if (ok && n_blocks > 0 && n_active > 0 && blocks) {
        hid_t ga2 = H5Gcreate2(g_rdm, "active_2rdm", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (ga2 < 0) ok = 0;
        else {
            int32_t nblk = 0;
            for (int32_t b = 0; b < n_blocks; ++b)
                if (!cq_h5_kind_is_raw(blocks[b].kind)) ++nblk;
            size_t na = (size_t)n_active;
            size_t n4 = na * na * na * na;
            int32_t *st_idx = (int32_t *)calloc((size_t)nblk, sizeof(int32_t));
            int64_t *st_id = (int64_t *)calloc((size_t)nblk, sizeof(int64_t));
            int32_t *reconstruction = (int32_t *)calloc((size_t)nblk, sizeof(int32_t));
            char *kbuf = (char *)calloc((size_t)nblk * 64u, 1u);
            char *scope_buf = (char *)calloc((size_t)nblk * 32u, 1u);
            double *tens = (double *)calloc((size_t)nblk * n4, sizeof(double));
            if (nblk == 0 || !st_idx || !st_id || !reconstruction || !kbuf || !scope_buf || !tens) ok = 0;
            else {
                int32_t k = 0;
                for (int32_t b = 0; b < n_blocks; ++b) {
                    if (cq_h5_kind_is_raw(blocks[b].kind)) continue;
                    st_idx[k] = blocks[b].state_index;
                    st_id[k] = blocks[b].state_id;
                    reconstruction[k] = blocks[b].full_space_reconstruction_supported ? 1 : 0;
                    snprintf(kbuf + (size_t)k * 64u, 64u, "%s",
                             blocks[b].kind ? blocks[b].kind : "MCSCF");
                    snprintf(scope_buf + (size_t)k * 32u, 32u, "%s",
                             blocks[b].basis_scope ? blocks[b].basis_scope : "active_space");
                    memcpy(tens + (size_t)k * n4, blocks[b].re, n4 * sizeof(double));
                    ++k;
                }
                hsize_t da[1] = {na}, db1[1] = {(hsize_t)nblk};
                hsize_t dt[2] = {(hsize_t)nblk, (hsize_t)n4};
                ok = h5_put_i32_scalar(ga2, "n_active", n_active) &&
                     h5_put_i32_scalar(ga2, "block_count", nblk) &&
                     h5_put_str_scalar(ga2, "basis_scope", "active_space") &&
                     h5_put_i32_arr(ga2, "active_mo_indices", 1, da, active_indices0) &&
                     h5_put_i32_arr(ga2, "state_index", 1, db1, st_idx) &&
                     h5_put_i64_arr(ga2, "state_id", 1, db1, st_id) &&
                     h5_put_str_arr(ga2, "kind", (size_t)nblk, 64u, kbuf) &&
                     h5_put_str_arr(ga2, "basis_scope_by_block", (size_t)nblk, 32u, scope_buf) &&
                     h5_put_i32_arr(ga2, "full_space_reconstruction_supported", 1, db1, reconstruction) &&
                     h5_put_f64_arr(ga2, "tensors", 2, dt, tens);
            }
            free(st_idx); free(st_id); free(reconstruction); free(kbuf); free(scope_buf); free(tens);
            H5Gclose(ga2);
        }
    }
    return ok;
}

static int write_native_energy_terms(hid_t g_sys, const cq_aimh5_data *d) {
    enum { NAME_WIDTH = 32, MAX_TERMS = 32 };
    const int32_t n = d->n_native_energy_terms;
    if (n <= 0 || n > MAX_TERMS || !d->native_energy_term_names || !d->native_energy_term_values ||
        !d->native_energy_state || !d->native_energy_identity) return 0;
    char names[MAX_TERMS * NAME_WIDTH];
    memset(names, 0, sizeof(names));
    for (int32_t k = 0; k < n; ++k) {
        const char *name = d->native_energy_term_names[k];
        const size_t len = name ? strlen(name) : 0u;
        if (len == 0u || len >= NAME_WIDTH) return 0;
        memcpy(names + (size_t)k * NAME_WIDTH, name, len);
    }
    hid_t g = H5Gcreate2(g_sys, "native_energy_terms", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (g < 0) return 0;
    hsize_t dn[1] = {(hsize_t)n};
    const int ok = h5_put_str_scalar(g, "state", d->native_energy_state) &&
                   h5_put_str_scalar(g, "identity", d->native_energy_identity) &&
                   h5_put_str_arr(g, "names", (size_t)n, NAME_WIDTH, names) &&
                   h5_put_f64_arr(g, "values_hartree", 1, dn, d->native_energy_term_values);
    H5Gclose(g);
    return ok;
}

/* /system/xc_definition: the exchange-correlation functional of a Kohn-Sham state, from AIM-WFX-3.0
 * <AIM Exchange-Correlation Functional Definition>. */
static int write_xc_definition(hid_t g_sys, const cq_aimh5_data *d) {
    enum { NAME_WIDTH = 48, MAX_COMPONENTS = 16 };
    const int32_t n = d->n_xc_definition_components;
    if (n <= 0 || n > MAX_COMPONENTS || !d->xc_definition_component_libxc_id ||
        !d->xc_definition_component_coefficient || !d->xc_definition_component_name ||
        !d->xc_definition_name || !d->xc_definition_evaluator || !d->xc_definition_spin_form) return 0;
    char names[MAX_COMPONENTS * NAME_WIDTH];
    memset(names, 0, sizeof(names));
    for (int32_t k = 0; k < n; ++k) {
        const char *name = d->xc_definition_component_name[k];
        const size_t len = name ? strlen(name) : 0u;
        if (len == 0u || len >= NAME_WIDTH || strchr(name, ' ')) return 0;
        memcpy(names + (size_t)k * NAME_WIDTH, name, len);
    }
    hid_t g = H5Gcreate2(g_sys, "xc_definition", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (g < 0) return 0;
    hsize_t dn[1] = {(hsize_t)n}, d3[1] = {3};
    int ok = h5_put_i32_scalar(g, "version", d->xc_definition_version) &&
             h5_put_str_scalar(g, "name", d->xc_definition_name) &&
             h5_put_str_scalar(g, "evaluator", d->xc_definition_evaluator) &&
             h5_put_str_scalar(g, "spin_form", d->xc_definition_spin_form) &&
             h5_put_f64_arr(g, "exact_exchange", 1, d3, d->xc_definition_exact_exchange) &&
             h5_put_i32_scalar(g, "exchange_in_two_electron", d->xc_definition_exchange_in_two_electron) &&
             h5_put_i32_arr(g, "component_libxc_id", 1, dn, d->xc_definition_component_libxc_id) &&
             h5_put_f64_arr(g, "component_coefficient", 1, dn, d->xc_definition_component_coefficient) &&
             h5_put_str_arr(g, "component_name", (size_t)n, NAME_WIDTH, names);
    if (ok && d->xc_definition_quadrature && d->xc_definition_quadrature[0])
        ok = h5_put_str_scalar(g, "quadrature", d->xc_definition_quadrature);
    H5Gclose(g);
    return ok;
}

/* /system/two_electron_approximation: records from AIM-WFX-3.0 <AIM Two-Electron Approximation>. */
static int copy_approximation_field(char *dst, size_t width, const char *src) {
    if (!src) return 1;
    const size_t len = strlen(src);
    if (len >= width || strchr(src, '\n') || strchr(src, '\r')) return 0;
    memcpy(dst, src, len);
    return 1;
}

static int write_two_electron_approximations(hid_t g_sys, const cq_aimh5_data *d) {
    enum { COMPONENT_WIDTH = 16, METHOD_WIDTH = 32, AUXILIARY_BASIS_WIDTH = 96 };
    const int32_t n = d->n_two_electron_approximations;
    if (n < 0) return 0;
    if (n == 0) return 1;
    if (!d->two_electron_approximation_components || !d->two_electron_approximation_methods ||
        !d->two_electron_approximation_auxiliary_bases || !d->two_electron_approximation_robust)
        return 0;
    const size_t count = (size_t)n;
    if (count > SIZE_MAX / COMPONENT_WIDTH || count > SIZE_MAX / METHOD_WIDTH ||
        count > SIZE_MAX / AUXILIARY_BASIS_WIDTH) return 0;
    char *components = (char *)calloc(count, COMPONENT_WIDTH);
    char *methods = (char *)calloc(count, METHOD_WIDTH);
    char *auxiliaryBases = (char *)calloc(count, AUXILIARY_BASIS_WIDTH);
    if (!components || !methods || !auxiliaryBases) {
        free(components);
        free(methods);
        free(auxiliaryBases);
        return 0;
    }
    int ok = 1;
    for (int32_t k = 0; ok && k < n; ++k) {
        const size_t i = (size_t)k;
        ok = copy_approximation_field(components + i * COMPONENT_WIDTH, COMPONENT_WIDTH,
                                      d->two_electron_approximation_components[k]) &&
             copy_approximation_field(methods + i * METHOD_WIDTH, METHOD_WIDTH,
                                      d->two_electron_approximation_methods[k]) &&
             copy_approximation_field(auxiliaryBases + i * AUXILIARY_BASIS_WIDTH,
                                      AUXILIARY_BASIS_WIDTH,
                                      d->two_electron_approximation_auxiliary_bases[k]) &&
             d->two_electron_approximation_robust[k] >= -1 &&
             d->two_electron_approximation_robust[k] <= 1;
    }
    if (!ok) {
        free(components);
        free(methods);
        free(auxiliaryBases);
        return 0;
    }

    hid_t g = H5Gcreate2(g_sys, "two_electron_approximation", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (g < 0) {
        free(components);
        free(methods);
        free(auxiliaryBases);
        return 0;
    }
    hsize_t dn[1] = {(hsize_t)n};
    ok = h5_put_i32_scalar(g, "n_records", n) &&
         h5_put_str_arr(g, "component", count, COMPONENT_WIDTH, components) &&
         h5_put_str_arr(g, "method", count, METHOD_WIDTH, methods) &&
         h5_put_str_arr(g, "auxiliary_basis", count, AUXILIARY_BASIS_WIDTH, auxiliaryBases) &&
         h5_put_i32_arr(g, "robust", 1, dn, d->two_electron_approximation_robust);
    /* AUX_KIND, AUX_COUNT and THRESHOLD of each record, when the exporter knows them */
    if (ok && (d->two_electron_approximation_auxiliary_kinds ||
               d->two_electron_approximation_auxiliary_counts || d->two_electron_approximation_thresholds)) {
        enum { AUXILIARY_KIND_WIDTH = 32 };
        char *kinds = count <= SIZE_MAX / AUXILIARY_KIND_WIDTH ? (char *)calloc(count, AUXILIARY_KIND_WIDTH) : NULL;
        int32_t *counts = (int32_t *)malloc(count * sizeof(int32_t));
        double *thresholds = (double *)malloc(count * sizeof(double));
        ok = kinds && counts && thresholds;
        for (int32_t k = 0; ok && k < n; ++k) {
            const size_t i = (size_t)k;
            counts[i] = d->two_electron_approximation_auxiliary_counts ? d->two_electron_approximation_auxiliary_counts[k] : -1;
            thresholds[i] = d->two_electron_approximation_thresholds ? d->two_electron_approximation_thresholds[k] : -1.0;
            ok = counts[i] >= -1 && isfinite(thresholds[i]) &&
                 copy_approximation_field(kinds + i * AUXILIARY_KIND_WIDTH, AUXILIARY_KIND_WIDTH,
                     d->two_electron_approximation_auxiliary_kinds ? d->two_electron_approximation_auxiliary_kinds[k] : NULL);
        }
        ok = ok && h5_put_str_arr(g, "aux_kind", count, AUXILIARY_KIND_WIDTH, kinds) &&
             h5_put_i32_arr(g, "aux_count", 1, dn, counts) &&
             h5_put_f64_arr(g, "threshold", 1, dn, thresholds);
        free(kinds);
        free(counts);
        free(thresholds);
    }
    H5Gclose(g);
    free(components);
    free(methods);
    free(auxiliaryBases);
    return ok;
}

static int write_unrolled_prims(
    hid_t g_basis, const char *space_name, int32_t n_prim,
    const int32_t *ctr0, const int32_t *lx, const int32_t *ly, const int32_t *lz,
    const double *exps) {
    hid_t gs = H5Gcreate2(g_basis, space_name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (gs < 0) return 0;
    hid_t gu = H5Gcreate2(gs, "unrolled_primitives", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (gu < 0) {
        H5Gclose(gs);
        return 0;
    }
    hsize_t dp[1] = {(hsize_t)n_prim};
    int ok = h5_put_i32_scalar(gu, "n_primitives", n_prim) &&
             h5_put_i32_arr(gu, "center_index", 1, dp, ctr0) &&
             h5_put_i32_arr(gu, "lx", 1, dp, lx) &&
             h5_put_i32_arr(gu, "ly", 1, dp, ly) &&
             h5_put_i32_arr(gu, "lz", 1, dp, lz) &&
             h5_put_f64_arr(gu, "exponents", 1, dp, exps);
    H5Gclose(gu);
    H5Gclose(gs);
    return ok;
}

static int write_contracted_shells(
    hid_t g_basis, const char *space_name, const cq_aimh5_data *d) {
    if (d->n_basis_shells < 0 || d->n_basis_shell_primitives < 0) return 0;
    if (d->n_basis_shells == 0) return d->n_basis_shell_primitives == 0;
    if (d->n_basis_shell_primitives <= 0 || !d->basis_shell_center0 || !d->basis_shell_l ||
        !d->basis_shell_is_cartesian || !d->basis_shell_group ||
        !d->basis_shell_coefficients_normalized || !d->basis_shell_primitive_offsets ||
        !d->basis_shell_exponents || !d->basis_shell_contraction_coefficients ||
        d->basis_shell_primitive_offsets[0] != 0 ||
        d->basis_shell_primitive_offsets[d->n_basis_shells] != d->n_basis_shell_primitives)
        return 0;
    for (int32_t i = 0; i < d->n_basis_shells; ++i) {
        int32_t p0 = d->basis_shell_primitive_offsets[i];
        int32_t p1 = d->basis_shell_primitive_offsets[i + 1];
        if (p0 < 0 || p1 <= p0 || p1 > d->n_basis_shell_primitives ||
            d->basis_shell_center0[i] < 0 || d->basis_shell_center0[i] >= d->n_atoms ||
            d->basis_shell_l[i] < 0 ||
            (d->basis_shell_is_cartesian[i] != 0 && d->basis_shell_is_cartesian[i] != 1) ||
            d->basis_shell_group[i] < 0 ||
            (d->basis_shell_coefficients_normalized[i] != 0 &&
             d->basis_shell_coefficients_normalized[i] != 1)) return 0;
    }

    hid_t gs = H5Gopen2(g_basis, space_name, H5P_DEFAULT);
    if (gs < 0) return 0;
    hid_t gc = H5Gcreate2(gs, "contracted_shells", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (gc < 0) { H5Gclose(gs); return 0; }
    hsize_t ds[1] = {(hsize_t)d->n_basis_shells};
    hsize_t doff[1] = {(hsize_t)d->n_basis_shells + 1u};
    hsize_t dp[1] = {(hsize_t)d->n_basis_shell_primitives};
    int ok = h5_put_i32_scalar(gc, "n_shell_records", d->n_basis_shells) &&
             h5_put_i32_scalar(gc, "n_primitives", d->n_basis_shell_primitives) &&
             h5_put_i32_arr(gc, "center_index", 1, ds, d->basis_shell_center0) &&
             h5_put_i32_arr(gc, "angular_momentum", 1, ds, d->basis_shell_l) &&
             h5_put_i32_arr(gc, "is_cartesian", 1, ds, d->basis_shell_is_cartesian) &&
             h5_put_i32_arr(gc, "group_index", 1, ds, d->basis_shell_group) &&
             h5_put_i32_arr(gc, "coefficients_are_normalized", 1, ds,
                            d->basis_shell_coefficients_normalized) &&
             h5_put_i32_arr(gc, "primitive_offsets", 1, doff, d->basis_shell_primitive_offsets) &&
             h5_put_f64_arr(gc, "exponents", 1, dp, d->basis_shell_exponents) &&
             h5_put_f64_arr(gc, "contraction_coefficients", 1, dp,
                            d->basis_shell_contraction_coefficients);
    H5Gclose(gc);
    H5Gclose(gs);
    return ok;
}

static int write_dataset_locked(hid_t fid, const cq_aimh5_data *d) {
    const char *title = d->title ? d->title : "ChronusQ Calculation";
    const char *src_fmt = d->source_format ? d->source_format : (d->is_spinor ? "PGA-WFX-2.0" : "AIM-WFX-3.0");

    int ok = h5_put_i32_attr(fid, "index_base", 0) &&
             h5_put_str_attr(fid, "format", "aimh5") &&
             h5_put_str_attr(fid, "format_name", "AIM HDF5") &&
             h5_put_str_attr(fid, "format_version", "1.0.0") &&
             h5_put_str_attr(fid, "units", "hartree_atomic_units") &&
             h5_put_str_attr(fid, "title", title) &&
             h5_put_str_attr(fid, "source_format", src_fmt);

    static const char *const group_names[14] = {
        "geometry", "system", "basis", "orbitals", "rdm", "fields",
        "multicomponent", "integrals", "approx_density", "aim",
        "metadata", "trajectory", "response", "wfx_passthrough"
    };
    hid_t g[14];
    for (int i = 0; i < 14; ++i) g[i] = -1;
    for (int i = 0; ok && i < 14; ++i) {
        g[i] = H5Gcreate2(fid, group_names[i], H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (g[i] < 0) ok = 0;
    }

    hid_t g_geom = g[0], g_sys = g[1], g_basis = g[2], g_orb = g[3], g_rdm = g[4];
    hid_t g_fld = g[5], g_mc = g[6], g_int = g[7], g_approx = g[8], g_aim = g[9];
    hid_t g_meta = g[10], g_traj = g[11], g_pass = g[13];

    if (ok) {
        ok = h5_put_i32_scalar(g_int, "has_integrals", 0) &&
             h5_put_i32_attr(g_approx, "present", 0) &&
             h5_put_str_scalar(g_aim, "status", "pending") &&
             h5_put_i32_scalar(g_aim, "has_topology", 0) &&
             h5_put_i32_scalar(g_aim, "has_basins", 0) &&
             h5_put_i32_scalar(g_aim, "has_bie", 0) &&
             h5_put_str_scalar(g_meta, "producer", "ChronusQ") &&
             h5_put_str_scalar(g_meta, "format_version", "1.0.0") &&
             h5_put_str_scalar(g_meta, "wfx_source_tag", src_fmt);
        if (ok && d->n_mc_species <= 0)
            ok = h5_put_i32_scalar(g_mc, "n_species", 0);
    }

    /* 1. /geometry */
    if (ok && d->n_atoms > 0) {
        hsize_t da[1] = {(hsize_t)d->n_atoms};
        hsize_t dc[2] = {(hsize_t)d->n_atoms, 3};
        ok = h5_put_i32_scalar(g_geom, "n_atoms", d->n_atoms) &&
             h5_put_f64_arr(g_geom, "atomic_numbers", 1, da, d->atomic_numbers) &&
             h5_put_f64_arr(g_geom, "nuclear_charges", 1, da, d->nuclear_charges) &&
             h5_put_f64_arr(g_geom, "coordinates_bohr", 2, dc, d->coords_bohr) &&
             h5_put_str_scalar(g_geom, "nuclear_charge_model",
                               d->nuclear_charge_model ? d->nuclear_charge_model : "POINT");
        if (ok && d->nuclear_gaussian_exponents)
            ok = h5_put_f64_arr(g_geom, "nuclear_gaussian_exponents", 1, da, d->nuclear_gaussian_exponents);
        if (ok && d->nuclear_velocities_au)
            ok = h5_put_f64_arr(g_geom, "nuclear_velocities_au", 2, dc, d->nuclear_velocities_au);
    }

    /* 2. /system */
    if (ok) {
        ok = h5_put_str_scalar(g_sys, "title", title) &&
             h5_put_str_scalar(g_sys, "keywords", d->keywords ? d->keywords : "GTO") &&
             h5_put_str_scalar(g_sys, "model", d->model ? d->model : "SCF") &&
             h5_put_f64_scalar(g_sys, "net_charge", d->net_charge) &&
             h5_put_f64_scalar(g_sys, "n_electrons", d->n_electrons) &&
             h5_put_i32_scalar(g_sys, "multiplicity", d->multiplicity) &&
             h5_put_i32_scalar(g_sys, "is_four_component", d->is_four_component ? 1 : 0) &&
             h5_put_i32_scalar(g_sys, "is_spinor", d->is_spinor ? 1 : 0) &&
             h5_put_i32_scalar(g_sys, "is_spin_free", d->is_spin_free ? 1 : 0) &&
             h5_put_f64_scalar(g_sys, "c_au", d->c_au > 0.0 ? d->c_au : 137.035999074) &&
             h5_put_i32_scalar(g_sys, "pair_density_unavailable", d->pair_density_unavailable ? 1 : 0);
        if (ok && !d->is_spinor)
            ok = h5_put_i32_scalar(g_sys, "n_alpha_electrons", d->n_alpha) &&
                 h5_put_i32_scalar(g_sys, "n_beta_electrons", d->n_beta);
        if (ok && d->rel_hamiltonian && d->rel_hamiltonian[0] && strcmp(d->rel_hamiltonian, "NONE") != 0)
            ok = h5_put_str_scalar(g_sys, "relativistic_hamiltonian", d->rel_hamiltonian);
        if (ok && d->has_system_energy)
            ok = h5_put_f64_scalar(g_sys, "energy_hartree", d->system_energy_hartree);
        if (ok && d->has_system_scf_density_convergence) {
            if (!isfinite(d->system_scf_density_convergence) || !(d->system_scf_density_convergence > 0.0)) ok = 0;
            else ok = h5_put_f64_scalar(g_sys, "scf_density_convergence", d->system_scf_density_convergence);
        }
        if (ok && d->has_two_electron_integral_classes) {
            hsize_t d4[1] = {4};
            ok = h5_put_i32_arr(g_sys, "two_electron_integral_classes", 1, d4,
                                d->two_electron_integral_classes) &&
                 h5_put_str_scalar(g_sys, "small_small_model",
                                   d->small_small_model && d->small_small_model[0] ? d->small_small_model : "NONE");
        }
        if (ok && d->n_native_energy_terms > 0) ok = write_native_energy_terms(g_sys, d);
        if (ok && d->has_xc_definition) ok = write_xc_definition(g_sys, d);
        if (ok) ok = write_two_electron_approximations(g_sys, d);
        if (ok && d->native_4c_operator_metadata && d->native_4c_operator_metadata[0])
            ok = h5_put_str_scalar(g_sys, "native_4c_operator_metadata",
                                   d->native_4c_operator_metadata);
        if (ok && d->one_electron_operator && d->one_electron_operator[0])
            ok = h5_put_str_scalar(g_sys, "one_electron_operator", d->one_electron_operator);
        if (ok)
            ok = h5_put_str_scalar(g_sys, "aim_extended_wfx_version", "AIM-WFX-3.0  ChronusQ");
        if (ok && d->is_spinor)
            ok = h5_put_str_scalar(g_sys, "pga_extended_wfx_version", "PGA-WFX-2.0  ChronusQ");
    }

    /* 3. /basis & 4. /orbitals & 5. /rdm */
    const char *large_space = d->is_spinor ? "electronic_large" : "electronic_scalar";
    if (ok && d->n_prim_l > 0) {
        ok = write_unrolled_prims(g_basis, large_space,
                                  d->n_prim_l, d->l_center0, d->l_lx, d->l_ly, d->l_lz, d->l_exponents);
    }
    if (ok) ok = write_contracted_shells(g_basis, large_space, d);
    if (ok && d->is_spinor && d->n_prim_s > 0) {
        ok = write_unrolled_prims(g_basis, "electronic_small", d->n_prim_s,
                                  d->s_center0, d->s_lx, d->s_ly, d->s_lz, d->s_exponents);
        if (ok && d->small_basis_provenance) {
            hid_t gs = H5Gopen2(g_basis, "electronic_small", H5P_DEFAULT);
            if (gs < 0) ok = 0;
            else {
                ok = h5_put_str_scalar(gs, "representation_provenance", d->small_basis_provenance);
                H5Gclose(gs);
            }
        }
    }
    if (ok && d->n_mo > 0 && d->n_prim_l > 0) {
        hsize_t dno[1] = {(hsize_t)d->n_mo};
        hsize_t dmc[2] = {(hsize_t)d->n_mo, (hsize_t)d->n_prim_l};
        ok = h5_put_i32_scalar(g_orb, "mo_count", d->n_mo) &&
             h5_put_f64_arr(g_orb, "occupations", 1, dno, d->mo_occ) &&
             h5_put_f64_arr(g_orb, "prim_coeffs_re", 2, dmc, d->mo_prim_re);
        if (ok && d->mo_prim_im)
            ok = h5_put_f64_arr(g_orb, "prim_coeffs_im", 2, dmc, d->mo_prim_im);
        if (ok && d->mo_energies)
            ok = h5_put_f64_arr(g_orb, "energies_hartree", 1, dno, d->mo_energies);
        if (ok && d->mo_spin_types) {
            char *sp_buf = (char *)calloc((size_t)d->n_mo * 16u, 1u);
            if (!sp_buf) ok = 0;
            else {
                for (int32_t m = 0; m < d->n_mo; ++m)
                    snprintf(sp_buf + (size_t)m * 16u, 16u, "%s",
                             d->mo_spin_types[m] ? d->mo_spin_types[m] : "Alpha and Beta");
                ok = h5_put_str_arr(g_orb, "spin_types", (size_t)d->n_mo, 16u, sp_buf);
                free(sp_buf);
            }
        }
        if (ok && d->n_ext_mo > 0 && d->ext_mo_prim_re) {
            hsize_t dex[2] = {(hsize_t)d->n_ext_mo, (hsize_t)d->n_prim_l};
            ok = h5_put_i32_scalar(g_orb, "extended_mo_count", d->n_ext_mo) &&
                 h5_put_f64_arr(g_orb, "extended_prim_coeffs_re", 2, dex, d->ext_mo_prim_re);
        }
    }
    if (ok && !d->is_spinor) {
        if (ok) ok = cq_h5_put_state_specific_1rdm(g_rdm, d->n_rdm1_blocks, d->rdm1_blocks);
        if (ok) ok = cq_h5_put_active_2rdm(g_rdm, d->n_rdm2_blocks, d->rdm2_blocks, d->n_active, d->active_indices0);
    } else if (ok) {
        if (ok && d->n_spinors > 0) {
            ok = h5_put_i32_scalar(g_orb, "n_spinors", d->n_spinors) &&
                 h5_put_i32_scalar(g_orb, "n_kramers_pairs", d->n_kramers_pairs);
            if (ok) {
                hid_t gspb = H5Gcreate2(g_orb, "spinor_basis", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
                if (gspb < 0) ok = 0;
                else {
                    hsize_t ds1[1] = {(hsize_t)d->n_spinors};
                    hsize_t dla[3] = {(hsize_t)d->n_spinors, (hsize_t)d->n_prim_l, 4};
                    ok = h5_put_i32_arr(gspb, "pair_index", 1, ds1, d->pair_index) &&
                         h5_put_i32_arr(gspb, "kramers_partner", 1, ds1, d->kramers_partner) &&
                         h5_put_f64_arr(gspb, "energies_hartree", 1, ds1, d->spinor_energies) &&
                         h5_put_f64_arr(gspb, "occupations", 1, ds1, d->spinor_occ) &&
                         h5_put_i32_arr(gspb, "shell_class", 1, ds1, d->shell_class) &&
                         h5_put_f64_arr(gspb, "large_alpha_beta_re_im", 3, dla, d->large_alpha_beta_re_im);
                    if (ok && d->n_prim_s > 0 && d->small_alpha_beta_re_im) {
                        hsize_t dsa[3] = {(hsize_t)d->n_spinors, (hsize_t)d->n_prim_s, 4};
                        ok = h5_put_f64_arr(gspb, "small_alpha_beta_re_im", 3, dsa, d->small_alpha_beta_re_im);
                    }
                    H5Gclose(gspb);
                }
            }
        }
        if (ok && d->n_rdm1_blocks > 0 && d->rdm1_blocks) {
            hid_t gk1 = H5Gcreate2(g_rdm, "kramers_1rdm", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            if (gk1 < 0) ok = 0;
            else {
                int32_t nblk = d->n_rdm1_blocks;
                int32_t dim = d->rdm1_blocks[0].dimension;
                size_t n2 = (size_t)dim * (size_t)dim;
                int32_t *st_idx = (int32_t *)calloc((size_t)nblk, sizeof(int32_t));
                int64_t *st_id = (int64_t *)calloc((size_t)nblk, sizeof(int64_t));
                int32_t *dims_a = (int32_t *)calloc((size_t)nblk, sizeof(int32_t));
                char *kbuf = (char *)calloc((size_t)nblk * 64u, 1u);
                double *dre = (double *)calloc((size_t)nblk * n2, sizeof(double));
                double *dim_arr = (double *)calloc((size_t)nblk * n2, sizeof(double));
                if (!st_idx || !st_id || !dims_a || !kbuf || !dre || !dim_arr) ok = 0;
                else {
                    for (int32_t b = 0; b < nblk; ++b) {
                        st_idx[b] = d->rdm1_blocks[b].state_index;
                        st_id[b] = d->rdm1_blocks[b].state_id;
                        dims_a[b] = d->rdm1_blocks[b].dimension;
                        snprintf(kbuf + (size_t)b * 64u, 64u, "%s",
                                 d->rdm1_blocks[b].kind ? d->rdm1_blocks[b].kind : "SCF");
                        memcpy(dre + (size_t)b * n2, d->rdm1_blocks[b].re, n2 * sizeof(double));
                        if (d->rdm1_blocks[b].im)
                            memcpy(dim_arr + (size_t)b * n2, d->rdm1_blocks[b].im, n2 * sizeof(double));
                    }
                    hsize_t db1[1] = {(hsize_t)nblk};
                    hsize_t dm3[3] = {(hsize_t)nblk, (hsize_t)dim, (hsize_t)dim};
                    ok = h5_put_i32_scalar(gk1, "block_count", nblk) &&
                         h5_put_i32_arr(gk1, "state_index", 1, db1, st_idx) &&
                         h5_put_i64_arr(gk1, "state_id", 1, db1, st_id) &&
                         h5_put_str_arr(gk1, "kind", (size_t)nblk, 64u, kbuf) &&
                         h5_put_i32_arr(gk1, "dimension", 1, db1, dims_a) &&
                         h5_put_f64_arr(gk1, "re", 3, dm3, dre) &&
                         h5_put_f64_arr(gk1, "im", 3, dm3, dim_arr);
                }
                free(st_idx); free(st_id); free(dims_a); free(kbuf); free(dre); free(dim_arr);
                H5Gclose(gk1);
            }
        }
        if (ok && d->n_rdm2_blocks > 0 && d->n_active > 0 && d->rdm2_blocks) {
            hid_t gk2 = H5Gcreate2(g_rdm, "kramers_active_2rdm", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            if (gk2 < 0) ok = 0;
            else {
                int32_t nblk = 0;
                for (int32_t b = 0; b < d->n_rdm2_blocks; ++b)
                    if (!cq_h5_kind_is_raw(d->rdm2_blocks[b].kind)) ++nblk;
                size_t na = (size_t)d->n_active;
                size_t n4 = na * na * na * na;
                int32_t *st_idx = (int32_t *)calloc((size_t)nblk, sizeof(int32_t));
                int64_t *st_id = (int64_t *)calloc((size_t)nblk, sizeof(int64_t));
                int32_t *reconstruction = (int32_t *)calloc((size_t)nblk, sizeof(int32_t));
                char *kbuf = (char *)calloc((size_t)nblk * 64u, 1u);
                char *scope_buf = (char *)calloc((size_t)nblk * 32u, 1u);
                double *kre = (double *)calloc((size_t)nblk * n4, sizeof(double));
                double *kim = (double *)calloc((size_t)nblk * n4, sizeof(double));
                if (nblk == 0 || !st_idx || !st_id || !reconstruction || !kbuf || !scope_buf || !kre || !kim) ok = 0;
                else {
                    int32_t k = 0;
                    for (int32_t b = 0; b < d->n_rdm2_blocks; ++b) {
                        if (cq_h5_kind_is_raw(d->rdm2_blocks[b].kind)) continue;
                        st_idx[k] = d->rdm2_blocks[b].state_index;
                        st_id[k] = d->rdm2_blocks[b].state_id;
                        reconstruction[k] = d->rdm2_blocks[b].full_space_reconstruction_supported ? 1 : 0;
                        snprintf(kbuf + (size_t)k * 64u, 64u, "%s",
                                 d->rdm2_blocks[b].kind ? d->rdm2_blocks[b].kind : "MCSCF");
                        snprintf(scope_buf + (size_t)k * 32u, 32u, "%s",
                                 d->rdm2_blocks[b].basis_scope ? d->rdm2_blocks[b].basis_scope : "active_space");
                        memcpy(kre + (size_t)k * n4, d->rdm2_blocks[b].re, n4 * sizeof(double));
                        if (d->rdm2_blocks[b].im)
                            memcpy(kim + (size_t)k * n4, d->rdm2_blocks[b].im, n4 * sizeof(double));
                        ++k;
                    }
                    hsize_t dam[1] = {na}, db1[1] = {(hsize_t)nblk};
                    hsize_t d2r[2] = {(hsize_t)nblk, (hsize_t)n4};
                    ok = h5_put_i32_scalar(gk2, "n_roots", d->n_roots > 0 ? d->n_roots : nblk) &&
                         h5_put_i32_scalar(gk2, "n_active", d->n_active) &&
                         h5_put_i32_scalar(gk2, "n_spinors", d->n_spinors) &&
                         h5_put_i32_arr(gk2, "active_spinor_map", 1, dam, d->active_indices0) &&
                         h5_put_i32_scalar(gk2, "block_count", nblk) &&
                         h5_put_i32_arr(gk2, "state_index", 1, db1, st_idx) &&
                         h5_put_i64_arr(gk2, "state_id", 1, db1, st_id) &&
                         h5_put_str_arr(gk2, "kind", (size_t)nblk, 64u, kbuf) &&
                         h5_put_str_scalar(gk2, "basis_scope", "active_space") &&
                         h5_put_str_arr(gk2, "basis_scope_by_block", (size_t)nblk, 32u, scope_buf) &&
                         h5_put_i32_arr(gk2, "full_space_reconstruction_supported", 1, db1, reconstruction) &&
                         h5_put_f64_arr(gk2, "re", 2, d2r, kre) &&
                         h5_put_f64_arr(gk2, "im", 2, d2r, kim);
                }
                free(st_idx); free(st_id); free(reconstruction); free(kbuf); free(scope_buf); free(kre); free(kim);
                H5Gclose(gk2);
            }
        }
        /* the declared spin-free image of the state: the scalar groups, next to the spinor ones, with the declaration */
        if (ok && d->spin_free_image_kind && d->spin_free_image_ordinal >= 1 && d->n_ext_mo > 0) {
            ok = h5_put_str_scalar(g_sys, "spin_free_image_kind", d->spin_free_image_kind) &&
                 h5_put_i32_scalar(g_sys, "spin_free_image_ordinal", d->spin_free_image_ordinal) &&
                 cq_h5_put_state_specific_1rdm(g_rdm, d->n_image_rdm1_blocks, d->image_rdm1_blocks) &&
                 cq_h5_put_active_2rdm(g_rdm, d->n_image_rdm2_blocks, d->image_rdm2_blocks, d->image_n_active,
                                       d->image_active_indices0);
        }
    }

    if (ok && d->n_state_identities > 0)
        ok = write_rdm_catalog(g_rdm, d);
    if (ok) {
        hid_t gen = H5Gcreate2(g_rdm, "state_ensemble", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        if (gen < 0) ok = 0;
        else {
            ok = h5_put_i32_scalar(gen, "state_average", d->state_average ? 1 : 0) &&
                 h5_put_i32_scalar(gen, "n_roots", d->n_roots > 0 ? d->n_roots : 1) &&
                 h5_put_i32_scalar(gen, "n_weights", d->n_sa_weights) &&
                 h5_put_i32_scalar(gen, "weights_state_mapping_resolved",
                                   d->n_sa_weights > 0 && d->sa_state_ids ? 1 : 0);
            if (ok && d->n_sa_weights > 0) {
                hsize_t dw[1] = {(hsize_t)d->n_sa_weights};
                ok = d->sa_weights && h5_put_f64_arr(gen, "weights", 1, dw, d->sa_weights);
                if (ok && d->sa_state_ids)
                    ok = h5_put_i64_arr(gen, "state_ids", 1, dw, d->sa_state_ids);
            }
            H5Gclose(gen);
        }
    }

    if (ok && d->n_gas > 0 && d->gas_n_orb && d->gas_min_e && d->gas_max_e) {
        hsize_t dgas[1] = {(hsize_t)d->n_gas};
        ok = h5_put_i32_scalar(g_rdm, "n_gas_subspaces", d->n_gas) &&
             h5_put_i32_arr(g_rdm, "gas_n_orbitals", 1, dgas, d->gas_n_orb) &&
             h5_put_i32_arr(g_rdm, "gas_min_elec", 1, dgas, d->gas_min_e) &&
             h5_put_i32_arr(g_rdm, "gas_max_elec", 1, dgas, d->gas_max_e);
    }

    /* 6. /fields */
    if (ok) {
        hsize_t d3[1] = {3};
        ok = h5_put_i32_scalar(g_fld, "has_ext_field_frame", d->has_ext_field_frame ? 1 : 0) &&
             h5_put_f64_arr(g_fld, "ext_efield_au", 1, d3, d->ext_efield_au) &&
             h5_put_f64_arr(g_fld, "ext_bfield_au", 1, d3, d->ext_bfield_au) &&
             h5_put_i32_scalar(g_fld, "london_giao", d->london_giao ? 1 : 0);
        if (ok && d->has_gauge_origin)
            ok = h5_put_f64_arr(g_fld, "gauge_origin_bohr", 1, d3, d->gauge_origin_bohr);
        if (ok && d->has_vector_potential)
            ok = h5_put_f64_arr(g_fld, "vector_potential_au", 1, d3, d->vector_potential_au);
        if (ok && (d->is_td_frame || d->time_step_index != 0 || d->time_au != 0.0)) {
            ok = h5_put_f64_scalar(g_fld, "time_au", d->time_au) &&
                 h5_put_i32_scalar(g_fld, "time_step_index", d->time_step_index);
        }
    }

    /* 7. /multicomponent */
    if (ok && d->n_mc_species > 0 && d->mc_species) {
        const char *frame = (d->mc_coordinate_frame && d->mc_coordinate_frame[0])
            ? d->mc_coordinate_frame : "body_frame";
        int32_t rnorm = (d->mc_rdm_norm == 2) ? 2 : 1;
        ok = h5_put_str_scalar(g_mc, "coordinate_frame", frame) &&
             h5_put_i32_scalar(g_mc, "rdm_norm", rnorm) &&
             h5_put_i32_scalar(g_mc, "n_species", d->n_mc_species);
        for (int32_t s = 0; ok && s < d->n_mc_species; ++s) {
            const cq_aimh5_mc_species *sp = &d->mc_species[s];
            char gname[32];
            snprintf(gname, sizeof(gname), "species_%d", (int)s);
            hid_t gs = H5Gcreate2(g_mc, gname, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            if (gs < 0) {
                ok = 0;
                break;
            }
            hsize_t d_ctr[2] = {(hsize_t)sp->n_prims, 3};
            hsize_t d_1[1] = {(hsize_t)sp->n_prims};
            ok = h5_put_i64_scalar(gs, "state_id", sp->state_id) &&
                 h5_put_str_scalar(gs, "symbol", sp->symbol ? sp->symbol : "H") &&
                 h5_put_f64_scalar(gs, "mass_me", sp->mass_me) &&
                 h5_put_f64_scalar(gs, "charge", sp->charge) &&
                 h5_put_f64_scalar(gs, "spin", sp->spin) &&
                 h5_put_str_scalar(gs, "statistics", sp->statistics ? sp->statistics : "FERMION") &&
                 h5_put_f64_scalar(gs, "n_particles", sp->n_particles) &&
                 h5_put_i32_scalar(gs, "n_prims", sp->n_prims) &&
                 h5_put_f64_arr(gs, "coordinates_bohr", 2, d_ctr, sp->coordinates_bohr) &&
                 h5_put_i32_arr(gs, "lx", 1, d_1, sp->lx) &&
                 h5_put_i32_arr(gs, "ly", 1, d_1, sp->ly) &&
                 h5_put_i32_arr(gs, "lz", 1, d_1, sp->lz) &&
                 h5_put_f64_arr(gs, "exponents", 1, d_1, sp->exponents);
            if (ok && sp->n_orb > 0 && sp->occ && sp->orb_coeffs) {
                hsize_t d_no[1] = {(hsize_t)sp->n_orb};
                hsize_t d_mc[2] = {(hsize_t)sp->n_orb, (hsize_t)sp->n_prims};
                ok = h5_put_i32_scalar(gs, "n_orb", sp->n_orb) &&
                     h5_put_f64_arr(gs, "occ", 1, d_no, sp->occ) &&
                     h5_put_f64_arr(gs, "orb_coeffs", 2, d_mc, sp->orb_coeffs);
            } else if (ok && sp->prim_rdm1 && sp->n_prims > 0) {
                hsize_t d_gp[2] = {(hsize_t)sp->n_prims, (hsize_t)sp->n_prims};
                ok = h5_put_i32_scalar(gs, "n_orb", 0) &&
                     h5_put_f64_arr(gs, "rdm1", 2, d_gp, sp->prim_rdm1);
            }
            if (ok && sp->has_ea_2rdm && sp->ea_n_e_orb > 0 && sp->ea_n_sp_orb > 0 && sp->gamma_ea) {
                size_t pair_dim = (size_t)sp->ea_n_e_orb * (size_t)sp->ea_n_sp_orb;
                hsize_t d_ea[1] = {(hsize_t)(pair_dim * pair_dim)};
                ok = h5_put_i32_scalar(gs, "has_ea_2rdm", 1) &&
                     h5_put_i32_scalar(gs, "ea_n_e_orb", sp->ea_n_e_orb) &&
                     h5_put_i32_scalar(gs, "ea_n_sp_orb", sp->ea_n_sp_orb) &&
                     h5_put_f64_arr(gs, "gamma_ea", 1, d_ea, sp->gamma_ea);
            }
            H5Gclose(gs);
        }
    }

    /* 12. /trajectory */
    if (ok) {
        ok = h5_put_i32_scalar(g_traj, "has_frames", d->is_td_frame ? 1 : 0) &&
             h5_put_f64_scalar(g_traj, "time_au", d->time_au) &&
             h5_put_i32_scalar(g_traj, "time_step_index", d->time_step_index);
    }

    /* 14. /wfx_passthrough */
    if (ok && d->raw_wfx_buf && d->raw_wfx_len > 0) {
        hsize_t draw[1] = {(hsize_t)d->raw_wfx_len};
        ok = h5_put_u8_arr(g_pass, "raw_wfx_text", 1, draw, (const uint8_t *)d->raw_wfx_buf);
    }

    for (int i = 13; i >= 0; --i) {
        if (g[i] >= 0) H5Gclose(g[i]);
    }
    return ok ? 0 : -1;
}

int32_t cq_aimh5_write_file(const char *h5_path, const cq_aimh5_data *data) {
    if (!h5_path || !*h5_path || !data) return -1;

    pthread_mutex_lock(&g_cq_aimh5_mutex);

    H5E_auto2_t old_func = NULL;
    void *old_ctx = NULL;
    H5Eget_auto2(H5E_DEFAULT, &old_func, &old_ctx);
    H5Eset_auto2(H5E_DEFAULT, NULL, NULL);

    int32_t rc = -1;
    hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
    if (fapl >= 0) {
        if (H5Pset_libver_bounds(fapl, H5F_LIBVER_V110, H5F_LIBVER_V110) >= 0) {
            hid_t fid = H5Fcreate(h5_path, H5F_ACC_TRUNC, H5P_DEFAULT, fapl);
            if (fid >= 0) {
                rc = write_dataset_locked(fid, data);
                H5Fflush(fid, H5F_SCOPE_GLOBAL);
                H5Fclose(fid);
            }
        }
        H5Pclose(fapl);
    }

    H5Eset_auto2(H5E_DEFAULT, old_func, old_ctx);
    pthread_mutex_unlock(&g_cq_aimh5_mutex);
    return rc;
}
