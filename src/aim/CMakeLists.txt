#
# This file is part of the Chronus Quantum (ChronusQ) software package
#
# Copyright (C) 2014-2026 Li Research Group (University of Washington)
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along
# with this program; if not, write to the Free Software Foundation, Inc.,
# 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
#
if(CQ_ENABLE_AIM_WFX)
  target_sources(cq PRIVATE aim_wfx_format.cxx aim_wfx_export.cxx aim_xc_definition.cxx)
endif()

if(CQ_ENABLE_AIM_H5)
  find_package(HDF5 COMPONENTS C REQUIRED)
  target_sources(cq PRIVATE aim_h5_writer.c aim_h5_export.cxx)
  target_include_directories(cq PRIVATE ${HDF5_INCLUDE_DIRS})
  target_link_libraries(cq PUBLIC ${HDF5_C_LIBRARIES} pthread)
endif()

if(CQ_ENABLE_AIM_DIRECT)
  find_package(HDF5 COMPONENTS C REQUIRED)
  set(AIM_AMALGAMATION_DIR "${CMAKE_CURRENT_SOURCE_DIR}" CACHE PATH "Directory containing hosted AIM source and header")
  if(NOT EXISTS "${AIM_AMALGAMATION_DIR}/aim.c" OR NOT EXISTS "${AIM_AMALGAMATION_DIR}/aim.h")
    message(FATAL_ERROR "CQ_ENABLE_AIM_DIRECT requires aim.c and aim.h in AIM_AMALGAMATION_DIR")
  endif()

  option(CQ_AIM_FORCE_INTERNAL_LINALG
    "Use AIM's internal C17 math kernels when no compatible ChronusQ BLAS/LAPACK provider is selected" OFF)

  set(_cq_aim_math_defs)
  set(_cq_aim_math_libs)
  set(_cq_aim_math_includes)
  set(_cq_aim_math_backend "AIM C17 internal kernels")

  if(NOT CQ_AIM_FORCE_INTERNAL_LINALG)
    # Consume ChronusQ's selected provider only. Do not run a second BLAS
    # discovery here: that could silently give the hosted C translation unit a
    # different library or integer ABI than the rest of ChronusQ.
    if(BLAS_LIBRARIES)
      list(APPEND _cq_aim_math_libs ${BLAS_LIBRARIES})
    elseif(TARGET BLAS::BLAS)
      list(APPEND _cq_aim_math_libs BLAS::BLAS)
    endif()
    if(LAPACK_LIBRARIES)
      list(PREPEND _cq_aim_math_libs ${LAPACK_LIBRARIES})
    elseif(TARGET LAPACK::LAPACK)
      list(PREPEND _cq_aim_math_libs LAPACK::LAPACK)
    endif()
    list(REMOVE_DUPLICATES _cq_aim_math_libs)
    list(APPEND _cq_aim_math_includes ${BLAS_INCLUDE_DIRS} ${LAPACK_INCLUDE_DIRS})
    list(REMOVE_DUPLICATES _cq_aim_math_includes)

    if(NOT _cq_aim_math_libs)
      message(FATAL_ERROR
        "CQ_ENABLE_AIM_DIRECT has no selected BLAS/LAPACK provider. Select one for ChronusQ or explicitly configure CQ_AIM_FORCE_INTERNAL_LINALG=ON.")
    endif()
    if(NOT DEFINED BLAS_IS_LP64 OR NOT DEFINED LAPACK_IS_LP64 OR
       NOT BLAS_IS_LP64 MATCHES "^(TRUE|FALSE|ON|OFF|YES|NO|1|0)$" OR
       NOT LAPACK_IS_LP64 MATCHES "^(TRUE|FALSE|ON|OFF|YES|NO|1|0)$")
      message(FATAL_ERROR
        "ChronusQ AIM needs explicit BLAS_IS_LP64 and LAPACK_IS_LP64 values from the selected provider; set CQ_AIM_FORCE_INTERNAL_LINALG=ON only when intentionally building without a compatible BLAS/LAPACK ABI.")
    endif()
    if(BLAS_IS_LP64 AND LAPACK_IS_LP64)
      set(_cq_aim_math_abi LP64)
      set(_cq_aim_math_bits 32)
      list(APPEND _cq_aim_math_defs AIM_BLAS_LP64=1)
    elseif(NOT BLAS_IS_LP64 AND NOT LAPACK_IS_LP64)
      set(_cq_aim_math_abi ILP64)
      set(_cq_aim_math_bits 64)
      list(APPEND _cq_aim_math_defs AIM_BLAS_ILP64=1)
    else()
      message(FATAL_ERROR
        "ChronusQ selected BLAS and LAPACK with different integer ABIs; AIM refuses a mixed LP64/ILP64 provider.")
    endif()

    include(CheckCSourceCompiles)
    include(CheckCSourceRuns)

    function(cq_aim_check_fortran_symbols suffix result)
      set(CMAKE_REQUIRED_LIBRARIES ${_cq_aim_math_libs})
      set(CMAKE_REQUIRED_INCLUDES ${_cq_aim_math_includes})
      set(_cq_aim_probe "CQ_AIM_FORTRAN_SYMBOLS_${_cq_aim_math_bits}_${suffix}")
      unset(${_cq_aim_probe} CACHE)
      check_c_source_compiles(
        "extern void dgemm${suffix}(void); extern void dgemv${suffix}(void);
         extern void daxpy${suffix}(void); extern void ddot${suffix}(void); extern void dnrm2${suffix}(void);
         extern void dscal${suffix}(void); extern void dcopy${suffix}(void); extern void dger${suffix}(void);
         extern void dsyev${suffix}(void); extern void dgetrf${suffix}(void);
         extern void dgetrs${suffix}(void); extern void dpotrf${suffix}(void); extern void dpotrs${suffix}(void);
         int main(void) { dgemm${suffix}(); dgemv${suffix}(); daxpy${suffix}(); (void)ddot${suffix}();
           (void)dnrm2${suffix}(); dscal${suffix}(); dcopy${suffix}(); dger${suffix}(); dsyev${suffix}();
           dgetrf${suffix}(); dgetrs${suffix}(); dpotrf${suffix}(); dpotrs${suffix}(); return 0; }"
        ${_cq_aim_probe})
      set(${result} "${${_cq_aim_probe}}" PARENT_SCOPE)
    endfunction()

    function(cq_aim_check_fortran_abi suffix expected_bits result)
      if(CMAKE_CROSSCOMPILING)
        # FindBLAS/FindLAPACK's explicit ABI result is the only safe source
        # during cross compilation; runtime dispatch retains its own guard.
        set(${result} TRUE PARENT_SCOPE)
        return()
      endif()
      set(CMAKE_REQUIRED_LIBRARIES ${_cq_aim_math_libs})
      set(CMAKE_REQUIRED_INCLUDES ${_cq_aim_math_includes})
      set(_cq_aim_probe "CQ_AIM_FORTRAN_ABI_${expected_bits}_${suffix}")
      unset(${_cq_aim_probe} CACHE)
      check_c_source_runs(
        "#include <limits.h>
         #include <stddef.h>
         #include <stdint.h>
         extern double ddot${suffix}(const void *, const double *, const void *, const double *, const void *);
         extern void dsyev${suffix}(const char *, const char *, const void *, double *, const void *, double *,
                                    double *, const void *, void *, size_t, size_t);
         int main(void) {
           union { int64_t i64; uint32_t u32[2]; } info;
           int64_t n = 0, lda = INT64_C(0x100000001), lwork = -1, one = 1;
           double a = 0.0, w = 0.0, work = 0.0;
           char job = 'N', uplo = 'U';
           info.u32[0] = info.u32[1] = UINT32_C(0x5a5a5a5a);
           dsyev${suffix}(&job, &uplo, &n, &a, &lda, &w, &work, &lwork, &info, 1, 1);
           int lapack_bits = 0;
           if ((info.u32[0] == 0 && info.u32[1] == UINT32_C(0x5a5a5a5a)) ||
               (info.u32[1] == 0 && info.u32[0] == UINT32_C(0x5a5a5a5a))) lapack_bits = 32;
           else if (info.i64 == 0) lapack_bits = 64;
           if (CHAR_BIT != 8) return 1;
           uint32_t marker = UINT32_C(0x01020304);
           const unsigned char *bytes = (const unsigned char *)&marker;
           int little = bytes[0] == 0x04 && bytes[3] == 0x01;
           int big = bytes[0] == 0x01 && bytes[3] == 0x04;
           if (!little && !big) return 1;
           int64_t count = little ? -INT64_C(4294967295) : INT64_C(1);
           const double x = 2.0, y = 3.0;
           double dot = ddot${suffix}(&count, &x, &one, &y, &one);
           int blas_bits = dot == 6.0 ? (little ? 32 : 64) : (dot == 0.0 ? (little ? 64 : 32) : 0);
           return lapack_bits == ${expected_bits} && blas_bits == ${expected_bits} ? 0 : 1;
         }"
        ${_cq_aim_probe})
      set(${result} "${${_cq_aim_probe}}" PARENT_SCOPE)
    endfunction()

    string(JOIN " " _cq_aim_provider_hint "${BLAS_VENDOR}" "${LAPACK_VENDOR}" ${_cq_aim_math_libs})
    string(TOLOWER "${_cq_aim_provider_hint}" _cq_aim_provider_hint_lower)
    set(_cq_aim_provider_name "${BLAS_VENDOR}")
    if(NOT _cq_aim_provider_name)
      set(_cq_aim_provider_name "${LAPACK_VENDOR}")
    endif()

    if(APPLE AND _cq_aim_provider_hint_lower MATCHES "accelerate|apple")
      # Accelerate's CBLAS/LAPACK integer type is declared by its framework
      # headers. Prefer the typed new LAPACK API when this SDK exposes it.
      set(_cq_aim_symbols_found FALSE)
      function(cq_aim_check_accelerate_typed use_new result)
        set(CMAKE_REQUIRED_LIBRARIES ${_cq_aim_math_libs})
        set(CMAKE_REQUIRED_INCLUDES ${_cq_aim_math_includes})
        set(CMAKE_REQUIRED_DEFINITIONS)
        if(use_new)
          list(APPEND CMAKE_REQUIRED_DEFINITIONS -DACCELERATE_NEW_LAPACK=1)
        endif()
        if(_cq_aim_math_abi STREQUAL "ILP64")
          list(APPEND CMAKE_REQUIRED_DEFINITIONS -DACCELERATE_LAPACK_ILP64=1)
        endif()
        set(_cq_aim_probe "CQ_AIM_ACCELERATE_TYPED_${_cq_aim_math_bits}_${use_new}")
        unset(${_cq_aim_probe} CACHE)
        check_c_source_compiles(
          "#include <limits.h>
           #include <Accelerate/Accelerate.h>
           #if defined(ACCELERATE_NEW_LAPACK)
           typedef __LAPACK_int cq_aim_accelerate_int;
           #else
           typedef __CLPK_integer cq_aim_accelerate_int;
           #endif
           _Static_assert(sizeof(cq_aim_accelerate_int) * CHAR_BIT == ${_cq_aim_math_bits},
                          \"Accelerate integer type must match ChronusQ's selected ABI\");
           int main(void) {
             cq_aim_accelerate_int n = 0, lda = 1, lwork = -1, info = 0;
             double a = 0.0, w = 0.0, work = 0.0, alpha = 1.0, beta = 0.0;
             char job = 'N', uplo = 'U';
             cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n,
                         alpha, &a, lda, &a, lda, beta, &a, lda);
             cblas_dgemv(CblasColMajor, CblasNoTrans, n, n, alpha, &a, lda, &a, 1, beta, &a, 1);
             (void)cblas_ddot(n, &a, 1, &a, 1);
             (void)cblas_dnrm2(n, &a, 1);
             cblas_daxpy(n, alpha, &a, 1, &a, 1);
             cblas_dscal(n, alpha, &a, 1);
             cblas_dcopy(n, &a, 1, &a, 1);
             cblas_dger(CblasColMajor, n, n, alpha, &a, 1, &a, 1, &a, lda);
             dsyev_(&job, &uplo, &n, &a, &lda, &w, &work, &lwork, &info);
             (void)sizeof(&dgetrf_); (void)sizeof(&dgetrs_);
             (void)sizeof(&dpotrf_); (void)sizeof(&dpotrs_);
             return 0;
           }"
          ${_cq_aim_probe})
        set(${result} "${${_cq_aim_probe}}" PARENT_SCOPE)
      endfunction()

      cq_aim_check_accelerate_typed(TRUE _cq_aim_accelerate_new_api)
      if(_cq_aim_accelerate_new_api)
        list(APPEND _cq_aim_math_defs AIM_HAVE_SYSTEM_BLAS_LAPACK=1 AIM_HAVE_ACCELERATE=1 ACCELERATE_NEW_LAPACK=1)
        set(_cq_aim_symbols_found TRUE)
      else()
        cq_aim_check_accelerate_typed(FALSE _cq_aim_accelerate_old_api)
        if(_cq_aim_accelerate_old_api)
          list(APPEND _cq_aim_math_defs AIM_HAVE_SYSTEM_BLAS_LAPACK=1 AIM_HAVE_ACCELERATE=1)
          set(_cq_aim_symbols_found TRUE)
        else()
          set(_cq_aim_symbols_found FALSE)
        endif()
      endif()
      if(_cq_aim_symbols_found)
        if(_cq_aim_math_abi STREQUAL "ILP64")
          list(APPEND _cq_aim_math_defs ACCELERATE_LAPACK_ILP64=1 AIM_ACCELERATE_ILP64=1)
        endif()
        set(_cq_aim_math_backend "Apple Accelerate typed ${_cq_aim_math_abi}")
      endif()
    else()
      set(_cq_aim_symbol_suffix "")
      set(_cq_aim_symbols_found FALSE)
      foreach(_cq_aim_candidate IN ITEMS "_" "64_" "_64")
        cq_aim_check_fortran_symbols("${_cq_aim_candidate}" _cq_aim_candidate_found)
        if(_cq_aim_candidate_found)
          set(_cq_aim_symbol_suffix "${_cq_aim_candidate}")
          set(_cq_aim_symbols_found TRUE)
          break()
        endif()
      endforeach()

      if(_cq_aim_symbols_found)
        cq_aim_check_fortran_abi("${_cq_aim_symbol_suffix}" "${_cq_aim_math_bits}" _cq_aim_abi_matches)
        if(_cq_aim_abi_matches)
          list(APPEND _cq_aim_math_defs AIM_HAVE_SYSTEM_BLAS_LAPACK=1)
          # The hosted bundle selects each external routine through AIM_BLAS_<NAME>_SYMBOL
          # (or AIM_BLAS_SYMBOL_SUFFIX) and falls back to <name>_. Name the exact symbols the
          # probes above resolved so a 64_ or _64 provider is called with the right entry point.
          foreach(_cq_aim_symbol IN ITEMS DGEMM DGEMV DAXPY DDOT DNRM2 DSCAL DCOPY DGER DSYEV DGETRF DGETRS DPOTRF DPOTRS)
            string(TOLOWER "${_cq_aim_symbol}" _cq_aim_symbol_lower)
            list(APPEND _cq_aim_math_defs "AIM_BLAS_${_cq_aim_symbol}_SYMBOL=${_cq_aim_symbol_lower}${_cq_aim_symbol_suffix}")
          endforeach()
          set(_cq_aim_math_backend "${_cq_aim_provider_name} ${_cq_aim_math_abi} Fortran BLAS/LAPACK")
        else()
          set(_cq_aim_symbols_found FALSE)
        endif()
      endif()

      # Grouped CBLAS is selected only for the already selected MKL provider,
      # after its header, integer typedef, symbol, and one-product behavior all
      # match the same ChronusQ BLAS/LAPACK libraries.
      if(_cq_aim_symbols_found AND _cq_aim_provider_hint_lower MATCHES "mkl|intel10_64")
        find_path(CQ_AIM_MKL_CBLAS_INCLUDE_DIR NAMES mkl_cblas.h
          HINTS ${_cq_aim_math_includes} "$ENV{MKLROOT}/include" "/opt/intel/oneapi/mkl/latest/include")
        if(CQ_AIM_MKL_CBLAS_INCLUDE_DIR)
          function(cq_aim_check_mkl_batch result)
            set(CMAKE_REQUIRED_LIBRARIES ${_cq_aim_math_libs})
            set(CMAKE_REQUIRED_INCLUDES "${CQ_AIM_MKL_CBLAS_INCLUDE_DIR}" ${_cq_aim_math_includes})
            set(CMAKE_REQUIRED_DEFINITIONS)
            if(_cq_aim_math_abi STREQUAL "ILP64")
              list(APPEND CMAKE_REQUIRED_DEFINITIONS -DMKL_ILP64=1)
            endif()
            set(_cq_aim_probe "CQ_AIM_MKL_BATCH_${_cq_aim_math_bits}")
            unset(${_cq_aim_probe} CACHE)
            set(_cq_aim_source
              "#include <limits.h>
               #include <mkl_cblas.h>
               _Static_assert(sizeof(MKL_INT) * CHAR_BIT == ${_cq_aim_math_bits}, \"MKL CBLAS integer ABI mismatch\");
               int main(void) {
                 CBLAS_TRANSPOSE t[1] = { CblasNoTrans };
                 MKL_INT d[1] = { 1 }, groups[1] = { 1 }, lda[1] = { 1 };
                 double alpha[1] = { 1.0 }, beta[1] = { 0.0 };
                 double av[1] = { 2.0 }, bv[1] = { 3.0 }, cv[1] = { 0.0 };
                 const double *a[1] = { av }, *b[1] = { bv }; double *c[1] = { cv };
                 cblas_dgemm_batch(CblasRowMajor, t, t, d, d, d, alpha, a, lda, b, lda,
                                   beta, c, lda, 1, groups);
                 return cv[0] == 6.0 ? 0 : 1;
               }")
            if(CMAKE_CROSSCOMPILING)
              check_c_source_compiles("${_cq_aim_source}" ${_cq_aim_probe})
            else()
              check_c_source_runs("${_cq_aim_source}" ${_cq_aim_probe})
            endif()
            set(${result} "${${_cq_aim_probe}}" PARENT_SCOPE)
          endfunction()

          cq_aim_check_mkl_batch(_cq_aim_mkl_batch_ok)
          if(_cq_aim_mkl_batch_ok)
            list(APPEND _cq_aim_math_defs AIM_HAVE_MKL=1 AIM_HAVE_CBLAS_DGEMM_BATCH=1)
            if(_cq_aim_math_abi STREQUAL "ILP64")
              list(APPEND _cq_aim_math_defs MKL_ILP64=1)
            endif()
            target_include_directories(cq SYSTEM PRIVATE "${CQ_AIM_MKL_CBLAS_INCLUDE_DIR}")
            set(_cq_aim_math_backend "${_cq_aim_math_backend}; verified MKL grouped CBLAS")
          endif()
        endif()
      endif()
    endif()

    if(NOT _cq_aim_symbols_found OR NOT _cq_aim_math_defs)
      message(FATAL_ERROR
        "ChronusQ's selected BLAS/LAPACK provider could not be proven compatible with AIM's required symbols and integer ABI. Select a compatible provider or explicitly configure CQ_AIM_FORCE_INTERNAL_LINALG=ON.")
    endif()

    target_link_libraries(cq PUBLIC ${_cq_aim_math_libs})
    message(STATUS "ChronusQ hosted AIM math backend: ${_cq_aim_math_backend}; ABI ${_cq_aim_math_abi}")
  else()
    list(APPEND _cq_aim_math_defs AIM_FORCE_INTERNAL_MATHLIB=1)
    message(STATUS "ChronusQ hosted AIM math backend: explicitly requested internal C17 kernels")
  endif()

  set(_cq_aim_bundle_defs AIM_HAVE_HDF5=1 ${_cq_aim_math_defs})
  set_source_files_properties("${AIM_AMALGAMATION_DIR}/aim.c" TARGET_DIRECTORY cq PROPERTIES
    COMPILE_DEFINITIONS "${_cq_aim_bundle_defs}")
  if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|AppleClang|IntelLLVM")
    set_source_files_properties("${AIM_AMALGAMATION_DIR}/aim.c" TARGET_DIRECTORY cq PROPERTIES
      COMPILE_OPTIONS "-std=c17;-Werror=vla;-ffp-contract=off")
  endif()
  target_sources(cq PRIVATE "${AIM_AMALGAMATION_DIR}/aim.c" aim_direct_bridge.cxx)
  target_include_directories(cq BEFORE PRIVATE "${AIM_AMALGAMATION_DIR}")
  target_include_directories(cq PRIVATE ${HDF5_INCLUDE_DIRS})
  target_link_libraries(cq PUBLIC ${HDF5_C_LIBRARIES} pthread m)
endif()
