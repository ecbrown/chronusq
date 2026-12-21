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
# Contact the Developers:
#   E-Mail: xsli@uw.edu
#

# Directories for RT tests
set(MCSCF_TEST_SOURCE_ROOT "${TEST_ROOT}/mcscf" )
set(MCSCF_TEST_BINARY_ROOT "${TEST_BINARY_ROOT}/mcscf" )
  

# Set up compilation of MCSCF test exe
add_executable(mcscftest ../ut.cxx ras.cxx cas.cxx)
if(CQ_ENABLE_AIM_WFX OR CQ_ENABLE_AIM_H5)
  target_sources(mcscftest PRIVATE aim_export.cxx)
endif()

target_include_directories(mcscftest PUBLIC ${MCSCF_TEST_SOURCE_ROOT} 
  ${TEST_BINARY_ROOT})
target_link_libraries(mcscftest PUBLIC cq)
target_link_libraries(mcscftest PUBLIC gtest)
if(CQ_AIM_MKL_CBLAS_INCLUDE_DIR AND BLAS_LIBRARIES MATCHES "[Mm][Kk][Ll]")
  target_include_directories(mcscftest PRIVATE "${CQ_AIM_MKL_CBLAS_INCLUDE_DIR}")
  target_compile_definitions(mcscftest PRIVATE CHRONUSQ_TEST_USE_MKL=1)
endif()

# Generate directories
file(MAKE_DIRECTORY ${MCSCF_TEST_BINARY_ROOT}/serial/cas)
file(MAKE_DIRECTORY ${MCSCF_TEST_BINARY_ROOT}/serial/ras)

file(MAKE_DIRECTORY ${MCSCF_TEST_BINARY_ROOT}/parallel/cas)
file(MAKE_DIRECTORY ${MCSCF_TEST_BINARY_ROOT}/parallel/ras)


include( CQTestGeneration )

# CAS test
add_cq_test(OneC_CASSCF_FULLMATRIX  mcscftest "OneC_CASSCF_FULLMATRIX.*")
add_cq_test(X2C_CASSCF_FULLMATRIX   mcscftest "X2C_CASSCF_FULLMATRIX.*")
add_cq_test(X2C_CASSCF_GIAO         mcscftest "X2C_CASSCF_GIAO.*")
add_cq_test(FourC_CASSCF_FULLMATRIX mcscftest "FourC_CASSCF_FULLMATRIX.*")
add_cq_test(CASCI_READMO_SKIPSCF mcscftest "CASCI_READMO_SKIPSCF.*")
add_cq_test(CASCI_DAVIDSON       mcscftest "CASCI_DAVIDSON.*")
add_cq_test(OneC_CAS_SWAP        mcscftest "OneC_CAS_SWAP.*")
add_cq_test(TwoC_CAS_SWAP        mcscftest "TwoC_CAS_SWAP.*")
add_cq_test(GHF_CAS_OSC          mcscftest "GHF_CAS_OSC.*")
add_cq_test(X2C_CAS_ANG_AND_SPIN mcscftest "X2C_CAS_ANG_AND_SPIN.*")
add_cq_test(MCSCF_FIELD          mcscftest "MCSCF_FIELD.*")
add_cq_test(OneC_CASSCF_READCI   mcscftest "OneC_CASSCF_READCI.*")
add_cq_test(X2C_CASSCF_READCI   mcscftest "X2C_CASSCF_READCI.*")
add_cq_test(FourC_CASSCF_READCI   mcscftest "FourC_CASSCF_READCI.*")
add_cq_test(NEO_CASCI             mcscftest "NEO_CASCI.*")
if(CQ_ENABLE_AIM_WFX OR CQ_ENABLE_AIM_H5)
  add_cq_test(AIM_EXPORT_STATE_CATALOG mcscftest "AIM_EXPORT_STATE_CATALOG.*")
  add_cq_test(AIM_EXPORT_NATIVE_OPERATOR mcscftest "AIM_EXPORT_NATIVE_OPERATOR.*")
  add_cq_test(AIM_EXPORT_TWO_ELECTRON_APPROXIMATION mcscftest
    "AIM_EXPORT_TWO_ELECTRON_APPROXIMATION.*")
  add_cq_test(AIM_EXPORT_SCF_CONVERGENCE mcscftest "AIM_EXPORT_SCF_CONVERGENCE.*")
endif()

# RAS test
add_cq_test(RASCI_DAVIDSON         mcscftest "RASCI_DAVIDSON.*")

if( CQ_ENABLE_MPI )

endif()

