# 
#  This file is part of the Chronus Quantum (ChronusQ) software package
#  
#  Copyright (C) 2014-2026 Li Research Group (University of Washington)
#  
#  This program is free software; you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation; either version 2 of the License, or
#  (at your option) any later version.
#  
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#  
#  You should have received a copy of the GNU General Public License along
#  with this program; if not, write to the Free Software Foundation, Inc.,
#  51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
#  
#  Contact the Developers:
#    E-Mail: xsli@uw.edu
#  
#

include( FetchContent )

# FetchContent clones the branches of a repository and then runs `git checkout <commit>`. A pinned
# commit that no branch of the upstream repository reaches fails in that checkout with
# "fatal: unable to read tree". GitHub serves any commit by its id, so fetch that commit directly
# and tell FetchContent to use the result as the source of <name>
# (FETCHCONTENT_SOURCE_DIR_<NAME>, which also skips its own download step).
function( cq_prefetch_pinned_commit _name _url _commit )
  find_package( Git REQUIRED )
  string( TOUPPER "${_name}" _upper )
  set( _dir "${FETCHCONTENT_BASE_DIR}/${_name}-prefetched" )

  if( NOT EXISTS "${_dir}/.git" )
    execute_process( COMMAND "${GIT_EXECUTABLE}" init --quiet "${_dir}"
                     RESULT_VARIABLE _rc )
    if( _rc )
      message( FATAL_ERROR "git init failed in ${_dir} (${_rc})" )
    endif()
  endif()

  execute_process( COMMAND "${GIT_EXECUTABLE}" -C "${_dir}" cat-file -e "${_commit}^{commit}"
                   RESULT_VARIABLE _have OUTPUT_QUIET ERROR_QUIET )
  if( _have )
    message( STATUS "Fetching ${_name} commit ${_commit} from ${_url}" )
    execute_process( COMMAND "${GIT_EXECUTABLE}" -C "${_dir}" fetch --quiet --depth 1 "${_url}" "${_commit}"
                     RESULT_VARIABLE _rc ERROR_VARIABLE _err )
    if( _rc )
      message( FATAL_ERROR "Cannot fetch ${_name} commit ${_commit} from ${_url}:\n${_err}" )
    endif()
  endif()

  execute_process( COMMAND "${GIT_EXECUTABLE}" -C "${_dir}" checkout --quiet --detach "${_commit}"
                   RESULT_VARIABLE _rc ERROR_VARIABLE _err )
  if( _rc )
    message( FATAL_ERROR "Cannot check out ${_name} commit ${_commit} in ${_dir}:\n${_err}" )
  endif()

  set( FETCHCONTENT_SOURCE_DIR_${_upper} "${_dir}" CACHE PATH
       "Source directory of ${_name}, fetched by commit id" FORCE )
endfunction()

# Do nothing if TA is disabled
if( CQ_ENABLE_TA )

  if( NOT CQ_ENABLE_MPI )
    message(FATAL_ERROR "TA requires MPI. Please rerun with CQ_ENABLE_MPI=On" )
  endif()

  # kit-cmake commit that the TiledArray commit below tracks (TA_TRACKED_VGCMAKEKIT_TAG in its
  # external/versions.cmake). No branch of ValeevGroup/kit-cmake reaches it.
  cq_prefetch_pinned_commit( vg_cmake_kit
    https://github.com/ValeevGroup/kit-cmake.git
    256d9462bb765787f5acb69be154b26d6efba8b6 )

  set( TA_SCALAPACK ON CACHE BOOL "Enable ScaLAPACK Bindings in TiledArray" FORCE )
  FetchContent_Declare( tiledarray
    GIT_REPOSITORY https://github.com/ValeevGroup/tiledarray.git
    GIT_TAG 84411a6c966bc7aa75b36a09635aa84c13b104bf
  )
  
  FetchContent_MakeAvailable( tiledarray )
  target_link_libraries( cq PUBLIC tiledarray)
  set(CQ_HAS_TA ON CACHE BOOL "" FORCE)
      
else( CQ_ENABLE_TA )
  message( STATUS "TiledArray not enabled; Coupled-cluster functionality in CQ is disabled." )
endif( CQ_ENABLE_TA )
