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
  target_sources(cq PRIVATE aim_wfx_format.cxx aim_wfx_export.cxx)
endif()

if(CQ_ENABLE_AIM_H5)
  find_package(HDF5 COMPONENTS C REQUIRED)
  target_sources(cq PRIVATE aim_h5_writer.c aim_h5_export.cxx)
  target_include_directories(cq PRIVATE ${HDF5_INCLUDE_DIRS})
  target_link_libraries(cq PUBLIC ${HDF5_C_LIBRARIES} pthread)
endif()

if(CQ_ENABLE_AIM_DIRECT)
  find_package(HDF5 COMPONENTS C REQUIRED)
  set_source_files_properties(aim.c PROPERTIES COMPILE_DEFINITIONS "AIM_HAVE_HDF5")
  target_sources(cq PRIVATE aim.c aim_direct_bridge.cxx)
  target_include_directories(cq PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${HDF5_INCLUDE_DIRS})
  target_link_libraries(cq PUBLIC ${HDF5_C_LIBRARIES} pthread m)
endif()
