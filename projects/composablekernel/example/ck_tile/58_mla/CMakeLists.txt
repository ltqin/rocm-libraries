# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

if(NOT GPU_TARGETS MATCHES "gfx125")
  message(DEBUG "Skipping the CK Tile MLA example: its kernels need gfx125x")
  return()
endif()

set(EXAMPLE_MLA_DECODE "tile_example_mla_decode")
add_executable(${EXAMPLE_MLA_DECODE} EXCLUDE_FROM_ALL example_mla_decode.cpp)
target_compile_options(${EXAMPLE_MLA_DECODE} PRIVATE -Wno-undefined-func-template -Wno-float-equal)
