# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

if(GPU_TARGETS MATCHES "gfx125")
  set(MLA_EXAMPLE_DIR ${PROJECT_SOURCE_DIR}/example/ck_tile/58_mla)

  add_gtest_executable(test_ck_tile_mla_decode_host test_mla_decode_host.cpp)
  target_include_directories(test_ck_tile_mla_decode_host PRIVATE ${MLA_EXAMPLE_DIR})
  ck_tile_restrict_archs(test_ck_tile_mla_decode_host "^gfx125")

  add_custom_target(ck_tile_mla_tests DEPENDS test_ck_tile_mla_decode_host)
endif()
