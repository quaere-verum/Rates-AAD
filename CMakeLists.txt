cmake_minimum_required(VERSION 3.20)

project(RatesAAD
  VERSION 0.1.0
  DESCRIPTION "Pathwise Monte Carlo AAD core for rates workloads"
  LANGUAGES CXX)

option(RATES_AAD_BUILD_TESTS "Build Rates-AAD tests" ON)
option(RATES_AAD_BUILD_BENCHMARKS "Build Rates-AAD benchmarks" ON)
option(RATES_AAD_ENABLE_AVX2 "Enable AVX2/FMA SIMD kernels" ON)
option(RATES_AAD_ENABLE_AVX512 "Enable optional AVX-512 benchmark kernels" ON)
option(RATES_AAD_ENABLE_BENCH_TIMING_SPLITS "Enable benchmark kernel timing splits" OFF)
set(RATES_AAD_SAVINE_ROOT "" CACHE PATH "Optional path to Antoine Savine's AAD core for comparison benchmarks")
if(NOT RATES_AAD_SAVINE_ROOT AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/savine_aad/AAD.cpp")
  set(RATES_AAD_SAVINE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/savine_aad")
endif()

find_package(sleef CONFIG REQUIRED)

add_library(rates_aad_compiled STATIC
  src/rates/engines/compiled/compiled_xva_exposure.cpp
  src/rates/engines/compiled/compiled_xva_exposure_batch4.cpp
  src/rates/engines/compiled/compiled_xva_exposure_batch8.cpp
  src/rates/engines/compiled/compiled_xva_exposure_bermudan.cpp
  src/rates/engines/compiled/compiled_xva_exposure_reductions.cpp
  src/rates/engines/compiled/compiled_xva_exposure_scalar.cpp
  src/rates/engines/compiled/compiled_xva_exposure_workspaces.cpp
  src/rates/engines/compiled/compiled_xva_plan.cpp)
add_library(rates_aad INTERFACE)
add_library(RatesAAD::rates_aad ALIAS rates_aad)

target_include_directories(rates_aad_compiled PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(rates_aad_compiled PUBLIC cxx_std_17)
target_link_libraries(rates_aad_compiled PUBLIC sleef::sleef)
target_compile_definitions(rates_aad_compiled PUBLIC RATES_AAD_ENABLE_SLEEF=1)
if(RATES_AAD_ENABLE_BENCH_TIMING_SPLITS)
  target_compile_definitions(rates_aad_compiled PUBLIC RATES_AAD_ENABLE_BENCH_TIMING_SPLITS=1)
endif()

if(MSVC)
  target_compile_options(rates_aad_compiled PUBLIC /W4 /permissive- /wd4324)
  if(RATES_AAD_ENABLE_AVX2)
    target_compile_options(rates_aad_compiled PUBLIC /arch:AVX2)
    target_compile_definitions(rates_aad_compiled PUBLIC RATES_AAD_ENABLE_AVX2=1)
  endif()
else()
  target_compile_options(rates_aad_compiled PUBLIC -Wall -Wextra -Wpedantic)
  if(RATES_AAD_ENABLE_AVX2)
    target_compile_options(rates_aad_compiled PUBLIC -mavx2 -mfma)
    target_compile_definitions(rates_aad_compiled PUBLIC RATES_AAD_ENABLE_AVX2=1)
  endif()
endif()

target_link_libraries(rates_aad INTERFACE rates_aad_compiled)

include(CTest)

if(RATES_AAD_BUILD_TESTS)
  add_executable(rates_aad_tests
    tests/test_main.cpp
    tests/test_aad_basic.cpp
    tests/test_active_passive_consistency.cpp
    tests/test_mc_swap.cpp
    tests/test_quote_curve.cpp
    tests/test_parallel_consistency.cpp
    tests/test_reverse_vs_fd.cpp
    tests/test_sobol_rng.cpp
    tests/test_fixed_topology.cpp
    tests/test_compiled_workload.cpp
    tests/test_xva.cpp
    tests/test_market.cpp
    tests/test_swaption.cpp
    tests/test_public_headers.cpp
    tests/test_tape_reset.cpp)
  target_link_libraries(rates_aad_tests PRIVATE RatesAAD::rates_aad)
  target_include_directories(rates_aad_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME rates_aad_tests COMMAND rates_aad_tests)
endif()

if(RATES_AAD_BUILD_BENCHMARKS)
  add_executable(bench_xva_comparisons benchmarks/bench_xva_comparisons.cpp)
  target_link_libraries(bench_xva_comparisons PRIVATE RatesAAD::rates_aad)
  target_include_directories(bench_xva_comparisons PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_definitions(bench_xva_comparisons PRIVATE RATES_AAD_ENABLE_BENCH_TIMING_SPLITS=1)
  if(RATES_AAD_ENABLE_AVX512)
    target_compile_definitions(bench_xva_comparisons PRIVATE RATES_AAD_ENABLE_AVX512=1)
    if(MSVC)
      target_compile_options(bench_xva_comparisons PRIVATE /arch:AVX512)
    else()
      target_compile_options(bench_xva_comparisons PRIVATE -mavx512f -mavx512dq -mavx512bw -mavx512vl)
    endif()
  endif()

  if(RATES_AAD_SAVINE_ROOT)
    if(NOT EXISTS "${RATES_AAD_SAVINE_ROOT}/AAD.h" OR NOT EXISTS "${RATES_AAD_SAVINE_ROOT}/AAD.cpp")
      message(FATAL_ERROR "RATES_AAD_SAVINE_ROOT must point to a CompFinance checkout containing AAD.h and AAD.cpp")
    endif()
    target_sources(bench_xva_comparisons PRIVATE "${RATES_AAD_SAVINE_ROOT}/AAD.cpp")
    if(EXISTS "${RATES_AAD_SAVINE_ROOT}/ThreadPool.cpp")
      target_sources(bench_xva_comparisons PRIVATE "${RATES_AAD_SAVINE_ROOT}/ThreadPool.cpp")
    endif()
    if(EXISTS "${RATES_AAD_SAVINE_ROOT}/sobol.cpp")
      target_sources(bench_xva_comparisons PRIVATE "${RATES_AAD_SAVINE_ROOT}/sobol.cpp")
    endif()
    target_include_directories(bench_xva_comparisons PRIVATE "${RATES_AAD_SAVINE_ROOT}")
    target_compile_definitions(bench_xva_comparisons PRIVATE RATES_AAD_ENABLE_SAVINE_AAD=1)
  endif()
endif()
