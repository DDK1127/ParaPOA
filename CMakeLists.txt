cmake_minimum_required(VERSION 3.18)
project(ParaPOA LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(PARAPOA_CUDA "Build the GPU code when a CUDA compiler is found" ON)
option(PARAPOA_PARALLEL_SCAN "Use a block-wide prefix scan in poa_gpu_resident (poa_gpu always uses its warp scan)" OFF)
option(PARAPOA_PARALLEL_WINDOWS "Parallelize independent CPU window fusion and sorting with OpenMP" OFF)
option(PARAPOA_WINDOW_DIAGNOSTICS "Measure per-thread CPU window work (requires PARAPOA_PARALLEL_WINDOWS)" OFF)
option(PARAPOA_WINDOWS_DYNAMIC "Schedule CPU windows dynamically in OpenMP (requires PARAPOA_PARALLEL_WINDOWS)" OFF)
option(PARAPOA_PARALLEL_INIT "Parallelize independent initial CPU graph construction (requires PARAPOA_PARALLEL_WINDOWS)" OFF)
option(PARAPOA_PARALLEL_PACKING "Pack independent GPU graphs and tasks in parallel on the CPU" OFF)
option(PARAPOA_PARALLEL_CONSENSUS "Parallelize per-window consensus and graph statistics" OFF)
option(PARAPOA_PARALLEL_UNPACKING "Unpack independent GPU alignment tasks in parallel on the CPU" OFF)
option(PARAPOA_PROFILE_STAGES "Collect detailed CPU stage and GPU memory measurements" OFF)
option(PARAPOA_GPU_CSR_SNAPSHOT "Build a GPU-side CSR snapshot for resident alignment" OFF)
option(PARAPOA_DP_INT16 "Store resident alignment DP matrices as int16 when score bounds permit" OFF)
set(PARAPOA_ALIGN_THREADS "128" CACHE STRING "Threads per resident alignment block (32, 64, 128, 256, 512)")
set_property(CACHE PARAPOA_ALIGN_THREADS PROPERTY STRINGS 32 64 128 256 512)
if(NOT PARAPOA_ALIGN_THREADS MATCHES "^(32|64|128|256|512)$")
  message(FATAL_ERROR "PARAPOA_ALIGN_THREADS must be 32, 64, 128, 256, or 512")
endif()
if((PARAPOA_WINDOW_DIAGNOSTICS OR PARAPOA_WINDOWS_DYNAMIC OR PARAPOA_PARALLEL_INIT) AND NOT PARAPOA_PARALLEL_WINDOWS)
  message(FATAL_ERROR "CPU window options require PARAPOA_PARALLEL_WINDOWS=ON")
endif()
if(PARAPOA_WINDOW_DIAGNOSTICS AND NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "PARAPOA_WINDOW_DIAGNOSTICS requires Linux thread CPU clocks")
endif()
set(PARAPOA_CUDA_ARCHS "auto" CACHE STRING
    "GPU architectures to build for: auto (common GPUs), native (this machine's GPU, CMake >= 3.24), or a list such as 86")
option(PARAPOA_NATIVE "Optimize for the build machine's CPU (-march=native)" ON)

# All executables go to <build>/bin, also with multi-config generators
# (Visual Studio), so the paths are the same on every platform.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
foreach(cfg IN ITEMS Debug Release RelWithDebInfo MinSizeRel)
  string(TOUPPER ${cfg} CFG)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${CFG} ${CMAKE_BINARY_DIR}/bin)
endforeach()

if(MSVC)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W4> $<$<COMPILE_LANGUAGE:CXX>:/permissive->)
else()
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
                      $<$<COMPILE_LANGUAGE:CXX>:-pedantic>)
  if(PARAPOA_NATIVE)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-march=native>)
  endif()
endif()

# ---------------------------------------------------------------- CPU code
add_library(poa_core STATIC src/graph.cpp src/align.cpp src/io.cpp src/driver.cpp)
target_include_directories(poa_core PUBLIC src)

add_executable(poa_seq src/poa_seq.cpp)
target_link_libraries(poa_seq PRIVATE poa_core)
# poa_seq -t N needs OpenMP; without it the program still builds for -t 1.
find_package(OpenMP COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
  target_link_libraries(poa_seq PRIVATE OpenMP::OpenMP_CXX)
elseif(NOT MSVC)
  target_compile_options(poa_seq PRIVATE -Wno-unknown-pragmas)
endif()

add_executable(poa_eval src/poa_eval.cpp)
target_link_libraries(poa_eval PRIVATE poa_core)

add_executable(test_poa tests/test_poa.cpp)
target_link_libraries(test_poa PRIVATE poa_core)

# ---------------------------------------------------------------- GPU code
# Optional: machines without CUDA (e.g. macOS) build the CPU tools only.
# On the lab server, select CUDA 12.4 with  export CUDACXX=/usr/local/cuda-12.4/bin/nvcc
# GPU code must not assume an RTX A6000: query SM count, shared memory and
# free memory at run time (see src/gpu/gpu_check.cu).
if(PARAPOA_CUDA)
  # Standard Linux/WSL installations may have nvcc outside PATH. Explicit
  # CMAKE_CUDA_COMPILER and CUDACXX selections still take precedence.
  if(NOT CMAKE_CUDA_COMPILER AND "$ENV{CUDACXX}" STREQUAL "")
    find_program(PARAPOA_NVCC NAMES nvcc
                 HINTS "${CUDAToolkit_ROOT}/bin" "$ENV{CUDAToolkit_ROOT}/bin"
                       "$ENV{CUDA_PATH}/bin"
                 PATHS "/usr/local/cuda/bin")
    if(PARAPOA_NVCC)
      set(CMAKE_CUDA_COMPILER "${PARAPOA_NVCC}")
    endif()
  endif()
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    # Placeholder so enable_language() does not probe; replaced below once
    # the CUDA version is known.
    set(CMAKE_CUDA_ARCHITECTURES 75)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    if(PARAPOA_CUDA_ARCHS STREQUAL "auto")
      # Machine code for Turing (RTX 20xx), Ampere (A100, RTX 30xx, RTX A6000)
      # and Ada (RTX 40xx). The newest one also gets PTX, which the driver
      # compiles at run time for newer GPUs (e.g. RTX 50xx).
      if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 11.8)
        set(CMAKE_CUDA_ARCHITECTURES 75-real 80-real 86-real 89)
      else()
        set(CMAKE_CUDA_ARCHITECTURES 75-real 80-real 86)
      endif()
    else()
      set(CMAKE_CUDA_ARCHITECTURES ${PARAPOA_CUDA_ARCHS})
    endif()
    message(STATUS "CUDA ${CMAKE_CUDA_COMPILER_VERSION}: building GPU code for ${CMAKE_CUDA_ARCHITECTURES}")

    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
    add_executable(gpu_check src/gpu/gpu_check.cu)
    add_library(poa_gpu_align STATIC src/gpu/gpu_align.cu)
    target_link_libraries(poa_gpu_align PUBLIC poa_core)
    add_executable(poa_gpu src/gpu/poa_gpu.cpp)
    target_link_libraries(poa_gpu PRIVATE poa_gpu_align)
    add_executable(test_gpu_align tests/test_gpu_align.cpp)
    target_link_libraries(test_gpu_align PRIVATE poa_gpu_align)
    add_executable(poa_gpu_resident src/gpu/poa_gpu_resident.cu)
    target_link_libraries(poa_gpu_resident PRIVATE poa_core)
    target_compile_definitions(poa_gpu_resident PRIVATE PARAPOA_ALIGN_THREADS=${PARAPOA_ALIGN_THREADS})
    if(PARAPOA_GPU_CSR_SNAPSHOT)
      target_compile_definitions(poa_gpu_resident PRIVATE PARAPOA_GPU_CSR_SNAPSHOT=1)
    endif()
    if(PARAPOA_DP_INT16)
      target_compile_definitions(poa_gpu_resident PRIVATE PARAPOA_DP_INT16=1)
    endif()
    if(PARAPOA_PARALLEL_SCAN)
      target_compile_definitions(poa_gpu_resident PRIVATE PARAPOA_PARALLEL_SCAN=1)
    endif()
    if(PARAPOA_PROFILE_STAGES)
      target_compile_definitions(poa_gpu_align PUBLIC PARAPOA_PROFILE_STAGES=1)
    endif()
    if(PARAPOA_PARALLEL_WINDOWS OR PARAPOA_PARALLEL_PACKING OR
       PARAPOA_PARALLEL_CONSENSUS OR PARAPOA_PARALLEL_UNPACKING)
      find_package(OpenMP REQUIRED COMPONENTS CXX)
      target_link_libraries(poa_gpu_align PUBLIC OpenMP::OpenMP_CXX)
      # Keep NVCC's host flags identical across the benchmark variants.
      # Packing/unpacking contain OpenMP pragmas in gpu_align.cu.
      separate_arguments(PARAPOA_OPENMP_HOST_FLAGS NATIVE_COMMAND "${OpenMP_CXX_FLAGS}")
      foreach(flag IN LISTS PARAPOA_OPENMP_HOST_FLAGS)
        target_compile_options(poa_gpu_align PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${flag}>)
      endforeach()
    endif()
    if(PARAPOA_PARALLEL_PACKING)
      target_compile_definitions(poa_gpu_align PRIVATE PARAPOA_PARALLEL_PACKING=1)
    endif()
    if(PARAPOA_PARALLEL_CONSENSUS)
      target_compile_definitions(poa_gpu PRIVATE PARAPOA_PARALLEL_CONSENSUS=1)
    endif()
    if(PARAPOA_PARALLEL_UNPACKING)
      target_compile_definitions(poa_gpu_align PRIVATE PARAPOA_PARALLEL_UNPACKING=1)
    endif()
    if(PARAPOA_PARALLEL_WINDOWS)
      target_compile_definitions(poa_gpu PRIVATE PARAPOA_PARALLEL_WINDOWS=1)
      if(PARAPOA_WINDOW_DIAGNOSTICS)
        target_compile_definitions(poa_gpu PRIVATE PARAPOA_WINDOW_DIAGNOSTICS=1)
      endif()
      if(PARAPOA_WINDOWS_DYNAMIC)
        target_compile_definitions(poa_gpu PRIVATE PARAPOA_WINDOWS_DYNAMIC=1)
      endif()
      if(PARAPOA_PARALLEL_INIT)
        target_compile_definitions(poa_gpu PRIVATE PARAPOA_PARALLEL_INIT=1)
      endif()
    endif()
  else()
    message(STATUS "No CUDA compiler found: building CPU tools only")
  endif()
endif()

# ---------------------------------------------------------------- tests
enable_testing()
add_test(NAME unit COMMAND test_poa)
if(TARGET test_gpu_align)
  add_test(NAME gpu_align COMMAND test_gpu_align)
  set_tests_properties(gpu_align PROPERTIES SKIP_RETURN_CODE 77)
endif()

find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  add_test(NAME golden_cpu
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/golden.py
                   --poa $<TARGET_FILE:poa_seq> --workdir ${CMAKE_BINARY_DIR}/golden_cpu)
  if(OpenMP_CXX_FOUND)
    add_test(NAME golden_cpu_threads
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/golden.py
                     --poa $<TARGET_FILE:poa_seq> --workdir ${CMAKE_BINARY_DIR}/golden_cpu_threads
                     -- -t 4)
  endif()
  if(TARGET poa_gpu)
    add_test(NAME golden_gpu
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/golden.py
                     --poa $<TARGET_FILE:poa_gpu> --workdir ${CMAKE_BINARY_DIR}/golden_gpu)
    set_tests_properties(golden_gpu PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME golden_gpu_resident
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/golden.py
                     --poa $<TARGET_FILE:poa_gpu_resident>
                     --workdir ${CMAKE_BINARY_DIR}/golden_gpu_resident)
    set_tests_properties(golden_gpu_resident PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  add_test(NAME e2e
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/e2e.py
                   --poa-seq $<TARGET_FILE:poa_seq> --poa-eval $<TARGET_FILE:poa_eval>
                   --workdir ${CMAKE_BINARY_DIR}/e2e)
else()
  message(STATUS "Python 3 not found: skipping the end-to-end test")
endif()
