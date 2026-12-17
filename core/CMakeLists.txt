cmake_minimum_required(VERSION 3.20)
project(vice_core CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Optional memory-safety build. The native tests are the ASAN gate: a mirror or
# index bug in the kernels is silent in a normal build (it reads a neighbor
# pixel) but trips here. Configure a separate build dir with -DVICE_ASAN=ON.
option(VICE_ASAN "Build with AddressSanitizer" OFF)
if(VICE_ASAN)
  if(MSVC)
    add_compile_options(/fsanitize=address /Zi)
    add_link_options(/fsanitize=address)
  else()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
  endif()
endif()

add_library(vice STATIC
  src/kernels.cpp
  src/forward.cpp
  src/descriptors.cpp
  src/regularization.cpp
  src/detail.cpp
  src/ibp.cpp
  src/noisy.cpp
  src/progressive.cpp
  src/burst.cpp
  src/color.cpp
  src/api.cpp
  src/psf.cpp
)
target_include_directories(vice PUBLIC include PRIVATE src)
target_compile_definitions(vice PRIVATE _USE_MATH_DEFINES)
option(VICE_AVX2 "Enable AVX2 for the native vice library (MSVC /arch:AVX2)" ON)
# Warnings apply to every target, not just the library: the tests and CLIs are
# where unused parameters and narrowing conversions actually accumulate.
if (MSVC)
  add_compile_options(/W4)
  # The library target predates this block, so the directory property does not
  # reach it; add the warning level to the target explicitly.
  if (TARGET vice)
    target_compile_options(vice PRIVATE /W4)
  endif()
  # The CLIs use portable stdio (fopen) on purpose; MSVC's deprecation notice
  # is the only thing /W4 adds for them.
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
  if (VICE_AVX2)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("/arch:AVX2" HAVE_MSVC_AVX2)
    if (HAVE_MSVC_AVX2)
      target_compile_options(vice PRIVATE /arch:AVX2)
    endif()
  endif()
else()
  add_compile_options(-Wall -Wextra)
  if (TARGET vice)
    target_compile_options(vice PRIVATE -Wall -Wextra)
  endif()
endif()

add_executable(vice_tests tests/test_all.cpp)
target_link_libraries(vice_tests PRIVATE vice)

add_executable(vice_upscale apps/vice_upscale.cpp)
target_link_libraries(vice_upscale PRIVATE vice)

add_executable(vice_burst apps/vice_burst.cpp)
target_link_libraries(vice_burst PRIVATE vice)

# ctest --test-dir core/build -C Release: one registered suite for CI.
include(CTest)
if(BUILD_TESTING)
  add_test(NAME vice_tests COMMAND vice_tests)
endif()
