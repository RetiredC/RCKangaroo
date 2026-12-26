cmake_minimum_required(VERSION 3.17)

# Must be set before project(), because this project compiles a .cu file.
if(WIN32)
    set(_default_cuda_root "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5")
    set(_nvcc_name "nvcc.exe")
else()
    set(_default_cuda_root "/usr/local/cuda-12.8")
    set(_nvcc_name "nvcc")
endif()
set(CUDAToolkit_ROOT "${_default_cuda_root}" CACHE PATH "CUDA Toolkit root")
set(CMAKE_CUDA_COMPILER "${CUDAToolkit_ROOT}/bin/${_nvcc_name}" CACHE FILEPATH "CUDA compiler")

project(rckangaroo
    VERSION 1.0
    LANGUAGES C CXX CUDA
)

set(TARGET_NAME rckangaroo)

# Make compile_commands.json for VS Code IntelliSense and clang tooling.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# The old Makefile always used -O3, so Release is the sensible default.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

find_package(CUDAToolkit REQUIRED)

set(THREADS_PREFER_PTHREAD_FLAG TRUE)
find_package(Threads REQUIRED)

set(PROJECT_SOURCES
    RCKangaroo.cpp
    GpuKang.cpp
    Ec.cpp
    utils.cpp
    Checkpoint.cpp
    CallCubin.cpp
    RCGpuCore.cu
)

add_executable(${TARGET_NAME} ${PROJECT_SOURCES})

target_include_directories(${TARGET_NAME} PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    ${CUDAToolkit_INCLUDE_DIRS}
)

# CUDA 13 dropped sm_61, while CUDA 12.8 and newer support sm_120.
set(RCK_CUDA_ARCHES 75 86 89)
if(CUDAToolkit_VERSION VERSION_LESS 13.0)
    list(APPEND RCK_CUDA_ARCHES 61)
endif()
if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.8)
    list(APPEND RCK_CUDA_ARCHES 120)
endif()
target_compile_options(${TARGET_NAME} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
foreach(_arch IN LISTS RCK_CUDA_ARCHES)
    target_compile_options(${TARGET_NAME} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_${_arch},code=compute_${_arch}>
    )
endforeach()

# Match the working project: static CUDA runtime plus NVIDIA driver API.
if(NOT TARGET CUDA::cudart_static)
    message(FATAL_ERROR "CUDA::cudart_static was not found. Check CUDAToolkit_ROOT and CUDA Toolkit installation.")
endif()

target_link_libraries(${TARGET_NAME} PRIVATE
    CUDA::cudart_static
    CUDA::cuda_driver
    Threads::Threads
    ${CMAKE_DL_LIBS}
)

if(UNIX AND NOT APPLE)
    target_link_libraries(${TARGET_NAME} PRIVATE rt)
endif()

if(MSVC)
    target_compile_options(${TARGET_NAME} PRIVATE /W4)
else()
    target_compile_options(${TARGET_NAME} PRIVATE
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wall>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wextra>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wpedantic>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-unknown-pragmas>
    )
endif()

set_target_properties(${TARGET_NAME} PROPERTIES
    CUDA_RUNTIME_LIBRARY Static
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
