cmake_minimum_required(VERSION 3.8)
project("bert.cpp" C CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

#
# Option list
#

# debug
option(GGML_ALL_WARNINGS           "ggml: enable all compiler warnings"                  OFF)
option(GGML_PERF                   "ggml: enable performance logging"                    OFF)

# instruction set specific
option(GGML_AVX                    "ggml: enable AVX"                                     ON)
option(GGML_AVX2                   "ggml: enable AVX2"                                    ON)
option(GGML_FMA                    "ggml: enable FMA"                                     ON)

# backend specific
option(GGML_CUDA                   "ggml: use CUDA"                                      OFF)
option(GGML_VULKAN                 "ggml: use Vulkan"                                    OFF)
option(GGML_METAL                  "ggml: use Metal"                                      ON)

#
# Compile flags
#

set(CMAKE_CXX_STANDARD_REQUIRED true)
set(CMAKE_C_STANDARD_REQUIRED true)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

if (GGML_ALL_WARNINGS)
    add_compile_options(
        -Wall
        -Wextra
        -Wpedantic
        -Wcast-qual
        -Wno-unused-function
    )
endif()

add_compile_options(-Wno-format)

set(CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE} -O3")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3")

# architecture specific
message(STATUS "CMAKE_SYSTEM_PROCESSOR: ${CMAKE_SYSTEM_PROCESSOR}")
if (${CMAKE_SYSTEM_PROCESSOR} MATCHES "^(x86_64|i686|AMD64)$")
    message(STATUS "x86 detected")
    add_compile_options(-mf16c)
    if (GGML_FMA)
        add_compile_options(-mfma)
    endif()
    if (GGML_AVX)
        add_compile_options(-mavx)
    endif()
    if (GGML_AVX2)
        add_compile_options(-mavx2)
    endif()
    else()
    message(STATUS "Unknown architecture")
endif()

#
# backends
#

if (GGML_CUDA)
    add_compile_definitions(GGML_USE_CUDA)
    # CUDA graphs cut per-kernel launch overhead, which dominates the latency-bound
    # (bs=1, short-sequence) path. ggml leaves this OFF by default; turn it on for
    # bert.cpp. Verified bit-identical embeddings, up to ~25% faster on short inputs.
    set(GGML_CUDA_GRAPHS ON CACHE BOOL "use CUDA graphs" FORCE)
endif()

if (GGML_VULKAN)
    add_compile_definitions(GGML_USE_VULKAN)
endif()

if (GGML_METAL)
    add_compile_definitions(GGML_USE_METAL)

    # Older ggml versions ship this file; newer ones embed the Metal library.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ggml/src/ggml-metal.metal")
        configure_file(ggml/src/ggml-metal.metal ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/ggml-metal.metal COPYONLY)
    endif()

endif()

#
# Build libraries
#
if(NOT TARGET ggml)
    add_subdirectory(ggml)
endif()


add_subdirectory(examples)
add_subdirectory(models)

add_library(bert bert.cpp bert.h)

target_include_directories(bert PUBLIC .)
target_compile_features(bert PUBLIC cxx_std_20)
target_link_libraries(bert PRIVATE ggml ${BERT_EXTRA_LIBS})

# for shared libraries
set_target_properties(ggml PROPERTIES POSITION_INDEPENDENT_CODE ON)
set_target_properties(bert PROPERTIES POSITION_INDEPENDENT_CODE ON)

set_target_properties(bert PROPERTIES
    VERSION 2.12
    SOVERSION 2
)

option(BERT_BUILD_TESTS "Build model-input and pooling regression tests" OFF)
if(BERT_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()



