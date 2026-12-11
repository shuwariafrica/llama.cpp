# ngamia's native artefact: llama.cpp (libllama, libmtmd, ggml and its backends, common/) and libngamia, the C
# layer over common/ and the generated pointer forms. A project of its own over the enclosing tree, so the fork
# carries it as an added directory and no upstream file changes to build it.
cmake_minimum_required(VERSION 3.14...3.28)
project(ngamia C CXX)

set(LLAMA_BUILD_COMMON   ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD     ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP      OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL        OFF CACHE BOOL "" FORCE)
set(LLAMA_SUBPROCESS     OFF CACHE BOOL "" FORCE)

# The artefact's form unless the configure says otherwise: static archives the program links, every backend compiled
# in so nothing loads at run time, and no OpenMP runtime to carry
set(BUILD_SHARED_LIBS OFF CACHE BOOL "build shared libraries")
set(GGML_BACKEND_DL   OFF CACHE BOOL "ggml: build backends as dynamic libraries")
set(GGML_OPENMP       OFF CACHE BOOL "ggml: use OpenMP")

# The build's instruction-set level, as sbt-snx gives a CMake build its variant: SNX_LEVEL the level's canonical token
# (`v3`, `v4+avx512_bf16+avx512_vbmi+avx512_vnni`, `v8.2+dotprod+fp16`), SNX_FEATURES every feature the level requires
# in sbt-snx's tokens, SNX_ACCELERATORS the compute APIs it compiles against (CMake lists). The level's compiler options
# reach every compile through the compiler and its flags; what is read here is what ggml chooses by its own options.
# Empty SNX_LEVEL: ggml's own defaults.
set(SNX_LEVEL        "" CACHE STRING "the instruction-set level, as sbt-snx names it")
set(SNX_FEATURES     "" CACHE STRING "every feature the level requires, in sbt-snx's tokens (a CMake list)")
set(SNX_ACCELERATORS "" CACHE STRING "the compute APIs the build compiles against (a CMake list): vulkan")

set(NGAMIA_CPU_LEVEL "${SNX_LEVEL}")
if (SNX_LEVEL)
    if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        # ggml's CPU options, each on exactly when the level requires what it compiles: GGML_AVX512 compiles F, CD, VL,
        # DQ and BW together (ggml/src/ggml-cpu/CMakeLists.txt); MSVC's own AVX handling is not this build's
        set(_ngamia_ggml
            "GGML_SSE42:sse4_2" "GGML_AVX:avx" "GGML_AVX2:avx2" "GGML_BMI2:bmi2" "GGML_FMA:fma" "GGML_F16C:f16c"
            "GGML_AVX_VNNI:avx_vnni" "GGML_AVX512:avx512f,avx512cd,avx512vl,avx512dq,avx512bw"
            "GGML_AVX512_VBMI:avx512_vbmi" "GGML_AVX512_VNNI:avx512_vnni" "GGML_AVX512_BF16:avx512_bf16"
            "GGML_AMX_TILE:amx_tile" "GGML_AMX_INT8:amx_int8" "GGML_AMX_BF16:amx_bf16")
        foreach(_pair IN LISTS _ngamia_ggml)
            string(REPLACE ":" ";" _kv "${_pair}")
            list(GET _kv 0 _option)
            list(GET _kv 1 _needs)
            string(REPLACE "," ";" _needs "${_needs}")
            set(_on ON)
            foreach(_f IN LISTS _needs)
                if (NOT _f IN_LIST SNX_FEATURES)
                    set(_on OFF)
                endif()
            endforeach()
            set(${_option} ${_on} CACHE BOOL "" FORCE)
        endforeach()
    elseif (CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
        # ggml takes the kernels' ISA from -march: the level's, which the compiler carries; none of its own
        set(GGML_CPU_ARM_ARCH "" CACHE STRING "" FORCE)
    else()
        message(FATAL_ERROR "SNX_LEVEL ${SNX_LEVEL} on ${CMAKE_SYSTEM_PROCESSOR}: no level mapping for this architecture")
    endif()
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(GGML_CPU_ALL_VARIANTS OFF CACHE BOOL "" FORCE)
endif()
if ("vulkan" IN_LIST SNX_ACCELERATORS)
    set(GGML_VULKAN ON CACHE BOOL "" FORCE)
endif()

# Archives whose bytes are their members' alone: `ar` stores no member's time, owner or mode (D), so a rebuild from the
# same sources gives the same archive, and llama.cpp's archives, made under this scope, take the same rule
foreach(_lang C CXX)
    set(CMAKE_${_lang}_ARCHIVE_CREATE "<CMAKE_AR> qcD <TARGET> <LINK_FLAGS> <OBJECTS>")
    set(CMAKE_${_lang}_ARCHIVE_APPEND "<CMAKE_AR> qD <TARGET> <LINK_FLAGS> <OBJECTS>")
    set(CMAKE_${_lang}_ARCHIVE_FINISH "<CMAKE_RANLIB> -D <TARGET>")
endforeach()
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/.. llama.cpp)
# ggml compiles nothing beyond the level: each x86 ISA option ggml declares is set by the table above, so none keeps its
# own default (GGML_AVX2, GGML_FMA and others default ON), which would compile instructions no start-up guard checks
if (SNX_LEVEL AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    set(_ngamia_set "")
    foreach(_pair IN LISTS _ngamia_ggml)
        string(REGEX REPLACE ":.*" "" _option "${_pair}")
        list(APPEND _ngamia_set ${_option})
    endforeach()
    get_cmake_property(_ngamia_cache CACHE_VARIABLES)
    foreach(_v IN LISTS _ngamia_cache)
        if (_v MATCHES "^GGML_(SSE|AVX|AMX|BMI|FMA|F16C|APX)" AND NOT _v IN_LIST _ngamia_set)
            message(FATAL_ERROR "ggml declares ${_v}, which the level's table does not set: map it to the features it compiles")
        endif()
    endforeach()
endif()

add_library(ngamia src/ngamia.cpp src/forward.c)
target_compile_definitions(ngamia PRIVATE NGAMIA_CPU_LEVEL="${NGAMIA_CPU_LEVEL}")
target_include_directories(ngamia PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
target_link_libraries(ngamia PUBLIC llama mtmd PRIVATE llama-common vendor::hash)
target_compile_features(ngamia PRIVATE cxx_std_17)
# common/'s enums are mapped by switches with no default: a release that adds a value fails this build until the C
# layer maps it
target_compile_options(ngamia PRIVATE -Werror=switch)
set_target_properties(ngamia PROPERTIES PUBLIC_HEADER "include/ngamia.h;include/ngamia-forward.h")
if (BUILD_SHARED_LIBS)
    target_compile_definitions(ngamia PRIVATE NGAMIA_BUILD PUBLIC NGAMIA_SHARED)
endif()

# The install is the artefact: every archive a static link of libngamia needs, the headers, and ggml's CMake package
# (installed by ggml), against which a co-resident ggml engine builds so the process holds one ggml. Upstream installs
# llama, llama-common, mtmd and ggml's libraries; the archives llama-common links privately it leaves out.
install(TARGETS ngamia LIBRARY ARCHIVE RUNTIME PUBLIC_HEADER)
if (NOT BUILD_SHARED_LIBS)
    install(TARGETS llama-common-base vendor-hash cpp-httplib ARCHIVE)
endif()

option(NGAMIA_BUILD_TESTS "build the C layer's tests and register them with CTest" OFF)
if (NGAMIA_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
