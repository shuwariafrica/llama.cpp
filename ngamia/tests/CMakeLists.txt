# The C layer's tests, run by CTest. Those that need a model or another engine's sources read them from the cache
# variables below; a test whose inputs are not given is registered disabled, so CTest reports it as not run.
set(NGAMIA_TEST_MODEL          "" CACHE FILEPATH "a GGUF model the C boundary and co-resident tests load")
set(NGAMIA_TEST_WHISPER_SOURCE "" CACHE PATH     "a whisper.cpp source tree, for the co-resident test")
set(NGAMIA_TEST_WHISPER_MODEL  "" CACHE FILEPATH "a whisper.cpp model, for the co-resident test")
set(NGAMIA_TEST_AUDIO          "" CACHE FILEPATH "16 kHz mono PCM16 speech; empty: the whisper.cpp tree's samples/jfk.wav")
option(NGAMIA_TEST_GPU "the co-resident test requires a GPU device among the build's" OFF)
set(NGAMIA_TEST_LEVEL_EMULATOR "" CACHE STRING "a command running a program on a CPU of the build's level (a CMake list); the C boundary test runs under it too")

set(templates ${CMAKE_CURRENT_SOURCE_DIR}/../../models/templates)

# disable_without(<test> <input>...): registers the test disabled when an input is empty
function(disable_without test)
    foreach(input IN LISTS ARGN)
        if (NOT ${input})
            set_tests_properties(${test} PROPERTIES DISABLED TRUE)
            message(STATUS "ngamia: ${test} is disabled: ${input} is not set")
        endif()
    endforeach()
endfunction()

# The input mark over the whole template engine, and the allowed tools over every shipped chat template
foreach(name jinja-marks allowed-tools)
    add_executable(ngamia-test-${name} ${name}.cpp)
    target_include_directories(ngamia-test-${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../common ${CMAKE_CURRENT_SOURCE_DIR}/../../vendor)
    target_link_libraries(ngamia-test-${name} PRIVATE llama-common)
    target_compile_features(ngamia-test-${name} PRIVATE cxx_std_17)
endforeach()
add_test(NAME ngamia-jinja-marks COMMAND ngamia-test-jinja-marks)
add_test(NAME ngamia-allowed-tools COMMAND ngamia-test-allowed-tools ${templates})

# Backends only from what the program names: a library planted where a search would find it never runs
add_library(ggml-cpu-planted MODULE planted-library.c)
set_target_properties(ggml-cpu-planted PROPERTIES PREFIX "lib" SUFFIX ".so")
add_executable(ngamia-test-planted planted.c)
target_link_libraries(ngamia-test-planted PRIVATE ngamia)
if (NOT GGML_BACKEND_DL)
    target_compile_definitions(ngamia-test-planted PRIVATE NGAMIA_TEST_BACKENDS_LINKED)
endif()
file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/planted)
add_test(NAME ngamia-planted COMMAND ngamia-test-planted $<TARGET_FILE:ggml-cpu-planted> ${CMAKE_CURRENT_BINARY_DIR}/planted)

if (NOT GGML_BACKEND_DL)
    # The C boundary: a code where llama.cpp or common/ would abort the process
    add_executable(ngamia-test-cboundary cboundary.c)
    target_link_libraries(ngamia-test-cboundary PRIVATE ngamia)
    add_test(NAME ngamia-cboundary COMMAND ngamia-test-cboundary ${NGAMIA_TEST_MODEL})
    disable_without(ngamia-cboundary NGAMIA_TEST_MODEL)
    if (NGAMIA_TEST_LEVEL_EMULATOR)
        add_test(NAME ngamia-cboundary-at-level COMMAND ${NGAMIA_TEST_LEVEL_EMULATOR} $<TARGET_FILE:ngamia-test-cboundary> ${NGAMIA_TEST_MODEL})
        disable_without(ngamia-cboundary-at-level NGAMIA_TEST_MODEL)
    endif()
endif()

if (NOT BUILD_SHARED_LIBS)
    # Nothing of the artefact initializes ahead of the start-up guard
    if (NOT CMAKE_READELF)
        message(FATAL_ERROR "ngamia: the initializer test reads archives with readelf, and none was found")
    endif()
    add_test(NAME ngamia-initializers
             COMMAND ${CMAKE_COMMAND} -DREADELF=${CMAKE_READELF} -DBUILD_DIR=${CMAKE_BINARY_DIR} -P ${CMAKE_CURRENT_SOURCE_DIR}/initializers.cmake)

    # The variant's ggml is the process's one ggml, as a co-resident engine builds against its install
    set(audio ${NGAMIA_TEST_AUDIO})
    if (NOT audio AND NGAMIA_TEST_WHISPER_SOURCE)
        set(audio ${NGAMIA_TEST_WHISPER_SOURCE}/samples/jfk.wav)
    endif()
    set(toolchain -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE} -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER} -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
        "-DCMAKE_C_FLAGS=${CMAKE_C_COMPILER_ARG1} ${CMAKE_C_FLAGS}" "-DCMAKE_CXX_FLAGS=${CMAKE_CXX_COMPILER_ARG1} ${CMAKE_CXX_FLAGS}"
        "-DCMAKE_EXE_LINKER_FLAGS=${CMAKE_EXE_LINKER_FLAGS}")
    foreach(v CMAKE_SYSROOT CMAKE_C_COMPILER_TARGET CMAKE_CXX_COMPILER_TARGET Vulkan_INCLUDE_DIR Vulkan_LIBRARY
              CMAKE_FIND_ROOT_PATH_MODE_PROGRAM CMAKE_FIND_ROOT_PATH_MODE_LIBRARY CMAKE_FIND_ROOT_PATH_MODE_INCLUDE
              CMAKE_FIND_ROOT_PATH_MODE_PACKAGE)
        if (${v})
            list(APPEND toolchain "-D${v}=${${v}}")
        endif()
    endforeach()
    if (CMAKE_CROSSCOMPILING)
        list(APPEND toolchain -DCMAKE_SYSTEM_NAME=${CMAKE_SYSTEM_NAME} -DCMAKE_SYSTEM_PROCESSOR=${CMAKE_SYSTEM_PROCESSOR})
    endif()
    set(settings ${CMAKE_CURRENT_BINARY_DIR}/coresident-settings.cmake)
    file(WRITE ${settings} "")
    foreach(pair "BUILD_DIR;${CMAKE_BINARY_DIR}" "WORK_DIR;${CMAKE_CURRENT_BINARY_DIR}/coresident"
                 "SOURCE_DIR;${CMAKE_CURRENT_SOURCE_DIR}/coresident" "GENERATOR;${CMAKE_GENERATOR}"
                 "MAKE_PROGRAM;${CMAKE_MAKE_PROGRAM}" "WHISPER_SOURCE;${NGAMIA_TEST_WHISPER_SOURCE}"
                 "WHISPER_MODEL;${NGAMIA_TEST_WHISPER_MODEL}" "AUDIO;${audio}" "LLAMA_MODEL;${NGAMIA_TEST_MODEL}")
        list(GET pair 0 key)
        list(SUBLIST pair 1 -1 value)
        file(APPEND ${settings} "set(${key} [==[${value}]==])\n")
    endforeach()
    foreach(key TOOLCHAIN EMULATOR)
        if (key STREQUAL TOOLCHAIN)
            set(values ${toolchain})
        else()
            set(values ${CMAKE_CROSSCOMPILING_EMULATOR})
        endif()
        file(APPEND ${settings} "set(${key}")
        foreach(value IN LISTS values)
            file(APPEND ${settings} " [==[${value}]==]")
        endforeach()
        file(APPEND ${settings} ")\n")
    endforeach()
    if (NGAMIA_TEST_GPU)
        file(APPEND ${settings} "set(GPU gpu)\n")
    else()
        file(APPEND ${settings} "set(GPU)\n")
    endif()
    add_test(NAME ngamia-coresident COMMAND ${CMAKE_COMMAND} -DSETTINGS=${settings} -P ${CMAKE_CURRENT_SOURCE_DIR}/coresident.cmake)
    set_tests_properties(ngamia-coresident PROPERTIES TIMEOUT 3600)
    disable_without(ngamia-coresident NGAMIA_TEST_MODEL NGAMIA_TEST_WHISPER_SOURCE NGAMIA_TEST_WHISPER_MODEL)
endif()
