# The variant's ggml is the process's one ggml: install the build (the artefact a consumer receives), build whisper.cpp
# against the ggml package it installs and link it with libngamia's archives from the same install, then run the
# program, which transcribes, generates and transcribes again. The build's toolchain and test inputs come from
# SETTINGS, written by tests/CMakeLists.txt. Usage: cmake -DSETTINGS=<file> -P coresident.cmake
include("${SETTINGS}")

function(run what)
    execute_process(COMMAND ${ARGN} RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
    if (NOT rc EQUAL 0)
        message("${out}")
        message("${err}")
        message(FATAL_ERROR "FAIL ${what}: exit ${rc}")
    endif()
    message("ok ${what}")
endfunction()

file(REMOVE_RECURSE "${WORK_DIR}")
run("the variant installs" "${CMAKE_COMMAND}" --install "${BUILD_DIR}" --prefix "${WORK_DIR}/prefix")
run("whisper.cpp configures against the installed ggml"
    "${CMAKE_COMMAND}" -S "${SOURCE_DIR}" -B "${WORK_DIR}/build" -G "${GENERATOR}" "-DCMAKE_MAKE_PROGRAM=${MAKE_PROGRAM}"
    "-DCMAKE_PREFIX_PATH=${WORK_DIR}/prefix" "-DWHISPER_SOURCE=${WHISPER_SOURCE}" ${TOOLCHAIN})
run("the program builds with one ggml" "${CMAKE_COMMAND}" --build "${WORK_DIR}/build")

execute_process(COMMAND ${EMULATOR} "${WORK_DIR}/build/ngamia-coresident" "${WHISPER_MODEL}" "${AUDIO}" "${LLAMA_MODEL}" ${GPU}
                RESULT_VARIABLE rc)
if (NOT rc EQUAL 0)
    message(FATAL_ERROR "FAIL the co-resident program: exit ${rc}")
endif()
