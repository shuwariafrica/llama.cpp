# A co-resident ggml engine built as a consumer builds it: whisper.cpp against the ggml package the variant installs
# (WHISPER_USE_SYSTEM_GGML), linked with libngamia's archives from the same install, so the program holds one ggml.
# Configured by coresident.cmake with CMAKE_PREFIX_PATH naming the install and WHISPER_SOURCE a whisper.cpp tree.
cmake_minimum_required(VERSION 3.18...3.28)
project(ngamia-coresident C CXX)

set(BUILD_SHARED_LIBS        OFF CACHE BOOL "" FORCE)
set(WHISPER_USE_SYSTEM_GGML  ON  CACHE BOOL "" FORCE)
set(WHISPER_BUILD_TESTS      OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_EXAMPLES   OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_SERVER     OFF CACHE BOOL "" FORCE)
add_subdirectory(${WHISPER_SOURCE} whisper)

find_package(ggml REQUIRED)
find_package(llama REQUIRED)
# the archives libngamia links privately, in link order; the install holds each
set(closure "")
foreach(name ngamia mtmd llama-common llama-common-base vendor-hash cpp-httplib)
    find_library(lib_${name} NAMES ${name} PATHS ${CMAKE_PREFIX_PATH} PATH_SUFFIXES lib lib64 NO_DEFAULT_PATH REQUIRED)
    list(APPEND closure ${lib_${name}})
endforeach()

add_executable(ngamia-coresident main.cpp)
target_compile_features(ngamia-coresident PRIVATE cxx_std_17)
target_include_directories(ngamia-coresident PRIVATE ${CMAKE_PREFIX_PATH}/include)
target_link_libraries(ngamia-coresident PRIVATE whisper ${closure} llama ggml::ggml)
