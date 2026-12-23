cmake_minimum_required(VERSION 3.16)
project("kvclient-example" CXX C)
include(CheckIncludeFileCXX)

set(TARGET kvclient-example)

set(KVCLIENT_DIR "${CMAKE_SOURCE_DIR}/..")

add_subdirectory("${KVCLIENT_DIR}" kvclient)

add_executable(${TARGET} example.cpp)

install(TARGETS ${TARGET} RUNTIME) # How to install bin file for target

target_link_libraries(${TARGET} PRIVATE kvclient ${CMAKE_THREAD_LIBS_INIT})

target_compile_features(${TARGET} PRIVATE cxx_std_17)