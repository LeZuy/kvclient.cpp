cmake_minimum_required(VERSION 3.16)
project("kvc-bench" CXX C)

set(TARGET kvc-bench)

set(KVCLIENT_DIR "${CMAKE_SOURCE_DIR}/..")

add_subdirectory("${KVCLIENT_DIR}" kvclient)

# the library must contain the network layer
get_target_property(KVCLIENT_SOURCES kvclient SOURCES)

if(NOT "${KVCLIENT_SOURCES}" MATCHES "kvc_network")
    message(FATAL_ERROR "add src/kvc_network.cpp to the kvclient library in kvclient/CMakeLists.txt")
endif()

if(NOT TARGET kvc-node)
    add_executable(kvc-node "${KVCLIENT_DIR}/kvc_node.cpp")
    target_link_libraries(kvc-node PRIVATE kvclient)
endif()

add_executable(${TARGET} bench_multi.cpp)

target_include_directories(${TARGET} PRIVATE "${KVCLIENT_DIR}/src")

target_link_libraries(${TARGET} PRIVATE kvclient ${CMAKE_THREAD_LIBS_INIT})

target_compile_features(${TARGET} PRIVATE cxx_std_17)
