cmake_minimum_required(VERSION 3.16)
project("kvclient" CXX C)
include(CheckIncludeFileCXX)

set(LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp")

add_library(kvclient STATIC
    src/kvclient.cpp
    src/kvc_chunk.cpp
    src/kvc_network.cpp
    src/kvc_prefill.cpp
    src/kvc_seq_state.cpp
    src/kvc_seq_state_io.cpp
)

add_subdirectory("${LLAMA_CPP_DIR}" llama.cpp)

target_include_directories(kvclient PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(kvclient PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

enable_language(C)
target_sources(kvclient PRIVATE ${LLAMA_CPP_DIR}/vendor/hash/sha256/sha256.c)
target_include_directories(kvclient PRIVATE ${LLAMA_CPP_DIR}/vendor/hash ${LLAMA_CPP_DIR}/vendor/hash/sha256)

target_compile_features(kvclient PRIVATE cxx_std_17)
target_link_libraries(kvclient PUBLIC llama)

find_package(Threads REQUIRED)
target_link_libraries(kvclient PUBLIC Threads::Threads)

add_executable(kvc-node kvc_node.cpp src/kvc_network.cpp)
target_include_directories(kvc-node PRIVATE include)
target_include_directories(kvc-node PRIVATE src)
target_compile_features(kvc-node PRIVATE cxx_std_17)
target_link_libraries(kvc-node PRIVATE Threads::Threads)