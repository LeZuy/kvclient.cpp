cmake_minimum_required(VERSION 3.16)
project("kvclient" CXX C)
include(CheckIncludeFileCXX)
include(CTest)

set(LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp")

add_library(kvclient STATIC
    src/kvclient.cpp
    src/kvc-chunk.cpp
    src/kvc-network.cpp
    src/kvc-prefill.cpp
    src/kvc-seq-state.cpp
    src/kvc-seq-state-io.cpp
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

add_executable(kvc-node kvc-node.cpp src/kvc-network.cpp)
target_include_directories(kvc-node PRIVATE include)
target_include_directories(kvc-node PRIVATE src)
target_compile_features(kvc-node PRIVATE cxx_std_17)
target_link_libraries(kvc-node PRIVATE Threads::Threads)

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()