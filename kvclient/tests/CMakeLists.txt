find_package(Threads REQUIRED)

add_executable(test-c test-c.c)
target_link_libraries(test-c PRIVATE kvclient)
target_compile_features(test-c PRIVATE c_std_11)
add_test(NAME test-c COMMAND test-c)

add_executable(test-kv-chunk test-kv-chunk.cpp)
target_include_directories(test-kv-chunk PRIVATE 
    "${CMAKE_CURRENT_SOURCE_DIR}/../src"
    ${LLAMA_CPP_DIR}/vendor/hash ${LLAMA_CPP_DIR}/vendor/hash/sha256
)
target_link_libraries(test-kv-chunk PRIVATE kvclient)
target_compile_features(test-kv-chunk PRIVATE cxx_std_17)
add_test(NAME test-kv-chunk COMMAND test-kv-chunk)

add_executable(test-kv-network test-kv-network.cpp)
target_include_directories(test-kv-network PRIVATE 
    "${CMAKE_CURRENT_SOURCE_DIR}/../src"
    ${LLAMA_CPP_DIR}/vendor/hash ${LLAMA_CPP_DIR}/vendor/hash/sha256
)

add_dependencies(test-kv-network kvc-node)
target_link_libraries(test-kv-network PRIVATE kvclient)
target_compile_features(test-kv-network PRIVATE cxx_std_17)
add_test(NAME test-kv-network COMMAND test-kv-network $<TARGET_FILE:kvc-node>)