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