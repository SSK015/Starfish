add_executable(run_chat_far run_chat_far.cpp)
target_link_libraries(run_chat_far ${COMMON_LIBS} m)

if(DEFINED STARFISH_LLAMA_OUTPUT_DIR)
    set_target_properties(run_chat_far
                          PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                     "${STARFISH_LLAMA_OUTPUT_DIR}")
endif()

if(STARFISH_BUILD_TESTS)
    add_executable(test_llama_grouped_matmul tests/grouped_matmul.cpp)
    target_compile_options(test_llama_grouped_matmul PRIVATE -UNDEBUG)
    add_test(NAME llama_grouped_matmul COMMAND test_llama_grouped_matmul)
endif()
