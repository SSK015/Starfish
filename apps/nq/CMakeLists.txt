add_executable(nhop_graph nhop_graph.cpp)
target_include_directories(nhop_graph PRIVATE
                           "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(nhop_graph hdr_histogram::hdr_histogram ${COMMON_LIBS})

if(DEFINED STARFISH_NQ_OUTPUT_DIR)
    set_target_properties(nhop_graph
                          PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                     "${STARFISH_NQ_OUTPUT_DIR}")
endif()

if(STARFISH_BUILD_TESTS)
    add_executable(nq_adjacency_layout_test adjacency_layout_test.cpp)
    target_compile_options(nq_adjacency_layout_test PRIVATE -UNDEBUG)
    add_test(NAME nq_adjacency_layout COMMAND nq_adjacency_layout_test)

    add_executable(nq_compact_graph_test compact_graph_test.cpp)
    target_compile_options(nq_compact_graph_test PRIVATE -UNDEBUG)
    target_link_libraries(nq_compact_graph_test PRIVATE Threads::Threads)
    add_test(NAME nq_compact_graph COMMAND nq_compact_graph_test)
    set_tests_properties(nq_compact_graph PROPERTIES TIMEOUT 30)
endif()
