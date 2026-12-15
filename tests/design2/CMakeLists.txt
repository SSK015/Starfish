add_executable(test_behavior_group_policy test_behavior_group_policy.cpp)
target_link_libraries(test_behavior_group_policy PRIVATE Threads::Threads)
target_compile_options(test_behavior_group_policy PRIVATE -UNDEBUG)
add_test(NAME design2_behavior_group_policy COMMAND test_behavior_group_policy)
set_tests_properties(design2_behavior_group_policy PROPERTIES TIMEOUT 30)

add_executable(test_backup_ranking_policy test_backup_ranking_policy.cpp)
target_compile_options(test_backup_ranking_policy PRIVATE -UNDEBUG)
add_test(NAME design1_backup_ranking_policy COMMAND test_backup_ranking_policy)
set_tests_properties(design1_backup_ranking_policy PROPERTIES TIMEOUT 30)

# Manual two-node RDMA regression. The launcher supplies a live memory endpoint.
add_executable(test_backup_ranking_rdma test_backup_ranking_rdma.cpp)
target_link_libraries(test_backup_ranking_rdma PRIVATE ${COMMON_LIBS})

set(DESIGN2_UNIT_ENV
    "FARLIB_SIMPLE_LOCAL_RESIDENT=1;FARLIB_SIMPLE_REGION_HEAT=1;FARLIB_SIMPLE_SIX_GROUPS=1;FARLIB_LIST_ONLY_SIX=1;FARLIB_LIST_ONLY_SIX_GROUPS=0;FARLIB_SIMPLE_HOTCOLD=1;FARLIB_SIMPLE_LOCAL_ROUTING=1;FARLIB_SIMPLE_REMOTE_HOTCOLD=1;FARLIB_SIMPLE_HOTCOLD_RELINK=1;FARLIB_SIMPLE_REGION_BUDGET=adaptive;FARLIB_SIMPLE_REGION_BUDGET_FAST=1;FARLIB_SIMPLE_REGION_HEAT_FAST=1;FARLIB_SIMPLE_REGION_HEAT_INTERVAL_MS=100;FARLIB_SIMPLE_REGION_BUDGET_INTERVAL_MS=100;FARLIB_FIXED_SIX_GROUPS=0;FARLIB_FIXED_SIX_POOLS=0")

foreach(check IN ITEMS budget allocator transitions)
    set(target "test_simple_resident_${check}")
    add_executable(${target} "${target}.cpp")
    target_compile_options(${target} PRIVATE -UNDEBUG)
    target_link_libraries(${target} PRIVATE ${COMMON_LIBS})
    add_test(NAME "design2_${check}" COMMAND ${target})
    set_tests_properties("design2_${check}" PROPERTIES
        ENVIRONMENT "${DESIGN2_UNIT_ENV}" TIMEOUT 30)
endforeach()

# This target requires a separate physical memory server and a site-specific
# config. Never register it as an automatic/same-host CTest.
add_executable(test_simple_resident_integration test_simple_resident_integration.cpp)
target_compile_options(test_simple_resident_integration PRIVATE -O1 -UNDEBUG)
target_link_libraries(test_simple_resident_integration PRIVATE ${COMMON_LIBS})

add_executable(test_temporary_replica test_temporary_replica.cpp)
target_compile_options(test_temporary_replica PRIVATE -UNDEBUG)
target_link_libraries(test_temporary_replica PRIVATE Threads::Threads)
add_test(NAME design2_temporary_replica COMMAND test_temporary_replica)
set_tests_properties(design2_temporary_replica PROPERTIES TIMEOUT 30)

add_executable(test_replica_conversion_drain test_replica_conversion_drain.cpp)
target_compile_options(test_replica_conversion_drain PRIVATE -UNDEBUG)
target_link_libraries(test_replica_conversion_drain PRIVATE Threads::Threads)
add_test(NAME design2_replica_conversion_drain COMMAND test_replica_conversion_drain)
set_tests_properties(design2_replica_conversion_drain PROPERTIES TIMEOUT 30)

# Real memory servers and an external fail-stop controller are required.
add_executable(test_design2_rdma test_design2_rdma.cpp)
target_link_libraries(test_design2_rdma PRIVATE ${COMMON_LIBS})

add_executable(test_mixed_object_rdma test_mixed_object_rdma.cpp)
target_link_libraries(test_mixed_object_rdma PRIVATE ${COMMON_LIBS})
