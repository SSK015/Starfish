cmake_minimum_required(VERSION 3.16)
project(Starfish)

include(cmake/LegacyOptions.cmake)

option(STARFISH_BUILD_APPLICATIONS "Build the bundled applications" OFF)

enable_language(CXX ASM)

find_package(Threads REQUIRED)
find_package(Boost COMPONENTS program_options REQUIRED)

# Find PAPI manually since it doesn't provide CMake config files everywhere.
find_path(PAPI_INCLUDE_DIR NAMES papi.h PATHS /usr/local/include /usr/include)
find_library(PAPI_LIBRARY NAMES papi libpapi PATHS /usr/local/lib /usr/lib /usr/lib64)
if(PAPI_INCLUDE_DIR AND PAPI_LIBRARY)
    message(STATUS "Found PAPI include: ${PAPI_INCLUDE_DIR}")
    message(STATUS "Found PAPI library: ${PAPI_LIBRARY}")
    include_directories(${PAPI_INCLUDE_DIR})
    add_compile_definitions(STARFISH_HAS_PAPI=1)
else()
    message(STATUS "PAPI counters disabled (optional)")
endif()

find_library(ISAL_LIBRARY NAMES isal libisal PATHS /usr/local/lib /usr/lib /usr/lib64 /usr/lib/x86_64-linux-gnu)
find_path(ISAL_INCLUDE_DIR NAMES erasure_code.h PATH_SUFFIXES isa-l)
if(NOT ISAL_LIBRARY OR NOT ISAL_INCLUDE_DIR)
    message(FATAL_ERROR "ISA-L headers and library are required for the EC codec")
endif()
message(STATUS "ISA-L EC codec: ${ISAL_LIBRARY}; headers: ${ISAL_INCLUDE_DIR}")
include_directories(SYSTEM ${ISAL_INCLUDE_DIR})

set(CMAKE_CXX_STANDARD 20)
set(STARFISH_EC_LAYOUT "4+2" CACHE STRING "Data and parity shards per EC group")
set_property(CACHE STARFISH_EC_LAYOUT PROPERTY STRINGS "4+1" "4+2" "6+2")
if(NOT STARFISH_EC_LAYOUT MATCHES "^(4[+]1|4[+]2|6[+]2)$")
    message(FATAL_ERROR "STARFISH_EC_LAYOUT must be 4+1, 4+2 or 6+2")
endif()
string(SUBSTRING "${STARFISH_EC_LAYOUT}" 0 1 STARFISH_EC_DATA)
string(SUBSTRING "${STARFISH_EC_LAYOUT}" 2 1 STARFISH_EC_PARITY)
add_compile_definitions(STARFISH_EC_DATA_SHARDS=${STARFISH_EC_DATA}
                        STARFISH_EC_PARITY_SHARDS=${STARFISH_EC_PARITY})
set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_EXPORT_COMPILE_COMMANDS 1)
option(STARFISH_BUILD_TESTS "Build starfish tests" OFF)
option(STARFISH_ENABLE_EVICT_BREAKDOWN "Compile runtime logical-worker eviction timing" OFF)
add_compile_definitions(STARFISH_ENABLE_EVICT_BREAKDOWN=$<BOOL:${STARFISH_ENABLE_EVICT_BREAKDOWN}>)
option(STARFISH_ENABLE_EC_RMW_TIMING
       "Compile sampled EC RMW timing diagnostics" OFF)
add_compile_definitions(STARFISH_ENABLE_EC_RMW_TIMING=$<BOOL:${STARFISH_ENABLE_EC_RMW_TIMING}>)
option(STARFISH_BUILD_WORDCOUNT
       "Build the optional recomputable/recipe Wordcount targets" OFF)
option(STARFISH_BUILD_MG
       "Build the optional MG benchmark target" OFF)
option(STARFISH_BUILD_NQ
       "Build the optional frozen Friendster n-hop graph benchmark" OFF)
option(STARFISH_BUILD_BANDWIDTH_MICROBENCHMARK
       "Build the synthetic 512/4000-byte bandwidth microbenchmark" OFF)
option(STARFISH_BUILD_OBJECT_SIZE
       "Deprecated alias for STARFISH_BUILD_BANDWIDTH_MICROBENCHMARK" OFF)
if(STARFISH_BUILD_OBJECT_SIZE)
    message(DEPRECATION "Use STARFISH_BUILD_BANDWIDTH_MICROBENCHMARK instead")
    set(STARFISH_BUILD_BANDWIDTH_MICROBENCHMARK ON)
endif()
option(STARFISH_BUILD_KVS "Build the aligned 512-byte KV throughput benchmark" OFF)

# This macro changes ConcurrentArrayCache layout. Keep runtime and every
# header consumer on the same numeric value, including standalone diagnostics.
option(STARFISH_BACKUP_ACCOUNTING_CACHELINE_ISOLATION
       "Isolate shared cache accounting fields on separate cache lines" ON)
set(STARFISH_CACHE_LAYOUT_DEFINITION
    STARFISH_BACKUP_ACCOUNTING_CACHELINE_ISOLATION=$<BOOL:${STARFISH_BACKUP_ACCOUNTING_CACHELINE_ISOLATION}>)
add_compile_definitions(${STARFISH_CACHE_LAYOUT_DEFINITION})
message(STATUS "Backup accounting cacheline isolation: ${STARFISH_BACKUP_ACCOUNTING_CACHELINE_ISOLATION}")
if(STARFISH_BUILD_TESTS)
    enable_testing()
endif()

include_directories(
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/include"
    /usr/include/
)
include_directories(SYSTEM ${Boost_INCLUDE_DIRS})

link_directories(/usr/lib/x86_64-linux-gnu/)

set(SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/runtime/src)
add_library(libcache STATIC
    ${SRC_DIR}/transport/rdma/client.cpp
    ${SRC_DIR}/transport/rdma/exchange_msg.cpp
    ${SRC_DIR}/mm/cache/cache.cpp
    ${SRC_DIR}/ft/ec/ec_update.cpp
    ${SRC_DIR}/mm/placement/backup_budget.cpp
    ${SRC_DIR}/profiling/stats.cpp
    ${SRC_DIR}/lib/control.cpp
    ${SRC_DIR}/async/uthreads.cpp)
add_library(libasync STATIC ${SRC_DIR}/async/signal.cpp)
# Also propagate the layout contract to targets outside this directory.
target_compile_definitions(libcache INTERFACE
    ${STARFISH_CACHE_LAYOUT_DEFINITION}
    STARFISH_EC_DATA_SHARDS=${STARFISH_EC_DATA}
    STARFISH_EC_PARITY_SHARDS=${STARFISH_EC_PARITY})
target_include_directories(libcache PUBLIC ${ISAL_INCLUDE_DIR})
target_link_libraries(libcache PUBLIC ${ISAL_LIBRARY})
set(COMMON_LIBS libcache libasync ibverbs Threads::Threads ${Boost_PROGRAM_OPTIONS_LIBRARY})
if(ISAL_LIBRARY)
    set(COMMON_LIBS ${COMMON_LIBS} ${ISAL_LIBRARY})
endif()

add_executable(server ${SRC_DIR}/transport/rdma/server.cpp ${SRC_DIR}/transport/rdma/exchange_msg.cpp)
target_link_libraries(server ibverbs Threads::Threads)
if(ISAL_LIBRARY)
    target_link_libraries(server ${ISAL_LIBRARY})
endif()

# Build the pinned source snapshot by default; no external checkout is needed.
include(cmake/LibFibre.cmake)
include_directories(SYSTEM ${STARFISH_FIBRE_INCLUDE_DIRS})
target_link_libraries(libcache PUBLIC starfish_libfibre)
target_link_libraries(libasync PUBLIC starfish_libfibre)
set(COMMON_LIBS ${COMMON_LIBS} starfish_libfibre)
if(PAPI_INCLUDE_DIR AND PAPI_LIBRARY)
    set(COMMON_LIBS ${COMMON_LIBS} ${PAPI_LIBRARY})
endif()

if(STARFISH_BUILD_TESTS)
    add_library(cpu_profile_state OBJECT tests/cpu_profile_state.cpp)
    # The original fixtures include literal RS(4,2) data and loss masks.
    # Other builds have their own exhaustive layout tests and RDMA fixture.
    if(STARFISH_EC_LAYOUT STREQUAL "4+2")
        add_subdirectory(tests/design2)
        add_subdirectory(tests/recovery)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/CMakeLists.txt")
            add_subdirectory(tests/integration)
        endif()
    else()
        add_executable(test_design2_rdma tests/design2/test_design2_rdma.cpp)
        target_link_libraries(test_design2_rdma PRIVATE ${COMMON_LIBS})
        set_target_properties(test_design2_rdma PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/design2")
    endif()
    foreach(name IN ITEMS codec update read)
        add_executable(test_ec_geometry_${name} tests/recovery/ec_geometry_${name}.cpp)
        target_sources(test_ec_geometry_${name} PRIVATE $<TARGET_OBJECTS:cpu_profile_state>)
        target_compile_options(test_ec_geometry_${name} PRIVATE -UNDEBUG)
        target_link_libraries(test_ec_geometry_${name} PRIVATE Threads::Threads ${ISAL_LIBRARY})
        add_test(NAME recovery_ec_geometry_${name} COMMAND test_ec_geometry_${name})
    endforeach()
endif()

if(STARFISH_BUILD_APPLICATIONS)
    find_package(hdr_histogram REQUIRED)
    find_package(OpenSSL REQUIRED)

    # Use bundled sources by default; allow an external application tree.
    set(STARFISH_APPS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/apps"
        CACHE PATH "Application source directory")
    get_filename_component(STARFISH_APPS_DIR "${STARFISH_APPS_DIR}" ABSOLUTE)
    foreach(app IN ITEMS llama bfs)
        if(NOT EXISTS "${STARFISH_APPS_DIR}/${app}/CMakeLists.txt")
            message(FATAL_ERROR "Missing shared application: ${STARFISH_APPS_DIR}/${app}")
        endif()
    endforeach()

    # Preserve the binary paths used by the existing runners.
    set(STARFISH_LLAMA_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/benchmark/llama")
    set(STARFISH_BFS_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/benchmark/microbenchmarks")
    set(STARFISH_NQ_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/benchmark/microbenchmarks")
    add_subdirectory("${STARFISH_APPS_DIR}/llama" "${CMAKE_CURRENT_BINARY_DIR}/apps/llama")
    add_subdirectory("${STARFISH_APPS_DIR}/bfs" "${CMAKE_CURRENT_BINARY_DIR}/apps/bfs")
    if(STARFISH_BUILD_BANDWIDTH_MICROBENCHMARK)
        add_subdirectory("${STARFISH_APPS_DIR}/bandwidth_microbenchmark"
                         "${CMAKE_CURRENT_BINARY_DIR}/apps/bandwidth_microbenchmark")
    endif()
    if(STARFISH_BUILD_KVS)
        add_subdirectory("${STARFISH_APPS_DIR}/kvs" "${CMAKE_CURRENT_BINARY_DIR}/apps/kvs")
    endif()
    if(STARFISH_BUILD_NQ)
        if(NOT EXISTS "${STARFISH_APPS_DIR}/nq/CMakeLists.txt")
            message(FATAL_ERROR "Missing optional NQ application sources")
        endif()
        add_subdirectory("${STARFISH_APPS_DIR}/nq"
                         "${CMAKE_CURRENT_BINARY_DIR}/apps/nq")
    endif()
    if(STARFISH_BUILD_WORDCOUNT)
        set(STARFISH_WORDCOUNT_RUNTIME ON)
        if(NOT EXISTS "${STARFISH_APPS_DIR}/wordcount/CMakeLists.txt")
            message(FATAL_ERROR "Missing optional Wordcount application sources")
        endif()
        set(STARFISH_WORDCOUNT_OUTPUT_DIR
            "${CMAKE_CURRENT_BINARY_DIR}/benchmark/mapreduce")
        add_subdirectory("${STARFISH_APPS_DIR}/wordcount"
                         "${CMAKE_CURRENT_BINARY_DIR}/apps/wordcount")
    endif()

    if(STARFISH_BUILD_MG)
        if(NOT EXISTS "${STARFISH_APPS_DIR}/mg/CMakeLists.txt")
            message(FATAL_ERROR "Missing optional MG application sources")
        endif()
        set(STARFISH_MG_OUTPUT_DIR
            "${CMAKE_CURRENT_BINARY_DIR}/benchmark/mg")
        add_subdirectory("${STARFISH_APPS_DIR}/mg"
                         "${CMAKE_CURRENT_BINARY_DIR}/apps/mg")
        target_compile_definitions(mg PRIVATE STARFISH_MG_RUNTIME=1)
        if(DEFINED MG_OBJECT_ALLOCATION_BYTES)
            if(NOT MG_OBJECT_ALLOCATION_BYTES MATCHES "^[1-9][0-9]*$")
                message(FATAL_ERROR "MG_OBJECT_ALLOCATION_BYTES must be a positive integer")
            endif()
            target_compile_definitions(mg PRIVATE MG_OBJECT_ALLOCATION_BYTES=${MG_OBJECT_ALLOCATION_BYTES})
        endif()
    endif()
endif()
