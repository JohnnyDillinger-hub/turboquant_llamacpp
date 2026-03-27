cmake_minimum_required(VERSION 3.23)

project(turboquant_llamacpp_starter
    VERSION 0.1.0
    DESCRIPTION "Standalone TurboQuant-style KV cache starter project"
    LANGUAGES CXX)

option(TQKV_BUILD_TESTS "Build unit tests" ON)
option(TQKV_BUILD_DEMO "Build demo executable" ON)
option(TQKV_ENABLE_WARNINGS "Enable compiler warnings" ON)
option(TQKV_STRICT_WARNINGS "Treat warnings as errors" OFF)
option(TQKV_ENABLE_SANITIZERS "Enable Address/Undefined sanitizers (non-MSVC, Debug only)" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(tqkv STATIC
    src/hadamard128.cpp
    src/tq4_mse_128.cpp
)

target_include_directories(tqkv
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(tqkv PUBLIC cxx_std_17)

if (TQKV_ENABLE_WARNINGS)
    if (MSVC)
        target_compile_options(tqkv PRIVATE /W4 /permissive- /EHsc)
        if (TQKV_STRICT_WARNINGS)
            target_compile_options(tqkv PRIVATE /WX)
        endif()
    else()
        target_compile_options(tqkv PRIVATE -Wall -Wextra -Wpedantic)
        if (TQKV_STRICT_WARNINGS)
            target_compile_options(tqkv PRIVATE -Werror)
        endif()
    endif()
endif()

if (TQKV_ENABLE_SANITIZERS AND NOT MSVC)
    target_compile_options(tqkv PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(tqkv PRIVATE -fsanitize=address,undefined)
endif()

if (TQKV_BUILD_DEMO)
    add_executable(tqkv_demo src/demo_main.cpp)
    target_link_libraries(tqkv_demo PRIVATE tqkv)

    if (TQKV_ENABLE_WARNINGS)
        if (MSVC)
            target_compile_options(tqkv_demo PRIVATE /W4 /permissive- /EHsc)
            if (TQKV_STRICT_WARNINGS)
                target_compile_options(tqkv_demo PRIVATE /WX)
            endif()
        else()
            target_compile_options(tqkv_demo PRIVATE -Wall -Wextra -Wpedantic)
            if (TQKV_STRICT_WARNINGS)
                target_compile_options(tqkv_demo PRIVATE -Werror)
            endif()
        endif()
    endif()

    if (TQKV_ENABLE_SANITIZERS AND NOT MSVC)
        target_compile_options(tqkv_demo PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(tqkv_demo PRIVATE -fsanitize=address,undefined)
    endif()
endif()

if (TQKV_BUILD_TESTS)
    include(CTest)
    enable_testing()

    add_executable(tqkv_tests tests/test_roundtrip.cpp)
    target_link_libraries(tqkv_tests PRIVATE tqkv)

    if (TQKV_ENABLE_WARNINGS)
        if (MSVC)
            target_compile_options(tqkv_tests PRIVATE /W4 /permissive- /EHsc)
            if (TQKV_STRICT_WARNINGS)
                target_compile_options(tqkv_tests PRIVATE /WX)
            endif()
        else()
            target_compile_options(tqkv_tests PRIVATE -Wall -Wextra -Wpedantic)
            if (TQKV_STRICT_WARNINGS)
                target_compile_options(tqkv_tests PRIVATE -Werror)
            endif()
        endif()
    endif()

    if (TQKV_ENABLE_SANITIZERS AND NOT MSVC)
        target_compile_options(tqkv_tests PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(tqkv_tests PRIVATE -fsanitize=address,undefined)
    endif()

    add_test(NAME tqkv_tests COMMAND tqkv_tests)
endif()
