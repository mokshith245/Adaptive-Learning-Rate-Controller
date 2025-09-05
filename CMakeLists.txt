cmake_minimum_required(VERSION 3.16)
project(adaptive_lr_controller LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Find OpenSSL 3
set(OPENSSL_ROOT_DIR "/opt/homebrew/opt/openssl@3")
find_package(OpenSSL 3 REQUIRED)

# Collect library sources
file(GLOB_RECURSE LIB_SOURCES
    src/common/*.cpp
    src/controller/*.cpp
    src/training/*.cpp
    src/sensors/*.cpp
    src/security/*.cpp
    src/threading/*.cpp
)

# Static library
add_library(alrc_lib STATIC ${LIB_SOURCES})
target_include_directories(alrc_lib PUBLIC include)
target_link_libraries(alrc_lib PUBLIC OpenSSL::SSL OpenSSL::Crypto)

# Main executable
add_executable(adaptive_lr_controller src/main.cpp)
target_link_libraries(adaptive_lr_controller PRIVATE alrc_lib)

# Tests
enable_testing()
add_subdirectory(tests)
