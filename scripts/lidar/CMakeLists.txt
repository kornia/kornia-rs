# Builds kiss_icp_odometry against a KISS-ICP 1.3.0 checkout:
#   cmake -S scripts/lidar -B build -DKISS_ICP_DIR=<kiss-icp>/cpp/kiss_icp
#   cmake --build build -j2
cmake_minimum_required(VERSION 3.16)
project(kiss_icp_odometry CXX)
set(CMAKE_BUILD_TYPE Release)
set(KISS_ICP_DIR "" CACHE PATH "kiss-icp/cpp/kiss_icp of a KISS-ICP 1.3.0 checkout")
set(USE_SYSTEM_EIGEN3 OFF CACHE BOOL "" FORCE)
set(USE_SYSTEM_SOPHUS OFF CACHE BOOL "" FORCE)
set(USE_SYSTEM_TSL-ROBIN-MAP OFF CACHE BOOL "" FORCE)
set(USE_SYSTEM_TBB OFF CACHE BOOL "" FORCE)
if(NOT KISS_ICP_DIR)
  message(FATAL_ERROR "set -DKISS_ICP_DIR=<kiss-icp>/cpp/kiss_icp")
endif()
add_subdirectory(${KISS_ICP_DIR} kiss)
add_executable(kiss_icp_odometry kiss_icp_odometry.cpp)
target_link_libraries(kiss_icp_odometry kiss_icp_core)
