# Napa. Copyright (c) 2026 Zachary Wilson. GPL-3.0-only, or a commercial license: see LICENSE and NOTICE.
# Napa's detector core as a plain C library, for C and C++ programs. Python users: pip install napa-vision.
#
#   cmake -S . -B build && cmake --build build && cmake --install build --prefix /usr/local
#
# Then, in your project: find_package(napa) and target_link_libraries(app PRIVATE napa::napa).
cmake_minimum_required(VERSION 3.15)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/napa_vision/_version.py")
file(STRINGS src/napa_vision/_version.py NAPA_VERSION_LINE REGEX "^__version__")
string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" NAPA_VERSION "${NAPA_VERSION_LINE}")
project(napa VERSION ${NAPA_VERSION} LANGUAGES C)

include(GNUInstallDirs)

option(BUILD_SHARED_LIBS "Build a shared library" OFF)
option(NAPA_BUILD_EXAMPLES "Build the example program" OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(NAPA_NATIVE ${CMAKE_CURRENT_SOURCE_DIR}/src/napa_vision/_native)
add_library(napa ${NAPA_NATIVE}/napa_core.c)
add_library(napa::napa ALIAS napa)
target_include_directories(napa PUBLIC
  $<BUILD_INTERFACE:${NAPA_NATIVE}>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
if(BUILD_SHARED_LIBS)
  target_compile_definitions(napa INTERFACE NAPA_SHARED)
else()
  target_compile_definitions(napa PUBLIC NAPA_STATIC)
endif()
set_target_properties(napa PROPERTIES
  C_STANDARD 99
  C_STANDARD_REQUIRED ON
  C_VISIBILITY_PRESET hidden
  POSITION_INDEPENDENT_CODE ON
  PUBLIC_HEADER ${NAPA_NATIVE}/napa_core.h)
if(MSVC)
  target_compile_options(napa PRIVATE $<$<CONFIG:Release>:/O2>)
else()
  # Signed overflow isn't relied on; -fno-wrapv keeps compilers free to optimise the inner loops. No fused
  # multiply-adds (GCC's gnu99 and Clang make them on ARM64), so every build gives the same detections.
  target_compile_options(napa PRIVATE $<$<CONFIG:Release>:-O3> -fno-wrapv -ffp-contract=off)
  # Optional worker threads (napa_set_threads). A plain flag rather than Threads::Threads, so the exported
  # napaConfig.cmake needs no find_dependency; empty where libc has pthreads (Android, glibc 2.34+).
  set(THREADS_PREFER_PTHREAD_FLAG ON)
  find_package(Threads REQUIRED)
  target_link_libraries(napa PRIVATE m ${CMAKE_THREAD_LIBS_INIT})
endif()

include(CMakePackageConfigHelpers)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/napaConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion)
install(TARGETS napa EXPORT napaTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES LICENSE LICENSE-QUESTNAV NOTICE THIRD_PARTY_NOTICES DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/napa)
install(EXPORT napaTargets NAMESPACE napa:: FILE napaConfig.cmake DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/napa)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/napaConfigVersion.cmake DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/napa)

if(NAPA_BUILD_EXAMPLES)
  add_executable(napa_detect_pgm examples/c/detect_pgm.c)
  target_link_libraries(napa_detect_pgm PRIVATE napa)
endif()
