
include(PrismDownloadExternal)

if (NOT TARGET igl::core)
  prism_download_libigl()
  set(LIBIGL_EIGEN_VERSION 3.3.7)
  set(CGAL_DO_NOT_WARN_ABOUT_CMAKE_BUILD_TYPE TRUE)
  option(LIBIGL_USE_STATIC_LIBRARY "" OFF)
  option(LIBIGL_WITH_CGAL              "Use CGAL"           ON)
  option(LIBIGL_WITH_EMBREE              "Use embree"           OFF)
  set(LIBIGL_INCLUDE_DIR ${PRISM_EXTERNAL}/libigl/include)
  find_package(LIBIGL REQUIRED)
endif()

# fmt
if(NOT TARGET fmt::fmt)
	prism_download_fmt()
	add_subdirectory(${PRISM_EXTERNAL}/fmt)
endif()

if(NOT TARGET spdlog::spdlog)
  prism_download_spdlog()
	add_library(spdlog INTERFACE)
	add_library(spdlog::spdlog ALIAS spdlog)
	target_include_directories(spdlog INTERFACE ${PRISM_EXTERNAL}/spdlog/include)
	target_compile_definitions(spdlog INTERFACE -DSPDLOG_FMT_EXTERNAL)
	target_link_libraries(spdlog INTERFACE fmt::fmt)
endif()

if(NOT TARGET spdlog::spdlog)
  prism_download_spdlog()
  option(SPDLOG_BUILD_SHARED "Build shared spdlog" ON)
  option(SPDLOG_FMT_EXTERNAL "Use external fmt" ON)
  add_subdirectory(${PRISM_EXTERNAL}/spdlog)
endif()

if (NOT TARGET json)
  prism_download_json()
  add_library(json INTERFACE)
  target_include_directories(json SYSTEM INTERFACE ${PRISM_EXTERNAL}/json/include)
endif()

if(NOT TARGET CLI11::CLI11)
    prism_download_cli11()
    add_subdirectory(${PRISM_EXTERNAL}/cli11)
endif()

if(NOT TARGET highfive)
  prism_download_HighFive()
  option(HIGHFIVE_USE_EIGEN "Enable Eigen support in HighFive" ON)

  find_package(HDF5 REQUIRED)
  add_library(highfive INTERFACE)
  target_include_directories(highfive SYSTEM INTERFACE ${PRISM_EXTERNAL}/HighFive/include/ ${HDF5_INCLUDE_DIRS})
  target_link_libraries(highfive INTERFACE ${HDF5_LIBRARIES})
  target_compile_definitions(highfive INTERFACE H5_BUILT_AS_DYNAMIC_LIB)
endif()

if(NOT TARGET geogram::geogram)
  prism_download_geogram()
  include(geogram)
endif()

# if (NOT TARGET tbb::tbb)
#   prism_download_tbb()

#   set(TBB_BUILD_STATIC ON CACHE BOOL " " FORCE)
#   set(TBB_BUILD_SHARED OFF CACHE BOOL " " FORCE)
#   set(TBB_BUILD_TBBMALLOC OFF CACHE BOOL " " FORCE)
#   set(TBB_BUILD_TBBMALLOC_PROXY OFF CACHE BOOL " " FORCE)
#   set(TBB_BUILD_TESTS OFF CACHE BOOL " " FORCE)

#   add_subdirectory(${PRISM_EXTERNAL}/tbb)

#   add_library(tbb::tbb ALIAS tbb_static)
# endif()

# Single-header dependencies are pinned to exact upstream commits with
# SHA256 hashes. They used to be fetched from moving `master` on every
# configure with no status check, so an upstream change (or a 404 error
# page) silently became part of the build.
if (NOT TARGET cvc3_rational)
  file(DOWNLOAD
    https://raw.githubusercontent.com/wildmeshing/fTetWild/8118f810478e0e65a7bf2d8cecdc5e203a876e97/src/external/Rational.h
    ${PRISM_EXTERNAL}/rational/Rational.h
    EXPECTED_HASH SHA256=0b886ebb1b2a379894eeb8558e58046748e80d87e1a67d1d86cba364248f6f4b
    TLS_VERIFY ON
    STATUS _rational_download_status)
  list(GET _rational_download_status 0 _rational_download_code)
  if(NOT _rational_download_code EQUAL 0)
    message(FATAL_ERROR
      "Failed to download pinned Rational.h: ${_rational_download_status}")
  endif()
  # Rational.h needs GMP; find it instead of relying on an unset
  # ${GMP_LIBRARIES} variable expanding to nothing.
  find_path(GMP_INCLUDE_DIR NAMES gmp.h)
  find_library(GMP_LIBRARY NAMES gmp)
  if(NOT GMP_INCLUDE_DIR OR NOT GMP_LIBRARY)
    message(FATAL_ERROR "GMP not found (needed by Rational.h); "
                        "install libgmp-dev or set GMP_INCLUDE_DIR/GMP_LIBRARY")
  endif()
  if(NOT TARGET GMP::GMP)
    add_library(GMP::GMP INTERFACE IMPORTED)
    set_target_properties(GMP::GMP PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${GMP_INCLUDE_DIR}"
      INTERFACE_LINK_LIBRARIES "${GMP_LIBRARY}")
  endif()
  add_library(cvc3_rational INTERFACE)
  target_include_directories(cvc3_rational INTERFACE ${PRISM_EXTERNAL}/rational/)
  target_link_libraries(cvc3_rational INTERFACE GMP::GMP)
endif()

if (NOT TARGET mitsuba_autodiff)
  file(DOWNLOAD
    https://raw.githubusercontent.com/polyfem/polyfem/66848b17bb5242c32b178404b335121dff037a3c/src/polyfem/utils/autodiff.h
    ${PRISM_EXTERNAL}/autodiff/autodiff_mitsuba.h
    EXPECTED_HASH SHA256=cca54d39a6700e7b88eb90301049c791531204e220a1a88f849074b802228b0e
    TLS_VERIFY ON
    STATUS _autodiff_download_status)
  list(GET _autodiff_download_status 0 _autodiff_download_code)
  if(NOT _autodiff_download_code EQUAL 0)
    message(FATAL_ERROR
      "Failed to download pinned autodiff.h: ${_autodiff_download_status}")
  endif()
  add_library(mitsuba_autodiff INTERFACE)
  target_include_directories(mitsuba_autodiff INTERFACE ${PRISM_EXTERNAL}/autodiff/)
endif()

if (NOT TARGET osqp)
  prism_download_project(osqp
  GIT_REPOSITORY https://github.com/oxfordcontrol/osqp.git
  GIT_TAG da403d4b41e86b7dc00237047ea4f00354d902ed
  # GIT_SHALLOW true
  # GIT_SUBMODULES qdldl
  )
  add_subdirectory(${PRISM_EXTERNAL}/osqp)
endif()

if (NOT TARGET libTetShell)
  prism_download_tetshell()
  option(TETSHELL_LIBONLY "Build TetShell as library only" ON)
  add_subdirectory(${PRISM_EXTERNAL}/tetshell)
endif()
