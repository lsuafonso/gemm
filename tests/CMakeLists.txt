include(FetchContent)

FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG        v1.18.0
)

set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(gemm_tests test_gemm.cu)
target_include_directories(gemm_tests PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(gemm_tests PRIVATE GTest::gtest_main CUDA::cublas)

include(GoogleTest)
gtest_discover_tests(gemm_tests)