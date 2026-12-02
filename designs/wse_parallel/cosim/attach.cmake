if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  cmake_language(DEFER CALL include "${WSE_DECODE_DIR}/cosim/targets.cmake")
endif()
