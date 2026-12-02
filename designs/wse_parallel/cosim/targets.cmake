add_executable(wse_ssm_probe "${WSE_DECODE_DIR}/cosim/probe.cpp")
target_include_directories(wse_ssm_probe PRIVATE
  "${CMAKE_SOURCE_DIR}/common_inc/superscalarNpuSim"
  "${CMAKE_SOURCE_DIR}/isa"
  "${CMAKE_SOURCE_DIR}/common"
  "${LIBELF_INCLUDE_DIR}" "${LIBELF_ROOT_INCLUDE_DIR}")
target_link_libraries(wse_ssm_probe PRIVATE gfsim_core wse_decode_network)
add_executable(wse_tlsu_contract_test "${WSE_DECODE_DIR}/tests/ssm_tlsu_contract.cpp")
target_include_directories(wse_tlsu_contract_test PRIVATE
  "$<TARGET_PROPERTY:model_lib,INCLUDE_DIRECTORIES>"
  "${CMAKE_SOURCE_DIR}/TimingSim" "${CMAKE_SOURCE_DIR}/TimingSim/common"
  "${CMAKE_SOURCE_DIR}/configs" "${CMAKE_SOURCE_DIR}/common"
  "${CMAKE_SOURCE_DIR}/isa"
  "${LIBELF_INCLUDE_DIR}" "${LIBELF_ROOT_INCLUDE_DIR}")
target_link_libraries(wse_tlsu_contract_test PRIVATE gfsim_core)
add_test(NAME wse_tlsu_contract COMMAND wse_tlsu_contract_test)
foreach(probe factory factory_ndebug boot wrapper port)
  if(TARGET gfsim_core_${probe}_test)
    target_include_directories(gfsim_core_${probe}_test PRIVATE
      "${LIBELF_INCLUDE_DIR}" "${LIBELF_ROOT_INCLUDE_DIR}")
  endif()
endforeach()
if(NOT WSE_NETWORK_BUILD)
  message(FATAL_ERROR "Build this checkout's WSE_parallel first and set WSE_NETWORK_BUILD")
endif()
# SSM calls its standalone executable gfsim; the independent executor calls
# its library gfsim. Import the separately built, revision-checked WSE targets
# under distinct names; no source renaming or dependency check bypass.
add_library(wse_decode_executor STATIC IMPORTED)
set_target_properties(wse_decode_executor PROPERTIES
  IMPORTED_LOCATION "${WSE_NETWORK_BUILD}/gfsim/libgfsim.a")
add_library(wse_decode_network STATIC IMPORTED)
set_target_properties(wse_decode_network PROPERTIES
  IMPORTED_LOCATION "${WSE_NETWORK_BUILD}/libwse_parallel.a"
  INTERFACE_INCLUDE_DIRECTORIES "${WSE_DECODE_DIR}/include"
  INTERFACE_LINK_LIBRARIES wse_decode_executor)
