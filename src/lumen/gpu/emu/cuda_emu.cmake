# CPU emulation of the CUDA back end (option LUMEN_CUDA_EMU). Included from
# src/CMakeLists.txt and tests/CMakeLists.txt when no CUDA compiler is used.
set(LUMEN_CUDA_EMU_DIR ${CMAKE_CURRENT_LIST_DIR})
set(LUMEN_CUDA_EMU_GEN ${CMAKE_BINARY_DIR}/cuda_emu/gen)

# lumen_cuda_emu_rewrite(<out-var> <dir> <file>...): generate plain-C++ copies
# of .cu/.cuh files (paths relative to <dir>) under the build tree and return
# the generated paths (.cu become .cpp). Headers (.cuh) are rewritten too so
# that #include "lumen/gpu/kernels.cuh" finds the rewritten copy first; list
# the result among a target's sources so the copies are generated before use.
function(lumen_cuda_emu_rewrite out dir)
  set(generated "")
  foreach(rel ${ARGN})
    get_filename_component(ext "${rel}" EXT)
    get_filename_component(name_we "${rel}" NAME_WE)
    get_filename_component(sub "${rel}" DIRECTORY)
    if(sub)
      set(sub "${sub}/")
    endif()
    if(ext STREQUAL ".cu")
      set(dest "${LUMEN_CUDA_EMU_GEN}/${sub}${name_we}.cpp")
    else()
      set(dest "${LUMEN_CUDA_EMU_GEN}/${rel}")
    endif()
    add_custom_command(
      OUTPUT "${dest}"
      COMMAND ${CMAKE_COMMAND} -DIN=${dir}/${rel} -DOUT=${dest} -P ${LUMEN_CUDA_EMU_DIR}/rewrite.cmake
      DEPENDS "${dir}/${rel}" "${LUMEN_CUDA_EMU_DIR}/rewrite.cmake"
      COMMENT "CUDA emulation: rewriting ${rel}"
      VERBATIM)
    list(APPEND generated "${dest}")
  endforeach()
  set(${out} "${generated}" PARENT_SCOPE)
endfunction()
