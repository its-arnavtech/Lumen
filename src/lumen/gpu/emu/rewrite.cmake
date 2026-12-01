# Rewrites CUDA launch syntax into plain C++ for the CPU emulation:
#   kernel<<<grid, block>>>(args)  ->  lumen_emu::launch_cfg(grid, block).run(kernel, args)
# Usage: cmake -DIN=<file> -DOUT=<file> -P rewrite.cmake
file(READ "${IN}" text)
string(REGEX REPLACE "([A-Za-z0-9_]+)[ \t]*<<<([^>]*)>>>[ \t]*\\(" "lumen_emu::launch_cfg(\\2).run(\\1, " text "${text}")
# Point compiler messages at the original source, not the generated copy.
file(WRITE "${OUT}" "#line 1 \"${IN}\"\n${text}")
