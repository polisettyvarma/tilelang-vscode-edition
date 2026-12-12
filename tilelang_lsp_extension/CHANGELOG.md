# Changelog

All notable changes to TileLang VS Code Edition will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added

- Experimental Intel XPU support: `target="xpu"` analysis (inlay hints and diagnostics) and
  kernel debugging with `gdb-oneapi` through the C/C++ extension (`tilelang.debug.backend`,
  `tilelang.debug.gdbOneapiPath`). Breakpoints in XPU kernels are not verified on hardware yet.
- CUDA debugging through Nsight/cuda-gdb, with Python breakpoints, TileLang line mapping,
  `-G`/`-lineinfo` build injection, generated CUDA source browsing, and opt-in Linux GPU
  integration tests. See `docs/cuda-debugging.md`.
- Initial release.

### Changed

- Rename the debug commands to **Debug Kernel** and **Open Generated Kernel Source**; the
  latter also lists generated SYCL (`.cpp`) sources.
- Rename the extension and generated VSIX package to TileLang VS Code Edition.
