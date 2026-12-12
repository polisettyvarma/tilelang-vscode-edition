# Intel XPU Kernel Debugging (Experimental)

**TileLang: Debug Kernel** can debug TileLang kernels on Intel GPUs (TileLang target `xpu`) with
`gdb-oneapi`, the Intel Distribution for GDB. It works like the
[CUDA debugging](./cuda-debugging.md) flow: the same `python -m tlsp.debug` launcher compiles the
kernels with debug information and Python line mapping, and VS Code's debugger sets breakpoints on
the Python lines of the kernel.

> **Status:** the launcher, the debug build and the line mapping are tested on an Intel Arc Pro
> B60. Stopping at a breakpoint inside a kernel has **not** been verified yet; see
> [Known issue](#known-issue-driver-stack-mismatch).

## Requirements

- Linux with an Intel GPU supported by the TileLang XPU backend (Xe2 / BMG).
- A TileLang build with the XPU backend (`USE_XPU=ON`) that includes
  `PassConfigKey.XPU_KERNELS_OUTPUT_DIR`. That change also forwards `-g` / `-O0` to IGC; older
  builds drop the debug information, so the launcher refuses them.
- PyTorch with XPU support (`torch.xpu.is_available()`), and `tlsp` in the same environment.
- `gdb-oneapi` from the oneAPI toolkit (default `/opt/intel/oneapi/debugger/latest/bin/gdb-oneapi`).
- The [Microsoft C/C++ extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode.cpptools),
  which provides the `cppdbg` debug type that drives `gdb-oneapi`.
- GPU debugging enabled in the kernel driver, as root. For the `xe` driver:

  ```bash
  for d in /sys/class/drm/card*/device; do
    [ "$(basename "$(readlink -f "$d/driver")")" = xe ] && echo 1 | sudo tee "$d/prelim_enable_eudebug"
  done
  ```

  The setting is lost on reboot; write `0` to turn it off. Programs running while it is on may be
  slower, so enable it only while debugging.

## Start debugging

1. Set `tilelang.pythonPath` to the environment above.
2. Open a script that runs an XPU kernel, for example with `@tilelang.jit(target="xpu")`, and set
   a breakpoint on a statement inside `with T.Kernel(...)`.
3. Run **TileLang: Debug Kernel**. With `tilelang.debug.backend` set to `auto` (the default) the
   XPU debugger is chosen when the script sets `target="xpu"` in a decorator, a compile call or a
   `# <typecheck>` directive; set it to `xpu` to force it.
4. Use **TileLang: Open Generated Kernel Source** to open the generated SYCL (`.cpp`) source.

## What the launcher does

`python -m tlsp.debug --backend xpu -- script.py`:

- adds `-g -O0` to the device compile flags (`-gline-tables-only` with
  `tilelang.debug.deviceDebug=false`); TileLang passes them to `icpx` and, as `-g` /
  `-cl-opt-disable`, to IGC;
- enables `tl.emit_line_directives`, so the line table points at the Python source;
- sets `xpu.kernels_output_dir` to `<debug-dir>/generated`, which keeps the SYCL source and SPIR-V;
- disables the kernel cache and sets `ZET_ENABLE_PROGRAM_DEBUGGING=1`, which makes Level Zero
  expose the GPU to the debugger.

From a terminal:

```bash
ZET_ENABLE_PROGRAM_DEBUGGING=1 /opt/intel/oneapi/debugger/latest/bin/gdb-oneapi \
  -ex "set breakpoint pending on" -ex "break kernel.py:10" -ex run \
  --args python -m tlsp.debug --backend xpu -- kernel.py
```

Do not source oneAPI's `setvars.sh` in this environment: it puts oneAPI's SYCL runtime ahead of
PyTorch's. `gdb-oneapi` finds its own libraries without it.

## Known issue: driver stack mismatch

With `ZET_ENABLE_PROGRAM_DEBUGGING=1`, the Level Zero GPU runtime checks that kernel debug mode is
on before it exposes a device. If the runtime and the kernel driver disagree on how that is
reported, the program sees no GPU:

```text
Kernel debug mode is not enabled for card1. Device is not available for use
RuntimeError: No XPU devices are available.
```

This was seen with `libze-intel-gpu1` 26.27.39122 on kernel 6.17.0-1010-intel: the runtime only
reads `prelim_enable_eu_debug` (the `i915` name), while that `xe` kernel exposes
`prelim_enable_eudebug`. It needs a GPU runtime and kernel that support `xe` debugging together;
nothing in TileLang or `tlsp` can work around it.

## Limitations

- Same execution-path coverage as CUDA debugging: normal `tilelang.jit` / `tilelang.compile`
  calls are covered; grouped autotune, direct `JITKernel` construction and compile subprocesses
  are not.
- `-O0` kernels are much slower than optimized ones, and can need more registers (TileLang then
  builds them with 256 registers per thread).
