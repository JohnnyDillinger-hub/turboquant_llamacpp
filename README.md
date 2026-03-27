# TurboQuant llama.cpp starter project

This is a **standalone CMake scaffold** for experimenting with a TurboQuant-style KV-cache format before wiring it into `llama.cpp`.

It is intentionally small and cross-platform:

- C++17
- CMake 3.23+
- builds on **Windows** and **Linux**
- works well from **CLion**
- no external dependencies

## What is implemented

This starter project contains a minimal **CPU reference path** for a KV-cache block format inspired by the first TurboQuant stage:

- `tq4_mse_128` block format
- 128-value blocks
- one FP16 norm per block
- 4-bit packed indices
- deterministic fast orthogonal transform:
  - sign mask
  - normalized Walsh-Hadamard transform
- placeholder 16-entry codebook
- row helpers for dimensions that are multiples of 128
- demo executable
- unit tests

## What is intentionally not implemented yet

This scaffold does **not** yet include:

- QJL residual correction
- entropy coding
- outlier split / 2.5-bit or 3.5-bit modes
- CUDA kernels
- Flash Attention integration
- direct registration in `ggml` / `llama.cpp`

Those next steps are documented in `docs/LLAMA_CPP_INTEGRATION_CHECKLIST.md`.

## Project layout

```text
.
├── CMakeLists.txt
├── CMakePresets.json
├── README.md
├── docs
│   ├── ARCHITECTURE.md
│   └── LLAMA_CPP_INTEGRATION_CHECKLIST.md
├── include
│   └── tqkv
│       ├── fp16.h
│       ├── hadamard128.h
│       └── tq4_mse_128.h
├── scripts
│   ├── build_linux.sh
│   ├── build_windows.bat
│   └── build_windows.ps1
├── src
│   ├── demo_main.cpp
│   ├── hadamard128.cpp
│   └── tq4_mse_128.cpp
└── tests
    └── test_roundtrip.cpp
```

## Open in CLion

1. Extract the zip.
2. Open the folder in CLion.
3. Let CLion detect the top-level `CMakeLists.txt`.
4. Pick one of the presets:
   - `default-debug`
   - `default-release`

`Ninja` is used by default in `CMakePresets.json`, which is usually the smoothest option in CLion on both Windows and Linux.

## Build on Linux

```bash
cmake --preset default-debug
cmake --build --preset build-default-debug
ctest --preset test-default-debug
./build/default-debug/tqkv_demo
```

Or use the helper script:

```bash
bash scripts/build_linux.sh
```

## Build on Windows (Developer PowerShell or CLion terminal)

```powershell
cmake --preset default-debug
cmake --build --preset build-default-debug
ctest --preset test-default-debug
.\build\default-debug\tqkv_demo.exe
```

Or use:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows.ps1
```

You can also run:

```bat
scripts\build_windows.bat
```

## Notes about the current quantizer

The codebook in this scaffold is a **placeholder development codebook** tuned for normalized rotated vectors. It is not the final learned Lloyd-Max codebook from the paper. The idea is to keep the code straightforward while giving you:

- a stable binary layout,
- a reference encode/decode path,
- a place to swap in a better codebook later.

## Suggested next steps

1. Replace the placeholder codebook with an offline-generated Lloyd-Max codebook.
2. Add dot-product-oriented evaluation for `q · k`.
3. Add a separate K-only residual correction path.
4. Port the block format into `ggml`.
5. Hook the new type into `llama.cpp` KV-cache creation and Flash Attention dispatch.
