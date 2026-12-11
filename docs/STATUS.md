# Status and roadmap

_Last updated 2026-12-11._

## Verified working

| area | state | tested on |
|------|-------|-----------|
| PTX → SPIR-V (common ISA) | working, `spirv-val` clean | — |
| Driver API (`libcuda`)    | vadd, saxpy, shared-mem reduction + atomics, tiled matmul | Intel OpenCL CPU runtime; UHD 750 |
| Runtime API (`libcudart`) | nvcc-compiled program runs unmodified | Intel OpenCL CPU runtime |
| cuBLAS SGEMM/GemmEx        | exact match vs CPU reference, including FP16 inputs | UHD 750 |
| cuBLAS DGEMM               | NOT_SUPPORTED on devices without FP64; separate module validates as SPIR-V | UHD 750 (no-FP64 path) |
| fatbin (LZ4) extraction    | working | — |
| `cuGetExportTable` glue    | runtime initialises | — |

## Not yet done

- **Broader iGPU validation.** Core driver and cuBLAS samples pass on a
  Rocket Lake UHD 750. Other Intel GPU generations and full application
  compatibility still need testing.
- **cuBLAS performance** — currently one thread per output element. Options:
  tiled kernels, or dispatch to Intel oneMKL.
- **cuDNN** (`libcudnn`) — not started; needed for most of PyTorch's NN ops.
- **Compiler gaps** for recent PTX: `mma`/`wmma` (tensor cores), `cp.async`,
  packed fp16x2/bf16x2 conversions, `prmt` non-default modes, `brx.idx`.
- **fp64 emulation** for devices without native double precision.
- **Windows build** (`nvcuda.dll` / `cudart64_12.dll`) — code is portable but
  unbuilt.
- **Device `printf`** (`vprintf`) and `assert`.
- Textures/surfaces, CUDA graphs, cooperative launch, IPC, MPS.

## Milestones

1. ✅ Driver API + JIT: hand-written and nvcc PTX run.
2. ✅ Runtime API: nvcc programs run without NVIDIA's runtime.
3. ✅ Minimal cuBLAS.
4. ✅ Validate core driver and cuBLAS samples on a physical UHD 750.
5. ⏳ Validate on other Intel GPU generations and run a full application.
6. ⏳ A real PyTorch tensor op end-to-end (needs cuBLAS speed + partial cuDNN).
7. ⏳ Windows.

## Known design limits

- Statically linked NVIDIA cudart needs rebuilding with `-cudart shared`.
- One in-order queue per context: streams serialise rather than overlap.
