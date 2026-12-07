// Copyright (c) 2026 DeepBeepMeep. See LICENSE-WanGP.txt.
// Dependent launches of the routed expert kernels (routed_iq.cu and the files it includes).
#pragma once

// Programmatic dependent launch (NVIDIA, compute capability 9.0 and later): a kernel launched with wgp_launch starts while the kernel before it in the stream
// is still running; it calls wgp_pdl_launch to let its own successor start and wgp_pdl_wait before reading anything another kernel writes or writing anything.
// Elsewhere both are no-ops and wgp_launch is a plain launch. WGP_LLM_DISABLE=pdl turns the launch attribute off (debug comparisons).
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void wgp_pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void wgp_pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
#else
__device__ __forceinline__ void wgp_pdl_wait() {}
__device__ __forceinline__ void wgp_pdl_launch() {}
#endif

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDACC__)
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <cstdint>
// Whether a kernel's loaded image waits in wgp_pdl_wait: compiled for 9.0 or later (a kernel JIT-compiled from older PTX has no wait and must not overlap). Asked of
// the driver once per kernel and kept in a small table of atomics (no container and no lock, so that the library asks for no version of the C++ runtime): a slot's
// key is claimed first, then its answer written; a thread that meets a claimed slot without its answer asks the driver itself.
inline bool wgp_pdl_kernel(const void * kernel) {
    static const bool disabled = [] { const char * value = getenv("WGP_LLM_DISABLE"); return value && strstr(value, "pdl"); }();
    if (disabled) return false;
    constexpr unsigned SLOTS = 512;  // the library's kernel instantiations number a few dozen
    static std::atomic<const void *> keys[SLOTS];
    static std::atomic<int> answers[SLOTS];  // 0: not known yet, 1: waits, 2: does not
    const auto ask = [kernel] { cudaFuncAttributes attributes = {}; return cudaFuncGetAttributes(&attributes, kernel) == cudaSuccess && attributes.ptxVersion >= 90; };
    unsigned slot = unsigned((uintptr_t(kernel) >> 4) * 2654435761u) % SLOTS;
    for (unsigned probe = 0; probe < SLOTS; probe++, slot = (slot + 1) % SLOTS) {
        const void * key = keys[slot].load(std::memory_order_acquire);
        if (key == nullptr && keys[slot].compare_exchange_strong(key, kernel, std::memory_order_acq_rel)) key = kernel;
        if (key != kernel) continue;
        const int answer = answers[slot].load(std::memory_order_acquire);
        if (answer) return answer == 1;
        const bool usable = ask();
        answers[slot].store(usable ? 1 : 2, std::memory_order_release);
        return usable;
    }
    return ask();
}

template<typename... Params, typename... Args>
inline void wgp_launch(void (*kernel)(Params...), dim3 grid, dim3 block, size_t shared, cudaStream_t stream, Args... args) {
    if (wgp_pdl_kernel((const void *)kernel)) {
        cudaLaunchAttribute attribute;
        attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attribute.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t config = {};
        config.gridDim = grid;
        config.blockDim = block;
        config.dynamicSmemBytes = shared;
        config.stream = stream;
        config.attrs = &attribute;
        config.numAttrs = 1;
        cudaLaunchKernelEx(&config, kernel, static_cast<Params>(args)...);
        return;
    }
    kernel<<<grid, block, shared, stream>>>(static_cast<Params>(args)...);
}
#elif defined(__HIPCC__) || defined(__CUDACC__)
template<typename... Params, typename... Args>
inline void wgp_launch(void (*kernel)(Params...), dim3 grid, dim3 block, size_t shared, cudaStream_t stream, Args... args) {
    kernel<<<grid, block, shared, stream>>>(static_cast<Params>(args)...);
}
#endif
