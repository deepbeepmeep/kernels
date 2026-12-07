"""Compile the routed IQ device library using the CUDA or HIP toolkit of the wheel."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import tempfile


FEATURE_ARCHS = ("100", "120", "121")


def build(compiler, output, archs):
    root = Path(__file__).resolve().parents[1]
    ggml = root / "_vendor/llama.cpp/ggml"
    includes = [ggml / "include", ggml / "src", ggml / "src/ggml-cuda", root / "csrc"]
    env = os.environ.copy()
    args = [str(compiler), "-std=c++17", "-O3", "-shared"]
    if "nvcc" in compiler.name.lower():
        codes = archs or [code.removeprefix("sm_") for code in subprocess.check_output([str(compiler), "--list-gpu-code"], text=True).split() if code.removeprefix("sm_").isdigit() and int(code[3:]) >= 61]
        codes = sorted({code.rstrip("af") for code in codes}, key=int)
        if not codes:
            raise RuntimeError("The toolkit has no supported native integer-dot target")
        for sm in codes:  # FEATURE_ARCHS: images with the architecture's own feature set (sm_120a ...), which the NVFP4 expert kernels' FP4 conversions need
            feature = "a" if sm in FEATURE_ARCHS else ""
            args.append(f"-gencode=arch=compute_{sm}{feature},code=sm_{sm}{feature}")
        args.append(f"-gencode=arch=compute_{codes[-1]},code=compute_{codes[-1]}")
        args.extend(["--threads", "3", "--expt-relaxed-constexpr", "-Xcompiler", "/Zc:preprocessor" if os.name == "nt" else "-fPIC"])
    else:
        sdk = compiler.resolve().parents[1]
        env.update(HIP_PATH=str(sdk), ROCM_PATH=str(sdk), HIP_PLATFORM="amd")
        env["PATH"] = os.pathsep.join([str(sdk/"lib/llvm/bin"), str(sdk/"bin"), env["PATH"]])
        targets = archs or ["gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1200", "gfx1201"]
        args += ["-x", "hip", "-DGGML_USE_HIP", "-DHIPBLAS_V2", f"--rocm-path={sdk}",
                 f"--rocm-device-lib-path={sdk / 'lib/llvm/amdgcn/bitcode'}",
                 *[f"--offload-arch={a}" for a in targets]]
        if os.name != "nt":  # the C++ runtime linked in and hidden, as the wheel's other libraries do not ship it: no libstdc++ / libgcc_s of the build machine needed
            args.extend(["-fPIC", "-fvisibility=hidden", "-static-libstdc++", "-static-libgcc", "-Wl,--exclude-libs,ALL"])
        args += shlex.split(os.environ.get("LLAMACPP_GGUF_HIP_EXTRA_FLAGS", ""))
        args += shlex.split(os.environ.get("LLAMACPP_GGUF_HIP_LINK_FLAGS", ""))  # e.g. -L<the GCC library folder> when a sysroot hides it
    output = output.resolve()
    output.parent.mkdir(exist_ok=True, parents=True)
    args.extend([*["-I" + str(p) for p in includes], str(root / "csrc/routed_iq.cu"), "-o", str(output)])
    scratch = os.environ.get("LLAMACPP_GGUF_ROUTED_TMPDIR")  # the compiler's temporaries: nvcc's link step fails when they are on a Windows drive mounted in WSL
    if scratch:
        env["TMPDIR"] = scratch
    with tempfile.TemporaryDirectory(dir=scratch) as cwd:
        subprocess.run(args, cwd=cwd, env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--arch", action="append")
    args = parser.parse_args()
    build(args.compiler, args.output, args.arch)
