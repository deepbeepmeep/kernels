from pathlib import Path
import os
import subprocess
import sys

from setuptools import find_packages, setup
import torch

if torch.version.hip is not None:
    from hip_build import build_hip
    build_hip()
    raise SystemExit(0)


def _vc_tools_dir() -> str:
    # Visual Studio 2022, any edition (Community, Professional, Enterprise, or the Build Tools, installed under Program Files (x86))
    bases = [Path(root) / "Microsoft Visual Studio" / "2022" / edition / "VC" / "Tools" / "MSVC"
             for root in (r"C:\Program Files", r"C:\Program Files (x86)") for edition in ("Community", "Professional", "Enterprise", "BuildTools")]
    entries = [entry for base in bases if base.is_dir() for entry in base.iterdir() if entry.is_dir()]
    if not entries:
        raise FileNotFoundError(f"Missing MSVC tools in {', '.join(map(str, bases))}")
    return str(sorted(entries, key=lambda entry: entry.name)[-1])


def _windows_sdk_dir() -> tuple[str, str]:
    base = Path(r"C:\Program Files (x86)\Windows Kits\10")
    lib_root = base / "Lib"
    versions = [entry.name for entry in lib_root.iterdir() if entry.is_dir()]
    if not versions:
        raise FileNotFoundError(f"Missing Windows SDK in {lib_root}")
    version = sorted(versions)[-1]
    return str(base), version


def _configure_windows_build_env() -> None:
    if os.name != "nt":
        return
    vc_tools = _vc_tools_dir()
    sdk_root, sdk_version = _windows_sdk_dir()
    python_root = os.path.dirname(sys.executable)
    python_scripts = os.path.join(python_root, "Scripts")
    host_bin = os.path.join(vc_tools, "bin", "Hostx64", "x64")
    sdk_bin = os.path.join(sdk_root, "bin", sdk_version, "x64")
    include_dirs = [
        os.path.join(vc_tools, "include"),
        os.path.join(sdk_root, "Include", sdk_version, "ucrt"),
        os.path.join(sdk_root, "Include", sdk_version, "shared"),
        os.path.join(sdk_root, "Include", sdk_version, "um"),
        os.path.join(sdk_root, "Include", sdk_version, "winrt"),
        os.path.join(sdk_root, "Include", sdk_version, "cppwinrt"),
    ]
    lib_dirs = [
        os.path.join(vc_tools, "lib", "x64"),
        os.path.join(sdk_root, "Lib", sdk_version, "ucrt", "x64"),
        os.path.join(sdk_root, "Lib", sdk_version, "um", "x64"),
    ]

    env = os.environ
    env["DISTUTILS_USE_SDK"] = "1"
    env["MSSdk"] = "1"
    env["VCToolsInstallDir"] = vc_tools + os.sep
    env["WindowsSdkDir"] = sdk_root + os.sep
    env["WindowsSDKVersion"] = sdk_version + os.sep
    cuda_root = env.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1")
    env["CUDA_PATH"] = cuda_root
    env["CUDA_HOME"] = env.get("CUDA_HOME", cuda_root)
    env["PATH"] = os.pathsep.join([python_scripts, host_bin, sdk_bin, env.get("PATH", "")])
    env["INCLUDE"] = os.pathsep.join([path for path in include_dirs if os.path.isdir(path)])
    env["LIB"] = os.pathsep.join([path for path in lib_dirs if os.path.isdir(path)])


_configure_windows_build_env()

from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).resolve().parent
CSRC = Path("csrc")
GGML = Path("_vendor") / "llama.cpp" / "ggml"
BASE_VERSION = "1.0.34"
VERSION_SUFFIX = os.environ.get("LLAMACPP_GGUF_CUDA_VERSION_SUFFIX", "").strip()
PACKAGE_VERSION = BASE_VERSION + VERSION_SUFFIX
PACKAGE_DESCRIPTION = os.environ.get("LLAMACPP_GGUF_CUDA_DESCRIPTION", "Reusable GGUF CUDA kernels built from llama.cpp CUDA code paths.")
BASE_NVCC_FLAGS = [
    "-std=c++17",
    "-O3",
    "-Xcudafe",
    "--diag_suppress=177",
    "-Xcudafe",
    "--diag_suppress=550",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
]
if os.name == "nt":
    BASE_NVCC_FLAGS.extend(["-Xcompiler", "/Zc:preprocessor"])
NVCC_THREADS = os.environ.get("LLAMACPP_GGUF_CUDA_NVCC_THREADS", "").strip()
if NVCC_THREADS:
    BASE_NVCC_FLAGS.append(f"--threads={NVCC_THREADS}")


def _fatbin_arch_flags() -> list[str]:
    env_list = os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip()
    if env_list:
        return []
    cuda_home = Path(os.environ["CUDA_HOME"])
    nvcc = cuda_home / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
    output = subprocess.check_output([str(nvcc), "--list-gpu-code"], text=True)
    codes = sorted({line.strip() for line in output.splitlines() if line.strip().startswith("sm_")}, key=lambda x: int(x.split("_", 1)[1]))
    if not codes:
        raise RuntimeError("nvcc did not report any GPU codes")
    flags = []
    for idx, code in enumerate(codes):
        num = code.split("_", 1)[1]
        flags.append(f"-gencode=arch=compute_{num},code=sm_{num}")
        if idx == len(codes) - 1:
            flags.append(f"-gencode=arch=compute_{num},code=compute_{num}")
    return flags


NVCC_FLAGS = BASE_NVCC_FLAGS + _fatbin_arch_flags()


def _env_path_list(name: str) -> list[str]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return []
    return [path for path in raw.split(os.pathsep) if path and os.path.isdir(path)]


def _write_version_file() -> None:
    version_file = ROOT / "src" / "llamacpp_gguf_cuda" / "version.py"
    version_file.write_text(f'__version__ = "{PACKAGE_VERSION}"\n', encoding="utf-8")


_write_version_file()

EXTRA_INCLUDE_DIRS = _env_path_list("LLAMACPP_GGUF_CUDA_INCLUDE_DIRS")
EXTRA_LIBRARY_DIRS = _env_path_list("LLAMACPP_GGUF_CUDA_LIB_DIRS")
EXTRA_LINK_ARGS: list[str] = []
if os.name != "nt":
    EXTRA_LINK_ARGS.extend(["-static-libstdc++", "-static-libgcc"])
    for library_dir in ("$ORIGIN/../torch/lib", "$ORIGIN/../nvidia/cublas/lib", "$ORIGIN/../nvidia/cuda_runtime/lib", "$ORIGIN/../nvidia/cu13/lib"):
        EXTRA_LINK_ARGS.extend(["-Wl,-rpath," + library_dir])

extra_compile_args = {
    "cxx": ["/std:c++17", "/EHsc", "/O2", "/Zc:preprocessor"] if os.name == "nt" else ["-std=c++17", "-O3"],
    "nvcc": NVCC_FLAGS,
}

ext_modules = [
    CUDAExtension(
        name="llamacpp_gguf_cuda._prism",
        sources=[str(CSRC / "prism_decode_bindings.cpp"), str(CSRC / "prism_decode.cu")],
        include_dirs=[str(ROOT / GGML / "include"), str(ROOT / GGML / "src"), str(ROOT / GGML / "src" / "ggml-cuda")],
        extra_compile_args=extra_compile_args,
        extra_link_args=EXTRA_LINK_ARGS,
        library_dirs=EXTRA_LIBRARY_DIRS,
    ),
    CUDAExtension(
        name="llamacpp_gguf_cuda._C",
        sources=[
            str(CSRC / "gguf_llamacpp_bindings.cpp"),
            str(CSRC / "prism_hadamard.cu"),
            str(CSRC / "gguf_llamacpp_kernels.cu"),
            str(CSRC / "mmq_typed.cu"),
            str(CSRC / "short_batch_mma.cu"),
            str(GGML / "src" / "ggml-cuda" / "quantize.cu"),
            str(GGML / "src" / "ggml-cuda" / "mmvq.cu"),
            str(GGML / "src" / "ggml-cuda" / "convert.cu"),
        ],
        include_dirs=[
            str(ROOT),
            str(ROOT / GGML / "include"),
            str(ROOT / GGML / "src"),
            str(ROOT / GGML / "src" / "ggml-cuda"),
            str(ROOT / CSRC),
        ] + EXTRA_INCLUDE_DIRS,
        extra_compile_args=extra_compile_args,
        extra_link_args=EXTRA_LINK_ARGS,
        libraries=["cublas"],
        library_dirs=EXTRA_LIBRARY_DIRS,
    ),
    CUDAExtension(
        name="llamacpp_gguf_cuda._attention",
        sources=[str(CSRC / "q8_paged_attention_bindings.cpp"), str(CSRC / "sm120_bindings.cpp"), str(CSRC / "q8_paged_attention.cu")],
        extra_compile_args=extra_compile_args,
        extra_link_args=EXTRA_LINK_ARGS,
        library_dirs=EXTRA_LIBRARY_DIRS,
        libraries=["cuda"],
    ),
]

class PortableBuildExtension(BuildExtension):
    def build_extensions(self):
        if os.name != "nt":
            # Conda's Python can inject its absolute prefix into LDSHARED.
            # Keep only the explicit, package-relative runtime paths below.
            # setuptools 72+ links C++ extensions with linker_so_cxx.
            for name in ("linker_so", "linker_so_cxx"):
                if hasattr(self.compiler, name):
                    setattr(self.compiler, name, [flag for flag in getattr(self.compiler, name) if not flag.startswith("-Wl,-rpath,")])
        super().build_extensions()
        import importlib.util  # by file: pip's build hook leaves the source tree off the path, and an installed package named scripts may shadow it
        spec = importlib.util.spec_from_file_location("build_routed_iq", Path(__file__).resolve().parent / "scripts" / "build_routed_iq.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        build = module.build
        binary = "routed_iq.dll" if os.name == "nt" else "librouted_iq.so"
        package = Path(self.get_ext_fullpath("llamacpp_gguf_cuda._C")).parent
        nvcc = Path(os.environ["CUDA_HOME"]) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
        targets = os.environ.get("TORCH_CUDA_ARCH_LIST", "").replace(";", " ").split()
        archs = [t.removesuffix("+PTX").replace(".", "") for t in targets]
        build(nvcc, package / binary, [a for a in archs if a.isdigit() and int(a) >= 61] or None)


setup(
    version=PACKAGE_VERSION,
    description=PACKAGE_DESCRIPTION,
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    package_data={"llamacpp_gguf_cuda": ["kernels/*/*.cubin", "kernels/*/manifest.json", "_packed_turing.cu", "_ptq1_turing.cu", "_iq_rows.cu", "_head_candidates.cu"]},
    ext_modules=ext_modules,
    cmdclass={"build_ext": PortableBuildExtension},
    license_files=["_vendor/llama.cpp/LICENSE", "_vendor/llama.cpp/ggml/LICENSE", "LICENSE-WanGP.txt", "LICENSE-qwengine.txt", "NOTICE-qwengine.txt"],
    zip_safe=False,
)
