"""FastNidhoggSim: Python bindings & auto-builder for the single-source C++/CUDA Castle simulator.

Universal cross-hardware support:
  - NVIDIA CUDA (Windows MSVC + nvcc / Linux g++ + nvcc): zero-copy GPU-resident simulator + bf16 obs
  - AMD ROCm (Linux/Windows): multi-core C++17 OpenMP CPU simulator + ROCm PyTorch acceleration
  - Apple Silicon (macOS MPS, M1-M4): native ARM64 C++17 .dylib simulator + MPS PyTorch acceleration
  - Any CPU (Windows MSVC/MinGW/Clang, Linux g++/clang++, macOS clang++): zero-GPU required!
"""
from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

# Exact 6 physical button bits (matches Nidhogg.exe input schema)
BUTTON_LEFT   = 0
BUTTON_RIGHT  = 1
BUTTON_UP     = 2
BUTTON_DOWN   = 3
BUTTON_JUMP   = 4
BUTTON_ATTACK = 5

SIM_DIR = Path(__file__).resolve().parent
BUILD_DIR = SIM_DIR / "_build"


def is_nvidia_cuda() -> bool:
    """True only on real NVIDIA CUDA (returns False on AMD ROCm/HIP builds)."""
    return bool(torch.cuda.is_available() and getattr(torch.version, "hip", None) is None)


def has_nvcc() -> bool:
    try:
        _find_nvcc()
        return True
    except RuntimeError:
        return False


def select_device(requested: str = "auto") -> torch.device:
    """Pick the best available PyTorch compute device across NVIDIA CUDA, AMD ROCm, Apple MPS, and CPU."""
    req = (requested or "auto").lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if req.startswith("cuda") and not torch.cuda.is_available():
        print("[FastNidhoggSim] Requested CUDA not available; falling back to auto device.")
        return select_device("auto")
    if req == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        print("[FastNidhoggSim] Requested MPS not available; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(req)


# Map IDs matching NidhoggMapId in all_maps_assets.cuh
MAP_CASTLE   = 0
MAP_MINES    = 1
MAP_CLOUDS   = 2
MAP_WILDS    = 3
MAP_CEMETERY = 4
MAP_NAME_TO_ID = {"castle": 0, "mines": 1, "clouds": 2, "sky": 2, "wilds": 3, "cemetery": 4, "graves": 4}
MAP_ID_TO_NAME = {0: "castle", 1: "mines", 2: "clouds", 3: "wilds", 4: "cemetery"}


def resolve_map_id(map_id: int | str) -> int:
    if isinstance(map_id, str):
        key = map_id.strip().lower()
        if key not in MAP_NAME_TO_ID:
            raise ValueError(f"Unknown map '{map_id}'. Expected one of: castle, mines, clouds, wilds, cemetery.")
        return MAP_NAME_TO_ID[key]
    mid = int(map_id)
    if mid not in MAP_ID_TO_NAME:
        raise ValueError(f"Unknown map_id={mid}. Expected 0..4.")
    return mid


def ensure_castle_assets() -> Path:
    """Ensure castle_assets.cuh & all_maps_assets.cuh exist; extract from local Steam data.win if missing."""
    hdr = SIM_DIR / "castle_assets.cuh"
    if not hdr.exists():
        extractor = SIM_DIR.parents[1] / "scripts" / "extract_from_steam.py"
        if not extractor.exists():
            raise FileNotFoundError(
                f"Missing {hdr}. Run `python scripts/extract_from_steam.py` with your Steam Nidhogg install."
            )
        print("[FastNidhoggSim] castle_assets.cuh not found — extracting from your local Steam Nidhogg data.win...")
        subprocess.run([sys.executable, str(extractor), "--out", str(hdr)], check=True)
    all_hdr = SIM_DIR / "all_maps_assets.cuh"
    if not all_hdr.exists():
        am_ext = SIM_DIR.parents[1] / "scripts" / "extract_all_maps.py"
        if am_ext.exists():
            print("[FastNidhoggSim] all_maps_assets.cuh not found — extracting all 4 maps from local Steam data.win...")
            subprocess.run([sys.executable, str(am_ext), "--out", str(all_hdr)], check=True)
        else:
            raise FileNotFoundError(
                f"Missing {all_hdr}. Run `python scripts/extract_all_maps.py` with your Steam Nidhogg install."
            )
    return hdr


class _HumanLimitsCStruct(ctypes.Structure):
    _fields_ = [
        ("enabled",           ctypes.c_int8),
        ("vis_delay_min",     ctypes.c_int8),
        ("vis_delay_max",     ctypes.c_int8),
        ("min_hold_frames",   ctypes.c_int8),
        ("same_repress_cd",   ctypes.c_int8),
        ("opp_reversal_cd",   ctypes.c_int8),
        ("viewport_only",     ctypes.c_int8),
        ("quantize_pixels",   ctypes.c_int8),
        ("motor_jitter_prob", ctypes.c_float),
        ("vel_noise_std",     ctypes.c_float),
        ("drift_prob",        ctypes.c_float),
        ("efference_frames",  ctypes.c_int8),
    ]


@dataclass
class HumanLimitsConfig:
    """Authentic neuro-motor constraints of a top 0.01% human (8 yrs, 8 hrs/day Nidhogg pro).

    - Visual latency: 11-14 frames (183-233 ms) with subtle attention drift
    - Zero-delay efference copy of own last 14 frames of button presses (cerebellar forward model)
    - Viewport-only (320x200) partial observability + pixel quantization + perceptual velocity noise
    - Biomechanical finger limits: >=2f hold, >=4f same-button repress gap (~10-12 Hz burst),
      >=3f opposing direction reversal gap (prevents inhuman 60 Hz vibration), ~6% 1-frame motor jitter
    """
    enabled: bool = True
    vis_delay_min: int = 11
    vis_delay_max: int = 14
    min_hold_frames: int = 2
    same_repress_cd: int = 4
    opp_reversal_cd: int = 3
    viewport_only: bool = True
    quantize_pixels: bool = True
    motor_jitter_prob: float = 0.06
    vel_noise_std: float = 0.12
    drift_prob: float = 0.01
    efference_frames: int = 14

    @classmethod
    def raw_parity(cls) -> "HumanLimitsConfig":
        """Zero-delay unfiltered mode for 1-to-1 parity testing against Steam Nidhogg.exe."""
        return cls(
            enabled=False,
            vis_delay_min=0,
            vis_delay_max=0,
            min_hold_frames=0,
            same_repress_cd=0,
            opp_reversal_cd=0,
            viewport_only=False,
            quantize_pixels=False,
            motor_jitter_prob=0.0,
            vel_noise_std=0.0,
            drift_prob=0.0,
            efference_frames=14,
        )

    @classmethod
    def god_live_parity(cls) -> "HumanLimitsConfig":
        """Unrestricted 60Hz God-Bot mode with live Win32 OS-lag immunity (0-3f DR + 2f clean holds + full X-ray sight)."""
        return cls(
            enabled=True,
            vis_delay_min=0,
            vis_delay_max=3,
            min_hold_frames=2,
            same_repress_cd=0,
            opp_reversal_cd=0,
            viewport_only=False,
            quantize_pixels=False,
            motor_jitter_prob=0.0,
            vel_noise_std=0.0,
            drift_prob=0.02,
            efference_frames=14,
        )

    def to_cstruct(self) -> _HumanLimitsCStruct:
        return _HumanLimitsCStruct(
            enabled=1 if self.enabled else 0,
            vis_delay_min=int(self.vis_delay_min),
            vis_delay_max=int(self.vis_delay_max),
            min_hold_frames=int(self.min_hold_frames),
            same_repress_cd=int(self.same_repress_cd),
            opp_reversal_cd=int(self.opp_reversal_cd),
            viewport_only=1 if self.viewport_only else 0,
            quantize_pixels=1 if self.quantize_pixels else 0,
            motor_jitter_prob=float(self.motor_jitter_prob),
            vel_noise_std=float(self.vel_noise_std),
            drift_prob=float(self.drift_prob),
            efference_frames=int(self.efference_frames),
        )


def _find_vcvars64() -> Optional[Path]:
    candidates = [
        Path(r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"),
    ]
    for c in candidates:
        if c.exists():
            return c
    # Fallback via vswhere
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if vswhere.exists():
        try:
            inst = subprocess.check_output(
                [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
                text=True,
            ).strip()
            p = Path(inst) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if p.exists():
                return p
        except Exception:
            pass
    return None


def _find_nvcc() -> str:
    nv = shutil.which("nvcc")
    if nv:
        return nv
    for ver in ("v12.8", "v12.6", "v12.4", "v12.2", "v12.1", "v12.0"):
        p = Path(rf"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\{ver}\bin\nvcc.exe")
        if p.exists():
            return str(p)
        p2 = Path(f"/usr/local/cuda-{ver[1:]}/bin/nvcc")
        if p2.exists():
            return str(p2)
    if Path("/usr/local/cuda/bin/nvcc").exists():
        return "/usr/local/cuda/bin/nvcc"
    raise RuntimeError("nvcc not found. Install CUDA Toolkit or run on a CUDA-enabled Colab VM.")


def _needs_rebuild(out_lib: Path, sources: list[Path]) -> bool:
    if not out_lib.exists():
        return True
    out_m = out_lib.stat().st_mtime
    for s in sources:
        if s.exists() and s.stat().st_mtime > out_m:
            return True
    return False


def _detect_cuda_arch() -> str:
    env_arch = os.environ.get("NIDHOGG_CUDA_ARCH")
    if env_arch:
        return env_arch
    if torch.cuda.is_available():
        maj, min_ = torch.cuda.get_device_capability(0)
        return f"sm_{maj}{min_}"
    return "sm_89"


def build_cpu_lib(force: bool = False) -> Path:
    ensure_castle_assets()
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    sys_name = platform.system()
    is_win = sys_name == "Windows"
    is_mac = sys_name == "Darwin"
    lib_name = "nidhogg_cpu.dll" if is_win else ("libnidhogg_cpu.dylib" if is_mac else "libnidhogg_cpu.so")
    out_lib = BUILD_DIR / lib_name
    deps = [
        SIM_DIR / "nidhogg_cpu.cpp",
        SIM_DIR / "nidhogg_core.cuh",
        SIM_DIR / "nidhogg_player.cuh",
        SIM_DIR / "nidhogg_human.cuh",
        SIM_DIR / "nidhogg_collision.cuh",
        SIM_DIR / "nidhogg_types.cuh",
        SIM_DIR / "castle_assets.cuh",
        SIM_DIR / "all_maps_assets.cuh",
    ]
    if not force and not _needs_rebuild(out_lib, deps):
        return out_lib

    src = SIM_DIR / "nidhogg_cpu.cpp"
    if is_win:
        vcvars = _find_vcvars64()
        if vcvars:
            cmd = (
                f'call "{vcvars}" >nul && '
                f'cl /nologo /O2 /openmp /std:c++17 /LD /EHsc /I"{SIM_DIR}" "{src}" '
                f'/Fo"{BUILD_DIR}\\nidhogg_cpu.obj" /Fe"{out_lib}"'
            )
            res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"MSVC build failed:\n{res.stdout}\n{res.stderr}")
        else:
            # Universal Windows fallback: MinGW g++ or LLVM clang++ (no Visual Studio needed!)
            cc = shutil.which("g++") or shutil.which("clang++")
            if not cc:
                raise RuntimeError(
                    "No C++17 compiler found (checked Visual Studio, g++, clang++). "
                    "Install Visual Studio Build Tools or MSYS2/MinGW g++ to compile FastNidhoggSim."
                )
            cmd = [cc, "-O3", "-fopenmp", "-std=c++17", "-shared", f"-I{SIM_DIR}", str(src), "-o", str(out_lib), "-lm"]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                # Retry without -fopenmp if minimal toolchain lacks libgomp
                cmd_no_omp = [c for c in cmd if c != "-fopenmp"]
                res = subprocess.run(cmd_no_omp, capture_output=True, text=True)
                if res.returncode != 0:
                    raise RuntimeError(f"{cc} Windows build failed:\n{res.stdout}\n{res.stderr}")
    elif is_mac:
        cc = shutil.which("clang++") or shutil.which("g++") or "clang++"
        # Try with Homebrew libomp first if installed, otherwise clean standard C++17 ARM64/x64 dylib
        omp_prefix = Path("/opt/homebrew/opt/libomp") if Path("/opt/homebrew/opt/libomp").exists() else Path("/usr/local/opt/libomp")
        if omp_prefix.exists():
            cmd = [
                cc, "-O3", "-Xpreprocessor", "-fopenmp", f"-I{omp_prefix}/include",
                f"-L{omp_prefix}/lib", "-lomp", "-std=c++17", "-dynamiclib", "-fPIC",
                f"-I{SIM_DIR}", str(src), "-o", str(out_lib), "-lm",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0:
                return out_lib
        cmd = [cc, "-O3", "-std=c++17", "-dynamiclib", "-fPIC", f"-I{SIM_DIR}", str(src), "-o", str(out_lib), "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"macOS build failed:\n{res.stdout}\n{res.stderr}")
    else:
        cc = shutil.which("g++") or shutil.which("clang++") or "g++"
        cmd = [
            cc, "-O3", "-fopenmp", "-std=c++17", "-shared", "-fPIC",
            f"-I{SIM_DIR}", str(src), "-o", str(out_lib), "-lm",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"{cc} Linux build failed:\n{res.stdout}\n{res.stderr}")
    return out_lib


def _resolve_supported_gencode(nvcc: str, arch_str: str) -> list[str]:
    """Return nvcc -gencode flags for `arch_str` (native SASS + PTX), gracefully falling
    back to the highest PTX architecture supported by the installed nvcc if a brand-new
    GPU (e.g. Blackwell sm_120) runs with an older CUDA toolkit."""
    compute_num = arch_str.replace("sm_", "")
    try:
        out = subprocess.check_output([nvcc, "--list-gpu-arch"], text=True, stderr=subprocess.STDOUT)
        supported = [ln.strip().replace("compute_", "") for ln in out.splitlines() if ln.strip().startswith("compute_")]
        if supported and compute_num not in supported:
            # Pick highest numeric compute_XX supported by this nvcc so the Blackwell driver JITs it
            best = max((int(c) for c in supported if c.isdigit()), default=89)
            return [f"-gencode=arch=compute_{best},code=compute_{best}"]
    except Exception:
        pass
    return [
        f"-gencode=arch=compute_{compute_num},code=sm_{compute_num}",
        f"-gencode=arch=compute_{compute_num},code=compute_{compute_num}",
    ]


def build_cuda_lib(force: bool = False, arch: Optional[str] = None) -> Path:
    ensure_castle_assets()
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    is_win = platform.system() == "Windows"
    arch_str = arch or _detect_cuda_arch()
    out_lib = BUILD_DIR / (f"nidhogg_cuda_{arch_str}.dll" if is_win else f"libnidhogg_cuda_{arch_str}.so")
    deps = [
        SIM_DIR / "nidhogg_cuda.cu",
        SIM_DIR / "nidhogg_core.cuh",
        SIM_DIR / "nidhogg_player.cuh",
        SIM_DIR / "nidhogg_human.cuh",
        SIM_DIR / "nidhogg_collision.cuh",
        SIM_DIR / "nidhogg_types.cuh",
        SIM_DIR / "castle_assets.cuh",
        SIM_DIR / "all_maps_assets.cuh",
    ]
    if not force and not _needs_rebuild(out_lib, deps):
        return out_lib

    nvcc = _find_nvcc()
    src = SIM_DIR / "nidhogg_cuda.cu"
    gencode_flags = _resolve_supported_gencode(nvcc, arch_str)
    if is_win:
        vcvars = _find_vcvars64()
        if not vcvars:
            raise RuntimeError("Could not find Visual Studio vcvars64.bat for nvcc host compiler")
        gencode_str = " ".join(gencode_flags)
        cmd = (
            f'call "{vcvars}" >nul && '
            f'"{nvcc}" -O3 -std=c++17 {gencode_str} -allow-unsupported-compiler --shared '
            f'-Xcompiler "/O2 /EHsc /MD" -I"{SIM_DIR}" "{src}" -o "{out_lib}"'
        )
        res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"NVCC Windows build failed:\n{res.stdout}\n{res.stderr}")
    else:
        cmd = [
            nvcc, "-O3", "-std=c++17",
            *gencode_flags,
            "--shared", "-Xcompiler", "-fPIC,-O3",
            f"-I{SIM_DIR}", str(src), "-o", str(out_lib),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"NVCC Linux build failed:\n{res.stdout}\n{res.stderr}")
    return out_lib


_CPU_LIB: Optional[ctypes.CDLL] = None
_CUDA_LIBS: dict[str, ctypes.CDLL] = {}


def _load_cpu_lib() -> ctypes.CDLL:
    global _CPU_LIB
    if _CPU_LIB is not None:
        return _CPU_LIB
    lib_path = build_cpu_lib()
    lib = ctypes.CDLL(str(lib_path))
    lib.nh_sizeof_env.restype = ctypes.c_int
    lib.nh_obs_actor_dim.restype = ctypes.c_int
    lib.nh_obs_critic_dim.restype = ctypes.c_int

    lib.nh_cpu_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(_HumanLimitsCStruct)]
    lib.nh_cpu_create.restype = ctypes.c_void_p
    lib.nh_cpu_destroy.argtypes = [ctypes.c_void_p]
    lib.nh_cpu_set_limits.argtypes = [ctypes.c_void_p, ctypes.POINTER(_HumanLimitsCStruct)]
    lib.nh_cpu_set_reward_scales.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
    lib.nh_cpu_set_map.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.nh_cpu_reset_all.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
    lib.nh_cpu_step_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.nh_cpu_get_debug_state.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.nh_cpu_set_player_pose.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int16, ctypes.c_int8, ctypes.c_int8, ctypes.c_int8, ctypes.c_int8,
    ]
    lib.nh_cpu_set_room.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int8, ctypes.c_int8]
    lib.nh_cpu_get_weapons_state.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    _CPU_LIB = lib
    return lib


def _load_cuda_lib(arch: Optional[str] = None) -> ctypes.CDLL:
    arch_str = arch or _detect_cuda_arch()
    if arch_str in _CUDA_LIBS:
        return _CUDA_LIBS[arch_str]
    lib_path = build_cuda_lib(arch=arch_str)
    lib = ctypes.CDLL(str(lib_path))
    lib.nh_cuda_sizeof_env.restype = ctypes.c_int
    lib.nh_cuda_obs_actor_dim.restype = ctypes.c_int
    lib.nh_cuda_obs_critic_dim.restype = ctypes.c_int

    lib.nh_cuda_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(_HumanLimitsCStruct)]
    lib.nh_cuda_create.restype = ctypes.c_void_p
    lib.nh_cuda_destroy.argtypes = [ctypes.c_void_p]
    lib.nh_cuda_set_limits.argtypes = [ctypes.c_void_p, ctypes.POINTER(_HumanLimitsCStruct)]
    lib.nh_cuda_set_reward_scales.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
    lib.nh_cuda_set_map.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.nh_cuda_reset_all.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64]
    lib.nh_cuda_reset_all.restype = ctypes.c_int
    lib.nh_cuda_reset_all_ex.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_uint64
    ]
    lib.nh_cuda_reset_all_ex.restype = ctypes.c_int
    lib.nh_cuda_step_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.nh_cuda_step_batch.restype = ctypes.c_int
    lib.nh_cuda_step_batch_ex.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.nh_cuda_step_batch_ex.restype = ctypes.c_int
    lib.nh_cuda_sync.restype = ctypes.c_int
    lib.nh_cuda_get_debug_state.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    _CUDA_LIBS[arch_str] = lib
    return lib


class FastNidhoggSim:
    """Zero-copy batched CPU or CUDA Castle Nidhogg simulator.

    Args:
        num_envs: Number of parallel 1v1 matches.
        device: "cuda" (zero-copy GPU tensors) or "cpu".
        start_mode:
            0 = Full Castle match (rCastleCenter warp-in faceoff, 100% authentic)
            1 = Instant grounded duel in rCastleCenter (fast RL early curriculum)
            2 = Random Castle room curriculum (rooms LeftB..RightB grounded duel)
            3 = Sudden Death (rCastleSuddenDeath)
        max_steps: Max 60 Hz simulation ticks per episode (0 = unlimited).
        limits: HumanLimitsConfig (defaults to elite 8-yr pro human limits).
    """

    def __init__(
        self,
        num_envs: int = 1,
        device: str = "cpu",
        start_mode: int = 0,
        max_steps: int = 7200,
        limits: Optional[HumanLimitsConfig] = None,
        obs_dtype: torch.dtype = torch.float32,
        map_id: int | str = MAP_CASTLE,
    ):
        self.num_envs = int(num_envs)
        self.map_id = resolve_map_id(map_id)
        self.map_name = MAP_ID_TO_NAME[self.map_id]
        self.torch_device = select_device(device)
        # Use native zero-copy NVIDIA CUDA sim only when real NVIDIA CUDA + nvcc are available;
        # on AMD ROCm, Apple MPS, or pure CPU, run multi-core C++17 CPU sim and transfer tensors seamlessly!
        use_cuda_sim = (self.torch_device.type == "cuda" and is_nvidia_cuda() and has_nvcc())
        self.device_str = "cuda" if use_cuda_sim else "cpu"
        self._sim_device = self.torch_device if use_cuda_sim else torch.device("cpu")
        self._bridge_to_gpu = (not use_cuda_sim) and (self.torch_device.type != "cpu")
        self.start_mode = int(start_mode)
        self.max_steps = int(max_steps)
        self.limits = limits if limits is not None else HumanLimitsConfig()
        if obs_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"Unsupported obs_dtype: {obs_dtype} (use float32 or bfloat16)")
        if obs_dtype == torch.bfloat16 and self.device_str != "cuda":
            obs_dtype = torch.float32
        self.obs_dtype = obs_dtype
        self._obs_bf16 = 1 if (self.obs_dtype == torch.bfloat16) else 0
        c_cfg = self.limits.to_cstruct()

        if self.device_str == "cuda":
            self._lib = _load_cuda_lib()
            self.obs_actor_dim = self._lib.nh_cuda_obs_actor_dim()
            self.obs_critic_dim = self._lib.nh_cuda_obs_critic_dim()
            self.env_bytes = self._lib.nh_cuda_sizeof_env()
            self._handle = self._lib.nh_cuda_create(self.num_envs, self.start_mode, self.max_steps, ctypes.byref(c_cfg))
            if self._handle and self.map_id != MAP_CASTLE:
                self._lib.nh_cuda_set_map(self._handle, int(self.map_id))
        else:
            self._lib = _load_cpu_lib()
            self.obs_actor_dim = self._lib.nh_obs_actor_dim()
            self.obs_critic_dim = self._lib.nh_obs_critic_dim()
            self.env_bytes = self._lib.nh_sizeof_env()
            self._handle = self._lib.nh_cpu_create(self.num_envs, self.start_mode, self.max_steps, ctypes.byref(c_cfg))
            if self._handle and self.map_id != MAP_CASTLE:
                self._lib.nh_cpu_set_map(self._handle, int(self.map_id))

        if not self._handle:
            raise RuntimeError(f"Failed to allocate FastNidhoggSim ({self.device_str}, num_envs={num_envs})")

        # Pre-allocated persistent tensors (zero allocation per step!)
        self.actor_obs = torch.zeros((self.num_envs, 2, self.obs_actor_dim), dtype=self.obs_dtype, device=self._sim_device)
        self.critic_obs = torch.zeros((self.num_envs, 2, self.obs_critic_dim), dtype=self.obs_dtype, device=self._sim_device)
        self.rewards = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self._sim_device)
        self.dones = torch.zeros((self.num_envs,), dtype=torch.uint8, device=self._sim_device)
        self.winners = torch.zeros((self.num_envs,), dtype=torch.int8, device=self._sim_device)
        self._act_buf = torch.zeros((self.num_envs, 2), dtype=torch.uint8, device=self._sim_device)
        self._fact_buf = torch.zeros((self.num_envs, 2, 4), dtype=torch.long, device=self._sim_device)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            if self.device_str == "cuda":
                self._lib.nh_cuda_destroy(self._handle)
            else:
                self._lib.nh_cpu_destroy(self._handle)
            self._handle = None

    def __del__(self):
        self.close()

    def set_limits(self, limits: HumanLimitsConfig) -> None:
        self.limits = limits
        c_cfg = limits.to_cstruct()
        if self.device_str == "cuda":
            self._lib.nh_cuda_set_limits(self._handle, ctypes.byref(c_cfg))
        else:
            self._lib.nh_cpu_set_limits(self._handle, ctypes.byref(c_cfg))

    def set_reward_scales(self, combat_scale: float = 1.0, room_scale: float = 1.0) -> None:
        """Dynamically anneal dense combat/room shaping (1.0 -> 0.0 for pure sparse +/-10 match wins)."""
        if self.device_str == "cuda":
            self._lib.nh_cuda_set_reward_scales(self._handle, float(combat_scale), float(room_scale))
        else:
            self._lib.nh_cpu_set_reward_scales(self._handle, float(combat_scale), float(room_scale))

    def set_map(self, map_id: int | str) -> None:
        """Switch simulator map (0=castle, 1=mines, 2=clouds, 3=wilds); takes effect on next reset()."""
        self.map_id = resolve_map_id(map_id)
        self.map_name = MAP_ID_TO_NAME[self.map_id]
        if self.device_str == "cuda":
            self._lib.nh_cuda_set_map(self._handle, int(self.map_id))
        else:
            self._lib.nh_cpu_set_map(self._handle, int(self.map_id))

    def reset(self, seed: int = 42) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.device_str == "cuda":
            stream_ptr = int(torch.cuda.current_stream(self.torch_device).cuda_stream)
            err = self._lib.nh_cuda_reset_all_ex(
                self._handle,
                int(seed) & 0xFFFFFFFF,
                self.actor_obs.data_ptr(),
                self.critic_obs.data_ptr(),
                self._obs_bf16,
                stream_ptr,
            )
            if err != 0:
                raise RuntimeError(f"CUDA reset kernel failed with error {err}")
        else:
            self._lib.nh_cpu_reset_all(
                self._handle,
                int(seed) & 0xFFFFFFFF,
                self.actor_obs.data_ptr(),
                self.critic_obs.data_ptr(),
            )
            if self._bridge_to_gpu:
                return (
                    self.actor_obs.to(self.torch_device, non_blocking=True),
                    self.critic_obs.to(self.torch_device, non_blocking=True),
                )
        return self.actor_obs, self.critic_obs

    def step(
        self,
        actions: torch.Tensor,
        frame_skip: int = 1,
        auto_reset: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Step all environments by `frame_skip` 60 Hz ticks.

        Args:
            actions: uint8 tensor of shape [num_envs, 2] containing raw 6-bit button masks
                     (bit0=L, bit1=R, bit2=U, bit3=D, bit4=Jump, bit5=Attack).
        Returns:
            (actor_obs, critic_obs, rewards, dones, winners)
        """
        if actions.device != self._sim_device or actions.dtype != torch.uint8 or not actions.is_contiguous():
            self._act_buf.copy_(actions.to(dtype=torch.uint8, device=self._sim_device))
            act_t = self._act_buf
        else:
            act_t = actions

        if self.device_str == "cuda":
            stream_ptr = int(torch.cuda.current_stream(self.torch_device).cuda_stream)
            err = self._lib.nh_cuda_step_batch_ex(
                self._handle,
                act_t.data_ptr(),
                0,
                int(frame_skip),
                1 if auto_reset else 0,
                self._obs_bf16,
                self.actor_obs.data_ptr(),
                self.critic_obs.data_ptr(),
                self.rewards.data_ptr(),
                self.dones.data_ptr(),
                self.winners.data_ptr(),
                stream_ptr,
            )
            if err != 0:
                raise RuntimeError(f"CUDA step kernel failed with error {err}")
        else:
            self._lib.nh_cpu_step_batch(
                self._handle,
                act_t.data_ptr(),
                int(frame_skip),
                1 if auto_reset else 0,
                self.actor_obs.data_ptr(),
                self.critic_obs.data_ptr(),
                self.rewards.data_ptr(),
                self.dones.data_ptr(),
                self.winners.data_ptr(),
            )
            if self._bridge_to_gpu:
                return (
                    self.actor_obs.to(self.torch_device, non_blocking=True),
                    self.critic_obs.to(self.torch_device, non_blocking=True),
                    self.rewards.to(self.torch_device, non_blocking=True),
                    self.dones.to(self.torch_device, non_blocking=True),
                    self.winners.to(self.torch_device, non_blocking=True),
                )
        return self.actor_obs, self.critic_obs, self.rewards, self.dones, self.winners

    def step_factored(
        self,
        factored_actions: torch.Tensor,
        frame_skip: int = 1,
        auto_reset: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-overhead CUDA step accepting canonical factored int64 actions [num_envs, 2, 4] directly."""
        if self.device_str != "cuda":
            raise NotImplementedError("step_factored direct path is CUDA-only; use NidhoggVecEnv.step on CPU")
        if (
            factored_actions.device != self.torch_device
            or factored_actions.dtype != torch.long
            or not factored_actions.is_contiguous()
        ):
            self._fact_buf.copy_(factored_actions.to(dtype=torch.long, device=self.torch_device))
            act_t = self._fact_buf
        else:
            act_t = factored_actions

        stream_ptr = int(torch.cuda.current_stream(self.torch_device).cuda_stream)
        err = self._lib.nh_cuda_step_batch_ex(
            self._handle,
            act_t.data_ptr(),
            1,
            int(frame_skip),
            1 if auto_reset else 0,
            self._obs_bf16,
            self.actor_obs.data_ptr(),
            self.critic_obs.data_ptr(),
            self.rewards.data_ptr(),
            self.dones.data_ptr(),
            self.winners.data_ptr(),
            stream_ptr,
        )
        if err != 0:
            raise RuntimeError(f"CUDA step_factored kernel failed with error {err}")
        return self.actor_obs, self.critic_obs, self.rewards, self.dones, self.winners

    def sync(self) -> None:
        if self.device_str == "cuda":
            self._lib.nh_cuda_sync()

    def get_debug_state(self, env_idx: int = 0) -> dict:
        buf = np.zeros(32, dtype=np.float32)
        if self.device_str == "cuda":
            self._lib.nh_cuda_get_debug_state(self._handle, int(env_idx), buf.ctypes.data)
        else:
            self._lib.nh_cpu_get_debug_state(self._handle, int(env_idx), buf.ctypes.data)
        return {
            "frame": int(buf[0]),
            "room_idx": int(buf[1]),
            "right_of_way": int(buf[2]),
            "winner": int(buf[3]),
            "cam_x": float(buf[4]),
            "cam_y": float(buf[5]),
            "spawn_timer": int(buf[6]),
            "nidhogg_awake": bool(buf[7] > 0.5),
            "p0": {
                "alive": bool(buf[8] > 0.5), "x": float(buf[9]), "y": float(buf[10]),
                "hspd": float(buf[11]), "vspd": float(buf[12]),
                "state": int(buf[13]), "stance": int(buf[14]), "weap_type": int(buf[15]),
                "weap_visible": bool(buf[16] > 0.5), "facing": int(buf[17]),
                "on_ground": bool(buf[18] > 0.5), "anim_frame": float(buf[19]),
            },
            "p1": {
                "alive": bool(buf[20] > 0.5), "x": float(buf[21]), "y": float(buf[22]),
                "hspd": float(buf[23]), "vspd": float(buf[24]),
                "state": int(buf[25]), "stance": int(buf[26]), "weap_type": int(buf[27]),
                "weap_visible": bool(buf[28] > 0.5), "facing": int(buf[29]),
                "on_ground": bool(buf[30] > 0.5), "anim_frame": float(buf[31]),
            },
        }

    def get_weapons_state(self, env_idx: int = 0) -> dict:
        if self.device_str != "cpu":
            raise NotImplementedError("get_weapons_state is for CPU replay inspection")
        buf = np.zeros(6 * 4 + 6 * 3 + 8 * 3, dtype=np.float32)
        self._lib.nh_cpu_get_weapons_state(self._handle, int(env_idx), buf.ctypes.data)
        k = 0
        flying, dropped, pickups = [], [], []
        for _ in range(6):
            if buf[k] > 0.5:
                flying.append((float(buf[k + 1]), float(buf[k + 2]), float(buf[k + 3])))
            k += 4
        for _ in range(6):
            if buf[k] > 0.5:
                dropped.append((float(buf[k + 1]), float(buf[k + 2])))
            k += 3
        for _ in range(8):
            if buf[k] > 0.5:
                pickups.append((float(buf[k + 1]), float(buf[k + 2])))
            k += 3
        return {"flying": flying, "dropped": dropped, "pickups": pickups}

    def set_player_pose(
        self, env_idx: int, pi: int, x: float, y: float, hspd: float = 0.0, vspd: float = 0.0,
        state: int = 29, stance: int = 3, weap_type: int = 2, facing: int = 1, weap_vis: int = 1,
    ) -> None:
        if self.device_str != "cpu":
            raise NotImplementedError("set_player_pose is supported on CPU backend")
        self._lib.nh_cpu_set_player_pose(
            self._handle, int(env_idx), int(pi),
            float(x), float(y), float(hspd), float(vspd),
            int(state), int(stance), int(weap_type), int(facing), int(weap_vis),
        )

    def set_room(self, env_idx: int, room_idx: int, right_of_way: int = 0) -> None:
        if self.device_str != "cpu":
            raise NotImplementedError("set_room is supported on CPU backend")
        self._lib.nh_cpu_set_room(self._handle, int(env_idx), int(room_idx), int(right_of_way))
