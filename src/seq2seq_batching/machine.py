"""Named facts about the machine and the software. Host name, user name and paths never enter a result file."""
from __future__ import annotations

import ctypes
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path


def output(*command: str) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def environment() -> dict:
    facts = {"system": f"{platform.system()} {platform.machine()}", "python": platform.python_version()}
    if sys.platform == "darwin":
        for name, key in (("processor", "machdep.cpu.brand_string"), ("model", "hw.model"), ("memory_gb", "hw.memsize"),
                          ("performance_cores", "hw.perflevel0.physicalcpu"), ("efficiency_cores", "hw.perflevel1.physicalcpu")):
            if value := output("sysctl", "-n", key).strip():  # a virtual Mac does not report all of these
                facts[name] = int(value) if value.isdigit() else value
        facts["macos"] = platform.mac_ver()[0]
        if "memory_gb" in facts:
            facts["memory_gb"] = round(facts["memory_gb"] / 2**30)
    else:
        facts |= {"processor": platform.processor(), "memory_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30)}
    packages = {}
    for name in ("torch", "numpy", "tokenizers", "sacrebleu"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return {**facts, "packages": packages}


def commit() -> str:
    """The version of the code, with a note if files were changed since."""
    root = str(Path(__file__).resolve().parents[2])
    number = output("git", "-C", root, "rev-parse", "HEAD").strip()
    changed = output("git", "-C", root, "status", "--porcelain", "--", "src", "benchmarks", "pyproject.toml")
    return (number or "unknown") + (" with local changes" if changed else "")


def thermal_state() -> int | None:
    """macOS: 0 nominal, 1 fair, 2 serious, 3 critical. Read from the system's notification service in some microseconds."""
    if sys.platform != "darwin":
        return None
    library, token, state = ctypes.CDLL(None), ctypes.c_int(), ctypes.c_uint64()
    if library.notify_register_check(b"com.apple.system.thermalpressurelevel", ctypes.byref(token)):
        return None
    failed = library.notify_get_state(token, ctypes.byref(state))
    library.notify_cancel(token)
    return None if failed else state.value


def on_mains() -> bool | None:
    """Is the Mac connected to power? None on other systems."""
    battery = output("pmset", "-g", "batt")
    return "'AC Power'" in battery if battery else None
