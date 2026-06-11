"""
Local launcher for BirdCLEF 2026 Python scripts (notebook exports, tools, etc.).

Sets IS_IN_LOCAL before runpy loads the target so scripts can branch (e.g. CFG["train_only"]).
"""

import os
import runpy
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent

# Default target when no CLI argument is given (train/infer kernel export).
_DEFAULT_SCRIPT = _REPO_ROOT / "notebooks" / "bc2026-train-new.py"

# Long-form aliases: python main.py --birdclef-train-infer  (optional .py suffix)
_SCRIPT_PRESETS: dict[str, Path] = {
    "birdclef-train-new": _REPO_ROOT / "notebooks" / "bc2026-train-new.py",
    "birdclef-data-process": _REPO_ROOT / "notebooks" / "birdclef2026-data-process.py",
}


def _preset_script_path(flag: str) -> Path | None:
    """Map --<preset> or --<preset>.py to a known script; unknown flags return None."""
    if not flag.startswith("--"):
        return None
    key = flag[2:].strip()
    if key.endswith(".py"):
        key = key[:-3]
    p = _SCRIPT_PRESETS.get(key)
    return p if p is not None and p.is_file() else None


def _resolve_script_path(arg: str) -> Path:
    """Resolve a user path: cwd first, then repo root."""
    p = Path(arg)
    if p.is_file():
        return p.resolve()
    q = (_REPO_ROOT / arg).resolve()
    if q.is_file():
        return q
    raise FileNotFoundError(f"Script not found: {arg!r} (tried cwd and repo root {_REPO_ROOT})")


def main() -> None:
    """Set local env, fix sys.path, then run the chosen script as __main__."""
    os.environ["IS_IN_LOCAL"] = "1"

    for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "scripts")):
        if _p not in sys.path:
            sys.path.insert(0, _p)

    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        if args and args[0] in ("-h", "--help"):
            presets = ", ".join(f"--{k}" for k in sorted(_SCRIPT_PRESETS))
            print(
                "Usage: python main.py [SCRIPT.py | PRESET] [ARG ...]\n"
                f"  (no args)  Run default: {_DEFAULT_SCRIPT.relative_to(_REPO_ROOT)}\n"
                f"  PRESET     One of: {presets} (optional .py on the name)\n"
                "  SCRIPT.py  Any Python file (cwd or repo root)\n"
                "  ARG        Forwarded to the child script (sys.argv after argv[0])\n"
            )
            return
        script_path = _DEFAULT_SCRIPT
    else:
        preset = _preset_script_path(args[0])
        if preset is not None:
            script_path = preset
        else:
            script_path = _resolve_script_path(args[0])
        args = args[1:]

    if not script_path.is_file():
        raise FileNotFoundError(f"Not a file: {script_path}")

    # Child sees argv[0] as its own path; remaining tokens are CLI args for the child.
    sys.argv = [str(script_path)] + args
    runpy.run_path(str(script_path), run_name="__main__")


if __name__ == "__main__":
    main()
