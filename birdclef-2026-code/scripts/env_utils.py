# Checking the running environment of the notebook
import os

# Must be set before any `import tensorflow` (this cell and the next).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

print(f"KAGGLE_IS_COMPETITION_RERUN: {os.getenv('KAGGLE_IS_COMPETITION_RERUN')}")
print(f"KAGGLE_KERNEL_RUN_TYPE: {os.getenv('KAGGLE_KERNEL_RUN_TYPE')}")

# Run in KAGGLE platform
IS_KAGGLE = 'KAGGLE_KERNEL_RUN_TYPE' in os.environ

# Rerun after click the "Submit" button
IS_SUBMITTING = (os.getenv('KAGGLE_IS_COMPETITION_RERUN') == 'true')

# Click the "run" or "run all" menu item
IS_RUN_INTERACTIVE = (os.getenv('KAGGLE_KERNEL_RUN_TYPE') == 'Interactive')

# Save and run all
IS_RUN_BATCH = (os.getenv('KAGGLE_KERNEL_RUN_TYPE') == 'Batch')

import sys
import subprocess
from importlib.metadata import version, PackageNotFoundError

def check_and_install_wheels(need_wheels: list):
    """
    Intelligent dependency installer:
    Parses wheel filenames to extract package names and versions, compares them 
    against the current system environment, and performs offline installation 
    only when the package is missing or the version is mismatched.
    """
    if not need_wheels:
        print("[setup] No wheels list provided for installation.")
        return

    for wheel_path in need_wheels:
        # 1. Extract the filename from the given path
        filename = os.path.basename(wheel_path)
        if not filename.endswith('.whl'):
            print(f"[setup] ⚠️ Skipping non-wheel file: {filename}")
            continue

        # 2. Parse the PEP 427 standard wheel filename
        # Format is typically: {distribution}-{version}(-{build tag})?-{python tag}-{abi tag}-{platform tag}.whl
        # Example: tensorflow-2.20.0-cp310-cp310-manylinux_2_17_x86_64.whl
        parts = filename[:-4].split('-')
        if len(parts) < 2:
            print(f"[setup] ⚠️ Cannot parse package name and version: {filename}")
            continue
            
        # PEP 427 specifies that hyphens in package names within filenames are 
        # converted to underscores. We revert them to standard hyphens here.
        pkg_name = parts[0].replace('_', '-') 
        required_version = parts[1]

        # 3. Check if installed and compare versions (silent check, avoids C++ runtime import)
        needs_install = True
        try:
            installed_version = version(pkg_name)
            
            # Logic: If you want to be compatible with 2.20.x, you could use installed_version.startswith("2.20.")
            # However, for offline wheels, strict equality (==) is usually the safest strategy.
            if installed_version == required_version:
                needs_install = False
                print(f"[setup] ✅ {pkg_name} (v{installed_version}) already satisfied, skipping installation.")
            else:
                print(f"[setup] 🔄 {pkg_name} version mismatch (installed: {installed_version}, required: {required_version}), preparing to overwrite...")
                
        except PackageNotFoundError:
            print(f"[setup] 📦 {pkg_name} not detected, preparing to install v{required_version}...")

        # 4. Perform on-demand installation
        if needs_install:
            try:
                # Keep --no-deps, as offline installations usually have all dependencies pre-downloaded
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "-q", "--no-deps", wheel_path],
                    check=True,
                )
                print(f"[setup] 🎉 Successfully installed: {pkg_name}=={required_version}")
            except subprocess.CalledProcessError as e:
                print(f"[setup] ❌ Installation failed for {filename}. Error: {e}")

# Test run
# check_and_install_wheels([])
# _TF_WHEELS = (
#     "/kaggle/input/notebooks/kdmitrie/bc26-tensorflow-2-20-0/wheel/tensorboard-2.20.0-py3-none-any.whl",
#     "/kaggle/input/notebooks/kdmitrie/bc26-tensorflow-2-20-0/wheel/tensorflow-2.20.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
# )
# _TF_WHEELS = glob.glob("/kaggle/input/notebooks/kdmitrie/bc26-tensorflow-2-20-0/wheel/*.whl")
# check_and_install_wheels(_TF_WHEELS)