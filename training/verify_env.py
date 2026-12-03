"""Verify that all required Python dependencies are installed and working."""

import sys
import importlib


def check_package(name: str, import_name: str | None = None) -> bool:
    """Try to import a package and print its version."""
    mod_name = import_name or name
    try:
        mod = importlib.import_module(mod_name)
        version = getattr(mod, "__version__", "unknown")
        print(f"  [PASS] {name} ({version})")
        return True
    except ImportError:
        print(f"  [FAIL] {name} - not installed")
        return False


def main() -> int:
    print(f"Python {sys.version}\n")

    required = [
        ("torch", None),
        ("torchvision", None),
        ("numpy", None),
        ("Pillow", "PIL"),
        ("matplotlib", "matplotlib"),
        ("scikit-learn", "sklearn"),
        ("tqdm", "tqdm"),
        ("onnx", "onnx"),
        ("onnxruntime", "onnxruntime"),
    ]

    print("Checking required packages:")
    results = [check_package(name, imp) for name, imp in required]

    # Check CUDA availability through PyTorch
    print("\nCUDA status:")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  [PASS] CUDA available - {torch.cuda.get_device_name(0)}")
        else:
            print("  [WARN] CUDA not available - training will use CPU")
    except ImportError:
        print("  [SKIP] torch not installed")

    passed = sum(results)
    total = len(results)
    print(f"\nResult: {passed}/{total} packages verified.")

    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
