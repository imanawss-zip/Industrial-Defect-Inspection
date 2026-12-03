# Installation and Build

The application has been built and tested in **Ubuntu 26.04 under WSL2** on Windows 11 (GUI shown through WSLg).
Model training runs natively on **Windows** with the CUDA PyTorch environment `venv312`.
A native Windows (MSVC) build is supported by the CMake files but **has not been verified** on this machine.

## 1. Versions used

| Component | Version |
|---|---|
| Compiler | GCC 15.2 (WSL) — C++17 |
| CMake / Ninja | 4.2.3 / Ubuntu package |
| OpenCV (C++) | 4.10.0 (`libopencv-dev`) |
| ONNX Runtime (C++) | 1.23.2 CPU SDK (`~/onnxruntime-sdk/onnxruntime-linux-x64-1.23.2`) |
| Qt | 6.10.2 (`qt6-base-dev`) |
| Python | 3.12, torch 2.14.1+cu126, torchvision 0.29.1, ultralytics 8.4.211, onnx 1.23.2, onnxruntime 1.31.1 |
| GPU | NVIDIA RTX 4050 Laptop (6 GB), driver 581.86 |

## 2. C++ application (WSL2 / Ubuntu)

```bash
# one-time system packages (run as root: `wsl -u root` from PowerShell avoids a sudo password prompt)
sudo apt-get install -y build-essential cmake ninja-build libopencv-dev qt6-base-dev libgl1-mesa-dev fonts-dejavu-core

# one-time ONNX Runtime SDK
mkdir -p ~/onnxruntime-sdk && cd ~/onnxruntime-sdk
wget https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-linux-x64-1.23.2.tgz
tar xzf onnxruntime-linux-x64-1.23.2.tgz

# configure, build, test (source on the Windows drive, build tree in the Linux file system for speed)
cd "/mnt/c/Users/<you>/OneDrive/Desktop/Industrial-Defect-Inspection"
cmake -S . -B ~/idi-build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build ~/idi-build -j
ctest --test-dir ~/idi-build --output-on-failure

# run
~/idi-build/idi_gui                                  # finds configs/app_config.yaml from the current directory
~/idi-build/idi_gui --image demo/samples/scratches_241.jpg --inspect
~/idi-build/idi_inspect --input demo/samples --out output/cli_demo
~/idi-build/idi_evaluate                             # writes evaluation/cpp/cpp_evaluation.json
~/idi-build/fundamentals_demo --root .               # writes experiments/fundamentals/
```

From **PowerShell** the same commands can be launched with `wsl -- bash -lc '<command>'`, for example:

```powershell
wsl -- bash -lc 'cd "/mnt/c/Users/Anas/OneDrive/Desktop/Industrial-Defect-Inspection" && ~/idi-build/idi_gui'
```

Use a different build directory name (`-B`) if you also build with Visual Studio, to keep the trees separate.

## 3. Native Windows build (optional, unverified)

1. Install Qt 6 for MSVC 2022 64-bit (e.g. `pip install aqtinstall` then `aqt install-qt windows desktop 6.8.3 win64_msvc2022_64 -O C:\Qt`).
2. Install OpenCV 4.10 Windows binaries (`opencv-4.10.0-windows.exe`, extract to `C:\opencv`).
3. Extract `onnxruntime-win-x64-1.23.2.zip` to `C:\onnxruntime\`.
4. From "Developer PowerShell for VS":
```powershell
cmake -S . -B build-win -G "Visual Studio 18 2026" -A x64 `
  -DCMAKE_PREFIX_PATH="C:/Qt/6.8.3/msvc2022_64" -DOpenCV_DIR="C:/opencv/build" `
  -DONNXRUNTIME_ROOT="C:/onnxruntime/onnxruntime-win-x64-1.23.2"
cmake --build build-win --config Release
```
5. Copy `onnxruntime.dll`, the OpenCV `opencv_world4100.dll`, and run `windeployqt build-win\Release\idi_gui.exe` before launching.
If Windows Smart App Control blocks unsigned executables, use the WSL build; do not disable security policies.

## 4. Python training environment (Windows, GPU)

```powershell
py -3.12 -m venv venv312
.\venv312\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\venv312\Scripts\python.exe -m pip install -r requirements.txt
.\venv312\Scripts\python.exe training\verify_env.py
```

Reproduce all experiments (resumable, ~2–3 h on an RTX 4050):

```powershell
& "C:\Program Files\Git\bin\bash.exe" training/run_all_experiments.sh
.\venv312\Scripts\python.exe evaluation\select_and_deploy.py      # choose models on VAL, copy to models/deploy
wsl -- bash -lc 'cd "/mnt/c/Users/Anas/OneDrive/Desktop/Industrial-Defect-Inspection" && ~/idi-build/idi_evaluate'
.\venv312\Scripts\python.exe evaluation\build_summary.py          # evaluation/summary.json + figures
```

On the first `torch` import Windows Smart App Control may block a DLL once ("An Application Control policy has
blocked this file"); re-running the command succeeded on this machine.
