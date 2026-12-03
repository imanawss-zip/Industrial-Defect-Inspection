# Demonstration Recording Workflow (≈ 5 minutes)

The video itself must be recorded on your machine (screen capture cannot be produced from this repository).
Use **OBS Studio** (free) or the Windows **Snipping Tool → Record** (Win + Shift + R). WSLg windows are captured like
normal Windows windows.

## Preparation (once)

```powershell
wsl -- bash -lc 'cd "/mnt/c/Users/Anas/OneDrive/Desktop/Industrial-Defect-Inspection" && ctest --test-dir ~/idi-build'
```
Optionally empty the history first (Inspection History → *Clear history*) so the dashboard counts start at zero.

## Script

| Time | Action | Say |
|---|---|---|
| 0:00 | Terminal: run `ctest --test-dir ~/idi-build` | "All 8 C++ test suites pass, including the real-model integration test and the GUI acceptance test." |
| 0:30 | Launch `bash demo/run_demo.sh` | "Native C++17 Qt 6 application; models run in-process through ONNX Runtime." |
| 0:45 | Dashboard | "Live statistics from the local inspection history — nothing simulated." |
| 1:00 | Image Inspection → Select `demo/samples/scratches_241.jpg` → Run | Explain boxes, confidences, classifier probabilities, verdict and reason, timing. |
| 1:45 | Toggle Boxes / Segmentation; Save Annotated; Export Report → PDF; open the PDF | "Reports contain the actual results." |
| 2:15 | Select `demo/samples/severstal_defect_*.jpg` → Run | Show the segmentation overlay and region table (Inspection Results). |
| 2:45 | Select `demo/samples/invalid_file_example.jpg` | "Invalid inputs are rejected gracefully." |
| 3:00 | Inspect Folder… → `demo/samples` | Batch processing, progress bar, dashboard updates. |
| 3:30 | Model Information | Tensor shapes and provider from the live sessions; held-out metrics from the manifest. |
| 3:50 | Evaluation | Confusion matrix, model comparison, robustness, latency. |
| 4:20 | Settings: raise FAIL threshold to 0.9 → Apply | Verdict of the current image is re-evaluated under the new policy. |
| 4:40 | History → Export CSV | Close with the deployment recommendation (technical report §8). |

Save the recording as `demo/demo_recording.mp4` (not committed if larger than your submission limit).
