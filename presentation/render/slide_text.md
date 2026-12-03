<!-- Slide number: 1 -->
AI-POWERED MANUFACTURING QUALITY CONTROL
Industrial Surface Defect Inspection Platform
![inspection_focus.png](App screenshot - inspection)
DefectScope — AI-Powered Manufacturing Quality Control
C++17
Qt 6
ONNX Runtime
OpenCV
PyTorch
Computer Vision
Real DefectScope window: YOLOv8n boxes, classifier probabilities and decision on a NEU test image
Presenter: [Your Name]
Roll No.: [Roll Number]
Institution: [Institution Name]
Academic Year 2026

### Notes:
Title slide. DefectScope is a native C++17 / Qt 6 inspection application that runs three deep-learning models (classification, detection, segmentation) through ONNX Runtime. Screenshot: the real app inspecting a held-out NEU test image.

<!-- Slide number: 2 -->
Problem Statement & Project Objectives
THE PROBLEM
PROJECT OBJECTIVES
Manual inspection is time-consuming
operators review every image by eye
Classify
defect type of each image
1
Detect
locate defects with boxes + confidence
Results are inconsistent
fatigue and subjectivity change decisions
2
Segment
mark defective pixels
Small defects are easy to miss
fine cracks and pits are low-contrast
3
Visualise
overlay predictions in a desktop app
Automation adds repeatability
same rule every time, with a logged trace
4
Report
PASS / REVIEW / FAIL, JSON · CSV · PDF
REAL DEFECT EXAMPLES  ·  NEU-DET test split, 200 × 200 px grayscale
![neu_grid.png](NEU defect examples)

### Notes:
Manual visual inspection is slow and inconsistent and small defects are easy to miss. The project builds an automated pipeline that classifies, localises and segments defects and produces traceable reports. The images at the bottom are real NEU-DET test images, one per defect class.

<!-- Slide number: 3 -->
Dataset Collection & Preprocessing
NEU-DET  ·  classification + detection
NEU-DET
1,800 images · 6 classes · 300 per class
200 × 200 px · Pascal VOC boxes
Severstal
12,568 images · 6,666 defective · 5,902 clean
4 classes → binary RLE mask · subset 3,000 + 1,000
![neu_grid.png](NEU grid)
Severstal (512 × 256 copy)  ·  segmentation + reject decision

### Chart: Severstal defect instances per class

| Category | Severstal defect instances per class |
| --- | --- |
| class 1 | 897.0 |
| class 2 | 247.0 |
| class 3 | 5150.0 |
| class 4 | 801.0 |

![severstal_grid.png](Severstal grid)
LEAKAGE-SAFE SPLITS (image level, seed 42)
Preprocessing & leakage control
Grey [0,1]; letterbox 320 px for YOLO; 512 × 256 for U-Net
Exact cross-split duplicates (MD5): 0 NEU · 0 Severstal
Near-duplicate pairs (dHash): 13 NEU · 195 Severstal (strip frames)
Academic, non-commercial use; mirror licences unverified
NEU-DET
train 1,224
val 216
test 360
Severstal subset
train 2,800
val 600
test 600

### Notes:
Two real public datasets. NEU-DET (Northeastern University) for classification and detection; a 512 x 256 copy of the Severstal competition data for segmentation. The Magnetic Tile dataset was not used in this project. NEU split is 1224/216/360 (the NEU validation folder is the untouched test set); the Severstal subset is 70/15/15. Model selection used validation data only.

<!-- Slide number: 4 -->
Proposed System Architecture & Technology Stack
Input image
Preprocessing
AI models
ONNX Runtime C++
Qt 6 dashboard
Inspection report
Classify  GoogLeNet
file · folder
OpenCV · letterbox
grey · resize
in-process · CPU
src/inference
7 pages · history
src/gui
verdict · JSON
CSV · PDF
Detect  YOLOv8n
Segment  ResNet18-U-Net
OFFLINE TRAINING (Python · GPU)
TECHNOLOGY STACK
C++ FUNDAMENTALS SANDBOX
PyTorch 2.14 + CUDA on RTX 4050
Ultralytics YOLO · torchvision backbones
ONNX export + parity check (≈1e-6)
Model selection on validation only
training/  ·  evaluation/
Tensors · broadcasting · matmul · SVD
2D / 3D convolution (= OpenCV filter2D)
MLP + backprop, gradient check
BatchGD · SGD · Momentum · Nesterov
Hebbian · Oja · competitive · perceptron · RBM
src/fundamentals/
C++17
CMake + Ninja
OpenCV 4.10
ONNX Runtime 1.23
Qt 6.10
PyTorch 2.14
Ultralytics
CTest · 8 suites

### Notes:
Online path: an image is preprocessed in C++ (OpenCV), three ONNX models run in-process through ONNX Runtime, a configurable policy decides PASS/REVIEW/FAIL, and the Qt dashboard shows results and exports reports. Offline path: PyTorch training on the RTX 4050, ONNX export with a parity check, and validation-based model selection.

<!-- Slide number: 5 -->
Deep-Learning Models & Training

| Task | Model | Compared with (test) | Test result |
| --- | --- | --- | --- |
| Classification | GoogLeNet | CNN 0.747 · ResNet-18 0.981 | acc 0.989 |
| Detection | YOLOv8n | YOLO11n 0.734 · Faster R-CNN 0.759 | mAP50 0.709 |
| Segmentation | ResNet18-U-Net | U-Net 0.464 | IoU 0.504 |
| Report encoder | Transformer | bag-of-words 0.994 | acc 0.900 |
| Defect synthesis | Conditional VAE | PSNR 25.1 dB | class match 0.18 |
| C++ MLP | Nesterov | BatchGD 0.425 · SGD 0.533 | acc 0.525 |

![detection_examples.png](YOLO predictions)
YOLOv8n on NEU test images · dashed = ground truth · teal = prediction (conf ≥ 0.25)
![segmentation_examples.png](Segmentation overlay)
Rows 1–3: deployed in the C++ app (chosen on val)   Rows 4–6: research experiments
![training_curves.png](Training curves)
Real training logs (validation curves)
Severstal test images at the 75th / 50th / 25th percentile of IoU

### Notes:
Deployed models (top three table rows) were each chosen on validation metrics among the benchmarked candidates; test numbers were measured once. Research experiments (bottom rows) support the academic requirements but are not part of the product. Segmentation examples are at the 75th/50th/25th percentile of per-image IoU, not the best cases.

<!-- Slide number: 6 -->
DefectScope — C++ Qt Desktop Application
![inspection_focus.png](Inspection page)
![dashboard.png](Dashboard page)
Dashboard: live statistics from the inspection history
![evaluation.png](Evaluation page)
Image Inspection: boxes + confidences, segmentation overlay, defect type, PASS/REVIEW/FAIL, timing
Select image
Run inspection
View defects
Save result
Export report
Native C++17
Qt 6 GUI
ONNX Runtime
Boxes + confidence
History + JSON/CSV/PDF
Evaluation dashboard: measured test results + figures

### Notes:
All screenshots were captured from the running Qt application after it inspected the 18 valid demo-sample images (the 19th file is deliberately corrupt and is rejected gracefully). Main image: inspection page with YOLO boxes, segmentation overlay, classifier probabilities, decision and per-model timing.

<!-- Slide number: 7 -->
Experimental Results & Performance Evaluation

### Chart: YOLOv8n AP@50 per class (NEU test)

| Category | YOLOv8n AP@50 per class (NEU test) |
| --- | --- |
| crazing | 0.412412 |
| inclusion | 0.752147 |
| patches | 0.915402 |
| pitted surface | 0.809219 |
| rolled-in scale | 0.541506 |
| scratches | 0.825999 |

![confusion_matrix.png](Confusion matrix)
Classification accuracy
Macro F1
98.89%
98.89%
NEU test · 360
NEU test
Detection mAP@50
mAP@50–95
70.94%
34.55%
NEU test · YOLOv8n
NEU test
Segmentation IoU
Dice
50.37%
66.99%
Severstal test · 600
Severstal test
False-reject rate
Defect miss rate

### Chart: Mean CPU latency per image (ms)

| Category | Mean CPU latency per image (ms) |
| --- | --- |
| Detector | 10.8807 |
| Classifier | 7.26084 |
| Segmenter | 63.7988 |
| End-to-end | 86.3768 |

14.00%
19.78%
Deployment readiness
19.8% of defective images missed and 14.0% of good ones rejected
Defect-free Severstal, combined policy: 19/150 PASS (detector domain shift)
→ decision support with human review
150 defect-free images
450 defective images
End-to-end latency
Throughput
86.38 ms
11.58 FPS
3 models · CPU
in-memory · 4 threads
Held-out test sets only · deployed ONNX models · ONNX Runtime CPU, 4 threads · peak memory 643 MB · source: evaluation/cpp/cpp_evaluation.json

### Notes:
All values from evaluation/cpp/cpp_evaluation.json, produced by idi_evaluate (the same C++ code as the GUI) on the held-out test sets: NEU-DET 360 images and Severstal 600 images, ONNX Runtime CPU with 4 threads. The C++ values equal the Python values for the same ONNX graphs. The 19.8% miss rate and 14% false-reject rate mean the system is a decision-support prototype, not ready for autonomous rejection.

<!-- Slide number: 8 -->
Conclusion, Limitations & Future Scope
1
2
3
CONCLUSION
LIMITATIONS
FUTURE SCOPE
•  Integrated classification, detection and segmentation in one pipeline
•  Native C++ Qt desktop inspection application
•  Automated inspection with annotated images and reports
•  Evaluated on held-out real test data (360 + 600 images)
•  Detection errors: mAP@50–95 0.35; diffuse classes hardest
•  False rejects 14% and missed defects 20%
•  Domain limits: two public datasets, no plant images
•  Needs further industrial validation
•  Live camera integration
•  Higher-resolution inspection
•  Improved detection recall
•  Edge-device deployment
•  Larger industrial datasets
•  Production-line testing
Recommendation:  deploy as operator-assist decision support with human review; validate on production-line data before any automatic rejection
Thank You — Questions?
DefectScope · Industrial Surface Defect Inspection Platform · 2026

### Notes:
Summary of what was built and measured, the honest limitations, and the next steps needed before industrial use.
