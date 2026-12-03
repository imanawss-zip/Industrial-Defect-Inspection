#pragma once
// Core value types shared by inference, reporting, evaluation and the GUI.
#include <opencv2/core.hpp>

#include <optional>
#include <string>
#include <vector>

namespace idi {

struct Detection {
    int id = 0;               // 1-based index inside one inspection
    int class_id = -1;
    std::string label;
    float confidence = 0.f;
    cv::Rect2f box;           // original-image pixel coordinates (x, y, w, h)
};

struct Classification {
    int class_id = -1;
    std::string label;
    float confidence = 0.f;              // softmax probability of the top class
    std::vector<float> probabilities;    // per class, same order as class names
};

struct DefectRegion {                    // connected component of the segmentation mask
    int id = 0;
    cv::Rect box;
    int area_px = 0;
};

struct SegmentationResult {
    cv::Mat mask;                        // CV_8U, 0/255, original image size
    double defect_area_fraction = 0.0;   // mask pixels / image pixels
    double decision_area_fraction = 0.0; // pixels with probability >= decision threshold / image pixels
    std::vector<DefectRegion> regions;   // instance-level analysis
};

struct Timing {
    double detect_ms = 0, classify_ms = 0, segment_ms = 0, total_ms = 0;
};

enum class Verdict { Pass, Review, Fail, Error };
const char* to_string(Verdict v);

struct InspectionResult {
    std::string image_path;
    std::string timestamp;               // ISO-8601 local time
    cv::Size image_size;
    std::vector<Detection> detections;
    std::optional<Classification> classification;
    std::optional<SegmentationResult> segmentation;
    Verdict verdict = Verdict::Error;
    std::string verdict_reason;
    Timing timing;
    std::string error;                   // non-empty when the inspection failed
    bool ok() const { return error.empty(); }
    float top_confidence() const;
};

std::string now_iso8601();

}  // namespace idi
