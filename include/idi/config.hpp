#pragma once
// Application configuration loaded from configs/app_config.yaml (OpenCV FileStorage YAML).
#include <string>
#include <vector>

namespace idi {

struct DetectorConfig {
    std::string model;            // path, relative to project root or absolute
    float confidence_threshold = 0.25f;
    float nms_threshold = 0.45f;
    std::string version = "unversioned";
};

struct ClassifierConfig {
    bool enabled = true;
    std::string model;
    std::string version = "unversioned";
};

struct SegmenterConfig {
    bool enabled = true;
    std::string model;
    float pixel_threshold = 0.5f;
    int min_region_area = 30;     // pixels, in original image resolution
    float decision_threshold = 0.5f;  // pixel probability used for the image-level reject decision
    std::string version = "unversioned";
};

struct PolicyConfig {
    // Prototype decision rule (NOT an industrial safety certification):
    //   FAIL   if any detection confidence >= fail_confidence
    //          or confident defect area (prob >= segmenter.decision_threshold) >= fail_area_fraction
    //   REVIEW if any detection confidence >= review_confidence
    //   PASS   otherwise
    float fail_confidence = 0.50f;
    float review_confidence = 0.25f;
    double fail_area_fraction = 0.002;
    // Which evidence drives the verdict: "combined" (detector + segmenter), "segmentation" (segmenter only)
    // or "detection" (detector only). Use the source that was validated on the site's own imagery.
    std::string decision_source = "combined";
};

struct RuntimeConfig {
    std::string device = "cpu";   // "cpu" or "cuda" (falls back to CPU if unavailable)
    int threads = 4;
};

struct AppConfig {
    std::string project_root;     // directory that relative paths are resolved against
    std::string config_path;
    std::vector<std::string> classes;
    DetectorConfig detector;
    ClassifierConfig classifier;
    SegmenterConfig segmenter;
    PolicyConfig policy;
    RuntimeConfig runtime;
    std::string output_dir = "output";
    std::string input_dir = "demo/samples";
    std::string evaluation_dir = "evaluation";

    std::string resolve(const std::string& path) const;   // project-root relative -> absolute
    static AppConfig load(const std::string& path);       // throws std::runtime_error
    void save(const std::string& path) const;
};

// Search for configs/app_config.yaml starting from the given directories and walking upwards.
std::string find_default_config(const std::vector<std::string>& start_dirs);

}  // namespace idi
