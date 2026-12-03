#pragma once
// End-to-end inspection pipeline: detection + classification + segmentation + pass/fail policy.
#include "idi/config.hpp"
#include "idi/models.hpp"
#include "idi/types.hpp"

#include <memory>
#include <string>

namespace idi {

struct RenderOptions {
    bool boxes = true;
    bool labels = true;
    bool segmentation = true;
    bool banner = true;
};

class InspectionPipeline {
public:
    explicit InspectionPipeline(AppConfig config);   // loads all enabled models; throws on failure

    InspectionResult inspect_file(const std::string& image_path);   // never throws; sets result.error
    InspectionResult inspect(const cv::Mat& bgr, const std::string& source_name);

    cv::Mat render(const cv::Mat& bgr, const InspectionResult& r, const RenderOptions& opt = {}) const;

    const AppConfig& config() const { return config_; }
    AppConfig& mutable_config() { return config_; }    // thresholds/policy can change without reload
    YoloDetector& detector() { return *detector_; }
    DefectClassifier* classifier() { return classifier_.get(); }
    DefectSegmenter* segmenter() { return segmenter_.get(); }

    Verdict decide(const InspectionResult& r, std::string& reason) const;

private:
    AppConfig config_;
    std::unique_ptr<YoloDetector> detector_;
    std::unique_ptr<DefectClassifier> classifier_;
    std::unique_ptr<DefectSegmenter> segmenter_;
};

cv::Scalar class_color(int class_id);

}  // namespace idi
