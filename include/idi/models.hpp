#pragma once
// Task-specific model adapters: YOLO detector, CNN classifier, U-Net segmenter.
#include "idi/onnx_model.hpp"
#include "idi/types.hpp"

#include <opencv2/core.hpp>

#include <memory>
#include <string>
#include <vector>

namespace idi {

struct Letterbox {
    float scale = 1.f;
    int pad_x = 0, pad_y = 0;
    // Map a box from network-input coordinates back to original-image coordinates (clipped).
    cv::Rect2f to_original(const cv::Rect2f& net_box, const cv::Size& original) const;
};
// Resize preserving aspect ratio and pad with grey 114 (Ultralytics convention).
cv::Mat letterbox(const cv::Mat& bgr, int size, Letterbox& info);

class YoloDetector {
public:
    YoloDetector(const std::string& model_path, std::vector<std::string> classes, const std::string& device, int threads);
    // Decodes Ultralytics output [1, 4 + num_classes, N] with class-wise NMS.
    std::vector<Detection> detect(const cv::Mat& bgr, float conf_threshold, float nms_threshold);
    int input_size() const { return input_size_; }
    const OnnxModel& model() const { return *model_; }

private:
    std::unique_ptr<OnnxModel> model_;
    std::vector<std::string> classes_;
    int input_size_ = 320;
};

class DefectClassifier {
public:
    DefectClassifier(const std::string& model_path, std::vector<std::string> classes, const std::string& device, int threads);
    Classification classify(const cv::Mat& bgr);
    cv::Size input_size() const { return input_size_; }
    const OnnxModel& model() const { return *model_; }

private:
    std::unique_ptr<OnnxModel> model_;
    std::vector<std::string> classes_;
    cv::Size input_size_{200, 200};
};

class DefectSegmenter {
public:
    DefectSegmenter(const std::string& model_path, const std::string& device, int threads);
    SegmentationResult segment(const cv::Mat& bgr, float pixel_threshold, int min_region_area, float decision_threshold = 0.5f);
    cv::Size input_size() const { return input_size_; }
    const OnnxModel& model() const { return *model_; }

private:
    std::unique_ptr<OnnxModel> model_;
    cv::Size input_size_{512, 256};
};

}  // namespace idi
