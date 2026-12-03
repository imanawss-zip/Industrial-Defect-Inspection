#pragma once
// Evaluation metrics. The detection AP algorithm matches training/detection/det_metrics.py.
#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace idi::metrics {

float iou(const cv::Rect2f& a, const cv::Rect2f& b);

// Greedy NMS; returns kept indices in descending score order.
std::vector<int> nms(const std::vector<cv::Rect2f>& boxes, const std::vector<float>& scores, float iou_threshold);

// COCO-style 101-point interpolated AP from cumulative recall/precision (recall ascending).
double average_precision(const std::vector<double>& recall, const std::vector<double>& precision);

struct PredBox { cv::Rect2f box; float score; int cls; };
struct GtBox { cv::Rect2f box; int cls; };

struct DetectionScores {
    double map50 = 0, map50_95 = 0, precision_at_conf = 0, recall_at_conf = 0;
    std::vector<double> per_class_ap50;   // NaN for classes absent from the ground truth
};
DetectionScores evaluate_detections(const std::vector<std::vector<PredBox>>& preds,
                                    const std::vector<std::vector<GtBox>>& gts, int num_classes,
                                    float conf_for_pr = 0.25f);

struct ClassificationScores {
    double accuracy = 0, macro_precision = 0, macro_recall = 0, macro_f1 = 0;
    std::vector<double> precision, recall, f1;
};
ClassificationScores classification_scores(const std::vector<std::vector<int>>& confusion);

struct SegmentationAccumulator {
    double intersection = 0, union_ = 0, pred = 0, truth = 0;
    void add(const cv::Mat& pred_mask, const cv::Mat& truth_mask);   // CV_8U, nonzero = defect
    double iou() const { return union_ > 0 ? intersection / union_ : 1.0; }
    double dice() const { return pred + truth > 0 ? 2 * intersection / (pred + truth) : 1.0; }
};

}  // namespace idi::metrics
