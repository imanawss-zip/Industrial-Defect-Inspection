// Unit tests for detection/classification/segmentation metrics, NMS and letterbox geometry.
#include "idi/metrics.hpp"
#include "idi/models.hpp"
#include "test_framework.hpp"

#include <opencv2/imgproc.hpp>

#include <limits>

using namespace idi;

TEST_CASE("iou: identical, disjoint, half-overlap") {
    CHECK_NEAR(metrics::iou({0, 0, 10, 10}, {0, 0, 10, 10}), 1.0, 1e-6);
    CHECK_NEAR(metrics::iou({0, 0, 10, 10}, {20, 20, 5, 5}), 0.0, 1e-6);
    CHECK_NEAR(metrics::iou({0, 0, 10, 10}, {5, 0, 10, 10}), 50.0 / 150.0, 1e-6);
}

TEST_CASE("nms keeps highest score and suppresses overlaps only") {
    std::vector<cv::Rect2f> b = {{0, 0, 10, 10}, {1, 1, 10, 10}, {50, 50, 10, 10}};
    std::vector<float> s = {0.6f, 0.9f, 0.5f};
    const auto keep = metrics::nms(b, s, 0.5f);
    CHECK(keep.size() == 2);
    CHECK(keep[0] == 1);
    CHECK(keep[1] == 2);
    CHECK(metrics::nms(b, s, 0.99f).size() == 3);
    CHECK_THROWS(metrics::nms(b, {0.1f}, 0.5f));
}

TEST_CASE("average precision matches the Python reference (det_metrics.py self-test, COCO 101-point)") {
    using metrics::GtBox;
    using metrics::PredBox;
    std::vector<std::vector<GtBox>> g = {{{{0, 0, 10, 10}, 0}}};
    std::vector<std::vector<PredBox>> p1 = {{{{0, 0, 10, 10}, 0.9f, 0}, {{50, 50, 10, 10}, 0.3f, 0}}};
    CHECK_NEAR(metrics::evaluate_detections(p1, g, 1).map50, 1.0, 1e-9);
    std::vector<std::vector<PredBox>> p2 = {{{{50, 50, 10, 10}, 0.9f, 0}, {{0, 0, 10, 10}, 0.3f, 0}}};
    CHECK_NEAR(metrics::evaluate_detections(p2, g, 1).map50, 0.5, 1e-9);   // FP ranked first
}

TEST_CASE("mAP50-95 decreases for a loosely localised box; absent classes ignored") {
    using metrics::GtBox;
    using metrics::PredBox;
    std::vector<std::vector<GtBox>> g = {{{{0, 0, 100, 100}, 1}}};
    std::vector<std::vector<PredBox>> p = {{{{0, 0, 100, 140}, 0.8f, 1}}};   // IoU = 0.714
    const auto s = metrics::evaluate_detections(p, g, 3);
    CHECK_NEAR(s.map50, 1.0, 1e-9);
    CHECK_NEAR(s.map50_95, 0.5, 1e-9);   // hits at t = 0.50..0.70 (5 of 10 thresholds)
    CHECK(std::isnan(s.per_class_ap50[0]));
    CHECK_NEAR(s.precision_at_conf, 1.0, 1e-9);
    CHECK_NEAR(s.recall_at_conf, 1.0, 1e-9);
}

TEST_CASE("classification scores from a confusion matrix") {
    const auto s = metrics::classification_scores({{8, 2}, {1, 9}});
    CHECK_NEAR(s.accuracy, 0.85, 1e-12);
    CHECK_NEAR(s.precision[0], 8.0 / 9.0, 1e-12);
    CHECK_NEAR(s.recall[1], 0.9, 1e-12);
    CHECK_NEAR(s.macro_f1, 0.5 * (2 * (8.0 / 9) * 0.8 / (8.0 / 9 + 0.8) + 2 * (9.0 / 11) * 0.9 / (9.0 / 11 + 0.9)), 1e-12);
    CHECK_THROWS(metrics::classification_scores({{1, 2}, {3}}));
}

TEST_CASE("segmentation IoU and Dice accumulate pixel counts") {
    cv::Mat a = cv::Mat::zeros(10, 10, CV_8U), b = cv::Mat::zeros(10, 10, CV_8U);
    a(cv::Rect(0, 0, 4, 5)).setTo(255);   // 20 px
    b(cv::Rect(2, 0, 4, 5)).setTo(1);     // 20 px, overlap 10
    metrics::SegmentationAccumulator acc;
    acc.add(a, b);
    CHECK_NEAR(acc.iou(), 10.0 / 30.0, 1e-12);
    CHECK_NEAR(acc.dice(), 20.0 / 40.0, 1e-12);
    metrics::SegmentationAccumulator empty;
    CHECK_NEAR(empty.iou(), 1.0, 1e-12);
    CHECK_THROWS(acc.add(a, cv::Mat::zeros(5, 5, CV_8U)));
}

TEST_CASE("letterbox geometry round-trips boxes for non-square images") {
    cv::Mat img(256, 512, CV_8UC3, cv::Scalar(10, 20, 30));
    Letterbox lb;
    const cv::Mat out = letterbox(img, 320, lb);
    CHECK(out.rows == 320 && out.cols == 320);
    CHECK_NEAR(lb.scale, 0.625, 1e-6);
    CHECK(lb.pad_x == 0 && lb.pad_y == 80);
    CHECK(out.at<cv::Vec3b>(10, 10) == cv::Vec3b(114, 114, 114));    // padding
    CHECK(out.at<cv::Vec3b>(160, 160) == cv::Vec3b(10, 20, 30));     // content
    const cv::Rect2f orig(100, 50, 40, 20);
    const cv::Rect2f net(orig.x * lb.scale + lb.pad_x, orig.y * lb.scale + lb.pad_y, orig.width * lb.scale, orig.height * lb.scale);
    const cv::Rect2f back = lb.to_original(net, img.size());
    CHECK_NEAR(back.x, 100, 1e-3);
    CHECK_NEAR(back.y, 50, 1e-3);
    CHECK_NEAR(back.width, 40, 1e-3);
    CHECK_NEAR(back.height, 20, 1e-3);
    const cv::Rect2f clipped = lb.to_original({-50, -50, 1000, 1000}, img.size());
    CHECK(clipped.x == 0 && clipped.y == 0 && clipped.width == 512 && clipped.height == 256);
}

TEST_MAIN()
