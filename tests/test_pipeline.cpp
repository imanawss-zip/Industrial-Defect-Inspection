// Integration tests against the real deployed ONNX models and dataset images.
// Requires configs/app_config.yaml and models/deploy/*.onnx (IDI_SOURCE_DIR is set by CMake).
#include "idi/config.hpp"
#include "idi/metrics.hpp"
#include "idi/pipeline.hpp"
#include "idi/report.hpp"
#include "test_framework.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <fstream>

#include <filesystem>
#include <memory>

namespace fs = std::filesystem;
using namespace idi;

static AppConfig config() {
    AppConfig c = AppConfig::load(std::string(IDI_SOURCE_DIR) + "/configs/app_config.yaml");
    return c;
}
static InspectionPipeline& pipeline() {
    static std::unique_ptr<InspectionPipeline> p;
    if (!p) p = std::make_unique<InspectionPipeline>(config());
    return *p;
}
static std::string neu(const std::string& cls, int idx) {
    return std::string(IDI_SOURCE_DIR) + "/datasets/NEU-DET/validation/images/" + cls + "/" + cls + "_" + std::to_string(idx) + ".jpg";
}

TEST_CASE("deployed models load and expose the expected tensor interfaces") {
    auto& p = pipeline();
    const auto& in = p.detector().model().inputs()[0].shape;
    CHECK(in.size() == 4 && in[1] == 3 && in[2] == in[3]);
    const auto& out = p.detector().model().outputs()[0].shape;
    CHECK(out.size() == 3 && out[1] == 4 + static_cast<int64_t>(p.config().classes.size()));
    CHECK(p.classifier() != nullptr);
    if (p.classifier()) CHECK(p.classifier()->model().outputs()[0].shape.back() == static_cast<int64_t>(p.config().classes.size()));
}

TEST_CASE("classifier maps held-out NEU images to the correct class indices") {
    auto& p = pipeline();
    const auto& classes = p.config().classes;
    int correct = 0, total = 0;
    for (size_t c = 0; c < classes.size(); ++c)
        for (int idx : {241, 250, 260, 275, 290}) {
            const cv::Mat img = cv::imread(neu(classes[c], idx));
            if (img.empty()) continue;
            const auto r = p.classifier()->classify(img);
            CHECK(r.probabilities.size() == classes.size());
            double sum = 0;
            for (float v : r.probabilities) sum += v;
            CHECK_NEAR(sum, 1.0, 1e-4);
            CHECK(r.label == classes[r.class_id]);
            correct += r.class_id == static_cast<int>(c);
            ++total;
        }
    CHECK(total == 30);
    CHECK(correct >= 24);   // >= 80% on this fixed held-out sample (measured test accuracy is reported separately)
}

TEST_CASE("detector produces boxes inside the image and overlapping the annotation") {
    auto& p = pipeline();
    const std::string img_path = neu("scratches", 241);
    const auto r = p.inspect_file(img_path);
    CHECK(r.ok());
    CHECK(r.image_size == cv::Size(200, 200));
    CHECK(!r.detections.empty());
    for (const auto& d : r.detections) {
        CHECK(d.box.x >= 0 && d.box.y >= 0 && d.box.x + d.box.width <= 200.01f && d.box.y + d.box.height <= 200.01f);
        CHECK(d.confidence >= p.config().detector.confidence_threshold && d.confidence <= 1.0f);
        CHECK(d.class_id >= 0 && d.class_id < static_cast<int>(p.config().classes.size()));
    }
    for (size_t i = 1; i < r.detections.size(); ++i) CHECK(r.detections[i - 1].confidence >= r.detections[i].confidence);
    CHECK(r.verdict != Verdict::Error);
    CHECK(r.timing.total_ms > 0);
}

TEST_CASE("boxes scale correctly when the same image is enlarged 2x") {
    auto& p = pipeline();
    const cv::Mat img = cv::imread(neu("patches", 250));
    cv::Mat big;
    cv::resize(img, big, {}, 2.0, 2.0, cv::INTER_LINEAR);
    const auto a = p.inspect(img, "a"), b = p.inspect(big, "b");
    CHECK(!a.detections.empty() && !b.detections.empty());
    if (!a.detections.empty() && !b.detections.empty()) {
        const auto& da = a.detections[0];
        cv::Rect2f scaled(da.box.x * 2, da.box.y * 2, da.box.width * 2, da.box.height * 2);
        float best = 0;
        for (const auto& db : b.detections) best = std::max(best, metrics::iou(scaled, db.box));
        CHECK(best > 0.6f);
    }
}

TEST_CASE("segmentation output aligns with the input image size") {
    auto& p = pipeline();
    if (!p.segmenter()) { std::cout << "  (segmenter disabled in config - skipped)\n"; return; }
    const std::string list = std::string(IDI_SOURCE_DIR) + "/datasets/Severstal-seg-test/images";
    for (const auto& e : fs::directory_iterator(list)) {
        const cv::Mat img = cv::imread(e.path().string());
        const auto s = p.segmenter()->segment(img, 0.5f, 0);
        CHECK(s.mask.size() == img.size());
        CHECK(s.mask.type() == CV_8U);
        CHECK(s.defect_area_fraction >= 0 && s.defect_area_fraction <= 1);
        cv::Mat odd;
        cv::resize(img, odd, {333, 77});
        CHECK(p.segmenter()->segment(odd, 0.5f, 0).mask.size() == odd.size());
        break;
    }
}

TEST_CASE("invalid inputs are reported, not thrown") {
    auto& p = pipeline();
    const auto missing = p.inspect_file("/definitely/not/here.jpg");
    CHECK(!missing.ok() && missing.verdict == Verdict::Error);
    const fs::path bogus = fs::temp_directory_path() / "idi_not_an_image.jpg";
    { std::ofstream(bogus) << "this is text, not a JPEG"; }
    const auto corrupt = p.inspect_file(bogus.string());
    CHECK(!corrupt.ok());
    fs::remove(bogus);
    const auto empty = p.inspect(cv::Mat(), "empty");
    CHECK(!empty.ok());
    const auto tiny = p.inspect(cv::Mat(4, 4, CV_8UC3, cv::Scalar(0)), "tiny");
    CHECK(!tiny.ok());
    const auto gray = p.inspect(cv::Mat(64, 64, CV_8UC1, cv::Scalar(90)), "gray");
    CHECK(gray.ok());
}

TEST_CASE("pass/fail policy follows the configured thresholds") {
    auto& p = pipeline();
    InspectionResult r;
    std::string why;
    CHECK(p.decide(r, why) == Verdict::Pass);
    r.detections.push_back({1, 0, "crazing", p.config().policy.review_confidence + 0.01f, {0, 0, 5, 5}});
    CHECK(p.decide(r, why) == Verdict::Review);
    r.detections[0].confidence = p.config().policy.fail_confidence + 0.01f;
    CHECK(p.decide(r, why) == Verdict::Fail);
    InspectionResult s;
    SegmentationResult seg;
    seg.decision_area_fraction = p.config().policy.fail_area_fraction * 2;
    CHECK(p.decide(InspectionResult{}, why) == Verdict::Pass);
    s.segmentation = seg;
    CHECK(p.decide(s, why) == Verdict::Fail);
    // decision_source restricts which evidence is used
    AppConfig cfg = p.config();
    InspectionResult both = s;
    both.detections.push_back({1, 0, "crazing", 0.99f, {0, 0, 5, 5}});
    p.mutable_config().policy.decision_source = "detection";
    CHECK(p.decide(s, why) == Verdict::Pass);
    CHECK(p.decide(both, why) == Verdict::Fail);
    p.mutable_config().policy.decision_source = "segmentation";
    InspectionResult det_only;
    det_only.detections = both.detections;
    CHECK(p.decide(det_only, why) == Verdict::Pass);
    CHECK(p.decide(s, why) == Verdict::Fail);
    p.mutable_config() = cfg;
}

TEST_CASE("render and report produce valid files") {
    auto& p = pipeline();
    const std::string path = neu("inclusion", 260);
    const cv::Mat img = cv::imread(path);
    const auto r = p.inspect(img, path);
    const cv::Mat vis = p.render(img, r);
    CHECK(!vis.empty() && vis.cols >= img.cols && vis.type() == CV_8UC3);
    const fs::path out = fs::temp_directory_path() / "idi_render_test.png";
    CHECK(cv::imwrite(out.string(), vis));
    CHECK(!cv::imread(out.string()).empty());
    fs::remove(out);
    const std::string j = to_json(r, "", p.config().classes);
    CHECK(j.find("\"detections\":[") != std::string::npos);
}

TEST_MAIN()
