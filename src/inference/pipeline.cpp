#include "idi/pipeline.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <sstream>

namespace idi {

const char* to_string(Verdict v) {
    switch (v) {
        case Verdict::Pass: return "PASS";
        case Verdict::Review: return "REVIEW";
        case Verdict::Fail: return "FAIL";
        default: return "ERROR";
    }
}

float InspectionResult::top_confidence() const {
    float top = 0.f;
    for (const auto& d : detections) top = std::max(top, d.confidence);
    return top;
}

std::string now_iso8601() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    std::ostringstream s;
    s << std::put_time(&tm, "%Y-%m-%dT%H:%M:%S");
    return s.str();
}

cv::Scalar class_color(int id) {
    static const cv::Scalar palette[] = {{208, 224, 64}, {80, 170, 255}, {255, 160, 90}, {120, 230, 120},
                                         {200, 120, 255}, {90, 210, 255}, {255, 255, 120}, {160, 160, 255}};
    return palette[(id < 0 ? 0 : id) % 8];
}

InspectionPipeline::InspectionPipeline(AppConfig cfg) : config_(std::move(cfg)) {
    const auto& rt = config_.runtime;
    detector_ = std::make_unique<YoloDetector>(config_.resolve(config_.detector.model), config_.classes, rt.device, rt.threads);
    if (config_.classifier.enabled && !config_.classifier.model.empty())
        classifier_ = std::make_unique<DefectClassifier>(config_.resolve(config_.classifier.model), config_.classes, rt.device, rt.threads);
    if (config_.segmenter.enabled && !config_.segmenter.model.empty())
        segmenter_ = std::make_unique<DefectSegmenter>(config_.resolve(config_.segmenter.model), rt.device, rt.threads);
}

InspectionResult InspectionPipeline::inspect_file(const std::string& path) {
    InspectionResult r;
    r.image_path = path;
    r.timestamp = now_iso8601();
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        r.error = "File not found: " + path;
        return r;
    }
    cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
    if (img.empty()) {
        r.error = "Unsupported or corrupt image file: " + path;
        return r;
    }
    return inspect(img, path);
}

InspectionResult InspectionPipeline::inspect(const cv::Mat& bgr, const std::string& source) {
    using clock = std::chrono::steady_clock;
    auto ms = [](clock::time_point a, clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    InspectionResult r;
    r.image_path = source;
    r.timestamp = now_iso8601();
    r.image_size = bgr.size();
    try {
        if (bgr.empty()) throw std::invalid_argument("Empty image");
        if (bgr.cols < 16 || bgr.rows < 16) throw std::invalid_argument("Image is too small (minimum 16x16 pixels)");
        const auto t0 = clock::now();
        r.detections = detector_->detect(bgr, config_.detector.confidence_threshold, config_.detector.nms_threshold);
        const auto t1 = clock::now();
        if (classifier_) r.classification = classifier_->classify(bgr);
        const auto t2 = clock::now();
        if (segmenter_) r.segmentation = segmenter_->segment(bgr, config_.segmenter.pixel_threshold, config_.segmenter.min_region_area,
                                                                config_.segmenter.decision_threshold);
        const auto t3 = clock::now();
        r.timing = {ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t0, t3)};
        r.verdict = decide(r, r.verdict_reason);
    } catch (const std::exception& e) {
        r.error = e.what();
        r.verdict = Verdict::Error;
        r.verdict_reason = r.error;
    }
    return r;
}

Verdict InspectionPipeline::decide(const InspectionResult& r, std::string& reason) const {
    const auto& p = config_.policy;
    char buf[256];
    const Detection* top = nullptr;
    const bool use_det = p.decision_source != "segmentation", use_seg = p.decision_source != "detection";
    if (use_det)
        for (const auto& d : r.detections) if (!top || d.confidence > top->confidence) top = &d;
    if (top && top->confidence >= p.fail_confidence) {
        std::snprintf(buf, sizeof buf, "Detection '%s' at %.1f%% >= fail threshold %.0f%%", top->label.c_str(),
                      100.0 * top->confidence, 100.0 * p.fail_confidence);
        reason = buf;
        return Verdict::Fail;
    }
    if (use_seg && r.segmentation && r.segmentation->decision_area_fraction >= p.fail_area_fraction) {
        std::snprintf(buf, sizeof buf, "Confident defect area %.2f%% (p >= %.2f) >= limit %.2f%%",
                      100.0 * r.segmentation->decision_area_fraction, config_.segmenter.decision_threshold, 100.0 * p.fail_area_fraction);
        reason = buf;
        return Verdict::Fail;
    }
    if (top && top->confidence >= p.review_confidence) {
        std::snprintf(buf, sizeof buf, "Low-confidence detection '%s' at %.1f%% requires operator review", top->label.c_str(),
                      100.0 * top->confidence);
        reason = buf;
        return Verdict::Review;
    }
    reason = p.decision_source == "segmentation" ? "Confident defect area below the limit (segmentation-only policy)"
             : p.decision_source == "detection" ? "No detection above the review threshold (detection-only policy)"
                                                 : "No detection above the review threshold and defect area below the limit";
    return Verdict::Pass;
}

cv::Mat InspectionPipeline::render(const cv::Mat& bgr_in, const InspectionResult& r, const RenderOptions& opt) const {
    if (bgr_in.empty()) return {};
    cv::Mat bgr;
    if (bgr_in.channels() == 1) cv::cvtColor(bgr_in, bgr, cv::COLOR_GRAY2BGR); else bgr = bgr_in.clone();
    // Small images (e.g. NEU 200x200) are upscaled so labels stay legible; boxes are scaled accordingly.
    const double f = std::max(1.0, 640.0 / std::min(bgr.cols, bgr.rows) * (std::max(bgr.cols, bgr.rows) > 1000 ? 0.5 : 1.0));
    cv::Mat canvas;
    if (f > 1.0) cv::resize(bgr, canvas, cv::Size(), f, f, cv::INTER_LINEAR); else canvas = bgr;
    const double s = std::max(0.5, std::min(canvas.cols, canvas.rows) / 640.0);
    const int thick = std::max(2, static_cast<int>(std::round(2 * s)));

    if (opt.segmentation && r.segmentation && !r.segmentation->mask.empty()) {
        cv::Mat mask;
        cv::resize(r.segmentation->mask, mask, canvas.size(), 0, 0, cv::INTER_NEAREST);
        cv::Mat overlay = canvas.clone();
        overlay.setTo(cv::Scalar(80, 40, 255), mask);
        cv::addWeighted(overlay, 0.45, canvas, 0.55, 0, canvas);
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        cv::drawContours(canvas, contours, -1, cv::Scalar(60, 60, 255), std::max(1, thick / 2));
    }
    if (opt.boxes) {
        for (const auto& d : r.detections) {
            const cv::Rect box(cv::Point(static_cast<int>(d.box.x * f), static_cast<int>(d.box.y * f)),
                               cv::Point(static_cast<int>((d.box.x + d.box.width) * f), static_cast<int>((d.box.y + d.box.height) * f)));
            const cv::Scalar c = class_color(d.class_id);
            cv::rectangle(canvas, box, c, thick, cv::LINE_AA);
            if (!opt.labels) continue;
            char text[128];
            std::snprintf(text, sizeof text, "#%d %s %.0f%%", d.id, d.label.c_str(), 100.0 * d.confidence);
            int base = 0;
            const double fs = 0.62 * s;
            const cv::Size ts = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, fs, std::max(1, thick / 2), &base);
            int y = box.y - 4 >= ts.height + 4 ? box.y - 4 : box.y + ts.height + 6;
            const int x = std::clamp(box.x, 0, std::max(0, canvas.cols - ts.width - 6));
            cv::rectangle(canvas, cv::Rect(x, y - ts.height - 4, ts.width + 6, ts.height + base + 6), c, cv::FILLED);
            cv::putText(canvas, text, cv::Point(x + 3, y), cv::FONT_HERSHEY_SIMPLEX, fs, cv::Scalar(20, 20, 20),
                        std::max(1, thick / 2), cv::LINE_AA);
        }
    }
    if (opt.banner) {
        const int h = static_cast<int>(44 * s);
        cv::Mat band(h, canvas.cols, CV_8UC3, cv::Scalar(37, 27, 16));
        const cv::Scalar vc = r.verdict == Verdict::Pass ? cv::Scalar(120, 200, 60)
                              : r.verdict == Verdict::Review ? cv::Scalar(40, 180, 250) : cv::Scalar(70, 70, 235);
        char text[256];
        std::snprintf(text, sizeof text, "%s  |  %zu detection(s)  |  top %.0f%%%s%s  |  %.1f ms", to_string(r.verdict),
                      r.detections.size(), 100.0 * r.top_confidence(), r.classification ? "  |  class: " : "",
                      r.classification ? r.classification->label.c_str() : "", r.timing.total_ms);
        // Shrink the font until the summary fits the image width (small images used to clip the class name).
        double fs = 0.72 * s;
        int base = 0;
        const int tt = std::max(2, thick / 2);
        while (fs > 0.3 && cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, fs, tt, &base).width > canvas.cols - static_cast<int>(20 * s))
            fs *= 0.92;
        cv::putText(band, text, cv::Point(static_cast<int>(10 * s), static_cast<int>(30 * s)), cv::FONT_HERSHEY_SIMPLEX, fs, vc, tt,
                    cv::LINE_AA);
        cv::vconcat(band, canvas, canvas);
    }
    return canvas;
}

}  // namespace idi
