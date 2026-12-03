#include "idi/config.hpp"

#include <opencv2/core.hpp>

#include <filesystem>
#include <stdexcept>

namespace fs = std::filesystem;

namespace idi {

std::string AppConfig::resolve(const std::string& p) const {
    if (p.empty()) return p;
    const fs::path path(p);
    if (path.is_absolute()) return path.lexically_normal().string();
    return (fs::path(project_root) / path).lexically_normal().string();
}

template <typename T>
static void read(const cv::FileNode& n, const char* key, T& out) {
    const cv::FileNode v = n[key];
    if (!v.empty()) v >> out;
}
static void read_bool(const cv::FileNode& n, const char* key, bool& out) {
    const cv::FileNode v = n[key];
    if (!v.empty()) out = static_cast<int>(v) != 0;
}

AppConfig AppConfig::load(const std::string& path) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) throw std::runtime_error("Configuration file not found: " + path);
    cv::FileStorage fsr;
    try {
        fsr.open(path, cv::FileStorage::READ | cv::FileStorage::FORMAT_YAML);
    } catch (const cv::Exception& e) {
        throw std::runtime_error("Cannot parse configuration '" + path + "': " + e.what());
    }
    if (!fsr.isOpened()) throw std::runtime_error("Cannot open configuration: " + path);
    AppConfig c;
    c.config_path = fs::absolute(path).lexically_normal().string();
    const fs::path cfg_dir = fs::path(c.config_path).parent_path();
    std::string root = "..";
    read(fsr.root(), "project_root", root);
    c.project_root = fs::path(root).is_absolute() ? root : (cfg_dir / root).lexically_normal().string();

    const cv::FileNode classes = fsr["classes"];
    if (classes.type() != cv::FileNode::SEQ || classes.size() == 0) throw std::runtime_error("Configuration needs a non-empty 'classes' list");
    for (const auto& n : classes) c.classes.push_back(static_cast<std::string>(n));

    const cv::FileNode d = fsr["detector"];
    if (d.empty()) throw std::runtime_error("Configuration needs a 'detector' section");
    read(d, "model", c.detector.model);
    read(d, "confidence_threshold", c.detector.confidence_threshold);
    read(d, "nms_threshold", c.detector.nms_threshold);
    read(d, "version", c.detector.version);
    if (c.detector.model.empty()) throw std::runtime_error("detector.model is required");

    const cv::FileNode k = fsr["classifier"];
    read_bool(k, "enabled", c.classifier.enabled);
    read(k, "model", c.classifier.model);
    read(k, "version", c.classifier.version);

    const cv::FileNode s = fsr["segmenter"];
    read_bool(s, "enabled", c.segmenter.enabled);
    read(s, "model", c.segmenter.model);
    read(s, "pixel_threshold", c.segmenter.pixel_threshold);
    read(s, "min_region_area", c.segmenter.min_region_area);
    read(s, "decision_threshold", c.segmenter.decision_threshold);
    read(s, "version", c.segmenter.version);

    const cv::FileNode p = fsr["policy"];
    read(p, "fail_confidence", c.policy.fail_confidence);
    read(p, "review_confidence", c.policy.review_confidence);
    read(p, "fail_area_fraction", c.policy.fail_area_fraction);
    read(p, "decision_source", c.policy.decision_source);

    const cv::FileNode r = fsr["runtime"];
    read(r, "device", c.runtime.device);
    read(r, "threads", c.runtime.threads);

    const cv::FileNode io = fsr["paths"];
    read(io, "output_dir", c.output_dir);
    read(io, "input_dir", c.input_dir);
    read(io, "evaluation_dir", c.evaluation_dir);

    auto in01 = [](float v) { return v >= 0.f && v <= 1.f; };
    if (!in01(c.detector.confidence_threshold) || !in01(c.detector.nms_threshold) || !in01(c.policy.fail_confidence) ||
        !in01(c.policy.review_confidence) || !in01(c.segmenter.pixel_threshold) || !in01(c.segmenter.decision_threshold))
        throw std::runtime_error("Thresholds must lie in [0, 1]");
    if (c.policy.decision_source != "combined" && c.policy.decision_source != "segmentation" && c.policy.decision_source != "detection")
        throw std::runtime_error("policy.decision_source must be combined, segmentation or detection");
    if (c.runtime.device != "cpu" && c.runtime.device != "cuda") throw std::runtime_error("runtime.device must be 'cpu' or 'cuda'");
    return c;
}

void AppConfig::save(const std::string& path) const {
    cv::FileStorage f(path, cv::FileStorage::WRITE | cv::FileStorage::FORMAT_YAML);
    if (!f.isOpened()) throw std::runtime_error("Cannot write configuration: " + path);
    f.writeComment("Industrial Surface Defect Inspection Platform - application configuration");
    f.writeComment("Relative paths are resolved against project_root (relative to this file's directory).");
    const fs::path cfg_dir = fs::absolute(path).parent_path();
    f << "project_root" << fs::relative(project_root, cfg_dir).generic_string();
    f << "classes" << "[";
    for (const auto& c : classes) f << c;
    f << "]";
    f << "detector" << "{" << "model" << detector.model << "confidence_threshold" << detector.confidence_threshold
      << "nms_threshold" << detector.nms_threshold << "version" << detector.version << "}";
    f << "classifier" << "{" << "enabled" << static_cast<int>(classifier.enabled) << "model" << classifier.model
      << "version" << classifier.version << "}";
    f << "segmenter" << "{" << "enabled" << static_cast<int>(segmenter.enabled) << "model" << segmenter.model
      << "pixel_threshold" << segmenter.pixel_threshold << "min_region_area" << segmenter.min_region_area << "decision_threshold" << segmenter.decision_threshold
      << "version" << segmenter.version << "}";
    f << "policy" << "{" << "fail_confidence" << policy.fail_confidence << "review_confidence" << policy.review_confidence
      << "fail_area_fraction" << policy.fail_area_fraction << "decision_source" << policy.decision_source << "}";
    f << "runtime" << "{" << "device" << runtime.device << "threads" << runtime.threads << "}";
    f << "paths" << "{" << "output_dir" << output_dir << "input_dir" << input_dir << "evaluation_dir" << evaluation_dir << "}";
}

std::string find_default_config(const std::vector<std::string>& start_dirs) {
    for (const auto& start : start_dirs) {
        std::error_code ec;
        fs::path dir = fs::absolute(start, ec);
        for (int i = 0; i < 6 && !dir.empty(); ++i) {
            const fs::path candidate = dir / "configs" / "app_config.yaml";
            if (fs::is_regular_file(candidate, ec)) return candidate.lexically_normal().string();
            if (dir == dir.parent_path()) break;
            dir = dir.parent_path();
        }
    }
    return {};
}

}  // namespace idi
