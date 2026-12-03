// Unit tests for configuration loading/saving and JSON/CSV report generation.
#include "idi/config.hpp"
#include "idi/report.hpp"
#include "test_framework.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;
using namespace idi;

static InspectionResult sample() {
    InspectionResult r;
    r.image_path = "dir/with,comma \"q\".jpg";
    r.timestamp = "2026-11-20T10:00:00";
    r.image_size = {200, 200};
    r.verdict = Verdict::Fail;
    r.verdict_reason = "Detection 'scratches' at 91.0%";
    r.detections.push_back({1, 5, "scratches", 0.91f, {10, 20, 30, 40}});
    r.detections.push_back({2, 1, "inclusion", 0.40f, {50, 60, 5, 6}});
    Classification c;
    c.class_id = 5; c.label = "scratches"; c.confidence = 0.8f; c.probabilities = {0.04f, 0.04f, 0.04f, 0.04f, 0.04f, 0.8f};
    r.classification = c;
    SegmentationResult s;
    s.defect_area_fraction = 0.0123;
    s.regions.push_back({1, {1, 2, 3, 4}, 12});
    r.segmentation = s;
    r.timing = {5, 2, 7, 14};
    return r;
}

TEST_CASE("json escaping of quotes, backslashes and control characters") {
    CHECK(json_escape("a\"b\\c\n\t") == "a\\\"b\\\\c\\n\\t");
    CHECK(json_escape(std::string(1, '\x01')) == "\\u0001");
}

TEST_CASE("csv escaping quotes fields with separators") {
    CHECK(csv_escape("plain") == "plain");
    CHECK(csv_escape("a,b") == "\"a,b\"");
    CHECK(csv_escape("say \"hi\"") == "\"say \"\"hi\"\"\"");
}

TEST_CASE("to_json contains detections, classification, segmentation and verdict") {
    const std::string j = to_json(sample(), "out.png", {"crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"});
    CHECK(j.front() == '{' && j.back() == '}');
    CHECK(j.find("\"verdict\":\"FAIL\"") != std::string::npos);
    CHECK(j.find("\"label\":\"scratches\",\"confidence\":0.9100") != std::string::npos);
    CHECK(j.find("\"rolled-in_scale\":0.0400") != std::string::npos);
    CHECK(j.find("\"defect_area_fraction\":0.012300") != std::string::npos);
    CHECK(j.find("\"annotated_image\":\"out.png\"") != std::string::npos);
    CHECK(j.find("with,comma \\\"q\\\".jpg") != std::string::npos);
}

TEST_CASE("to_csv writes one row per detection with a constant column count") {
    InspectionResult empty = sample();
    empty.detections.clear();
    const std::string csv = to_csv({sample(), empty});
    std::istringstream in(csv);
    std::string line;
    std::vector<std::string> lines;
    while (std::getline(in, line)) lines.push_back(line);
    CHECK(lines.size() == 4);   // header + 2 detections + 1 empty-result row
    auto columns = [](const std::string& l) {
        int n = 1; bool q = false;
        for (char c : l) { if (c == '"') q = !q; else if (c == ',' && !q) ++n; }
        return n;
    };
    for (const auto& l : lines) CHECK(columns(l) == 16);
    CHECK(lines[1].find("scratches,0.9100,10.0,20.0,30.0,40.0") != std::string::npos);
}

TEST_CASE("history appends one JSON object per line") {
    const fs::path dir = fs::temp_directory_path() / "idi_test_history";
    fs::remove_all(dir);
    const std::string p = (dir / "h.jsonl").string();
    CHECK(append_history(p, sample(), "a.png"));
    CHECK(append_history(p, sample(), "b.png"));
    std::ifstream f(p);
    int n = 0;
    std::string l;
    while (std::getline(f, l)) { ++n; CHECK(l.front() == '{'); }
    CHECK(n == 2);
    fs::remove_all(dir);
}

TEST_CASE("config load/save round trip and validation") {
    const fs::path dir = fs::temp_directory_path() / "idi_test_cfg" / "configs";
    fs::remove_all(dir.parent_path());
    fs::create_directories(dir);
    const std::string p = (dir / "app_config.yaml").string();
    {
        std::ofstream f(p);
        f << "%YAML:1.0\n---\nproject_root: \"..\"\nclasses: [ a, b ]\ndetector:\n   model: \"m/det.onnx\"\n   confidence_threshold: 0.3\n"
             "policy:\n   fail_confidence: 0.7\nruntime:\n   device: \"cpu\"\n   threads: 2\n";
    }
    AppConfig c = AppConfig::load(p);
    CHECK(c.classes.size() == 2);
    CHECK_NEAR(c.detector.confidence_threshold, 0.3, 1e-6);
    CHECK_NEAR(c.policy.fail_confidence, 0.7, 1e-6);
    CHECK(c.resolve("m/det.onnx") == (dir.parent_path() / "m" / "det.onnx").lexically_normal().string());
    CHECK(find_default_config({(dir.parent_path() / "m").string()}).empty() ||
          find_default_config({dir.parent_path().string()}) == fs::path(p).lexically_normal().string());
    c.detector.nms_threshold = 0.33f;
    const std::string p2 = (dir / "saved.yaml").string();
    c.save(p2);
    AppConfig c2 = AppConfig::load(p2);
    CHECK_NEAR(c2.detector.nms_threshold, 0.33, 1e-6);
    CHECK(c2.project_root == c.project_root);
    CHECK(c2.classes == c.classes);
    {
        std::ofstream f(p);
        f << "%YAML:1.0\n---\nclasses: [ a ]\ndetector:\n   model: \"x.onnx\"\n   confidence_threshold: 1.5\n";
    }
    CHECK_THROWS(AppConfig::load(p));
    CHECK_THROWS(AppConfig::load((dir / "missing.yaml").string()));
    fs::remove_all(dir.parent_path());
}

TEST_MAIN()
