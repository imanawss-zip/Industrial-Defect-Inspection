// Headless inspection CLI: inspects one image or every image in a folder and writes
// annotated images, a JSON report per image and one CSV summary.
//   idi_inspect [--config configs/app_config.yaml] --input <image|folder> [--out <dir>] [--no-history]
#include "idi/config.hpp"
#include "idi/pipeline.hpp"
#include "idi/report.hpp"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <set>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    std::string config, input, out;
    bool history = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::cerr << "Missing value for " << a << "\n"; std::exit(2); } return argv[++i]; };
        if (a == "--config") config = next();
        else if (a == "--input") input = next();
        else if (a == "--out") out = next();
        else if (a == "--no-history") history = false;
        else if (a == "-h" || a == "--help") {
            std::cout << "Usage: idi_inspect [--config app_config.yaml] --input <image|folder> [--out dir] [--no-history]\n";
            return 0;
        } else { std::cerr << "Unknown argument: " << a << "\n"; return 2; }
    }
    if (input.empty()) { std::cerr << "--input is required (see --help)\n"; return 2; }
    if (config.empty()) config = idi::find_default_config({fs::current_path().string(), fs::path(argv[0]).parent_path().string()});
    try {
        idi::AppConfig cfg = idi::AppConfig::load(config);
        if (out.empty()) out = cfg.resolve(cfg.output_dir);
        fs::create_directories(fs::path(out) / "annotated");
        fs::create_directories(fs::path(out) / "reports");
        idi::InspectionPipeline pipeline(cfg);
        std::cerr << "Loaded models on " << pipeline.detector().model().provider() << "\n";

        std::vector<std::string> files;
        const std::set<std::string> exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"};
        if (fs::is_directory(input)) {
            for (const auto& e : fs::directory_iterator(input)) {
                std::string ext = e.path().extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
                if (e.is_regular_file() && exts.count(ext)) files.push_back(e.path().string());
            }
            std::sort(files.begin(), files.end());
        } else {
            files.push_back(input);
        }
        std::vector<idi::InspectionResult> results;
        int failures = 0;
        for (const auto& f : files) {
            idi::InspectionResult r = pipeline.inspect_file(f);
            std::string annotated;
            if (r.ok()) {
                const cv::Mat img = cv::imread(f, cv::IMREAD_COLOR);
                annotated = (fs::path(out) / "annotated" / (fs::path(f).stem().string() + "_annotated.png")).string();
                cv::imwrite(annotated, pipeline.render(img, r));
            } else {
                ++failures;
            }
            idi::write_text_file((fs::path(out) / "reports" / (fs::path(f).stem().string() + ".json")).string(),
                                 idi::to_json(r, annotated, cfg.classes));
            if (history) idi::append_history((fs::path(out) / "history.jsonl").string(), r, annotated);
            std::cout << idi::to_string(r.verdict) << "\t" << r.detections.size() << " det\t" << r.timing.total_ms << " ms\t" << f;
            if (!r.ok()) std::cout << "\t" << r.error;
            if (r.classification) std::cout << "\tclass=" << r.classification->label;
            std::cout << "\n";
            results.push_back(std::move(r));
        }
        idi::write_text_file((fs::path(out) / "inspection_summary.csv").string(), idi::to_csv(results));
        std::cerr << "Wrote reports to " << out << "\n";
        return failures == static_cast<int>(files.size()) && !files.empty() ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
