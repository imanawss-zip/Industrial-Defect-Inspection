// End-to-end C++ evaluation of the deployed ONNX models on the held-out test splits.
//   idi_evaluate [--config configs/app_config.yaml] [--out evaluation/cpp] [--quick]
// Produces <out>/cpp_evaluation.json with:
//   classification (accuracy, macro P/R/F1, confusion matrix, misclassified files)
//   detection      (mAP@50, mAP@50-95, P/R at the configured confidence)
//   segmentation   (pixel IoU, Dice, false-reject rate on defect-free images, miss rate)
//   performance    (per-model latency mean/p95, end-to-end FPS, resident/peak memory)
//   robustness     (all of the above under noise, blur, brightness, contrast, JPEG and rotation)
#include "idi/config.hpp"
#include "idi/metrics.hpp"
#include "idi/pipeline.hpp"
#include "idi/report.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>

namespace fs = std::filesystem;
using idi::metrics::GtBox;
using idi::metrics::PredBox;

namespace {

struct Perturbation {
    std::string name;
    std::function<cv::Mat(const cv::Mat&)> apply;
    bool rotate180 = false;
};

std::vector<Perturbation> perturbations() {
    auto noise = [](double sigma) {
        return [sigma](const cv::Mat& m) {
            cv::Mat n(m.size(), CV_16SC3);
            cv::RNG rng(1234);
            rng.fill(n, cv::RNG::NORMAL, 0, sigma);
            cv::Mat out;
            cv::Mat m16;
            m.convertTo(m16, CV_16SC3);
            cv::add(m16, n, m16);
            m16.convertTo(out, CV_8UC3);
            return out;
        };
    };
    return {
        {"clean", [](const cv::Mat& m) { return m; }},
        {"gaussian_noise_s10", noise(10)},
        {"gaussian_noise_s25", noise(25)},
        {"gaussian_blur_k5", [](const cv::Mat& m) { cv::Mat o; cv::GaussianBlur(m, o, {5, 5}, 0); return o; }},
        {"gaussian_blur_k9", [](const cv::Mat& m) { cv::Mat o; cv::GaussianBlur(m, o, {9, 9}, 0); return o; }},
        {"brightness_+40", [](const cv::Mat& m) { cv::Mat o; m.convertTo(o, -1, 1.0, 40); return o; }},
        {"brightness_-40", [](const cv::Mat& m) { cv::Mat o; m.convertTo(o, -1, 1.0, -40); return o; }},
        {"contrast_x0.6", [](const cv::Mat& m) { cv::Mat o; const double mean = cv::mean(m)[0]; m.convertTo(o, -1, 0.6, 0.4 * mean); return o; }},
        {"jpeg_q15", [](const cv::Mat& m) {
             std::vector<uchar> buf;
             cv::imencode(".jpg", m, buf, {cv::IMWRITE_JPEG_QUALITY, 15});
             return cv::imdecode(buf, cv::IMREAD_COLOR);
         }},
        {"rotate_180", [](const cv::Mat& m) { cv::Mat o; cv::rotate(m, o, cv::ROTATE_180); return o; }, true},
    };
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1) + 0.5))];
}

std::string jnum(double v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream s;
    s << std::setprecision(6) << v;
    return s.str();
}


struct ClsData { std::vector<std::string> files; std::vector<int> labels; };
ClsData classification_files(const idi::AppConfig& cfg) {
    ClsData d;
    for (size_t c = 0; c < cfg.classes.size(); ++c) {
        const fs::path dir = fs::path(cfg.resolve("datasets/NEU-DET/validation/images")) / cfg.classes[c];
        if (!fs::is_directory(dir)) continue;
        std::vector<std::string> f;
        for (const auto& e : fs::directory_iterator(dir)) if (e.path().extension() == ".jpg") f.push_back(e.path().string());
        std::sort(f.begin(), f.end());
        for (auto& x : f) { d.files.push_back(x); d.labels.push_back(static_cast<int>(c)); }
    }
    return d;
}

std::vector<GtBox> read_yolo_labels(const fs::path& p, int w, int h) {
    std::vector<GtBox> g;
    std::ifstream f(p);
    float c, cx, cy, bw, bh;
    while (f >> c >> cx >> cy >> bw >> bh)
        g.push_back({{(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h}, static_cast<int>(c)});
    return g;
}

}  // namespace

int main(int argc, char** argv) {
    std::string config, out = "";
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--config" && i + 1 < argc) config = argv[++i];
        else if (a == "--out" && i + 1 < argc) out = argv[++i];
        else if (a == "--quick") quick = true;
        else { std::cerr << "Usage: idi_evaluate [--config file] [--out dir] [--quick]\n"; return 2; }
    }
    if (config.empty()) config = idi::find_default_config({fs::current_path().string(), fs::path(argv[0]).parent_path().string()});
    try {
        idi::AppConfig cfg = idi::AppConfig::load(config);
        if (out.empty()) out = cfg.resolve(cfg.evaluation_dir + "/cpp");
        fs::create_directories(out);
        // Evaluation needs every model and raw, low-threshold detector output.
        cfg.classifier.enabled = true;
        cfg.segmenter.enabled = true;
        idi::InspectionPipeline pipe(cfg);
        auto& det = pipe.detector();
        auto* cls = pipe.classifier();
        auto* seg = pipe.segmenter();
        if (!cls || !seg) throw std::runtime_error("Classifier and segmenter must be configured for evaluation");
        const auto perts = perturbations();
        const size_t n_perts = quick ? 2 : perts.size();
        std::ostringstream J;
        J << "{\"config\":\"" << idi::json_escape(cfg.config_path) << "\",\"generated\":\"" << idi::now_iso8601() << "\""
          << ",\"provider\":\"" << det.model().provider() << "\",\"threads\":" << cfg.runtime.threads
          << ",\"models\":{\"detector\":\"" << idi::json_escape(cfg.detector.model) << "\",\"classifier\":\""
          << idi::json_escape(cfg.classifier.model) << "\",\"segmenter\":\"" << idi::json_escape(cfg.segmenter.model) << "\"}";

        // ------------------------------------------------------------ classification
        const ClsData cd = classification_files(cfg);
        std::cerr << "Classification test images: " << cd.files.size() << "\n";
        std::vector<cv::Mat> cls_imgs;
        for (const auto& f : cd.files) cls_imgs.push_back(cv::imread(f, cv::IMREAD_COLOR));
        std::ostringstream jcls, jrob_cls;
        std::vector<std::string> misclassified;
        for (size_t pi = 0; pi < n_perts; ++pi) {
            std::vector<std::vector<int>> cm(cfg.classes.size(), std::vector<int>(cfg.classes.size(), 0));
            for (size_t i = 0; i < cls_imgs.size(); ++i) {
                const auto c = cls->classify(perts[pi].apply(cls_imgs[i]));
                cm[cd.labels[i]][c.class_id]++;
                if (pi == 0 && c.class_id != cd.labels[i])
                    misclassified.push_back(fs::path(cd.files[i]).filename().string() + " -> " + c.label + " (" + jnum(c.confidence) + ")");
            }
            const auto s = idi::metrics::classification_scores(cm);
            if (pi == 0) {
                jcls << "{\"images\":" << cls_imgs.size() << ",\"accuracy\":" << jnum(s.accuracy) << ",\"macro_precision\":"
                     << jnum(s.macro_precision) << ",\"macro_recall\":" << jnum(s.macro_recall) << ",\"macro_f1\":" << jnum(s.macro_f1)
                     << ",\"per_class\":{";
                for (size_t c = 0; c < cfg.classes.size(); ++c)
                    jcls << (c ? "," : "") << "\"" << cfg.classes[c] << "\":{\"precision\":" << jnum(s.precision[c]) << ",\"recall\":"
                         << jnum(s.recall[c]) << ",\"f1\":" << jnum(s.f1[c]) << "}";
                jcls << "},\"confusion_matrix\":[";
                for (size_t r = 0; r < cm.size(); ++r) {
                    jcls << (r ? "," : "") << "[";
                    for (size_t c = 0; c < cm.size(); ++c) jcls << (c ? "," : "") << cm[r][c];
                    jcls << "]";
                }
                jcls << "],\"misclassified\":[";
                for (size_t k = 0; k < misclassified.size(); ++k) jcls << (k ? "," : "") << "\"" << idi::json_escape(misclassified[k]) << "\"";
                jcls << "]}";
            }
            jrob_cls << (pi ? "," : "") << "\"" << perts[pi].name << "\":{\"accuracy\":" << jnum(s.accuracy) << ",\"macro_f1\":" << jnum(s.macro_f1) << "}";
            std::cerr << "  [cls] " << perts[pi].name << " acc=" << s.accuracy << "\n";
        }
        J << ",\"classification\":" << jcls.str();

        // ------------------------------------------------------------ detection
        const fs::path dimg = cfg.resolve("datasets/NEU-YOLO-split/images/test");
        const fs::path dlab = cfg.resolve("datasets/NEU-YOLO-split/labels/test");
        std::vector<std::string> dfiles;
        if (fs::is_directory(dimg))
            for (const auto& e : fs::directory_iterator(dimg)) if (e.path().extension() == ".jpg") dfiles.push_back(e.path().string());
        std::sort(dfiles.begin(), dfiles.end());
        std::cerr << "Detection test images: " << dfiles.size() << "\n";
        std::vector<cv::Mat> dimgs;
        std::vector<std::vector<GtBox>> dgts;
        for (const auto& f : dfiles) {
            dimgs.push_back(cv::imread(f, cv::IMREAD_COLOR));
            dgts.push_back(read_yolo_labels(dlab / (fs::path(f).stem().string() + ".txt"), dimgs.back().cols, dimgs.back().rows));
        }
        std::ostringstream jdet, jrob_det;
        for (size_t pi = 0; pi < n_perts && !dimgs.empty(); ++pi) {
            std::vector<std::vector<PredBox>> preds;
            std::vector<std::vector<GtBox>> gts = dgts;
            for (size_t i = 0; i < dimgs.size(); ++i) {
                std::vector<PredBox> p;
                for (const auto& d : det.detect(perts[pi].apply(dimgs[i]), 0.001f, 0.6f)) p.push_back({d.box, d.confidence, d.class_id});
                preds.push_back(std::move(p));
                if (perts[pi].rotate180)
                    for (auto& g : gts[i]) g.box = {dimgs[i].cols - g.box.x - g.box.width, dimgs[i].rows - g.box.y - g.box.height, g.box.width, g.box.height};
            }
            const auto s = idi::metrics::evaluate_detections(preds, gts, static_cast<int>(cfg.classes.size()), cfg.detector.confidence_threshold);
            if (pi == 0) {
                jdet << "{\"images\":" << dimgs.size() << ",\"map50\":" << jnum(s.map50) << ",\"map50_95\":" << jnum(s.map50_95)
                     << ",\"precision_at_conf\":" << jnum(s.precision_at_conf) << ",\"recall_at_conf\":" << jnum(s.recall_at_conf)
                     << ",\"conf_threshold\":" << jnum(cfg.detector.confidence_threshold) << ",\"per_class_ap50\":{";
                for (size_t c = 0; c < cfg.classes.size(); ++c) jdet << (c ? "," : "") << "\"" << cfg.classes[c] << "\":" << jnum(s.per_class_ap50[c]);
                jdet << "}}";
            }
            jrob_det << (pi ? "," : "") << "\"" << perts[pi].name << "\":{\"map50\":" << jnum(s.map50) << ",\"map50_95\":" << jnum(s.map50_95) << "}";
            std::cerr << "  [det] " << perts[pi].name << " mAP50=" << s.map50 << " mAP50-95=" << s.map50_95 << "\n";
        }
        J << ",\"detection\":" << (jdet.str().empty() ? "null" : jdet.str());

        // ------------------------------------------------------------ segmentation
        const fs::path sdir = cfg.resolve("datasets/Severstal-seg-test");
        std::vector<std::pair<std::string, int>> sitems;
        {
            std::ifstream f(sdir / "test_list.csv");
            std::string line;
            std::getline(f, line);
            while (std::getline(f, line)) {
                const auto comma = line.find(',');
                if (comma != std::string::npos) sitems.push_back({line.substr(0, comma), std::stoi(line.substr(comma + 1))});
            }
        }
        std::cerr << "Segmentation test images: " << sitems.size() << "\n";
        std::vector<cv::Mat> simgs, smasks;
        for (const auto& [name, has] : sitems) {
            simgs.push_back(cv::imread((sdir / "images" / name).string(), cv::IMREAD_COLOR));
            smasks.push_back(cv::imread((sdir / "masks" / (fs::path(name).stem().string() + ".png")).string(), cv::IMREAD_GRAYSCALE));
        }
        std::ostringstream jseg, jrob_seg;
        struct Worst { double iou; std::string name; };
        std::vector<Worst> worst;
        for (size_t pi = 0; pi < n_perts && !simgs.empty(); ++pi) {
            idi::metrics::SegmentationAccumulator acc;
            int clean_total = 0, clean_rejected = 0, defect_total = 0, defect_missed = 0;
            for (size_t i = 0; i < simgs.size(); ++i) {
                const cv::Mat in = perts[pi].apply(simgs[i]);
                cv::Mat truth = smasks[i];
                if (perts[pi].rotate180) cv::rotate(truth, truth, cv::ROTATE_180);
                const auto r = seg->segment(in, cfg.segmenter.pixel_threshold, 0, cfg.segmenter.decision_threshold);
                acc.add(r.mask, truth);
                const bool reject = r.decision_area_fraction >= cfg.policy.fail_area_fraction;
                if (sitems[i].second) { ++defect_total; defect_missed += !reject; }
                else { ++clean_total; clean_rejected += reject; }
                if (pi == 0 && sitems[i].second) {
                    idi::metrics::SegmentationAccumulator one;
                    one.add(r.mask, truth);
                    worst.push_back({one.iou(), sitems[i].first});
                }
            }
            const double frr = clean_total ? static_cast<double>(clean_rejected) / clean_total : NAN;
            const double miss = defect_total ? static_cast<double>(defect_missed) / defect_total : NAN;
            if (pi == 0) {
                std::sort(worst.begin(), worst.end(), [](const Worst& a, const Worst& b) { return a.iou < b.iou; });
                jseg << "{\"images\":" << simgs.size() << ",\"defect_images\":" << defect_total << ",\"defect_free_images\":" << clean_total
                     << ",\"iou\":" << jnum(acc.iou()) << ",\"dice\":" << jnum(acc.dice()) << ",\"decision_pixel_threshold\":" << jnum(cfg.segmenter.decision_threshold) << ",\"reject_area_fraction\":"
                     << jnum(cfg.policy.fail_area_fraction) << ",\"false_reject_rate\":" << jnum(frr) << ",\"miss_rate\":" << jnum(miss)
                     << ",\"worst_images\":[";
                for (size_t k = 0; k < std::min<size_t>(8, worst.size()); ++k)
                    jseg << (k ? "," : "") << "{\"image\":\"" << worst[k].name << "\",\"iou\":" << jnum(worst[k].iou) << "}";
                jseg << "]}";
            }
            jrob_seg << (pi ? "," : "") << "\"" << perts[pi].name << "\":{\"iou\":" << jnum(acc.iou()) << ",\"dice\":" << jnum(acc.dice())
                     << ",\"false_reject_rate\":" << jnum(frr) << "}";
            std::cerr << "  [seg] " << perts[pi].name << " IoU=" << acc.iou() << " Dice=" << acc.dice() << " FRR=" << frr << "\n";
        }
        J << ",\"segmentation\":" << (jseg.str().empty() ? "null" : jseg.str());

        // ------------------------------------------------------------ performance
        const int warm = 10, runs = quick ? 30 : 200;
        auto bench = [&](const cv::Mat& img, const std::function<void(const cv::Mat&)>& fn) {
            for (int i = 0; i < warm; ++i) fn(img);
            std::vector<double> t;
            for (int i = 0; i < runs; ++i) {
                const auto a = std::chrono::steady_clock::now();
                fn(img);
                t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
            }
            const double mean = std::accumulate(t.begin(), t.end(), 0.0) / t.size();
            std::ostringstream s;
            s << "{\"mean_ms\":" << jnum(mean) << ",\"p95_ms\":" << jnum(percentile(t, 0.95)) << ",\"fps\":" << jnum(1000.0 / mean) << ",\"runs\":" << runs << "}";
            return std::make_pair(s.str(), mean);
        };
        const cv::Mat neu = !dimgs.empty() ? dimgs[0] : cv::Mat(200, 200, CV_8UC3, cv::Scalar(128, 128, 128));
        const cv::Mat sev = !simgs.empty() ? simgs[0] : cv::Mat(256, 512, CV_8UC3, cv::Scalar(128, 128, 128));
        const auto bdet = bench(neu, [&](const cv::Mat& m) { det.detect(m, cfg.detector.confidence_threshold, cfg.detector.nms_threshold); });
        const auto bcls = bench(neu, [&](const cv::Mat& m) { cls->classify(m); });
        const auto bseg = bench(sev, [&](const cv::Mat& m) { seg->segment(m, 0.5f, cfg.segmenter.min_region_area); });
        const auto be2e = bench(neu, [&](const cv::Mat& m) { pipe.inspect(m, "bench"); });
        const auto be2e_file = bench(neu, [&](const cv::Mat&) { pipe.inspect_file(dfiles.empty() ? std::string() : dfiles[0]); });
        const auto mem = idi::process_memory();
        J << ",\"performance\":{\"detector\":" << bdet.first << ",\"classifier\":" << bcls.first << ",\"segmenter\":" << bseg.first
          << ",\"end_to_end_in_memory\":" << be2e.first << ",\"end_to_end_with_file_decode\":" << be2e_file.first
          << ",\"memory_resident_mb\":" << jnum(mem.resident_mb) << ",\"memory_peak_mb\":" << jnum(mem.peak_mb) << "}";
        std::cerr << "  [perf] det " << bdet.second << " ms, cls " << bcls.second << " ms, seg " << bseg.second << " ms, e2e " << be2e.second
                  << " ms, peak RSS " << mem.peak_mb << " MB\n";

        J << ",\"robustness\":{\"classification\":{" << jrob_cls.str() << "},\"detection\":{" << jrob_det.str() << "},\"segmentation\":{"
          << jrob_seg.str() << "}}}";
        const std::string path = (fs::path(out) / (quick ? "cpp_evaluation_quick.json" : "cpp_evaluation.json")).string();
        if (!idi::write_text_file(path, J.str())) throw std::runtime_error("cannot write " + path);
        std::cout << "Wrote " << path << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
