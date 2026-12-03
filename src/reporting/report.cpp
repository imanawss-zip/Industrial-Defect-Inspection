#include "idi/report.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define PSAPI_VERSION 2
#include <windows.h>
#include <psapi.h>
#endif

namespace idi {

std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                else o += static_cast<char>(c);
        }
    }
    return o;
}

std::string csv_escape(const std::string& s) {
    if (s.find_first_of(",\"\n\r") == std::string::npos) return s;
    std::string o = "\"";
    for (char c : s) { if (c == '"') o += '"'; o += c; }
    return o + '"';
}

static std::string num(double v, int p = 4) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(p) << v;
    return s.str();
}

std::string to_json(const InspectionResult& r, const std::string& annotated, const std::vector<std::string>& classes) {
    std::ostringstream j;
    j << "{\"image\":\"" << json_escape(r.image_path) << "\",\"timestamp\":\"" << r.timestamp << "\""
      << ",\"width\":" << r.image_size.width << ",\"height\":" << r.image_size.height
      << ",\"verdict\":\"" << to_string(r.verdict) << "\",\"verdict_reason\":\"" << json_escape(r.verdict_reason) << "\""
      << ",\"annotated_image\":\"" << json_escape(annotated) << "\"";
    if (!r.error.empty()) j << ",\"error\":\"" << json_escape(r.error) << "\"";
    j << ",\"timing_ms\":{\"detection\":" << num(r.timing.detect_ms, 3) << ",\"classification\":" << num(r.timing.classify_ms, 3)
      << ",\"segmentation\":" << num(r.timing.segment_ms, 3) << ",\"total\":" << num(r.timing.total_ms, 3) << "}";
    j << ",\"detections\":[";
    for (size_t i = 0; i < r.detections.size(); ++i) {
        const auto& d = r.detections[i];
        j << (i ? "," : "") << "{\"id\":" << d.id << ",\"class_id\":" << d.class_id << ",\"label\":\"" << json_escape(d.label)
          << "\",\"confidence\":" << num(d.confidence) << ",\"box\":{\"x\":" << num(d.box.x, 1) << ",\"y\":" << num(d.box.y, 1)
          << ",\"w\":" << num(d.box.width, 1) << ",\"h\":" << num(d.box.height, 1) << "}}";
    }
    j << "]";
    if (r.classification) {
        const auto& c = *r.classification;
        j << ",\"classification\":{\"label\":\"" << json_escape(c.label) << "\",\"class_id\":" << c.class_id
          << ",\"confidence\":" << num(c.confidence) << ",\"probabilities\":{";
        for (size_t i = 0; i < c.probabilities.size(); ++i)
            j << (i ? "," : "") << "\"" << json_escape(i < classes.size() ? classes[i] : "class_" + std::to_string(i))
              << "\":" << num(c.probabilities[i]);
        j << "}}";
    }
    if (r.segmentation) {
        const auto& s = *r.segmentation;
        j << ",\"segmentation\":{\"defect_area_fraction\":" << num(s.defect_area_fraction, 6) << ",\"decision_area_fraction\":" << num(s.decision_area_fraction, 6)
          << ",\"regions\":[";
        for (size_t i = 0; i < s.regions.size(); ++i) {
            const auto& g = s.regions[i];
            j << (i ? "," : "") << "{\"id\":" << g.id << ",\"x\":" << g.box.x << ",\"y\":" << g.box.y << ",\"w\":" << g.box.width
              << ",\"h\":" << g.box.height << ",\"area_px\":" << g.area_px << "}";
        }
        j << "]}";
    }
    j << "}";
    return j.str();
}

std::string to_csv(const std::vector<InspectionResult>& results) {
    std::ostringstream c;
    c << "timestamp,image,verdict,detection_id,defect_class,confidence,x,y,w,h,classifier_label,classifier_confidence,"
         "defect_area_fraction,segment_regions,total_ms,status\n";
    for (const auto& r : results) {
        const std::string cls = r.classification ? r.classification->label : "";
        const std::string clsc = r.classification ? num(r.classification->confidence) : "";
        const std::string area = r.segmentation ? num(r.segmentation->defect_area_fraction, 6) : "";
        const std::string regs = r.segmentation ? std::to_string(r.segmentation->regions.size()) : "";
        const std::string status = r.ok() ? "ok" : "error: " + r.error;
        auto prefix = [&]() {
            return r.timestamp + "," + csv_escape(r.image_path) + "," + to_string(r.verdict) + ",";
        };
        auto suffix = [&]() {
            return "," + csv_escape(cls) + "," + clsc + "," + area + "," + regs + "," + num(r.timing.total_ms, 3) + "," + csv_escape(status) + "\n";
        };
        if (r.detections.empty()) {
            c << prefix() << ",,,,,," << suffix();   // 7 empty detection fields
            continue;
        }
        for (const auto& d : r.detections)
            c << prefix() << d.id << "," << csv_escape(d.label) << "," << num(d.confidence) << "," << num(d.box.x, 1) << ","
              << num(d.box.y, 1) << "," << num(d.box.width, 1) << "," << num(d.box.height, 1) << suffix();
    }
    return c.str();
}

bool write_text_file(const std::string& path, const std::string& content) {
    std::error_code ec;
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f << content;
    return static_cast<bool>(f);
}

bool append_history(const std::string& path, const InspectionResult& r, const std::string& annotated) {
    std::error_code ec;
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);
    std::ofstream f(path, std::ios::app | std::ios::binary);
    if (!f) return false;
    f << to_json(r, annotated) << '\n';
    return static_cast<bool>(f);
}

MemoryUsage process_memory() {
    MemoryUsage m;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) {
        m.resident_mb = pmc.WorkingSetSize / 1048576.0;
        m.peak_mb = pmc.PeakWorkingSetSize / 1048576.0;
    }
#else
    std::ifstream f("/proc/self/status");
    std::string key;
    double value;
    std::string unit;
    while (f >> key) {
        if (key == "VmRSS:" && f >> value >> unit) m.resident_mb = value / 1024.0;
        else if (key == "VmHWM:" && f >> value >> unit) m.peak_mb = value / 1024.0;
    }
#endif
    return m;
}

}  // namespace idi
