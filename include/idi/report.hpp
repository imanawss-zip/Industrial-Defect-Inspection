#pragma once
// Inspection reports (JSON / CSV) and the local inspection history (JSON Lines).
#include "idi/types.hpp"

#include <string>
#include <vector>

namespace idi {

std::string json_escape(const std::string& s);
std::string csv_escape(const std::string& s);

// classes: optional class names used to label the classifier probability vector.
std::string to_json(const InspectionResult& r, const std::string& annotated_path = "",
                    const std::vector<std::string>& classes = {});
// One header line plus one row per detection (or one "no detection" row).
std::string to_csv(const std::vector<InspectionResult>& results);

bool write_text_file(const std::string& path, const std::string& content);
// Appends one JSON object per line. Returns false when the file cannot be written.
bool append_history(const std::string& history_path, const InspectionResult& r, const std::string& annotated_path);

// Process memory in MiB (resident and peak resident); 0 when unavailable.
struct MemoryUsage { double resident_mb = 0, peak_mb = 0; };
MemoryUsage process_memory();

}  // namespace idi
