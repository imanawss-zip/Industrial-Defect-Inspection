#include "idi/metrics.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace idi::metrics {

float iou(const cv::Rect2f& a, const cv::Rect2f& b) {
    const float x1 = std::max(a.x, b.x), y1 = std::max(a.y, b.y);
    const float x2 = std::min(a.x + a.width, b.x + b.width), y2 = std::min(a.y + a.height, b.y + b.height);
    const float inter = std::max(0.f, x2 - x1) * std::max(0.f, y2 - y1);
    const float uni = a.width * a.height + b.width * b.height - inter;
    return uni > 0 ? inter / uni : 0.f;
}

std::vector<int> nms(const std::vector<cv::Rect2f>& boxes, const std::vector<float>& scores, float thr) {
    if (boxes.size() != scores.size()) throw std::invalid_argument("nms: boxes/scores size mismatch");
    std::vector<int> order(boxes.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] > scores[b]; });
    std::vector<int> keep;
    std::vector<bool> removed(boxes.size(), false);
    for (size_t i = 0; i < order.size(); ++i) {
        const int a = order[i];
        if (removed[a]) continue;
        keep.push_back(a);
        for (size_t j = i + 1; j < order.size(); ++j)
            if (!removed[order[j]] && iou(boxes[a], boxes[order[j]]) > thr) removed[order[j]] = true;
    }
    return keep;
}

double average_precision(const std::vector<double>& recall, const std::vector<double>& precision) {
    // COCO-style 101-point interpolation: precision envelope sampled at recall thresholds 0, 0.01, ..., 1.
    // A recall threshold that is never reached contributes 0.
    std::vector<double> p = precision;
    for (size_t i = p.size(); i-- > 1;) p[i - 1] = std::max(p[i - 1], p[i]);
    double sum = 0;
    for (int k = 0; k <= 100; ++k) {
        const double x = k / 100.0;
        const size_t idx = static_cast<size_t>(std::lower_bound(recall.begin(), recall.end(), x - 1e-12) - recall.begin());
        sum += idx < p.size() ? p[idx] : 0.0;
    }
    return sum / 101.0;
}

DetectionScores evaluate_detections(const std::vector<std::vector<PredBox>>& preds, const std::vector<std::vector<GtBox>>& gts,
                                    int num_classes, float conf_for_pr) {
    if (preds.size() != gts.size()) throw std::invalid_argument("evaluate_detections: image count mismatch");
    DetectionScores out;
    out.per_class_ap50.assign(num_classes, std::numeric_limits<double>::quiet_NaN());
    double sum50 = 0, sum_all = 0;
    int valid = 0;
    long tp_conf = 0, fp_conf = 0, n_gt_total = 0;
    for (const auto& g : gts) n_gt_total += static_cast<long>(g.size());
    for (int c = 0; c < num_classes; ++c) {
        long n_gt = 0;
        for (const auto& g : gts) for (const auto& b : g) n_gt += b.cls == c;
        if (n_gt == 0) continue;
        struct D { size_t img; const PredBox* p; };
        std::vector<D> dets;
        for (size_t i = 0; i < preds.size(); ++i) for (const auto& p : preds[i]) if (p.cls == c) dets.push_back({i, &p});
        std::stable_sort(dets.begin(), dets.end(), [](const D& a, const D& b) { return a.p->score > b.p->score; });
        double ap_sum = 0;
        for (int ti = 0; ti < 10; ++ti) {
            const double t = 0.5 + 0.05 * ti;
            std::vector<std::vector<bool>> used(gts.size());
            for (size_t i = 0; i < gts.size(); ++i) used[i].assign(gts[i].size(), false);
            std::vector<double> rec, prec;
            double ctp = 0, cfp = 0;
            for (const auto& d : dets) {
                double best = -1; int bj = -1;
                const auto& g = gts[d.img];
                for (size_t j = 0; j < g.size(); ++j) {
                    if (g[j].cls != c || used[d.img][j]) continue;
                    const double v = iou(d.p->box, g[j].box);
                    if (v > best) { best = v; bj = static_cast<int>(j); }
                }
                const bool hit = bj >= 0 && best >= t - 1e-12;
                if (hit) { used[d.img][bj] = true; ++ctp; } else { ++cfp; }
                if (ti == 0 && d.p->score >= conf_for_pr) (hit ? tp_conf : fp_conf)++;
                rec.push_back(ctp / n_gt);
                prec.push_back(ctp / std::max(ctp + cfp, 1e-12));
            }
            const double ap = dets.empty() ? 0.0 : average_precision(rec, prec);
            if (ti == 0) { out.per_class_ap50[c] = ap; sum50 += ap; }
            ap_sum += ap;
        }
        sum_all += ap_sum / 10.0;
        ++valid;
    }
    if (valid) { out.map50 = sum50 / valid; out.map50_95 = sum_all / valid; }
    out.precision_at_conf = tp_conf + fp_conf ? static_cast<double>(tp_conf) / (tp_conf + fp_conf) : 0.0;
    out.recall_at_conf = n_gt_total ? static_cast<double>(tp_conf) / n_gt_total : 0.0;
    return out;
}

ClassificationScores classification_scores(const std::vector<std::vector<int>>& m) {
    ClassificationScores s;
    const size_t n = m.size();
    double correct = 0, total = 0;
    for (size_t i = 0; i < n; ++i) {
        if (m[i].size() != n) throw std::invalid_argument("confusion matrix must be square");
        double col = 0, row = 0;
        for (size_t j = 0; j < n; ++j) { col += m[j][i]; row += m[i][j]; total += m[i][j]; }
        correct += m[i][i];
        const double p = col > 0 ? m[i][i] / col : 0.0, r = row > 0 ? m[i][i] / row : 0.0;
        s.precision.push_back(p);
        s.recall.push_back(r);
        s.f1.push_back(p + r > 0 ? 2 * p * r / (p + r) : 0.0);
    }
    auto mean = [](const std::vector<double>& v) { return v.empty() ? 0.0 : std::accumulate(v.begin(), v.end(), 0.0) / v.size(); };
    s.accuracy = total > 0 ? correct / total : 0.0;
    s.macro_precision = mean(s.precision);
    s.macro_recall = mean(s.recall);
    s.macro_f1 = mean(s.f1);
    return s;
}

void SegmentationAccumulator::add(const cv::Mat& p, const cv::Mat& t) {
    if (p.size() != t.size()) throw std::invalid_argument("segmentation masks differ in size");
    const cv::Mat pb = p != 0, tb = t != 0;
    intersection += cv::countNonZero(pb & tb);
    union_ += cv::countNonZero(pb | tb);
    pred += cv::countNonZero(pb);
    truth += cv::countNonZero(tb);
}

}  // namespace idi::metrics
