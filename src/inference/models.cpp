#include "idi/metrics.hpp"
#include "idi/models.hpp"

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace idi {

// ---------------------------------------------------------------- letterbox
cv::Mat letterbox(const cv::Mat& bgr, int size, Letterbox& info) {
    const float r = std::min(static_cast<float>(size) / bgr.rows, static_cast<float>(size) / bgr.cols);
    const int nw = static_cast<int>(std::round(bgr.cols * r));
    const int nh = static_cast<int>(std::round(bgr.rows * r));
    info.scale = r;
    info.pad_x = (size - nw) / 2;
    info.pad_y = (size - nh) / 2;
    cv::Mat canvas(size, size, CV_8UC3, cv::Scalar(114, 114, 114));
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
    resized.copyTo(canvas(cv::Rect(info.pad_x, info.pad_y, nw, nh)));
    return canvas;
}

cv::Rect2f Letterbox::to_original(const cv::Rect2f& b, const cv::Size& original) const {
    float x1 = (b.x - pad_x) / scale, y1 = (b.y - pad_y) / scale;
    float x2 = (b.x + b.width - pad_x) / scale, y2 = (b.y + b.height - pad_y) / scale;
    x1 = std::clamp(x1, 0.f, static_cast<float>(original.width));
    x2 = std::clamp(x2, 0.f, static_cast<float>(original.width));
    y1 = std::clamp(y1, 0.f, static_cast<float>(original.height));
    y2 = std::clamp(y2, 0.f, static_cast<float>(original.height));
    return {x1, y1, x2 - x1, y2 - y1};
}

static cv::Mat to_bgr(const cv::Mat& img) {
    if (img.empty()) throw std::invalid_argument("Empty image");
    if (img.depth() != CV_8U) throw std::invalid_argument("Only 8-bit images are supported");
    if (img.channels() == 3) return img;
    cv::Mat out;
    if (img.channels() == 1) cv::cvtColor(img, out, cv::COLOR_GRAY2BGR);
    else if (img.channels() == 4) cv::cvtColor(img, out, cv::COLOR_BGRA2BGR);
    else throw std::invalid_argument("Unsupported channel count");
    return out;
}

static cv::Mat to_gray_input(const cv::Mat& img, cv::Size size) {
    cv::Mat bgr = to_bgr(img), gray, resized, f;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    if (gray.size() != size) {
        const bool shrink = gray.cols > size.width || gray.rows > size.height;
        cv::resize(gray, resized, size, 0, 0, shrink ? cv::INTER_AREA : cv::INTER_LINEAR);
    } else {
        resized = gray;
    }
    resized.convertTo(f, CV_32F, 1.0 / 255.0);
    return f;   // continuous HxW float == NCHW with N=C=1
}

// ---------------------------------------------------------------- detector
YoloDetector::YoloDetector(const std::string& path, std::vector<std::string> classes, const std::string& device, int threads)
    : model_(std::make_unique<OnnxModel>(path, device, threads)), classes_(std::move(classes)) {
    const auto& in = model_->inputs()[0].shape;
    if (in.size() != 4 || in[1] != 3) throw std::runtime_error("Detector input must be [1,3,S,S], got " + shape_to_string(in));
    if (in[2] > 0) input_size_ = static_cast<int>(in[2]);
    const auto& out = model_->outputs()[0].shape;
    if (out.size() == 3 && out[1] > 0 && out[1] - 4 != static_cast<int64_t>(classes_.size()))
        throw std::runtime_error("Detector predicts " + std::to_string(out[1] - 4) + " classes but configuration lists " +
                                 std::to_string(classes_.size()));
}

std::vector<Detection> YoloDetector::detect(const cv::Mat& image, float conf, float nms_thr) {
    const cv::Mat bgr = to_bgr(image);
    Letterbox lb;
    const cv::Mat input = letterbox(bgr, input_size_, lb);
    const cv::Mat blob = cv::dnn::blobFromImage(input, 1.0 / 255.0, cv::Size(), cv::Scalar(), /*swapRB=*/true, false, CV_32F);
    auto outputs = model_->run(reinterpret_cast<const float*>(blob.data), {1, 3, input_size_, input_size_});
    const auto& o = outputs.at(0);
    if (o.shape.size() != 3) throw std::runtime_error("Unexpected detector output rank");
    const int channels = static_cast<int>(o.shape[1]);
    const int n = static_cast<int>(o.shape[2]);
    const int nc = channels - 4;
    const float* d = o.data.data();

    std::map<int, std::vector<int>> per_class;
    std::vector<cv::Rect2f> boxes;
    std::vector<float> scores;
    std::vector<int> cls;
    for (int i = 0; i < n; ++i) {
        int best = -1;
        float best_score = 0.f;
        for (int c = 0; c < nc; ++c) {
            const float s = d[(4 + c) * n + i];
            if (s > best_score) { best_score = s; best = c; }
        }
        if (best < 0 || best_score < conf) continue;
        const float cx = d[i], cy = d[n + i], w = d[2 * n + i], h = d[3 * n + i];
        const cv::Rect2f box = lb.to_original({cx - w / 2, cy - h / 2, w, h}, bgr.size());
        if (box.width <= 1 || box.height <= 1) continue;
        per_class[best].push_back(static_cast<int>(boxes.size()));
        boxes.push_back(box); scores.push_back(best_score); cls.push_back(best);
    }
    std::vector<int> kept;
    for (const auto& [c, idx] : per_class) {
        std::vector<cv::Rect2f> b; std::vector<float> s;
        for (int i : idx) { b.push_back(boxes[i]); s.push_back(scores[i]); }
        for (int k : metrics::nms(b, s, nms_thr)) kept.push_back(idx[k]);
    }
    std::sort(kept.begin(), kept.end(), [&](int a, int b) { return scores[a] > scores[b]; });
    if (kept.size() > 300) kept.resize(300);
    std::vector<Detection> result;
    for (int i : kept) {
        Detection det;
        det.id = static_cast<int>(result.size()) + 1;
        det.class_id = cls[i];
        det.label = cls[i] < static_cast<int>(classes_.size()) ? classes_[cls[i]] : "class_" + std::to_string(cls[i]);
        det.confidence = scores[i];
        det.box = boxes[i];
        result.push_back(det);
    }
    return result;
}

// ---------------------------------------------------------------- classifier
DefectClassifier::DefectClassifier(const std::string& path, std::vector<std::string> classes, const std::string& device, int threads)
    : model_(std::make_unique<OnnxModel>(path, device, threads)), classes_(std::move(classes)) {
    const auto& in = model_->inputs()[0].shape;
    if (in.size() != 4 || in[1] != 1) throw std::runtime_error("Classifier input must be [1,1,H,W], got " + shape_to_string(in));
    if (in[2] > 0 && in[3] > 0) input_size_ = cv::Size(static_cast<int>(in[3]), static_cast<int>(in[2]));
}

Classification DefectClassifier::classify(const cv::Mat& image) {
    const cv::Mat x = to_gray_input(image, input_size_);
    auto outputs = model_->run(reinterpret_cast<const float*>(x.data), {1, 1, input_size_.height, input_size_.width});
    const auto& logits = outputs.at(0).data;
    Classification c;
    const float mx = *std::max_element(logits.begin(), logits.end());
    float sum = 0.f;
    for (float v : logits) { c.probabilities.push_back(std::exp(v - mx)); sum += c.probabilities.back(); }
    for (auto& p : c.probabilities) p /= sum;
    c.class_id = static_cast<int>(std::max_element(c.probabilities.begin(), c.probabilities.end()) - c.probabilities.begin());
    c.confidence = c.probabilities[c.class_id];
    c.label = c.class_id < static_cast<int>(classes_.size()) ? classes_[c.class_id] : "class_" + std::to_string(c.class_id);
    return c;
}

// ---------------------------------------------------------------- segmenter
DefectSegmenter::DefectSegmenter(const std::string& path, const std::string& device, int threads)
    : model_(std::make_unique<OnnxModel>(path, device, threads)) {
    const auto& in = model_->inputs()[0].shape;
    if (in.size() != 4 || in[1] != 1) throw std::runtime_error("Segmenter input must be [1,1,H,W], got " + shape_to_string(in));
    if (in[2] > 0 && in[3] > 0) input_size_ = cv::Size(static_cast<int>(in[3]), static_cast<int>(in[2]));
}

SegmentationResult DefectSegmenter::segment(const cv::Mat& image, float pixel_threshold, int min_region_area, float decision_threshold) {
    const cv::Mat x = to_gray_input(image, input_size_);
    auto outputs = model_->run(reinterpret_cast<const float*>(x.data), {1, 1, input_size_.height, input_size_.width});
    const auto& o = outputs.at(0);
    cv::Mat logits(input_size_.height, input_size_.width, CV_32F, const_cast<float*>(o.data.data()));
    cv::Mat prob;
    cv::exp(-logits, prob);
    prob = 1.0 / (1.0 + prob);
    cv::Mat prob_full;
    cv::resize(prob, prob_full, image.size(), 0, 0, cv::INTER_LINEAR);
    SegmentationResult r;
    r.mask = prob_full >= pixel_threshold;   // CV_8U 0/255
    r.decision_area_fraction = static_cast<double>(cv::countNonZero(prob >= decision_threshold)) / static_cast<double>(prob.total());

    cv::Mat labels, stats, centroids;
    const int n = cv::connectedComponentsWithStats(r.mask, labels, stats, centroids, 8, CV_32S);
    for (int i = 1; i < n; ++i) {
        const int area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (area < min_region_area) {
            r.mask.setTo(0, labels == i);
            continue;
        }
        DefectRegion reg;
        reg.id = static_cast<int>(r.regions.size()) + 1;
        reg.area_px = area;
        reg.box = {stats.at<int>(i, cv::CC_STAT_LEFT), stats.at<int>(i, cv::CC_STAT_TOP),
                   stats.at<int>(i, cv::CC_STAT_WIDTH), stats.at<int>(i, cv::CC_STAT_HEIGHT)};
        r.regions.push_back(reg);
    }
    std::sort(r.regions.begin(), r.regions.end(), [](const DefectRegion& a, const DefectRegion& b) { return a.area_px > b.area_px; });
    for (size_t i = 0; i < r.regions.size(); ++i) r.regions[i].id = static_cast<int>(i) + 1;
    r.defect_area_fraction = static_cast<double>(cv::countNonZero(r.mask)) / (static_cast<double>(r.mask.total()));
    return r;
}

}  // namespace idi
