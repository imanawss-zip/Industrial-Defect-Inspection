
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>

struct Detection {
    cv::Rect box;
    int class_id;
    float confidence;
};

const std::vector<std::string> CLASSES = {
    "crazing", "inclusion", "patches",
    "pitted_surface", "rolled-in_scale", "scratches"
};

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: yolo_detector <model.onnx> <image.jpg>\n";
        return 1;
    }

    try {
        const std::string model_path = argv[1];
        const std::string image_path = argv[2];

        cv::Mat image = cv::imread(image_path);
        if (image.empty()) {
            throw std::runtime_error("Cannot open image");
        }

        const int input_size = 320;

        cv::Mat resized, rgb, blob;
        cv::resize(image, resized, cv::Size(input_size, input_size));
        cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
        rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);

        cv::dnn::blobFromImage(
            rgb, blob, 1.0, cv::Size(input_size, input_size),
            cv::Scalar(), false, false
        );

        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "DefectDetector");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(2);

        Ort::Session session(env, model_path.c_str(), options);

        std::vector<int64_t> shape = {1, 3, 320, 320};

        auto memory = Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator, OrtMemTypeDefault
        );

        Ort::Value input = Ort::Value::CreateTensor<float>(
            memory,
            reinterpret_cast<float*>(blob.data),
            blob.total(),
            shape.data(),
            shape.size()
        );

        Ort::AllocatorWithDefaultOptions allocator;
        auto input_name = session.GetInputNameAllocated(0, allocator);
        auto output_name = session.GetOutputNameAllocated(0, allocator);

        const char* input_names[] = {input_name.get()};
        const char* output_names[] = {output_name.get()};

        auto outputs = session.Run(
            Ort::RunOptions{nullptr},
            input_names, &input, 1,
            output_names, 1
        );

        float* data = outputs[0].GetTensorMutableData<float>();
        auto output_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();

        const int channels = static_cast<int>(output_shape[1]);
        const int predictions = static_cast<int>(output_shape[2]);

        std::vector<cv::Rect> boxes;
        std::vector<float> scores;
        std::vector<int> class_ids;

        for (int i = 0; i < predictions; ++i) {
            float best_score = 0.0f;
            int best_class = -1;

            for (int c = 4; c < channels; ++c) {
                float score = data[c * predictions + i];
                if (score > best_score) {
                    best_score = score;
                    best_class = c - 4;
                }
            }

            if (best_score < 0.25f) continue;

            float cx = data[i];
            float cy = data[predictions + i];
            float w = data[2 * predictions + i];
            float h = data[3 * predictions + i];

            float sx = static_cast<float>(image.cols) / input_size;
            float sy = static_cast<float>(image.rows) / input_size;

            int x = static_cast<int>((cx - w / 2) * sx);
            int y = static_cast<int>((cy - h / 2) * sy);
            int width = static_cast<int>(w * sx);
            int height = static_cast<int>(h * sy);

            boxes.emplace_back(x, y, width, height);
            scores.push_back(best_score);
            class_ids.push_back(best_class);
        }

        std::vector<int> keep;
        cv::dnn::NMSBoxes(boxes, scores, 0.25f, 0.45f, keep);

        for (int i : keep) {
            const auto& box = boxes[i];
            cv::rectangle(image, box, cv::Scalar(0, 255, 0), 2);

            std::string label = CLASSES[class_ids[i]] +
                " " + cv::format("%.2f", scores[i]);

            cv::putText(image, label,
                        cv::Point(box.x, std::max(15, box.y - 5)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45,
                        cv::Scalar(0, 255, 0), 1);

            std::cout << label << "\n";
        }

        cv::imwrite("detection_result.jpg", image);
        std::cout << "Detections: " << keep.size() << "\n";
        std::cout << "Saved: detection_result.jpg\n";

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
