#include "idi/onnx_model.hpp"

#include <algorithm>
#include <filesystem>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace idi {

std::string shape_to_string(const std::vector<int64_t>& shape) {
    std::ostringstream s;
    s << '[';
    for (size_t i = 0; i < shape.size(); ++i) s << (i ? ", " : "") << (shape[i] < 0 ? std::string("?") : std::to_string(shape[i]));
    s << ']';
    return s.str();
}

std::vector<std::string> available_providers() { return Ort::GetAvailableProviders(); }

bool cuda_available() {
    const auto p = available_providers();
    return std::find(p.begin(), p.end(), "CUDAExecutionProvider") != p.end();
}

Ort::Env& OnnxModel::env() {
    static Ort::Env instance(ORT_LOGGING_LEVEL_WARNING, "industrial-defect-inspection");
    return instance;
}

static std::unique_ptr<Ort::Session> make_session(Ort::Env& env, const std::string& path, Ort::SessionOptions& opt) {
#ifdef _WIN32
    const std::wstring wide = fs::path(path).wstring();
    return std::make_unique<Ort::Session>(env, wide.c_str(), opt);
#else
    return std::make_unique<Ort::Session>(env, path.c_str(), opt);
#endif
}

OnnxModel::OnnxModel(const std::string& path, const std::string& device, int threads) : path_(path) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) throw std::runtime_error("Model file not found: " + path);
    file_size_ = fs::file_size(path, ec);

    auto base_options = [threads]() {
        Ort::SessionOptions o;
        o.SetIntraOpNumThreads(std::max(1, threads));
        o.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        return o;
    };
    provider_ = "CPUExecutionProvider";
    if (device == "cuda") {
        if (!cuda_available()) {
            fallback_reason_ = "CUDAExecutionProvider is not part of the linked ONNX Runtime build; using CPU.";
        } else {
            try {
                Ort::SessionOptions o = base_options();
                OrtCUDAProviderOptions cuda{};
                o.AppendExecutionProvider_CUDA(cuda);
                session_ = make_session(env(), path, o);
                provider_ = "CUDAExecutionProvider";
            } catch (const Ort::Exception& e) {
                fallback_reason_ = std::string("CUDA initialisation failed (") + e.what() + "); using CPU.";
                session_.reset();
            }
        }
    }
    if (!session_) {
        Ort::SessionOptions o = base_options();
        try {
            session_ = make_session(env(), path, o);
        } catch (const Ort::Exception& e) {
            throw std::runtime_error("Cannot load ONNX model '" + path + "': " + e.what());
        }
    }

    Ort::AllocatorWithDefaultOptions alloc;
    for (size_t i = 0; i < session_->GetInputCount(); ++i) {
        TensorInfo t{session_->GetInputNameAllocated(i, alloc).get(),
                     session_->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape()};
        input_names_.push_back(t.name);
        inputs_.push_back(std::move(t));
    }
    for (size_t i = 0; i < session_->GetOutputCount(); ++i) {
        TensorInfo t{session_->GetOutputNameAllocated(i, alloc).get(),
                     session_->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape()};
        output_names_.push_back(t.name);
        outputs_.push_back(std::move(t));
    }
    if (inputs_.size() != 1) throw std::runtime_error("Expected a single-input model: " + path);
}

std::vector<OnnxModel::Output> OnnxModel::run(const float* input, const std::vector<int64_t>& shape) {
    const size_t count = std::accumulate(shape.begin(), shape.end(), size_t{1},
                                         [](size_t a, int64_t b) { return a * static_cast<size_t>(b); });
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value tensor = Ort::Value::CreateTensor<float>(memory, const_cast<float*>(input), count, shape.data(), shape.size());
    std::vector<const char*> in{input_names_[0].c_str()};
    std::vector<const char*> out;
    for (const auto& n : output_names_) out.push_back(n.c_str());
    auto values = session_->Run(Ort::RunOptions{nullptr}, in.data(), &tensor, 1, out.data(), out.size());
    std::vector<Output> result;
    for (auto& v : values) {
        auto info = v.GetTensorTypeAndShapeInfo();
        const float* d = v.GetTensorData<float>();
        result.push_back({std::vector<float>(d, d + info.GetElementCount()), info.GetShape()});
    }
    return result;
}

}  // namespace idi
