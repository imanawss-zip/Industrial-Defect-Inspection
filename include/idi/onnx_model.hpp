#pragma once
// Thin RAII wrapper around an ONNX Runtime session with provider selection and introspection.
#include <onnxruntime_cxx_api.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace idi {

struct TensorInfo {
    std::string name;
    std::vector<int64_t> shape;
};

std::string shape_to_string(const std::vector<int64_t>& shape);
std::vector<std::string> available_providers();
bool cuda_available();

class OnnxModel {
public:
    // device: "cpu" or "cuda". When CUDA is requested but unavailable the model runs on CPU and
    // provider() reports "CPUExecutionProvider"; fallback_reason() explains why.
    OnnxModel(const std::string& path, const std::string& device, int threads);

    // Runs one input tensor (float32, NCHW) and returns every output as a flat vector + shape.
    struct Output { std::vector<float> data; std::vector<int64_t> shape; };
    std::vector<Output> run(const float* input, const std::vector<int64_t>& shape);

    const std::string& path() const { return path_; }
    const std::string& provider() const { return provider_; }
    const std::string& fallback_reason() const { return fallback_reason_; }
    const std::vector<TensorInfo>& inputs() const { return inputs_; }
    const std::vector<TensorInfo>& outputs() const { return outputs_; }
    std::uintmax_t file_size() const { return file_size_; }

private:
    static Ort::Env& env();
    std::string path_, provider_, fallback_reason_;
    std::uintmax_t file_size_ = 0;
    std::unique_ptr<Ort::Session> session_;
    std::vector<TensorInfo> inputs_, outputs_;
    std::vector<std::string> input_names_, output_names_;
};

}  // namespace idi
