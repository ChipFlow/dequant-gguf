#pragma once

#include <torch/torch.h>

torch::Tensor dequantize_gguf(torch::Tensor &W, int64_t quant_type,
                               int64_t m, int64_t n,
                               c10::optional<at::ScalarType> dtype);
