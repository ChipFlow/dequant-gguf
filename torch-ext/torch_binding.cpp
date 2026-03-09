#include <torch/library.h>

#include "registration.h"
#include "torch_binding.h"

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def("dequantize_gguf(Tensor W, int quant_type, int m, int n,"
          "                ScalarType? dtype=None) -> Tensor");
#if defined(METAL_KERNEL)
  ops.impl("dequantize_gguf", torch::kMPS, dequantize_gguf);
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
