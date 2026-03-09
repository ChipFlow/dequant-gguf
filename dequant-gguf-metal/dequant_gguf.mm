#include <ATen/mps/MPSStream.h>
#include <torch/torch.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

// Include the auto-generated header with embedded metallib.
#ifdef EMBEDDED_METALLIB_HEADER
#include EMBEDDED_METALLIB_HEADER
#else
#error "EMBEDDED_METALLIB_HEADER not defined"
#endif

static inline id<MTLBuffer> getMTLBufferStorage(const torch::Tensor &tensor) {
  return __builtin_bit_cast(id<MTLBuffer>, tensor.storage().data());
}

// Cache pipeline states to avoid recompilation per call.
static id<MTLComputePipelineState> getPipelineState(id<MTLDevice> device,
                                                     NSString *kernelName) {
  static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *cache =
      [NSMutableDictionary new];

  id<MTLComputePipelineState> pso = cache[kernelName];
  if (pso) return pso;

  NSError *error = nil;
  id<MTLLibrary> lib =
      EMBEDDED_METALLIB_NAMESPACE::createLibrary(device, &error);
  TORCH_CHECK(lib, "Failed to create Metal library: ",
              error ? error.localizedDescription.UTF8String : "unknown error");

  id<MTLFunction> fn = [lib newFunctionWithName:kernelName];
  TORCH_CHECK(fn, "Missing Metal kernel function: ", kernelName.UTF8String);

  pso = [device newComputePipelineStateWithFunction:fn error:&error];
  TORCH_CHECK(pso, "Failed to create pipeline state: ",
              error ? error.localizedDescription.UTF8String : "unknown error");

  cache[kernelName] = pso;
  return pso;
}

// Map GGML quant type ID to Metal kernel function name.
// Returns nil for unsupported types.
static NSString *kernelNameForType(int64_t quant_type) {
  switch (quant_type) {
    case 2:  return @"dequantize_q4_0";
    case 3:  return @"dequantize_q4_1";
    case 6:  return @"dequantize_q5_0";
    case 7:  return @"dequantize_q5_1";
    case 8:  return @"dequantize_q8_0";
    case 10: return @"dequantize_q2_k";
    case 11: return @"dequantize_q3_k";
    case 12: return @"dequantize_q4_k";
    case 13: return @"dequantize_q5_k";
    case 14: return @"dequantize_q6_k";
    default: return nil;
  }
}

torch::Tensor dequantize_gguf(torch::Tensor &W, int64_t quant_type,
                               int64_t m, int64_t n,
                               c10::optional<at::ScalarType> dtype) {
  TORCH_CHECK(W.device().is_mps(), "W must be on MPS device");
  TORCH_CHECK(W.is_contiguous(), "W must be contiguous");

  NSString *kernelName = kernelNameForType(quant_type);
  TORCH_CHECK(kernelName != nil,
              "Unsupported GGUF quant type for Metal dequant: ", quant_type);

  // Output dtype: use requested dtype if given, otherwise fp16
  auto out_dtype = dtype.has_value() ? dtype.value() : at::ScalarType::Half;
  TORCH_CHECK(out_dtype == at::ScalarType::Half,
              "Only fp16 output is currently supported for GGUF Metal dequant");

  auto output = torch::empty({m, n},
                              torch::dtype(out_dtype).device(W.device()));
  const uint32_t total_elements = static_cast<uint32_t>(m * n);

  if (total_elements == 0) return output;

  @autoreleasepool {
    at::mps::MPSStream *stream = at::mps::getCurrentMPSStream();
    TORCH_CHECK(stream, "Failed to get MPS stream");

    id<MTLDevice> device = stream->device();
    id<MTLComputePipelineState> pso = getPipelineState(device, kernelName);

    dispatch_sync(stream->queue(), ^{
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      TORCH_CHECK(enc, "Failed to create compute encoder");

      [enc setComputePipelineState:pso];

      // Buffer 0: raw packed weight data
      [enc setBuffer:getMTLBufferStorage(W)
              offset:W.storage_offset() * W.element_size()
             atIndex:0];
      // Buffer 1: output fp16
      [enc setBuffer:getMTLBufferStorage(output)
              offset:0
             atIndex:1];

      // Scalar parameters
      uint32_t rows = static_cast<uint32_t>(m);
      uint32_t cols = static_cast<uint32_t>(n);
      [enc setBytes:&rows length:sizeof(uint32_t) atIndex:2];
      [enc setBytes:&cols length:sizeof(uint32_t) atIndex:3];

      // Dispatch: one thread per output element
      NSUInteger threadGroupSize =
          std::min<NSUInteger>(pso.maxTotalThreadsPerThreadgroup,
                               total_elements);
      MTLSize grid = MTLSizeMake(total_elements, 1, 1);
      MTLSize tg = MTLSizeMake(threadGroupSize, 1, 1);
      [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    });

    stream->synchronize(at::mps::SyncType::COMMIT_AND_CONTINUE);
  }

  return output;
}
