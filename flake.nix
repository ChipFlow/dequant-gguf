{
  description = "Flake for GGUF dequantization kernel (Q4_0/Q8_0/Q4_K)";

  inputs = {
    kernel-builder.url = "github:ChipFlow/kernels/metal-stack";
  };

  outputs =
    {
      self,
      kernel-builder,
    }:
    kernel-builder.lib.genFlakeOutputs {
      inherit self;
      path = ./.;
    };
}
