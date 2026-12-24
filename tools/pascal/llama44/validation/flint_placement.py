"""Fixed stock llama.cpp placement for the validated Flint v1.1 fixture."""

DEPTH = 8192
CONTEXT = 16896
DEPTHS = (8192, 16384, 32768)
CONTEXT_32K = 33280
# The full-length F16 cache grows by 448 MiB from 16896 to 33280 slots.
EXTRA_KV_32K_MIB = 448
# Fingerprint of the 16K release device assignments, excluding buffer sizes.
WEIGHT_AND_CONTEXT_PLACEMENT_SHA256 = "1f21b607a4f227e8d4a03260688128b9b239979867492ec4a0168c0b0ecc03bb"
GPU_LAYERS = 50
MODEL_BUFFER_MIB = "5466.19"
# Center of the measured native fit window (6080–6149 MiB), translated
# to NVML's reported free memory. This guides the reference only.
NATIVE_FIT_CENTER_MIB = 6115
PLANNER_NVML_GAP_MIB = 85
# Native b13525 fit on this GTX 1070. Keep attention on the GPU and
# move the selected FFN tensors to CPU, using llama.cpp's own buffer types.
CPU_OVERRIDES = ",".join([
    r"blk\.22\.ffn_(gate|gate_up|down).*=CPU",
    *(rf"blk\.{layer}\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU"
      for layer in range(23, 50)),
])


def context_for_depth(depth):
    if depth not in DEPTHS:
        raise ValueError(f"unsupported Flint input depth: {depth}")
    return CONTEXT_32K if depth == 32768 else CONTEXT


if __name__ == "__main__":
    import argparse
    from shlex import join
    # Arguments for the stock llama-server, not a phase 44 profile.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, choices=DEPTHS, default=DEPTH)
    args = parser.parse_args()
    print(join(["--fit", "off", "-c", str(context_for_depth(args.depth)), "-ngl", str(GPU_LAYERS),
                "-ot", CPU_OVERRIDES]))
