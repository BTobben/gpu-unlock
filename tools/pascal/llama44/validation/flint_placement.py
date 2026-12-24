"""Fixed stock llama.cpp placement for the validated Flint v1.1 fixture."""

DEPTH = 8192
CONTEXT = 16896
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


if __name__ == "__main__":
    from shlex import join
    # Arguments for the stock llama-server, not a phase 44 profile.
    print(join(["--fit", "off", "-c", str(CONTEXT), "-ngl", str(GPU_LAYERS),
                "-ot", CPU_OVERRIDES]))
