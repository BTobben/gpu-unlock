set -eu
nvidia-smi --query-gpu=name,pci.bus_id,driver_version,pstate,persistence_mode,power.limit,power.default_limit,clocks.current.sm,clocks.current.memory,pcie.link.gen.max,pcie.link.width.max,memory.total,memory.free --format=csv
nvidia-settings -q '[gpu:0]/GPUPowerMizerMode' -q '[gpu:0]/GPUMemoryTransferRateOffsetAllPerformanceLevels' -q '[gpu:0]/GPUGraphicsClockOffsetAllPerformanceLevels'
nvidia-smi -q -d PERFORMANCE,POWER,TEMPERATURE,CLOCK
