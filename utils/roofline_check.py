#!/usr/bin/env python3
"""
Quick roofline sanity checker for the case study.
Students can plug in flops, bytes moved, and runtime.
"""

def roofline(flops, bytes_moved, runtime_ms, peak_flops, peak_bw):
    intensity = flops / bytes_moved  # FLOPs per byte
    achieved_flops = flops / (runtime_ms * 1e-3)
    achieved_bw    = bytes_moved / (runtime_ms * 1e-3)

    print(f"Arithmetic intensity: {intensity:.3f} FLOPs/byte")
    print(f"Achieved perf: {achieved_flops/1e9:.3f} GFLOP/s")
    print(f"Achieved BW:  {achieved_bw/1e9:.3f} GB/s")
    print(f"Peak FLOPs:   {peak_flops/1e9:.1f} GFLOP/s")
    print(f"Peak BW:      {peak_bw/1e9:.1f} GB/s")

if __name__ == "__main__":
    # TODO: replace these with actual measurements
    flops       = 1e9      # e.g. estimated total flops
    bytes_moved = 4e9      # e.g. estimated total bytes
    runtime_ms  = 20.0     # measured
    peak_flops  = 5e12     # GPU spec
    peak_bw     = 900e9    # GPU spec

    roofline(flops, bytes_moved, runtime_ms, peak_flops, peak_bw)
