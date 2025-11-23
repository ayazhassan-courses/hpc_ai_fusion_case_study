#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
import sys

def main(fname, N):
    data = np.fromfile(fname, dtype=np.float32)
    if data.size != N * N:
        raise ValueError(f"Expected {N*N} values, got {data.size}")
    field = data.reshape(N, N)

    plt.imshow(field, origin='lower')
    plt.colorbar()
    plt.title(f"Field from {fname}")
    plt.show()

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: plot_heatmap.py field.bin N")
        sys.exit(1)
    main(sys.argv[1], int(sys.argv[2]))
