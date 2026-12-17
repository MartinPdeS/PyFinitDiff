"""Report CSR assembly time, matrix-free application time and traced peak bytes."""

from statistics import median
from time import perf_counter
import tracemalloc
import numpy as np
from PyFinitDiff import Grid

for shape in [(64, 64), (128, 128), (256, 256), (64, 64, 64)]:
    field = np.ones(shape[::-1])
    operator = Grid(shape=shape).laplacian()
    matrix = operator.to_sparse()
    np.testing.assert_allclose(operator.apply(field).ravel(), matrix @ field.ravel())
    for method in ("assemble", "apply"):
        timings = []
        for repeat in range(7):
            start = perf_counter()
            if method == "assemble":
                Grid(shape=shape).laplacian().to_sparse()
            else:
                operator.apply(field)
            timings.append(perf_counter() - start)
        tracemalloc.start()
        if method == "assemble":
            Grid(shape=shape).laplacian().to_sparse()
        else:
            operator.apply(field)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        print(shape, method, f"{median(timings) * 1000:.3f} ms, {peak / 2**20:.2f} MiB")
