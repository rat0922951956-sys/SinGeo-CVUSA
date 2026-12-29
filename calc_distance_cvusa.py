"""Build CVUSA training neighbours locally without an executable pickle cache."""

import argparse
from pathlib import Path


def nearest(ids, coordinates, chunk=512, count=128):
    """Match upstream raw-coordinate haversine ordering in bounded CPU memory."""
    import numpy as np
    from sklearn.metrics import DistanceMetric
    import torch

    if chunk < 1 or not 0 < count < len(ids):
        raise ValueError("invalid chunk or neighbour count")
    metric = DistanceMetric.get_metric("haversine")
    output = np.empty((len(ids), count), dtype=np.int64)
    for start in range(0, len(ids), chunk):
        stop = min(start + chunk, len(ids))
        distances = metric.pairwise(coordinates[start:stop], coordinates)
        if not np.isfinite(distances).all():
            raise ValueError("Non-finite distance in the GPS table")
        rows = np.arange(stop - start)
        distances[rows, start + rows] = np.inf
        neighbours = torch.topk(
            torch.from_numpy(distances), k=count, dim=1, largest=False
        ).indices
        output[start:stop] = ids[neighbours.numpy()]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/CVUSA"))
    parser.add_argument("--output", type=Path, default=Path("runs/gps.npz"))
    parser.add_argument("--chunk", type=int, default=512)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Please choose a new cache path")
    import numpy as np
    import pandas as pd

    train = pd.read_csv(args.data / "splits/train-19zl.csv", header=None)
    ids = np.array([int(Path(name).stem) for name in train[0]], dtype=np.int64)
    if len(ids) != 35532 or len(set(ids)) != len(ids) or min(ids) <= 0:
        parser.error("Expected 35,532 unique positive CVUSA training IDs")
    gps = pd.read_csv(args.data / "split_locations/all.csv", header=None)
    coordinates = gps.iloc[ids - 1, [2, 3]].to_numpy(dtype=np.float64)
    if not np.isfinite(coordinates).all():
        parser.error("Expected finite GPS coordinates")
    print("Computing 128 neighbours for each training image", flush=True)
    neighbours = nearest(ids, coordinates, args.chunk)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez(stream, ids=ids, neighbours=neighbours)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
