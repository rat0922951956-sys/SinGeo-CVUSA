"""Evaluate a final CVUSA checkpoint at paired random headings."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

FIELDS = ["condition", "seed", "r1", "r5", "r10", "r1pct", "checkpoint"]


def cvusa_loader(root, view, transforms, seed):
    import torch
    from torch.utils.data import DataLoader
    from singeo.dataset.cvusa import CVUSADatasetEval

    dataset = CVUSADatasetEval(root, split="test", img_type=view, transforms=transforms)
    return DataLoader(
        dataset,
        batch_size=16,
        num_workers=4,
        pin_memory=True,
        generator=torch.Generator().manual_seed(seed),
    )


def recalls(query_features, gallery_features, query_ids, gallery_ids):
    import torch

    # Use the released evaluator's dot product, strict greater-than rank, and floor top 1%.
    gallery_index = {label: i for i, label in enumerate(gallery_ids.tolist())}
    total = [0, 0, 0, 0]
    thresholds = (1, 5, 10, len(gallery_ids) // 100)
    for start in range(0, len(query_ids), 1000):
        scores = query_features[start : start + 1000] @ gallery_features.T
        ids = query_ids[start : start + 1000].tolist()
        cols = torch.as_tensor([gallery_index[label] for label in ids], device=scores.device)
        positive = scores.gather(1, cols[:, None])
        ranks = (scores > positive).sum(1)
        for i, threshold in enumerate(thresholds):
            total[i] += (ranks < threshold).sum().item()
    return [100 * value / len(query_ids) for value in total]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("data/CVUSA"))
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".csv":
        parser.error("Specify a new .csv output path")
    if not args.checkpoint.is_file() or len(args.seeds) != len(set(args.seeds)):
        parser.error("Check the checkpoint file and supply distinct seeds")

    import cv2
    import torch

    from singeo.evaluate.cvusa_and_cvact import calculate_scores
    from singeo.model import TimmModel_SinGeo
    from singeo.trainer import predict
    from singeo.transforms import get_transforms_val

    if not torch.cuda.is_available():
        raise RuntimeError("CVUSA evaluation requires a visible CUDA GPU")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    config = SimpleNamespace(device="cuda:0", verbose=False, normalize_features=True)
    model = TimmModel_SinGeo(pretrained=False)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.to(config.device)
    data_config = model.get_config()

    def transforms(fov):
        return get_transforms_val(
            (384, 384),
            (140, 768),
            mean=data_config["mean"],
            std=data_config["std"],
            fov=float(fov),
        )

    gallery_features, gallery_ids = predict(
        config, model, cvusa_loader(args.data, "reference", transforms(0)[0], 42)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(".partial.csv")
    with partial.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for fov in (0, 360, 180, 90, 70):
            for seed in ([42] if fov == 0 else args.seeds):
                query_features, query_ids = predict(
                    config, model, cvusa_loader(args.data, "query", transforms(fov)[1], seed)
                )
                if len(query_ids) != 8884 or len(gallery_ids) != 8884:
                    raise RuntimeError("Expected all 8,884 CVUSA validation pairs")
                values = recalls(query_features, gallery_features, query_ids, gallery_ids)
                if args.verify and fov == 0:
                    official_r1 = calculate_scores(
                        query_features,
                        gallery_features,
                        query_ids,
                        gallery_ids,
                        step_size=1000,
                        ranks=[1, 5, 10],
                    )
                    if abs(official_r1 - values[0]) > 0.0001:
                        raise RuntimeError(
                            f"Official R@1 {official_r1} disagrees with {values[0]}"
                        )
                writer.writerow(
                    [fov, seed, *[f"{value:.6f}" for value in values], args.checkpoint.name]
                )
                stream.flush()
                print(
                    f"FoV={fov} seed={seed} R@1/5/10/1%: "
                    + " / ".join(f"{x:.4f}" for x in values),
                    flush=True,
                )
    partial.replace(args.output)


if __name__ == "__main__":
    main()
