"""Train a CVUSA SinGeo baseline or its retrieval-feedback variant on one CUDA GPU."""

import argparse
import csv
import os
from pathlib import Path
from types import SimpleNamespace


def load_gps(path, train_ids):
    import numpy as np

    with np.load(path, allow_pickle=False) as cache:
        ids, neighbours = cache["ids"], cache["neighbours"]
    if not np.array_equal(ids, train_ids) or neighbours.shape != (len(ids), 128):
        raise ValueError("Incompatible GPS cache. Rebuild it with calc_distance_cvusa.py")
    if not np.isin(neighbours, ids).all() or np.any(ids[:, None] == neighbours):
        raise ValueError("Invalid neighbour ID")
    return dict(zip(ids.tolist(), neighbours.tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["baseline", "adaptive"])
    parser.add_argument("--data", type=Path, default=Path("data/CVUSA"))
    parser.add_argument("--gps", type=Path, default=Path("runs/gps.npz"))
    parser.add_argument("--output", type=Path, help="new directory, default runs/METHOD")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4 if os.name != "nt" else 0)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    out = args.output or Path("runs") / args.method
    if out.exists():
        parser.error("Choose a new --output directory to avoid overwriting a run")
    if args.epochs < 1 or args.workers < 0 or not 2 <= args.batch_size <= 1024:
        parser.error("Expected positive epochs, nonnegative workers and batch size 2 to 1024")
    if not args.gps.is_file():
        parser.error("First build --gps with calc_distance_cvusa.py")
    if os.getenv("SIN_GEO_CONVNEXT") and not Path(os.environ["SIN_GEO_CONVNEXT"]).is_file():
        parser.error("SIN_GEO_CONVNEXT should point to a local pretrained checkpoint")

    import torch
    from torch.cuda.amp import GradScaler
    from torch.utils.data import DataLoader
    from transformers import get_cosine_schedule_with_warmup

    from cvusa_curriculum import FeedbackDataset, RetrievalCurriculum
    from singeo.dataset.cvusa import CVUSADatasetEval, CVUSADatasetTrainSinGeo
    from singeo.evaluate.cvusa_and_cvact import evaluate, calc_sim
    from singeo.loss import InfoNCE
    from singeo.model import TimmModel_SinGeo
    from singeo.trainer import train_contrast_singeo
    from singeo.transforms import (
        build_satellite_dynamic_transforms,
        get_dynamic_fov,
        get_dynamic_rotate_prob,
        get_transforms_train_singeo,
        get_transforms_train_singeo_rot,
        get_transforms_val,
    )
    from singeo.utils import setup_system

    if not torch.cuda.is_available():
        parser.error("Training requires a visible CUDA GPU")
    adaptive = args.method == "adaptive"
    config = SimpleNamespace(
        device="cuda:0", verbose=True, normalize_features=True, neighbour_range=128
    )
    setup_system(seed=args.seed, cudnn_deterministic=False)
    model = TimmModel_SinGeo(pretrained=True)
    data_config = model.get_config()
    model.set_grad_checkpointing(True)
    model.to(config.device)
    sizes = ((384, 384), (140, 768))
    norm = dict(mean=data_config["mean"], std=data_config["std"])
    sat1, sat2, ground1, ground2 = get_transforms_train_singeo(*sizes, **norm)
    dataset_class = FeedbackDataset if adaptive else CVUSADatasetTrainSinGeo
    dataset = dataset_class(
        data_folder=args.data,
        transforms_query1=ground1,
        transforms_query2=ground2,
        transforms_reference1=sat1,
        transforms_reference2=sat2,
        prob_flip=0.5,
        prob_rotate=0.75,
        shuffle_batch_size=args.batch_size,
    )
    loader_kwargs = dict(num_workers=args.workers, shuffle=False, pin_memory=True)
    train_loader = DataLoader(dataset, batch_size=args.batch_size, **loader_kwargs)
    reference_transform, query_transform = get_transforms_val(*sizes, **norm, fov=180.0)

    def make_loader(split, kind, transform):
        data = CVUSADatasetEval(args.data, split=split, img_type=kind, transforms=transform)
        expected = 35532 if split == "train" else 8884
        if len(data) != expected:
            raise ValueError(f"Expected {expected} {split} samples")
        return DataLoader(data, batch_size=16, **loader_kwargs)

    val_ref = make_loader("test", "reference", reference_transform)
    val_query = make_loader("test", "query", query_transform)
    sim_dict = load_gps(args.gps, dataset.train_ids)
    sim_query = make_loader("train", "query", query_transform)
    sim_ref = make_loader("train", "reference", reference_transform)

    loss = InfoNCE(torch.nn.CrossEntropyLoss(label_smoothing=0.1), device=config.device)
    scaler = GradScaler(init_scale=2.0**10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    # Upstream computes the schedule before dropping the final incomplete batch.
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_training_steps=len(train_loader) * args.epochs,
        num_warmup_steps=len(train_loader),
    )
    dataset.shuffle(sim_dict, neighbour_select=64, neighbour_range=128)
    out.mkdir(parents=True, exist_ok=False)
    if adaptive:
        dataset.curriculum = RetrievalCurriculum(
            dataset, *sizes, **norm, seed=args.seed, log=out / "curriculum.csv"
        )

    best = 0
    with (out / "train.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "train_loss", "lr", "val_180_r1"])
        for epoch in range(1, args.epochs + 1):
            keep = get_dynamic_rotate_prob(epoch, args.epochs)
            fov = get_dynamic_fov(epoch, args.epochs, fov_start=360, fov_end=70)
            dataset.transforms_reference2 = build_satellite_dynamic_transforms(
                sizes[0], **norm, rotate_prob=keep
            )
            *_, dataset.transforms_query2 = get_transforms_train_singeo_rot(
                *sizes, **norm, fov=fov
            )
            # Hard-negative mining stays on the original linear schedule in both runs.
            _, sim_query.dataset.transforms = get_transforms_val(*sizes, **norm, fov=fov)
            if adaptive:
                dataset.curriculum.configure(epoch, args.epochs)
            print(
                f"Epoch {epoch}/{args.epochs}, linear FoV={fov:.2f}, keep={keep:.4f}",
                flush=True,
            )
            avg = train_contrast_singeo(
                config, model, train_loader, loss, optimizer, scheduler, scaler
            )
            val_r1 = None
            if epoch % 4 == 0 or epoch == args.epochs:
                val_r1 = evaluate(config, model, val_ref, val_query)
                _, sim_dict = calc_sim(config, model, sim_ref, sim_query)
                if val_r1 > best:
                    best = val_r1
                    torch.save(model.state_dict(), out / "weights_best.pth")
            writer.writerow([epoch, avg, optimizer.param_groups[0]["lr"], val_r1])
            stream.flush()
            dataset.shuffle(sim_dict, neighbour_select=64, neighbour_range=128)
    torch.save(model.state_dict(), out / "weights_end.pth")


if __name__ == "__main__":
    main()
