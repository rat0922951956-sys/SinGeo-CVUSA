"""Training-only CVUSA curriculum based on lagged batch retrieval feedback."""

import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from singeo.dataset.cvusa import CVUSADatasetTrainSinGeo
from singeo.transforms import (
    build_satellite_dynamic_transforms,
    get_transforms_train_singeo_rot,
)


class FeedbackDataset(CVUSADatasetTrainSinGeo):
    def __getitem__(self, index):
        if hasattr(self, "curriculum"):
            group = self.curriculum.batch_groups[index // self.shuffle_batch_size]
            self.transforms_query2, self.transforms_reference2 = self.curriculum.transforms[
                group
            ]
        return super().__getitem__(index)


class RetrievalCurriculum:
    def __init__(self, dataset, image_size_sat, image_size_ground, mean, std, seed, log):
        self.dataset = dataset
        self.image_size_sat = image_size_sat
        self.image_size_ground = image_size_ground
        self.mean = mean
        self.std = std
        self.seed = seed
        self.ema = np.full(max(dataset.train_ids) + 1, 0.5, dtype=np.float32)
        self.progress = np.zeros(3)
        self.log = Path(log)
        with self.log.open("x", newline="") as stream:
            csv.writer(stream).writerow(
                [
                    "epoch",
                    "group",
                    "batches",
                    "previous_r1_ema",
                    "ground_fov",
                    "satellite_keep_probability",
                ]
            )

    @torch.no_grad()
    def observe(self, labels, ground, satellite):
        ground = normalize(ground.detach().float(), dim=1)
        satellite = normalize(satellite.detach().float(), dim=1)
        scores = ground @ satellite.T
        recovered = (scores > scores.diagonal()[:, None]).sum(dim=1).eq(0)
        ids = labels.detach().cpu().numpy()
        self.ema[ids] = 0.8 * self.ema[ids] + 0.2 * recovered.cpu().numpy()

    def configure(self, epoch, epochs):
        batch_size = self.dataset.shuffle_batch_size
        sample_ids = np.asarray(self.dataset.samples)
        if len(sample_ids) % batch_size:
            raise ValueError("The upstream hard-negative sampler must return complete batches")
        mastery = self.ema[sample_ids].reshape(-1, batch_size).mean(axis=1)
        groups = np.array_split(np.argsort(mastery, kind="stable"), 3)
        if any(len(group) == 0 for group in groups):
            raise ValueError("The training epoch must provide at least three batches")
        self.batch_groups = np.empty(len(mastery), dtype=np.int8)
        linear = epoch / epochs
        window = 4 * linear * (1 - linear)
        rows = []
        for group_id, indices in enumerate(groups):
            self.batch_groups[indices] = group_id
            score = float(mastery[indices].mean())
            feedback = 0 if epoch <= 4 else np.clip((score - 0.7) / 0.3, -1, 1)
            target = np.clip(linear + 0.12 * window * feedback, 0, 1)
            self.progress[group_id] = max(self.progress[group_id], target)
            rows.append(
                (
                    group_id,
                    score,
                    360 - 290 * self.progress[group_id],
                    1 - 0.75 * self.progress[group_id],
                )
            )
        if epoch > 4 and len(mastery) >= 10:
            rng = np.random.default_rng(self.seed + epoch)
            replay = rng.choice(len(mastery), len(mastery) // 10, replace=False)
            self.batch_groups[replay] = 3
            rows.append((3, float(mastery[replay].mean()), 360.0, 1 - 0.75 * linear))
        self.transforms = {}
        with self.log.open("a", newline="") as stream:
            writer = csv.writer(stream)
            names = ["hard", "middle", "easy", "panorama"]
            for group_id, score, fov, keep in rows:
                *_, ground = get_transforms_train_singeo_rot(
                    self.image_size_sat,
                    self.image_size_ground,
                    mean=self.mean,
                    std=self.std,
                    fov=float(fov),
                )
                satellite = build_satellite_dynamic_transforms(
                    self.image_size_sat,
                    self.mean,
                    self.std,
                    float(keep),
                )
                self.transforms[group_id] = ground, satellite
                count = int((self.batch_groups == group_id).sum())
                writer.writerow([epoch, names[group_id], count, score, fov, keep])
                print(
                    f"Feedback epoch {epoch}: {names[group_id]} batches={count} "
                    f"R@1 EMA={score:.4f} FoV={fov:.2f} satellite_keep={keep:.4f}",
                    flush=True,
                )
