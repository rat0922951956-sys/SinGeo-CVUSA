"""Shared training step and retrieval inference for the CVUSA experiments."""

import time

import torch
from torch.cuda.amp import autocast
from torch.nn import functional as F
from tqdm import tqdm

from .utils import AverageMeter


def train_contrast_singeo(
    config, model, dataloader, loss_function, optimizer, scheduler, scaler
):
    model.train()
    losses = AverageMeter()
    optimizer.zero_grad(set_to_none=True)
    curriculum = getattr(dataloader.dataset, "curriculum", None)
    bar = tqdm(dataloader, disable=not config.verbose)
    for query1, query2, reference1, reference2, ids in bar:
        with autocast():
            q1, q2, r1, r2 = model(
                *(x.to(config.device) for x in (query1, query2, reference1, reference2))
            )
            # Preserve the original six symmetric InfoNCE terms and their order.
            scale = model.logit_scale
            loss = (
                loss_function(q1, r1, scale.exp())
                + 0.5 * loss_function(q1, q2, scale.exp())
                + 0.5 * loss_function(r1, r2, scale.exp())
                + 0.25 * loss_function(r1, q2, scale.exp())
                + 0.25 * loss_function(r2, q1, scale.exp())
                + 0.25 * loss_function(r2, q2, scale.exp())
            )
            losses.update(loss.item())
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_value_(model.parameters(), 100.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        scheduler.step()
        if curriculum is not None:
            curriculum.observe(ids, q1, r1)
        bar.set_postfix(loss=f"{losses.avg:.4f}", lr=optimizer.param_groups[0]["lr"])
    return losses.avg


def predict(train_config, model, dataloader):

    model.eval()

    # wait before starting progress bar
    time.sleep(0.1)

    if train_config.verbose:
        bar = tqdm(dataloader, total=len(dataloader))
    else:
        bar = dataloader

    img_features_list = []

    ids_list = []
    with torch.no_grad():

        for img, ids in bar:

            ids_list.append(ids)

            with autocast():

                img = img.to(train_config.device)
                img_feature = model(img)

                # normalize is calculated in fp32
                if train_config.normalize_features:
                    img_feature = F.normalize(img_feature, dim=-1)

            # save features in fp32 for sim calculation
            img_features_list.append(img_feature.to(torch.float32))

        # keep Features on GPU
        img_features = torch.cat(img_features_list, dim=0)
        ids_list = torch.cat(ids_list, dim=0).to(train_config.device)

    if train_config.verbose:
        bar.close()

    return img_features, ids_list
