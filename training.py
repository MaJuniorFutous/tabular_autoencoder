import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Literal

from utils.modules import CustomMSE, WeightedMSELoss


def train_model(
    model,
    dataloader,
    no_of_epochs: int,
    learning_rate: float = 1e-3,
    device: str = "cpu",
    loss_type: Literal["huber", "mse", "wmse"] = "wmse",
    log_every_n_epoch: int = 1,
    log_every_n_step: int = None,
    empty_cuda_cache: bool = False,
    cat_weight: float = None,
    verbose: bool = False,
):

    model.to(device)

    # Loss selection
    if loss_type == "huber":
        criterion = nn.HuberLoss()
    elif loss_type == "mse":
        criterion = CustomMSE(n_cont=model.no_of_cont)
    elif loss_type == "wmse":
        criterion = WeightedMSELoss(n_cont=model.no_of_cont)
    else:
        raise ValueError("Unknown loss type")

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    epoch_losses = []
    latents_per_epoch = []

    for epoch in range(no_of_epochs):
        model.train()
        epoch_loss = 0

        all_preds = []
        all_targets = []

        for i, batch in enumerate(dataloader):

            # unpack
            if len(batch) == 3:
                cont_x, cat_x, weights = batch
                weights = weights.to(device)
            else:
                raise ValueError("Dataloader must return (cont, cat, weights)")

            cont_x = cont_x.to(device)
            cat_x = cat_x.to(device)

            # Forward
            preds, latent = model(cont_x, cat_x)

            # Rebuild targets (embedding + cont)
            cat_embeddings = torch.cat(
                [
                    emb(cat_x[:, j])
                    for j, emb in enumerate(model.emb_vectors)
                ],
                dim=1,
            )

            target = torch.cat([cat_embeddings, cont_x], dim=1)

            # Loss
            if isinstance(criterion, WeightedMSELoss):
                loss = criterion(preds, target, weights, cat_weight)
            else:
                loss = criterion(preds, target)

            # Backprop
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            all_preds.append(preds.detach().cpu().numpy())
            all_targets.append(target.detach().cpu().numpy())

            if empty_cuda_cache and device == "cuda":
                torch.cuda.empty_cache()

        avg_loss = epoch_loss / len(dataloader)
        epoch_losses.append(avg_loss)

        if verbose and epoch % log_every_n_epoch == 0:
            print(f"Epoch {epoch}: loss={avg_loss:.4f}")

        # -------- LATENT COLLECTION --------
        model.eval()
        latents = []

        with torch.no_grad():
            for batch in dataloader:
                cont_x, cat_x, *_ = batch
                cont_x = cont_x.to(device)
                cat_x = cat_x.to(device)

                _, latent = model(cont_x, cat_x)
                latents.append(latent.cpu())

        latents = torch.cat(latents, dim=0).numpy()
        latents_per_epoch.append(latents)

    return model, epoch_losses, latents_per_epoch