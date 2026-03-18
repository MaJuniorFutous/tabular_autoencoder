import torch
import numpy as np
import pandas as pd
from typing import List, Optional


def evaluate_model(
    model,
    dataloader,
    cont_features: List[str],
    cat_features: List[str],
    cat_error_weights: Optional[float] = None,
    pandas_df: Optional[pd.DataFrame] = None,
    device: str = "cpu",
):
    """
    Evaluates reconstruction error of autoencoder model.

    Returns:
        model,
        reconstruction_errors_per_feature_df,
        reconstruction_errors_mse_df
        OR (if pandas_df provided)
        model, merged_results_df
    """

    if cat_error_weights is not None:
        assert 0 <= cat_error_weights <= 2, \
            "cat_error_weights must be between 0 and 2."

    model.eval()

    reconstruction_errors_per_feature = []
    reconstruction_errors_mse = []

    with torch.inference_mode():
        for batch in dataloader:
            # Expected: (cont, cat, label/weight)
            cont_x, cat_x = batch[0], batch[1]

            cont_x = cont_x.to(device)
            cat_x = cat_x.to(device)

            # ---- Embedding step (manual reconstruction target) ----
            cat_embeddings = []
            for j, emb_layer in enumerate(model.emb_vectors):
                # Safety check
                if torch.max(cat_x[:, j]) >= emb_layer.num_embeddings:
                    raise ValueError(
                        f"Feature {j} has values outside embedding range"
                    )

                emb = emb_layer(cat_x[:, j])
                cat_embeddings.append(emb)

            cat_embeddings = torch.cat(cat_embeddings, dim=1)

            # Combine inputs (target for reconstruction)
            combined_inputs = torch.cat([cat_embeddings, cont_x], dim=1)

            # ---- Forward pass ----
            preds, _ = model(cont_x, cat_x)

            if preds.shape != combined_inputs.shape:
                raise ValueError(
                    f"Shape mismatch: preds {preds.shape} vs inputs {combined_inputs.shape}"
                )

            # ---- Reconstruction error ----
            errors = (preds - combined_inputs) ** 2

            # ---- Categorical feature errors ----
            start_idx = 0
            mean_cat_errors = []

            for j, emb_layer in enumerate(model.emb_vectors):
                emb_dim = emb_layer.embedding_dim
                end_idx = start_idx + emb_dim

                # Mean error across embedding dims
                cat_err = errors[:, start_idx:end_idx].mean(dim=1, keepdim=True)
                mean_cat_errors.append(cat_err)

                start_idx = end_idx

            mean_cat_errors = torch.cat(mean_cat_errors, dim=1)

            # ---- Continuous feature errors ----
            cont_errors = errors[:, -cont_x.shape[1]:]

            # ---- Weighting ----
            if cat_error_weights is not None:
                ecat = mean_cat_errors * cat_error_weights
                econt = cont_errors * (2 - cat_error_weights)
            else:
                ecat = mean_cat_errors
                econt = cont_errors

            combined_errors = torch.cat([ecat, econt], dim=1)

            # ---- Sample-level MSE ----
            sample_errors = combined_errors.mean(dim=1)

            reconstruction_errors_per_feature.append(
                combined_errors.cpu().numpy()
            )
            reconstruction_errors_mse.append(
                sample_errors.cpu().numpy()
            )

    # ---- Convert to DataFrames ----
    reconstruction_errors_per_feature = np.vstack(
        reconstruction_errors_per_feature
    )
    reconstruction_errors_mse = np.concatenate(
        reconstruction_errors_mse
    )

    feature_names = cat_features + cont_features

    reconstruction_errors_per_feature_df = pd.DataFrame(
        reconstruction_errors_per_feature,
        columns=[f"Error_{col}" for col in feature_names],
    )

    reconstruction_errors_mse_df = pd.DataFrame(
        reconstruction_errors_mse,
        columns=["Reconstruction_Error_MSE"],
    )

    # ---- Merge with original dataframe if provided ----
    if pandas_df is not None and not pandas_df.empty:
        pandas_df = pandas_df.reset_index(drop=True)

        results_df = pd.concat(
            [
                pandas_df,
                reconstruction_errors_per_feature_df,
                reconstruction_errors_mse_df,
            ],
            axis=1,
        )
        return model, results_df

    return model, reconstruction_errors_per_feature_df, reconstruction_errors_mse_df