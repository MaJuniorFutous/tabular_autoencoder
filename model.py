import math
from typing import List, Literal, Optional

import torch
import torch.nn as nn

from utils.modules import FiLM


def _initialize_weights(
    module,
    activation: Literal["leaky_relu", "relu"] = "leaky_relu",
    gain=1e-2,
    verbose=False,
):
    if isinstance(module, nn.Linear):
        if verbose:
            print(f"Initializing: {module}")

        if activation == "leaky_relu":
            nn.init.kaiming_normal_(
                module.weight,
                a=gain,
                mode="fan_in",
                nonlinearity="leaky_relu",
            )
        else:
            nn.init.kaiming_normal_(
                module.weight,
                mode="fan_in",
                nonlinearity="relu",
            )

        if module.bias is not None:
            nn.init.zeros_(module.bias)


class Base(nn.Module):
    def __init__(
        self,
        emb_dims,
        no_of_cont,
        hidden_layer_sizes,
        dropout_rates=None,
        padding_idx=None,
        activation_fn="leaky_relu",
        leaky_relu_gain=None,
        verbose=False,
    ):
        super().__init__()

        self.emb_dims = emb_dims
        self.no_of_cont = no_of_cont
        self.hidden_layer_sizes = hidden_layer_sizes
        self.dropout_rates = dropout_rates
        self.verbose = verbose

        # Activation
        if activation_fn == "relu":
            self.activation = nn.ReLU()
            self.leaky_relu_gain = None
        elif activation_fn == "leaky_relu":
            gain = leaky_relu_gain if leaky_relu_gain is not None else 1e-2
            self.activation = nn.LeakyReLU(negative_slope=gain)
            self.leaky_relu_gain = gain
        else:
            raise ValueError(f"Unsupported activation: {activation_fn}")

        self.activation_fn = activation_fn

        # Embeddings
        if padding_idx is not None:
            self.emb_vectors = nn.ModuleList(
                [nn.Embedding(x + 1, y, padding_idx=padding_idx) for x, y in emb_dims]
            )
        else:
            self.emb_vectors = nn.ModuleList(
                [nn.Embedding(x, y) for x, y in emb_dims]
            )

        no_of_embs = sum(y for _, y in emb_dims)
        self.in_features = no_of_embs + no_of_cont

        if verbose:
            print("Emb dims:", emb_dims)
            print("Input features:", self.in_features)


class AE(Base):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Assume first embedding is "user"
        self.user_embedding_size = self.emb_dims[0][1]
        self.user_embedding = self.emb_vectors[0]

        self._construct_layers()

        self.apply(
            lambda m: _initialize_weights(
                m,
                self.activation_fn,
                self.leaky_relu_gain,
                self.verbose,
            )
        )

    def _construct_layers(self):
        self.encoder = nn.ModuleList()
        self.film_projections = nn.ModuleList()

        prev_dim = self.in_features

        for i, layer_size in enumerate(self.hidden_layer_sizes):
            self.encoder.append(nn.Linear(prev_dim, layer_size))
            self.encoder.append(FiLM(layer_size, layer_size))
            self.film_projections.append(
                nn.Linear(self.user_embedding_size, layer_size)
            )
            self.encoder.append(self.activation)

            if self.dropout_rates and i < len(self.dropout_rates):
                self.encoder.append(nn.Dropout(self.dropout_rates[i]))

            prev_dim = layer_size

        # Projection for user embedding into latent
        self.user_projection = nn.Linear(
            self.user_embedding_size, self.hidden_layer_sizes[-1]
        )

        # Decoder
        decoder_layers = []
        rev_sizes = list(reversed(self.hidden_layer_sizes))

        for i in range(len(rev_sizes) - 1):
            decoder_layers.append(nn.Linear(rev_sizes[i], rev_sizes[i + 1]))
            decoder_layers.append(self.activation)

        decoder_layers.append(nn.Linear(rev_sizes[-1], self.in_features))

        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, cont_data, cat_data):
        # Embeddings
        emb_list = [
            emb(cat_data[:, i]) for i, emb in enumerate(self.emb_vectors)
        ]
        x = torch.cat(emb_list, dim=1)

        # Add continuous
        if self.no_of_cont > 0:
            x = torch.cat([x, cont_data], dim=1)

        # User embedding
        user_emb = self.user_embedding(cat_data[:, 0])

        # Encoder with FiLM
        film_idx = 0
        for module in self.encoder:
            if isinstance(module, FiLM):
                cond = self.film_projections[film_idx](user_emb)
                x = module(x, cond)
                film_idx += 1
            else:
                x = module(x)

        # Concatenate user projection into latent
        latent = torch.cat([x, self.user_projection(user_emb)], dim=1)

        # Decode
        out = self.decoder(x)

        return out, latent