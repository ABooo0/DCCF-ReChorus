"""Time-prior augmentation and prototype regularization on top of DCCF."""

import math
import numpy as np
import torch
from torch.nn import functional as F

from models.general.DCCF import DCCF


class TIDCCF(DCCF):
    extra_log_args = DCCF.extra_log_args + ["time_mode", "time_ref", "time_window", "beta",
                                            "proto_reg", "balance_reg"]

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument("--time_mode", choices=("none", "base", "aug", "both"), default="both")
        parser.add_argument("--time_ref", choices=("user", "global"), default="user")
        parser.add_argument("--time_window", type=float, default=10)
        parser.add_argument("--beta", type=float, default=0.2)
        parser.add_argument("--proto_reg", type=float, default=0.01)
        parser.add_argument("--balance_reg", type=float, default=0.01)
        return DCCF.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.proto_reg, self.balance_reg = args.proto_reg, args.balance_reg

    def edge_priors(self, args, edges):
        if args.time_window <= 0 or not 0 <= args.beta <= 1:
            raise ValueError("time_window must be positive and beta must be in [0, 1]")
        if args.time_ref == "user":
            age = edges.groupby(level="user_id").rank(method="dense", ascending=False) - 1
        else:
            age = (edges.max() - edges) / 86400  # input timestamps are Unix seconds
        prior = args.beta + (1 - args.beta) * np.exp(-age.to_numpy() / args.time_window)
        prior = torch.from_numpy(prior).float().repeat(2)
        base = prior if args.time_mode in ("base", "both") else torch.ones_like(prior)
        aug = prior if args.time_mode in ("aug", "both") else None
        return base, aug

    def loss(self, out):
        loss = super().loss(out)
        for ids, table, centers in [(out["users"], self.user_embedding, self.user_intent),
                                    (out["positive"], self.item_embedding, self.item_intent)]:
            if self.proto_reg and centers.shape[1] > 1:
                prototypes = F.normalize(centers.T, dim=1)
                # Gram form avoids the unsupported CUDA backward of some pdist builds.
                upper = torch.triu_indices(len(prototypes), len(prototypes), 1, device=centers.device)
                cos = (prototypes @ prototypes.T)[upper[0], upper[1]]
                loss = loss + self.proto_reg * (torch.logsumexp(-4 * (1 - cos), 0) - math.log(len(cos)))
            if self.balance_reg:
                q = (table(ids.unique()) @ centers).softmax(dim=1).mean(0)
                loss = loss + self.balance_reg * (q * (q * len(q)).clamp_min(1e-12).log()).sum()
        return loss
