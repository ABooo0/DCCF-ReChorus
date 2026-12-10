"""Time-prior augmentation and prototype regularization on top of DCCF."""

import math
import numpy as np
import torch
from torch.nn import functional as F

from models.general.DCCF import DCCF


class TIDCCF(DCCF):
    extra_log_args = DCCF.extra_log_args + ["time_mode", "time_ref", "time_window", "beta",
                                            "proto_reg", "balance_reg", "intent_routing", "intent_temp"]

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument("--time_mode", choices=("none", "base", "aug", "both"), default="both")
        parser.add_argument("--time_ref", choices=("user", "global"), default="user")
        parser.add_argument("--time_window", type=float, default=10)
        parser.add_argument("--beta", type=float, default=0.2)
        parser.add_argument("--proto_reg", type=float, default=0.01)
        parser.add_argument("--balance_reg", type=float, default=0.01)
        parser.add_argument("--intent_routing", choices=("dot", "cosine"), default="cosine")
        parser.add_argument("--intent_temp", type=float, default=0.2)
        return DCCF.parse_model_args(parser)

    def __init__(self, args, corpus):
        if not math.isfinite(args.intent_temp) or args.intent_temp <= 0:
            raise ValueError("intent_temp must be finite and positive")
        super().__init__(args, corpus)
        self.proto_reg, self.balance_reg = args.proto_reg, args.balance_reg
        self.intent_routing, self.intent_temp = args.intent_routing, args.intent_temp

    def route_intent(self, features, prototypes):
        if self.intent_routing == "dot":
            return super().route_intent(features, prototypes)
        unit_features = F.normalize(features, dim=1)
        unit_prototypes = F.normalize(prototypes, dim=0)
        return ((unit_features @ unit_prototypes) / self.intent_temp).softmax(dim=1)

    def edge_priors(self, args, edges):
        if not math.isfinite(args.time_window) or args.time_window <= 0 or not 0 <= args.beta <= 1:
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
                q = self.route_intent(table(ids.unique()), centers).mean(0)
                loss = loss + self.balance_reg * (q * (q * len(q)).clamp_min(1e-12).log()).sum()
        return loss
