"""Pure PyTorch port of Ren et al., Disentangled Contrastive Collaborative Filtering."""

import torch
from torch import nn
from torch.nn import functional as F

from models.BaseModel import GeneralModel


class DCCF(GeneralModel):
    reader, runner = "BaseReader", "BaseRunner"
    extra_log_args = ["emb_size", "n_layers", "n_intents", "temp", "ssl_reg", "batch_size"]

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument("--emb_size", type=int, default=64)
        parser.add_argument("--n_layers", type=int, default=2)
        parser.add_argument("--n_intents", type=int, default=128)
        parser.add_argument("--temp", type=float, default=1.0)
        parser.add_argument("--emb_reg", type=float, default=2.5e-5)
        parser.add_argument("--cen_reg", type=float, default=5e-3)
        parser.add_argument("--ssl_reg", type=float, default=0.1)
        for channel in ("int", "gaa", "iaa"):
            parser.add_argument(f"--use_{channel}", type=int, choices=(0, 1), default=1)
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.n_layers, self.temp = args.n_layers, args.temp
        self.emb_reg, self.cen_reg, self.ssl_reg = args.emb_reg, args.cen_reg, args.ssl_reg
        self.use_int, self.use_gaa, self.use_iaa = args.use_int, args.use_gaa, args.use_iaa
        if min(args.emb_size, args.n_layers, args.n_intents, args.temp) <= 0:
            raise ValueError("Embedding size, layers, intents and temperature must be positive")
        self.user_embedding = nn.Embedding(self.user_num, args.emb_size)
        self.item_embedding = nn.Embedding(self.item_num, args.emb_size)
        self.user_intent = nn.Parameter(torch.empty(args.emb_size, args.n_intents))
        self.item_intent = nn.Parameter(torch.empty(args.emb_size, args.n_intents))
        for parameter in self.parameters():
            nn.init.xavier_normal_(parameter)

        edges = corpus.data_df["train"].groupby(["user_id", "item_id"], sort=True).time.max()
        users = torch.from_numpy(edges.index.get_level_values("user_id").to_numpy().copy()).long()
        items = torch.from_numpy(edges.index.get_level_values("item_id").to_numpy().copy()).long() + self.user_num
        head, tail = torch.cat((users, items)), torch.cat((items, users))
        self.register_buffer("head", head, persistent=False)
        self.register_buffer("tail", tail, persistent=False)
        base, aug = self.edge_priors(args, edges)
        self.register_buffer("aug_prior", aug, persistent=False)
        degree = base.new_zeros(self.user_num + self.item_num).index_add_(0, head, base)
        inv = degree.masked_fill(degree == 0, 1).rsqrt()
        values = base * inv[head] * inv[tail]
        graph = torch.sparse_coo_tensor(torch.stack((head, tail)), values, (len(degree), len(degree)))
        self.register_buffer("graph", graph.coalesce(), persistent=False)
        self.cached_embeddings = None
        self.diagnostic_losses = None

    def edge_priors(self, args, edges):
        return torch.ones(2 * len(edges)), None

    def train(self, mode=True):
        if mode:
            self.cached_embeddings = None
        return super().train(mode)

    def load_state_dict(self, *args, **kwargs):
        self.cached_embeddings = None
        return super().load_state_dict(*args, **kwargs)

    def route_intent(self, features, prototypes):
        return (features @ prototypes).softmax(1)

    def adaptive(self, view, features):
        normalized = F.normalize(view, dim=1)
        count = self.head.numel() // 2
        # Cosine similarity is symmetric, so evaluate each undirected edge once.
        scores = (normalized[self.head[:count]] * normalized[self.tail[:count]]).sum(1)
        weights = ((scores + 1) * 0.5).repeat(2)
        if self.aug_prior is not None:
            weights = weights * self.aug_prior
        degree = weights.new_zeros(len(features)).index_add_(0, self.head, weights)
        weights = weights / degree.masked_fill(degree == 0, 1)[self.head]
        return torch.zeros_like(features).index_add_(0, self.head, weights[:, None] * features[self.tail])

    def propagate(self):
        features = torch.cat((self.user_embedding.weight, self.item_embedding.weight))
        total = features
        views = []
        for _ in range(self.n_layers):
            graph = torch.sparse.mm(self.graph, features)
            channels = []
            if self.use_int or self.use_iaa:
                user, item = features.split((self.user_num, self.item_num))
                intent = torch.cat((self.route_intent(user, self.user_intent) @ self.user_intent.T,
                                    self.route_intent(item, self.item_intent) @ self.item_intent.T))
                if self.use_int:
                    channels.append(intent)
            if self.use_gaa:
                channels.append(self.adaptive(graph, features))
            if self.use_iaa:
                channels.append(self.adaptive(intent, features))
            features = features + graph
            for channel in channels:
                features = features + channel
            total = total + features
            views.append((graph, channels))
        return total, views

    def forward(self, feed):
        if self.training:
            embeddings, views = self.propagate()
        else:
            if self.cached_embeddings is None:
                with torch.no_grad():
                    self.cached_embeddings = self.propagate()[0]
            embeddings = self.cached_embeddings
        users, items = feed["user_id"], feed["item_id"]
        prediction = (embeddings[users, None] * embeddings[items + self.user_num]).sum(-1)
        out = {"prediction": prediction}
        if self.training:
            out.update(users=users, items=items, positive=feed["pos_item"], views=views)
        return out

    def contrast(self, views, users, positives):
        loss = self.user_intent.new_zeros(())
        for ids in (users.unique(), positives.unique() + self.user_num):
            labels = torch.arange(len(ids), device=ids.device)
            for graph, channels in views:
                anchors = F.normalize(graph[ids], dim=1)
                for channel in channels:
                    logits = anchors @ F.normalize(channel[ids], dim=1).T / self.temp
                    loss = loss + F.cross_entropy(logits, labels)
        return loss

    def loss(self, out):
        # BaseRunner has restored the target to column zero before calling loss().
        scores = out["prediction"]
        ranking = F.softplus(scores[:, 1:] - scores[:, :1]).mean()
        ego = self.user_embedding(out["users"]).square().sum() + self.item_embedding(out["items"]).square().sum()
        centers = self.user_intent.square().sum() + self.item_intent.square().sum()
        emb_loss, cen_loss = self.emb_reg * ego, self.cen_reg * centers
        loss = ranking + emb_loss + cen_loss
        cl_loss = None
        if self.ssl_reg:
            cl_loss = self.ssl_reg * self.contrast(out["views"], out["users"], out["positive"])
            loss = loss + cl_loss
        if self.diagnostic_losses is not None:
            with torch.no_grad():
                self.diagnostic_losses += torch.stack(
                    (ranking, emb_loss, cen_loss, cl_loss if cl_loss is not None else loss.new_zeros(()))
                )
                self.diagnostic_batches += 1
        return loss

    def start_epoch_diagnostics(self):
        self.diagnostic_losses = self.user_intent.new_zeros(4)
        self.diagnostic_batches = 0

    @torch.no_grad()
    def intent_statistics(self, features, prototypes):
        probs = self.route_intent(features, prototypes).double()
        mean = probs.mean(0)
        mean_entropy = -(mean * mean.clamp_min(1e-12).log()).sum()
        node_entropy = -(probs * probs.clamp_min(1e-12).log()).sum(1).mean()
        return {
            "mean_prototype_norm": float(prototypes.norm(dim=0).mean()),
            "mean_top_probability": float(probs.max(1).values.mean()),
            "mean_assignment_entropy": float(node_entropy),
            "effective_intents": float(mean_entropy.exp()),
            "mutual_information": float(mean_entropy - node_entropy),
        }

    @torch.no_grad()
    def epoch_diagnostics(self):
        loss_keys = ("bpr_loss", "emb_loss", "cen_loss", "cl_loss")
        stats = dict(zip(loss_keys, (self.diagnostic_losses / self.diagnostic_batches).tolist()))
        self.diagnostic_losses = None
        output = self.cached_embeddings if self.cached_embeddings is not None else self.propagate()[0]
        nodes = self.head.unique()
        initial = torch.cat((self.user_embedding.weight, self.item_embedding.weight))
        stats["mean_output_norm"] = float(output[nodes].norm(dim=1).mean())
        stats["mean_initial_norm"] = float(initial[nodes].norm(dim=1).mean())
        for side, ids, weight, prototype in (
            ("user", nodes[nodes < self.user_num], self.user_embedding.weight, self.user_intent),
            ("item", nodes[nodes >= self.user_num] - self.user_num, self.item_embedding.weight, self.item_intent),
        ):
            stats.update({f"{key}_{side}": value for key, value in self.intent_statistics(weight[ids], prototype).items()})
        return stats

    class Dataset(GeneralModel.Dataset):
        def _get_feed_dict(self, index):
            feed = super()._get_feed_dict(index)
            if self.phase == "train":
                feed["pos_item"] = self.data["item_id"][index]
            return feed
