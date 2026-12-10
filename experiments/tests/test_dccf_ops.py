"""Check the ReChorus port against dense equations on a graph with isolated IDs."""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ReChorus" / "src"))
from models.general.DCCF import DCCF
from models.general.TIDCCF import TIDCCF


def make_model(model_type, *extra):
    parser = model_type.parse_model_args(argparse.ArgumentParser())
    args = parser.parse_args(["--emb_size", "4", "--n_intents", "3", *extra])
    args.device = torch.device("cpu")
    frame = pd.DataFrame({"user_id": [1, 1, 1, 2, 2], "item_id": [1, 2, 3, 1, 3],
                          "time": [10, 20, 20, 5, 7]})
    return model_type(args, SimpleNamespace(n_users=4, n_items=5, data_df={"train": frame}))


class TestDCCF(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def test_propagation_and_gradients(self):
        model = make_model(DCCF).double()
        adjacency = torch.zeros(9, 9, dtype=torch.double)
        for user, item in [(1, 1), (1, 2), (1, 3), (2, 1), (2, 3)]:
            adjacency[user, item + 4] = adjacency[item + 4, user] = 1
        degree = adjacency.sum(1).clamp_min(1).rsqrt()
        base = degree[:, None] * adjacency * degree
        torch.testing.assert_close(model.graph.to_dense(), base, rtol=1e-6, atol=1e-7)
        features = torch.cat((model.user_embedding.weight, model.item_embedding.weight))
        total = features
        for _ in range(2):
            graph = base @ features
            intent = torch.cat([(x @ p).softmax(1) @ p.T for x, p in
                                zip(features.split((4, 5)), (model.user_intent, model.item_intent))])
            augmented = []
            for view in (graph, intent):
                unit = F.normalize(view, dim=1)
                weights = adjacency * ((unit @ unit.T + 1) / 2)
                augmented.append((weights / weights.sum(1, keepdim=True).clamp_min(1e-12)) @ features)
            features = features + graph + intent + augmented[0] + augmented[1]
            total = total + features
        actual = model.propagate()[0]
        torch.testing.assert_close(actual, total, rtol=1e-5, atol=1e-5)
        params = tuple(model.parameters())
        grad_actual = torch.autograd.grad(actual.square().sum(), params)
        grad_ref = torch.autograd.grad(total.square().sum(), params)
        for a, b in zip(grad_actual, grad_ref):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)

    def test_contrast(self):
        model = make_model(DCCF)
        users, pos = torch.tensor([1, 2, 1]), torch.tensor([2, 1, 2])
        _, views = model.propagate()
        loss = torch.tensor(0.)
        for graph, channels in views:
            for ids in (torch.tensor([1, 2]), torch.tensor([5, 6])):
                anchor = F.normalize(graph[ids], dim=1)
                for view in channels:
                    sim = (anchor @ F.normalize(view[ids], dim=1).T / model.temp).exp()
                    loss -= (sim.diag() / sim.sum(1)).log().mean()
        torch.testing.assert_close(model.contrast(views, users, pos), loss)

    def test_cache(self):
        model = make_model(DCCF).eval()
        feed = {"user_id": torch.tensor([1]), "item_id": torch.tensor([[1, 2]])}
        model(feed)
        cache = model.cached_embeddings
        model(feed)
        self.assertIs(cache, model.cached_embeddings)
        model.load_state_dict(model.state_dict())
        self.assertIsNone(model.cached_embeddings)
        model(feed)
        model.train()
        self.assertIsNone(model.cached_embeddings)

    def test_runner_shuffle_preserves_bpr_and_positive_contrast(self):
        model = make_model(DCCF)
        frame = pd.DataFrame({"user_id": [1, 2], "item_id": [2, 3], "neg_items": [[4], [2]]})
        corpus = SimpleNamespace(data_df={"train": frame})
        dataset = model.Dataset(model, corpus, "train")
        feed = dataset.collate_batch([dataset[i] for i in range(len(dataset))])
        original = feed["item_id"].clone()
        order = torch.tensor([[1, 0], [0, 1]])
        feed["item_id"] = original.gather(1, order)
        out = model(feed)
        out["prediction"] = torch.zeros_like(out["prediction"]).scatter(1, order, out["prediction"])
        torch.testing.assert_close(out["positive"], original[:, 0])
        features, _ = model.propagate()
        u, pos, neg = out["users"], original[:, 0], original[:, 1]
        margin = (features[u] * (features[neg + model.user_num] - features[pos + model.user_num])).sum(1)
        ego = sum(x.square().sum() for x in (model.user_embedding(u), model.item_embedding(pos), model.item_embedding(neg)))
        centers = model.user_intent.square().sum() + model.item_intent.square().sum()
        expected = (F.softplus(margin).mean() + model.emb_reg * ego + model.cen_reg * centers
                    + model.ssl_reg * model.contrast(out["views"], u, pos))
        torch.testing.assert_close(model.loss(out), expected)

    def test_time_prior_and_disabled_modules(self):
        base = make_model(DCCF)
        ti = make_model(TIDCCF, "--time_mode", "none", "--proto_reg", "0", "--balance_reg", "0")
        ti.load_state_dict(base.state_dict())
        feed = {"user_id": torch.tensor([1, 2]), "item_id": torch.tensor([[2, 4], [3, 2]]),
                "pos_item": torch.tensor([2, 3])}
        torch.testing.assert_close(ti.loss(ti(feed)), base.loss(base(feed)))
        weighted = make_model(TIDCCF, "--time_window", "1", "--beta", "0")
        priors = torch.tensor([-1., 0., 0., -1., 0.]).exp().repeat(2)
        torch.testing.assert_close(weighted.aug_prior, priors)
        weighted.loss(weighted(feed)).backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in weighted.parameters()))


if __name__ == "__main__":
    unittest.main()
