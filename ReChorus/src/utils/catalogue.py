"""Full-catalogue ranks for single-positive recommendation evaluation."""

from collections import defaultdict

import numpy as np
import torch


def embedding_pairs(model, name):
    if name in ("DCCF", "TIDCCF"):
        embeddings = model.cached_embeddings
        if embeddings is None:
            embeddings = model.propagate()[0]
        return [embeddings.split((model.user_num, model.item_num))]
    if name == "LightGCN":
        users = torch.arange(model.user_num, device=model.device)
        items = torch.arange(model.item_num, device=model.device)
        return [model.encoder(users, items)]
    if name == "BUIR":
        u, i = model.user_online.weight, model.item_online.weight
        return [(model.predictor(u), i), (u, model.predictor(i))]
    if name == "POP":
        return [(torch.ones((model.user_num, 1), device=model.device, dtype=torch.float64),
                 torch.as_tensor(model.popularity, device=model.device)[:, None])]
    if name in ("BPRMF", "DirectAU"):
        return [(model.u_embeddings.weight, model.i_embeddings.weight)]
    raise ValueError(f"Unsupported model {name}")


@torch.no_grad()
def catalogue_ranks(model, name, corpus, split, *, verify_scores=False, dev_only_mask=False):
    model.eval()
    pairs = embedding_pairs(model, name)
    frame = corpus.data_df[split]
    residual = corpus.residual_clicked_set
    if split == "dev" and dev_only_mask and "test" in corpus.data_df:
        residual = defaultdict(set)
        for uid, iid in zip(frame.user_id, frame.item_id):
            residual[uid].add(iid)
    all_ranks = []
    for start in range(0, len(frame), 128):
        batch = frame.iloc[start:start + 128]
        uids = batch.user_id.to_numpy().copy()
        users = torch.tensor(uids, dtype=torch.long, device=model.device)
        targets = torch.tensor(batch.item_id.to_numpy().copy(), dtype=torch.long, device=model.device)
        scores = sum(u[users] @ i.T for u, i in pairs)
        threshold = scores.gather(1, targets[:, None])
        if verify_scores and start == 0:
            candidates = torch.stack((targets, (targets % (model.item_num - 1)) + 1), dim=1)
            native = model({"user_id": users, "item_id": candidates,
                            "phase": split, "batch_size": len(batch)})["prediction"]
            torch.testing.assert_close(scores.gather(1, candidates), native, rtol=1e-4, atol=2e-5)
        scores[:, 0] = -torch.inf
        row_idx, col_idx = [], []
        for row, uid in enumerate(uids):
            seen = corpus.train_clicked_set[uid] | residual[uid]
            row_idx.extend([row] * len(seen))
            col_idx.extend(seen)
        scores[row_idx, col_idx] = -torch.inf
        # Count the held-out item separately from its masked catalogue entry.
        all_ranks.append((1 + (scores >= threshold).sum(1)).cpu().numpy())
    return np.concatenate(all_ranks)


def metrics_from_ranks(ranks, topk, metrics):
    evaluations = {}
    for k in topk:
        hit = ranks <= k
        for metric in metrics:
            key = f"{metric}@{k}"
            if metric == "HR":
                evaluations[key] = hit.mean()
            elif metric == "NDCG":
                evaluations[key] = (hit / np.log2(ranks + 1)).mean()
            else:
                raise ValueError(f"Undefined evaluation metric: {metric}.")
    return evaluations
