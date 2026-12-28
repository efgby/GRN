"""Small CPU-capable training entry for the spatial GENELink smoke test.

This is intentionally separate from the legacy benchmark loop in main.py.
The global label is read from SVGRN's allcells_GRN.csv; spot-specific truth is
reserved for evaluation and is never used to construct the training label.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim import Adam

from model import GENELink
from spatial_context import knn_rbf_context
from spatial_evaluation import evaluate_spots
from spatial_preprocess import load_svgrn_example, train_val_test_spots


def load_global_label(dataset, root: Path) -> torch.Tensor:
    frame = pd.read_csv(root / "allcells_GRN.csv", index_col=0)
    frame.index = frame.index.astype(str)
    frame.columns = frame.columns.astype(str)
    if frame.index.has_duplicates:
        for target_name, group in frame.groupby(level=0, sort=False):
            if len(group) > 1 and not np.allclose(group.to_numpy(), group.iloc[[0]].to_numpy()):
                raise ValueError(f"Conflicting duplicate global target {target_name!r}")
        frame = frame[~frame.index.duplicated(keep="first")]
    gene_to_index = {name: i for i, name in enumerate(dataset.gene_names)}
    tf_names = [dataset.gene_names[i] for i in dataset.tf_indices]
    edge_to_index = {tuple(edge): i for i, edge in enumerate(dataset.edge_index.tolist())}
    label = np.zeros(len(dataset.edge_index), dtype=np.float32)
    for target_name in frame.index:
        if target_name not in gene_to_index:
            continue
        target = gene_to_index[target_name]
        for tf_name in frame.columns:
            if tf_name not in tf_names:
                continue
            tf = gene_to_index[tf_name]
            label[edge_to_index[(tf, target)]] = float(frame.loc[target_name, tf_name] != 0.0)
    return torch.from_numpy(label)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="SVGRN-main/in_sim/example_data")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output", default="results/spatial_cpu_smoke")
    args = parser.parse_args()

    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    device = torch.device("cpu")
    root = Path(args.data_root)
    dataset = load_svgrn_example(root)
    context = torch.from_numpy(knn_rbf_context(dataset.expression, dataset.coordinates, k=args.k))
    x = torch.from_numpy(dataset.expression.T.copy())
    adj = torch.eye(x.shape[0], dtype=torch.float32)
    edge_index = torch.from_numpy(dataset.edge_index)
    global_label = load_global_label(dataset, root)
    train_ids, val_ids, test_ids = train_val_test_spots(len(dataset.spot_names), seed=8)

    model = GENELink(
        input_dim=x.shape[1], hidden1_dim=32, hidden2_dim=16, hidden3_dim=16,
        output_dim=8, num_head1=1, num_head2=1, alpha=0.2, device=device,
        type="adaptive", reduction="mean", spatial_conditioned=True,
        spatial_hidden_dim=16, spatial_context_dim=context.shape[1],
    ).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr)
    start = time.time()
    logs = []
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()
        logits = model.forward_spatial(x, adj, edge_index, context, spot_chunk_size=4)
        labels = global_label.unsqueeze(0).expand(len(train_ids), -1)
        loss = F.binary_cross_entropy_with_logits(logits[train_ids], labels)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits = model.forward_spatial(x, adj, edge_index, context, spot_chunk_size=4)
        val_loss = F.binary_cross_entropy_with_logits(
            val_logits[val_ids], global_label.unsqueeze(0).expand(len(val_ids), -1)
        ).item()
        logs.append({"epoch": epoch + 1, "train_loss": float(loss.item()), "val_loss": val_loss})
        print(logs[-1])

    with torch.no_grad():
        final_logits = model.forward_spatial(x, adj, edge_index, context, spot_chunk_size=4)
    test_scores = torch.sigmoid(final_logits[test_ids]).cpu().numpy()
    test_truth = dataset.spot_truth[test_ids]
    metrics = evaluate_spots(test_scores, test_truth)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "test_scores.npy", test_scores)
    np.save(output / "test_truth.npy", test_truth)
    (output / "logs.json").write_text(json.dumps({
        "status": "non_formal_example_smoke_test",
        "epochs": logs,
        "metrics": metrics,
        "train_spots": train_ids.tolist(),
        "val_spots": val_ids.tolist(),
        "test_spots": test_ids.tolist(),
        "runtime_seconds": time.time() - start,
        "device": str(device),
    }, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"saved: {output}")


if __name__ == "__main__":
    main()
