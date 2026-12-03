"""ResT v2 on GPDS: the same model with a validation split and a protocol fixed before training.

v1 (train_gpds_sampled.py) picked the epoch and the threshold on the 30 test
writers, so its 75.2% is optimistic. v2 fixes the protocol up front:

    writers     105 train / 15 validation / 30 test. The 30 test writers and
                their 1,920 test pairs are exactly v1's (and the Weka hold-out's,
                datamining/data/gpds_pairs_test.arff, row for row).
    selection   best epoch = highest validation AUC; threshold = the validation
                accuracy-maximising distance threshold of that epoch. The test
                writers are touched ONCE, after training, with that threshold.
    training    64 fresh balanced pairs per train writer per epoch (resampled
                every epoch), up to 30 epochs, early stop after 6 epochs without
                a validation AUC gain. Adam with a lower learning rate for the
                pretrained ViT branch (1e-5) than for the rest (5e-5), 1 warm-up
                epoch then cosine decay. Same augmentation and loss as v1.
    timing      GPU and CPU milliseconds per pair on the test pairs.

Colab sessions end, so every epoch also writes <output>_last.pt with the
optimizer state; run the same command again and it resumes from there.

Outputs next to --output:

    <name>_best.pt              best-on-validation weights; metrics.threshold is the
                                validation threshold, so webapp/app.py can load it
    <name>_last.pt              resume state (delete it to start over)
    <name>_report.json          protocol, per-epoch history, final test metrics
    <name>_test_distances.csv   one row per test pair, same order as the Weka test ARFF
    <name>_embeddings.npz       (--export-embeddings) encoder embedding of every image

Usage (Colab, T4):

    python train_gpds_v2.py --gpds-root /content/gpds --vit-npz ViT-B_16.npz \\
        --output /content/drive/MyDrive/ResT/checkpoints/rest_gpds_v2 --export-embeddings
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from rest_siamese import ContrastiveLoss, ResTConfig, ResTEncoder, SiameseResT
from train_cedar import (
    CedarPairDataset,
    SignatureTransform,
    atomic_torch_save,
    compute_metrics,
    load_vit_b16_imagenet21k,
    seed_everything,
)
from train_gpds_sampled import format_seconds, make_loader, scan_gpds, split_writers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpds-root", type=Path, required=True)
    parser.add_argument("--vit-npz", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="path prefix, e.g. checkpoints/rest_gpds_v2")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6, help="early stop after this many epochs without a val AUC gain")
    parser.add_argument("--validation-writers", type=int, default=15)
    parser.add_argument("--pairs-per-writer", type=int, default=64)
    parser.add_argument("--eval-pairs-per-writer", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=5e-5, help="shared conv, ResNet-18 branch")
    parser.add_argument("--vit-learning-rate", type=float, default=1e-5, help="pretrained ViT branch")
    parser.add_argument("--warmup-epochs", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026, help="must stay 2026 to keep v1's test writers and pairs")
    parser.add_argument("--no-gradient-checkpointing", action="store_true",
                        help="faster, but needs more GPU memory (try with --batch-size 16 if it runs out)")
    parser.add_argument("--max-train-batches", type=int, default=0, help="smoke test: stop each epoch early")
    parser.add_argument("--export-embeddings", action="store_true")
    parser.add_argument("--log-every", type=int, default=20)
    return parser.parse_args()


def split_validation(train_writers: list[str], count: int, seed: int) -> tuple[list[str], list[str]]:
    """Carve validation writers out of v1's 120 training writers; the test writers are untouched."""
    shuffled = sorted(train_writers)
    random.Random(seed + 7).shuffle(shuffled)
    return sorted(shuffled[count:]), sorted(shuffled[:count])


@torch.no_grad()
def distances_for(model: SiameseResT, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, float]:
    """Distances, labels and GPU milliseconds per pair (forward pass only)."""
    model.eval()
    distances, labels, seconds = [], [], 0.0
    for reference, query, label in loader:
        reference = reference.to(device, non_blocking=True)
        query = query.to(device, non_blocking=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            _, _, distance = model(reference, query)
        torch.cuda.synchronize()
        seconds += time.perf_counter() - start
        distances.append(distance.float().cpu().numpy())
        labels.append(label.numpy())
    distances, labels = np.concatenate(distances), np.concatenate(labels)
    return distances, labels, 1000 * seconds / len(labels)


def accuracy_at(distances: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, float]:
    genuine = distances <= threshold
    positive = labels == 1
    return {
        "accuracy": float(np.mean(genuine == positive)),
        "far": float(np.mean(genuine[~positive])),  # forgeries accepted
        "frr": float(np.mean(~genuine[positive])),  # genuine rejected
    }


@torch.no_grad()
def cpu_ms_per_pair(model: SiameseResT, dataset: CedarPairDataset, pairs: int = 16) -> float:
    """Batch-size-1 fp32 CPU latency, like the web app. Colab CPUs are slow; re-measure locally for the report."""
    cpu_model = SiameseResT(ResTEncoder(ResTConfig(**{**asdict(model.encoder.config), "gradient_checkpointing": False})))
    cpu_model.load_state_dict({k: v.float().cpu() for k, v in model.state_dict().items()})
    cpu_model.eval()
    torch.set_num_threads(os.cpu_count() or 1)
    reference, query, _ = dataset[0]
    cpu_model(reference[None], query[None])  # warm-up
    start = time.perf_counter()
    for index in range(pairs):
        reference, query, _ = dataset[index]
        cpu_model(reference[None], query[None])
    return 1000 * (time.perf_counter() - start) / pairs


@torch.no_grad()
def export_embeddings(model: SiameseResT, writers: dict, splits: dict[str, str], path: Path, device: torch.device) -> None:
    transform = SignatureTransform(training=False)
    model.eval()
    names, writer_ids, kinds, split_names, vectors = [], [], [], [], []
    batch: list[torch.Tensor] = []

    def flush() -> None:
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            vectors.append(model.encoder(torch.stack(batch).to(device)).float().cpu().numpy())
        batch.clear()

    for writer in sorted(writers):
        for kind in ("genuine", "forged"):
            for image in writers[writer][kind]:
                names.append(image.name)
                writer_ids.append(writer)
                kinds.append(kind)
                split_names.append(splits[writer])
                batch.append(transform(image))
                if len(batch) == 64:
                    flush()
    if batch:
        flush()
    np.savez_compressed(path, file=np.array(names), writer=np.array(writer_ids), kind=np.array(kinds),
                        split=np.array(split_names), embedding=np.concatenate(vectors).astype(np.float16))
    print(f"saved_embeddings={path} images={len(names)}", flush=True)


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Training needs a CUDA GPU (use Colab: Runtime > Change runtime type > T4 GPU).")
    seed_everything(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    prefix = args.output
    prefix.parent.mkdir(parents=True, exist_ok=True)
    best_path = prefix.with_name(prefix.name + "_best.pt")
    last_path = prefix.with_name(prefix.name + "_last.pt")
    report_path = prefix.with_name(prefix.name + "_report.json")

    writers = scan_gpds(args.gpds_root)
    v1_train, test_writers = split_writers(list(writers), train_count=120, seed=args.seed)
    train_writers, validation_writers = split_validation(v1_train, args.validation_writers, args.seed)

    train_set = CedarPairDataset(writers, train_writers, args.pairs_per_writer, training=True, seed=args.seed)
    validation_set = CedarPairDataset(writers, validation_writers, args.eval_pairs_per_writer, training=False,
                                      seed=args.seed + 200_000)
    # Same writers, pairs per writer and seed as v1, so these are v1's 1,920 test pairs.
    test_set = CedarPairDataset(writers, test_writers, args.eval_pairs_per_writer, training=False,
                                seed=args.seed + 100_000)
    train_loader = make_loader(train_set, args.batch_size, args.num_workers)
    validation_loader = make_loader(validation_set, args.batch_size, args.num_workers)
    test_loader = make_loader(test_set, args.batch_size, args.num_workers)

    config = ResTConfig(gradient_checkpointing=not args.no_gradient_checkpointing)
    encoder = ResTEncoder(config)
    initialization = load_vit_b16_imagenet21k(encoder, args.vit_npz)
    model = SiameseResT(encoder).to(device)
    criterion = ContrastiveLoss(margin=1.0, positive_weight=1.0, negative_weight=1.0)
    vit_parameters = list(model.encoder.global_branch.parameters())
    vit_ids = {id(p) for p in vit_parameters}
    other_parameters = [p for p in model.parameters() if id(p) not in vit_ids]
    optimizer = torch.optim.Adam([
        {"params": vit_parameters, "lr": args.vit_learning_rate},
        {"params": other_parameters, "lr": args.learning_rate},
    ])
    steps_per_epoch = args.max_train_batches or len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, int(args.warmup_epochs * steps_per_epoch))

    def schedule(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler("cuda")

    protocol = {
        "script": Path(__file__).name,
        "device": torch.cuda.get_device_name(0),
        "parameters": sum(p.numel() for p in model.parameters()),
        "seed": args.seed,
        "writers": {"train": len(train_writers), "validation": len(validation_writers), "test": len(test_writers)},
        "pairs": {"train_per_epoch": len(train_set), "validation": len(validation_set), "test": len(test_set)},
        "selection": "epoch with the highest validation AUC; threshold = validation accuracy-maximising threshold",
        "early_stopping_patience": args.patience,
        "training_args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "initialization": {"source": "Google ViT-B/16 ImageNet-21k", **initialization},
        "train_writers": train_writers,
        "validation_writers": validation_writers,
        "test_writers": test_writers,
    }

    history: list[dict] = []
    start_epoch, best_auc, best_epoch = 0, -math.inf, 0
    if last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, best_auc, best_epoch = state["history"], state["best_auc"], state["best_epoch"]
        start_epoch = state["epoch"]
        print(f"RESUMED from {last_path} after epoch {start_epoch} (best val AUC {best_auc:.4f} at epoch {best_epoch})")
    print("protocol=" + json.dumps({k: v for k, v in protocol.items() if not k.endswith("_writers")}, indent=2), flush=True)

    started = time.time()
    for epoch in range(start_epoch, args.epochs):
        if epoch - best_epoch >= args.patience and best_epoch > 0:
            print(f"EARLY STOP: no validation AUC gain since epoch {best_epoch}", flush=True)
            break
        train_set.resample(epoch)
        model.train()
        running, processed, epoch_started = 0.0, 0, time.time()
        for step, (reference, query, label) in enumerate(train_loader, start=1):
            if step > steps_per_epoch:
                break
            reference, query, label = (t.to(device, non_blocking=True) for t in (reference, query, label))
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                _, _, distance = model(reference, query)
                loss = criterion(distance, label)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            running += float(loss.detach()) * reference.shape[0]
            processed += reference.shape[0]
            if step == 1 or step % args.log_every == 0 or step == steps_per_epoch:
                rate = processed / max(time.time() - epoch_started, 1e-6)
                print(f"epoch={epoch + 1}/{args.epochs} step={step}/{steps_per_epoch} "
                      f"loss={running / processed:.5f} pairs_per_sec={rate:.1f} "
                      f"epoch_eta~{format_seconds((len(train_set) - processed) / rate)}", flush=True)

        distances, labels, _ = distances_for(model, validation_loader, device)
        metrics = compute_metrics(distances, labels)
        record = {"epoch": epoch + 1, "train_loss": running / max(processed, 1),
                  "seconds": time.time() - epoch_started, "lr_vit": optimizer.param_groups[0]["lr"],
                  **{f"val_{k}": v for k, v in metrics.items()}}
        history.append(record)
        print("validation=" + json.dumps(record), flush=True)

        if metrics["auc"] > best_auc:
            best_auc, best_epoch = metrics["auc"], epoch + 1
            atomic_torch_save({
                "format": "ResT-GPDS-v2",
                "paper": "Symmetry 2026, 18, 149",
                "epoch": epoch + 1,
                "model_config": asdict(config),
                "model_state_dict": model.state_dict(),
                "metrics": metrics,  # validation metrics: threshold is chosen on validation writers only
                "threshold_source": "validation",
                "protocol": protocol,
            }, best_path)
            print(f"saved_best={best_path} val_auc={best_auc:.4f}", flush=True)
        atomic_torch_save({
            "epoch": epoch + 1, "model_state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "history": history, "best_auc": best_auc, "best_epoch": best_epoch,
        }, last_path)

    # The only time the test writers are used.
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    threshold = best["metrics"]["threshold"]
    distances, labels, gpu_ms = distances_for(model, test_loader, device)
    test = {
        "at_validation_threshold": {"threshold": threshold, **accuracy_at(distances, labels, threshold)},
        "threshold_free": {k: v for k, v in compute_metrics(distances, labels).items()
                           if k in ("auc", "eer", "eer_threshold")},
        # Comparable with v1's 75.2%, which used this optimistic test-chosen threshold. Do not report as the main number.
        "oracle_test_threshold_accuracy": compute_metrics(distances, labels)["accuracy"],
        "gpu_ms_per_pair": gpu_ms,
        "cpu_ms_per_pair_colab": cpu_ms_per_pair(model, test_set),
    }
    print("TEST=" + json.dumps(test, indent=2), flush=True)

    distances_path = prefix.with_name(prefix.name + "_test_distances.csv")
    with distances_path.open("w", newline="", encoding="utf-8") as handle:
        out = csv.writer(handle)
        out.writerow(["reference", "query", "label", "distance", "predicted_genuine"])
        for (first, second, label), distance in zip(test_set.pairs, distances):
            out.writerow([first.name, second.name, "genuine" if label else "forged",
                          f"{distance:.6f}", int(distance <= threshold)])

    if args.export_embeddings:
        splits = {w: "train" for w in train_writers} | {w: "validation" for w in validation_writers} \
            | {w: "test" for w in test_writers}
        export_embeddings(model, writers, splits, prefix.with_name(prefix.name + "_embeddings.npz"), device)

    report = {**protocol, "best_epoch": best_epoch, "best_validation_auc": best_auc,
              "epochs_run": len(history), "this_session_seconds": time.time() - started,
              "history": history, "test": test, "checkpoint": str(best_path)}
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"training_complete report={report_path}", flush=True)


if __name__ == "__main__":
    main()
