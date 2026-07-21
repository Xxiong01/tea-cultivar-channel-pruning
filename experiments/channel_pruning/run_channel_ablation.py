#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""可复现的重要性消融实验。

比较固定结构化剪枝比例下三种通道重要性：
  1. L1
  2. L1 + BIO（叶脉/轮廓探针响应）
  3. L1 + BIO + SE（完整融合方法）

所有变体使用同一个基线权重、数据划分、随机种子、剪枝比例和微调轮数。
输出 ``ablation_results.csv`` 与 ``ablation_results.json``；CSV 可由 Excel 直接打开。

示例：
    conda run -n tea_youhua python experiments/channel_pruning/run_channel_ablation.py --pruning-ratio 0.2 --finetune-epochs 20
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    import torch_pruning as tp
except ImportError as exc:  # pragma: no cover - 由运行环境决定
    raise SystemExit("缺少 torch-pruning。请在 tea_youhua 环境安装 requirements_enhanced.txt。") from exc


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from tea_cultivar import config as tea_config
from tea_cultivar.data.dataset import TeaLeafDataset, get_data_transforms
from tea_cultivar.models.mobile_optimized_model import MobileOptimizedModel
from tea_cultivar.utils.utils import set_seed


VARIANTS = {
    "l1": "L1",
    "l1_bio": "L1 + BIO",
    "l1_bio_se": "L1 + BIO + SE (Ours)",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="固定条件下的通道重要性消融实验")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "baseline_mobilenetv3_large.pth",
    )
    parser.add_argument(
        "--scores-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "importance_scores",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--pruning-ratio", type=float, default=0.2)
    parser.add_argument("--finetune-epochs", type=int, default=0,
                        help="每个变体相同的恢复训练轮数；论文实验建议设为 20 或更高")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0, help="Windows 下建议为 0")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-train-batches", type=int, default=0,
                        help="每轮最多训练批次数；0 表示使用完整训练集")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timing-batches", type=int, default=30)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS),
                        help="要运行的消融变体；例如 --variants l1_bio")
    parser.add_argument("--save-models", action="store_true")
    parser.add_argument("--resume-model", type=Path, default=None,
                        help="Load a previously saved pruned state_dict after rebuilding the same pruned topology")
    parser.add_argument("--validate-every-epoch", action="store_true",
                        help="Evaluate after each fine-tuning epoch and save the running history")
    parser.add_argument("--epoch-start", type=int, default=0,
                        help="Number of already completed fine-tuning epochs when resuming")
    parser.add_argument("--history-file", type=Path, default=None,
                        help="Existing per-epoch JSON history to merge into a resumed run")
    return parser.parse_args()


def min_max_normalize(score: torch.Tensor) -> torch.Tensor:
    score = score.detach().float().flatten().cpu()
    return (score - score.min()) / (score.max() - score.min() + 1e-12)


class ScoreStore:
    """兼容旧版嵌套格式和 progressive 脚本输出的三字典格式。"""

    def __init__(self, score_dir: Path):
        raw_path = score_dir / "raw_importance_scores_progressive.pt"
        if not raw_path.exists():
            raise FileNotFoundError(f"未找到原始重要性分数：{raw_path}")
        raw = torch.load(raw_path, map_location="cpu")
        self.scores: Dict[str, Dict[str, torch.Tensor]] = {}

        if {"l1_scores", "bio_scores", "se_scores"}.issubset(raw):
            keys = set().union(*(raw[key].keys() for key in ("l1_scores", "bio_scores", "se_scores")))
            for name in keys:
                self.scores[name] = {
                    key.replace("_scores", ""): raw[key][name]
                    for key in ("l1_scores", "bio_scores", "se_scores")
                    if name in raw[key] and isinstance(raw[key][name], torch.Tensor)
                }
        else:
            for name, item in raw.items():
                if not isinstance(item, Mapping):
                    continue
                values = {
                    "l1": item.get("l1_importance"),
                    "bio": item.get("bio_importance"),
                    "se": item.get("se_importance"),
                }
                self.scores[name] = {key: value for key, value in values.items() if isinstance(value, torch.Tensor)}

        if not self.scores:
            raise ValueError("重要性文件不包含可用的 L1/BIO/SE 通道分数。")

    def _layer_score(self, values: Mapping[str, torch.Tensor], variant: str) -> torch.Tensor | None:
        required = {
            "l1": ("l1",),
            "l1_bio": ("l1", "bio"),
            # 只有含 SE 的 inverted-residual 块才有 SE 分数；其余卷积层按原始
            # 融合实现将 SE 项视为零，而不是丢弃该层。
            "l1_bio_se": ("l1", "bio"),
        }[variant]
        if any(key not in values for key in required):
            return None
        weights = {
            "l1": {"l1": 1.0},
            "l1_bio": {"l1": 0.5, "bio": 0.5},
            "l1_bio_se": {"l1": 0.2, "bio": 0.5, "se": 0.3},
        }[variant]
        result = torch.zeros_like(min_max_normalize(values[required[0]]))
        for key, weight in weights.items():
            if key not in values:
                continue
            candidate = min_max_normalize(values[key])
            if candidate.numel() != result.numel():
                if key == "se":
                    # SE 模块的中间通道数可能与卷积输出通道数不同；遵循分数
                    # 生成脚本的处理方式，无法对齐时把该项置零。
                    continue
                return None
            result += weight * candidate
        return result

    def build(self, variant: str, model: nn.Module) -> Tuple[Dict[str, torch.Tensor], List[str]]:
        result: Dict[str, torch.Tensor] = {}
        missing: List[str] = []
        for name, module in model.named_modules():
            if not isinstance(module, nn.Conv2d):
                continue
            # 探针分数由 torchvision MobileNet 提取，名称不含本项目模型封装的
            # ``base_model.`` 前缀。
            values = self.scores.get(name) or self.scores.get(name.removeprefix("base_model."))
            score = self._layer_score(values, variant) if values else None
            if score is not None and score.numel() == module.out_channels:
                result[name] = score
            else:
                missing.append(name)
        return result, missing


class PrecomputedImportance(tp.importance.Importance):
    """将预计算通道分数传递给 torch-pruning 的依赖组。"""

    def __init__(self, model: nn.Module, scores: Mapping[str, torch.Tensor]):
        self.names = {id(module): name for name, module in model.named_modules()}
        self.scores = scores
        self.fallback = tp.importance.MagnitudeImportance(p=1, normalizer="mean", group_reduction="first")
        self.used_layers: set[str] = set()

    @torch.no_grad()
    def __call__(self, group, **_kwargs):
        # 第一个依赖通常是该组的根输出通道；只有形状完全一致时才使用外部分数。
        for dep, indices in group:
            module = dep.layer
            name = self.names.get(id(module))
            score = self.scores.get(name)
            if score is not None and score.numel() == len(indices):
                self.used_layers.add(name)
                return score.to(module.weight.device)
        return self.fallback(group)


def load_model(checkpoint: Path, device: torch.device) -> nn.Module:
    if not checkpoint.exists():
        raise FileNotFoundError(f"未找到基线权重：{checkpoint}")
    model = MobileOptimizedModel(tea_config.NUM_VARIETY_CLASSES, pretrained=False, qat_enabled=False)
    state = torch.load(checkpoint, map_location="cpu")
    state = state.get("state_dict", state)
    target = model.state_dict()
    cleaned = {}
    for key, value in state.items():
        key = key.removeprefix("module.")
        # The packaged baseline checkpoint was exported from MultitaskModel; its shared backbone is named
        # ``backbone``，而移动模型封装名为 ``base_model``。
        if key.startswith("backbone."):
            key = "base_model." + key.removeprefix("backbone.")
        elif key in {"classifier.weight", "classifier.bias"}:
            key = "classifier.0." + key.split(".")[-1]
        if key in target and target[key].shape == value.shape:
            cleaned[key] = value
    missing, _unexpected = model.load_state_dict(cleaned, strict=False)
    print(f"已加载 {len(cleaned)}/{len(target)} 个兼容权重键；未加载 {len(missing)} 个键。")
    if "classifier.0.weight" not in cleaned:
        raise ValueError("检查点未能提供与当前 10 类分类头兼容的权重。")
    return model.to(device)


def make_loaders(args: argparse.Namespace) -> Tuple[DataLoader, DataLoader]:
    train_transform, val_transform = get_data_transforms(input_size=448, augment_level="normal")
    train = TeaLeafDataset(tea_config.TRAIN_DIR, tea_config.VARIETY_CLASSES, train_transform, is_train=True)
    val = TeaLeafDataset(tea_config.VAL_DIR, tea_config.VARIETY_CLASSES, val_transform, is_train=False)
    common = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": args.device.startswith("cuda"),
    }
    if args.workers > 0:
        # Windows workers otherwise keep two complete 16-image batches each
        # in flight, which needlessly exhausts CPU/shared memory.
        common["prefetch_factor"] = 1
    # On Windows, validation is run while the CUDA model is resident in the
    # parent process.  Keeping its workers in-process prevents worker-spawn
    # memory failures; the training loader still uses --workers (4 here).
    val_common = {"batch_size": args.batch_size, "num_workers": 0, "pin_memory": args.device.startswith("cuda")}
    return DataLoader(train, shuffle=True, **common), DataLoader(val, shuffle=False, **val_common)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    correct1 = correct3 = samples = 0
    for batch in tqdm(loader, desc="Validation", leave=False):
        images, labels = batch["image"].to(device), batch["label"].to(device)
        logits = model(images)
        topk = logits.topk(min(3, logits.shape[1]), dim=1).indices
        correct1 += (topk[:, 0] == labels).sum().item()
        correct3 += topk.eq(labels[:, None]).any(dim=1).sum().item()
        samples += labels.numel()
    return {"top1": 100 * correct1 / samples, "top3": 100 * correct3 / samples}


def save_epoch_history(history: List[Dict[str, float | int]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["epoch", "train_loss", "train_top1", "val_top1", "val_top3"]
    with path.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(history)
    with path.with_suffix(".json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, ensure_ascii=False, indent=2)


def finetune(model: nn.Module, train_loader: DataLoader, device: torch.device, epochs: int, lr: float,
             max_batches: int = 0, val_loader: DataLoader | None = None,
             history_path: Path | None = None, best_model_path: Path | None = None,
             epoch_start: int = 0, existing_history: List[Dict[str, float | int]] | None = None) -> List[Dict[str, float | int]]:
    history = list(existing_history or [])
    if epochs <= 0:
        return history
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.CrossEntropyLoss()
    best_top1 = max((float(row["val_top1"]) for row in history), default=float("-inf"))
    for epoch in range(epochs):
        model.train()
        total_loss = correct = samples = 0
        for batch_index, batch in enumerate(tqdm(train_loader, desc=f"Finetune {epoch + 1}/{epochs}", leave=False)):
            if max_batches and batch_index >= max_batches:
                break
            images, labels = batch["image"].to(device), batch["label"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.numel()
            correct += (logits.argmax(dim=1) == labels).sum().item()
            samples += labels.numel()
        if val_loader is not None:
            validation = evaluate(model, val_loader, device)
            row: Dict[str, float | int] = {
                "epoch": epoch_start + epoch + 1,
                "train_loss": total_loss / samples,
                "train_top1": 100 * correct / samples,
                "val_top1": validation["top1"],
                "val_top3": validation["top3"],
            }
            history.append(row)
            print("Epoch {epoch}: train_loss={train_loss:.4f}, train_top1={train_top1:.2f}%, "
                  "val_top1={val_top1:.2f}%, val_top3={val_top3:.2f}%".format(**row))
            if history_path:
                save_epoch_history(history, history_path)
            if best_model_path and validation["top1"] > best_top1:
                best_top1 = validation["top1"]
                torch.save(model.state_dict(), best_model_path)
    return history


def count_flops(model: nn.Module, device: torch.device, input_size: int = 448) -> float:
    macs = 0
    hooks = []
    def hook(module, _inputs, output):
        nonlocal macs
        if isinstance(module, nn.Conv2d):
            macs += output.numel() * (module.in_channels // module.groups) * module.kernel_size[0] * module.kernel_size[1]
        elif isinstance(module, nn.Linear):
            macs += output.numel() * module.in_features
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            hooks.append(module.register_forward_hook(hook))
    model.eval()
    with torch.no_grad():
        model(torch.randn(1, 3, input_size, input_size, device=device))
    for item in hooks:
        item.remove()
    return float(macs * 2)  # 乘法与加法各计一次


@torch.no_grad()
def measure_speed(model: nn.Module, loader: DataLoader, device: torch.device, batches: int) -> Tuple[float, float]:
    model.eval()
    iterator = iter(loader)
    for _ in range(5):
        try:
            model(next(iterator)["image"].to(device))
        except StopIteration:
            break
    elapsed = samples = 0.0
    for index, batch in enumerate(loader):
        if index >= batches:
            break
        images = batch["image"].to(device)
        if device.type == "cuda": torch.cuda.synchronize(device)
        start = time.perf_counter()
        model(images)
        if device.type == "cuda": torch.cuda.synchronize(device)
        elapsed += time.perf_counter() - start
        samples += images.shape[0]
    return 1000 * elapsed / samples, samples / elapsed


def metric_row(name: str, model: nn.Module, loader: DataLoader, device: torch.device,
               baseline_top1: float | None, timing_batches: int) -> Dict[str, float | str]:
    result = evaluate(model, loader, device)
    params = sum(parameter.numel() for parameter in model.parameters())
    ms, fps = measure_speed(model, loader, device, timing_batches)
    result.update({
        "Variant": name,
        "Parameters": params,
        "Model Size (MB)": params * 4 / 1024 ** 2,
        "FLOPs (G)": count_flops(model, device) / 1e9,
        "Inference (ms/image)": ms,
        "FPS": fps,
        "Accuracy Retention (%)": 100.0 if baseline_top1 is None else 100 * result["top1"] / baseline_top1,
    })
    return result


def save_results(rows: List[Dict[str, float | str]], output_dir: Path, metadata: Mapping[str, object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = ["Variant", "Parameters", "Model Size (MB)", "FLOPs (G)", "top1", "top3", "Inference (ms/image)", "FPS", "Accuracy Retention (%)"]
    with (output_dir / "ablation_results.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "ablation_results.json").open("w", encoding="utf-8") as handle:
        json.dump({"metadata": metadata, "results": rows}, handle, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()
    if not 0 < args.pruning_ratio < 1:
        raise ValueError("--pruning-ratio 必须位于 (0, 1) 内")
    device = torch.device(args.device)
    output_dir = args.output_dir or (
        PROJECT_ROOT / "results" / "generated" / f"channel_pruning_{datetime.now():%Y%m%d_%H%M%S}"
    )
    set_seed(args.seed)
    train_loader, val_loader = make_loaders(args)
    baseline = load_model(args.checkpoint, device)
    rows = [metric_row("Baseline", baseline, val_loader, device, None, args.timing_batches)]
    # 基线已完成测量，移回 CPU，避免它与待训练的剪枝副本同时占用 GPU 显存。
    baseline.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    store = ScoreStore(args.scores_dir)

    for key in args.variants:
        label = VARIANTS[key]
        set_seed(args.seed)  # 每个变体从相同随机状态开始
        model = copy.deepcopy(baseline).to(device)
        scores, missing = store.build(key, model)
        if not scores:
            raise RuntimeError(f"{label} 没有任何与模型输出通道匹配的重要性分数。")
        importance = PrecomputedImportance(model, scores)
        ignored = [module for name, module in model.named_modules() if "classifier" in name]
        example = torch.randn(1, 3, 448, 448, device=device)
        pruner = tp.pruner.MagnitudePruner(model, example, importance=importance,
                                           ch_sparsity=args.pruning_ratio, ignored_layers=ignored)
        pruner.step()
        if not importance.used_layers:
            raise RuntimeError(f"{label} 未将任何预计算分数送入剪枝器；已停止以避免伪消融结果。")
        print(f"{label}: 使用预计算分数的根层 {len(importance.used_layers)} 个；未匹配卷积层 {len(missing)} 个")
        if args.resume_model:
            if not args.resume_model.exists():
                raise FileNotFoundError(f"未找到续训权重: {args.resume_model}")
            resumed = torch.load(args.resume_model, map_location="cpu")
            resumed = resumed.get("state_dict", resumed)
            model.load_state_dict(resumed, strict=True)
            print(f"{label}: 已载入续训权重 {args.resume_model}")
        history_path = output_dir / f"{key}_epoch_validation" if args.validate_every_epoch else None
        best_model_path = output_dir / f"best_{key}_pruned.pth" if args.validate_every_epoch else None
        existing_history: List[Dict[str, float | int]] | None = None
        if args.history_file:
            if not args.history_file.exists():
                raise FileNotFoundError(f"未找到历史指标: {args.history_file}")
            with args.history_file.open("r", encoding="utf-8") as handle:
                existing_history = json.load(handle)
        finetune(model, train_loader, device, args.finetune_epochs, args.lr, args.max_train_batches,
                 val_loader=val_loader if args.validate_every_epoch else None,
                 history_path=history_path, best_model_path=best_model_path,
                 epoch_start=args.epoch_start, existing_history=existing_history)
        rows.append(metric_row(label, model, val_loader, device, rows[0]["top1"], args.timing_batches))
        if args.save_models:
            torch.save(model.state_dict(), output_dir / f"{key}_pruned.pth")
        del model
        if device.type == "cuda": torch.cuda.empty_cache()

    metadata = vars(args) | {"device": str(device), "score_variants": VARIANTS,
                              "flops_definition": "2 × MACs (Conv2d and Linear only)"}
    metadata = {key: str(value) if isinstance(value, Path) else value for key, value in metadata.items()}
    save_results(rows, output_dir, metadata)
    print(f"\n完成。结果：{output_dir / 'ablation_results.csv'}")


if __name__ == "__main__":
    main()
