import argparse
import csv
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from data import PairedImages, load_split
from infer import ROOT, choose_device, load_model, pixels, restore_image, restore_tta
from model import BLOCK_KERNELS, ResidualUNet


def learning_rate(step, cfg):
    warmup = cfg["warmup_steps"]
    if step < warmup:
        return cfg["lr"] * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, cfg["total_steps"] - 1 - warmup))
    return cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) * (1 + math.cos(math.pi * progress))


def psnr(image, target):
    difference = (pixels(image).float() - pixels(target).float()) / 255
    mse = difference.square().mean().item()
    return -10 * math.log10(max(mse, 1e-12))


@torch.inference_mode()
def evaluate(model, dataset, device, tile, restore=restore_image):
    model.eval()
    rows = []
    for i, pair in enumerate(dataset.pairs):
        blur, sharp = dataset[i]
        prediction = restore(model, blur, device, tile)
        if not torch.isfinite(prediction).all():
            raise RuntimeError("NaN/Inf")
        rows.append(dict(image=pair["blur"], input_psnr=psnr(blur, sharp),
                         output_psnr=psnr(prediction, sharp)))
    return sum(row["output_psnr"] for row in rows) / len(rows), rows


def save_best(path, model, cfg, step, score):
    torch.save(dict(model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    channels=cfg["channels"], blocks=cfg["blocks"],
                    block_kernel=model.block_kernel,
                    step=step, val_psnr=score, config=cfg), path)


def train(cfg, training, validation, output, device):
    torch.manual_seed(cfg["seed"])
    model = ResidualUNet(cfg["channels"], cfg["blocks"], cfg.get("block_kernel", "square")).to(device)
    optimizer_type = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam}[cfg["optimizer"]]
    optimizer = optimizer_type(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    criterion = {"l1": nn.L1Loss, "mse": nn.MSELoss}[cfg["loss"]]()
    cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    total = cfg["total_steps"]
    batch = cfg["micro_batch_size"]
    accumulation = cfg["accumulation_steps"]
    loader = DataLoader(training, sampler=range(total * batch * accumulation),
                        batch_size=batch, num_workers=cfg["workers"], pin_memory=cuda,
                        generator=torch.Generator().manual_seed(cfg["seed"]))

    best, _ = evaluate(model, validation, device, cfg["tile"])
    save_best(output / "best.pt", model, cfg, 0, best)
    batches = iter(loader)
    reference, stale, loss_sum = None, 0, 0.0
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        log = csv.writer(stream)
        log.writerow(["step", "train_loss", "val_psnr", "lr"])
        log.writerow([0, "", best, learning_rate(0, cfg)])
        stream.flush()
        model.train()
        for step in range(1, total + 1):
            lr = learning_rate(step - 1, cfg)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(accumulation):
                blur, sharp = (x.to(device, non_blocking=True) for x in next(batches))
                with torch.autocast(device_type=device.type, enabled=cuda):
                    prediction = model(blur)
                loss = criterion(prediction.float(), sharp.float())
                value = loss.item()
                if not math.isfinite(value):
                    raise RuntimeError("NaN/Inf")
                step_loss += value / accumulation
                scaler.scale(loss / accumulation).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += step_loss

            if step % cfg["validate_every"] == 0 or step == total:
                score, _ = evaluate(model, validation, device, cfg["tile"])
                if score > best:
                    best = score
                    save_best(output / "best.pt", model, cfg, step, score)
                count = (step - 1) % cfg["validate_every"] + 1
                log.writerow([step, loss_sum / count, score, lr])
                stream.flush()
                print(f"{step:>6} | PSNR {score:.3f} dB | best {best:.3f} dB", flush=True)
                loss_sum = 0.0
                if step >= cfg["min_train_steps"]:
                    if reference is None or score > reference + cfg["min_delta"]:
                        reference, stale = score, 0
                    else:
                        stale += 1
                    if stale >= cfg["patience"]:
                        break
                model.train()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--split", type=Path, default=ROOT / "split.json")
    parser.add_argument("--block-kernel", choices=tuple(BLOCK_KERNELS), help="Convolutions inside each residual block.")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.tta and args.weights is None:
        parser.error("--tta requires --weights")
    if args.block_kernel is not None and args.weights is not None:
        parser.error("--block-kernel applies to training; --weights uses the saved architecture")

    torch.set_num_threads(args.threads)
    device = choose_device(args.device)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    block_kernel = args.block_kernel or cfg.get("block_kernel", "square")
    if not isinstance(block_kernel, str) or block_kernel not in BLOCK_KERNELS:
        parser.error("config block_kernel must be square or rectangular")
    cfg["block_kernel"] = block_kernel
    split = load_split(args.data, args.split)
    if (cfg["archive_id"], cfg["seed"]) != (split["archive_id"], split["seed"]):
        raise ValueError("config/split mismatch")
    args.output.mkdir(parents=True, exist_ok=False)

    if args.weights:
        model = load_model(args.weights, device)
        images = PairedImages(args.data, split["validation"])
        restore = restore_tta if args.tta else restore_image
        try:
            score, rows = evaluate(model, images, device, cfg["tile"], restore)
        finally:
            images.close()
        with (args.output / "full_validation.csv").open("w", newline="", encoding="utf-8") as stream:
            log = csv.DictWriter(stream, fieldnames=list(rows[0]))
            log.writeheader()
            log.writerows(rows)
        print(f"{len(rows)} images | PSNR {score:.3f} dB")
    else:
        training = PairedImages(args.data, split["train"], patch=cfg["patch"], seed=cfg["seed"])
        fixed_pairs = [split["validation"][i] for i in split["scored_validation_indices"]]
        validation = PairedImages(args.data, fixed_pairs)
        try:
            train(cfg, training, validation, args.output, device)
        finally:
            training.close()
            validation.close()


if __name__ == "__main__":
    main()
