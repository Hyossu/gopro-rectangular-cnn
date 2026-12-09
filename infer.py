import argparse
from pathlib import Path

import torch
from PIL import Image

from data import tensor_image
from model import ResidualUNet

ROOT = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def pixels(image):
    return image.clamp(0, 1).mul(255).round().to(torch.uint8)


@torch.inference_mode()
def restore_image(model, image, device, tile=384):
    # Restore the tile plus its surroundings, then keep the center.
    height, width = image.shape[-2:]
    if tile == 0 or max(height, width) <= tile:
        return model(image.unsqueeze(0).to(device))[0].cpu()
    result = torch.empty_like(image, device="cpu")
    for y in range(0, height, tile):
        for x in range(0, width, tile):
            end_y, end_x = min(y + tile, height), min(x + tile, width)
            start_y = max(0, y - model.radius)
            start_x = max(0, x - model.radius)
            start_y -= start_y % model.alignment
            start_x -= start_x % model.alignment
            stop_y, stop_x = min(height, end_y + model.radius), min(width, end_x + model.radius)
            patch = image[:, start_y:stop_y, start_x:stop_x].unsqueeze(0).to(device)
            restored = model(patch)[0]
            result[:, y:end_y, x:end_x] = restored[
                :, y - start_y:end_y - start_y, x - start_x:end_x - start_x
            ].cpu()
    return result


@torch.inference_mode()
def restore_tta(model, image, device, tile):
    total = restore_image(model, image, device, tile).float()
    for axes in [(-1,), (-2,), (-2, -1)]:
        prediction = restore_image(model, image.flip(axes), device, tile)
        total.add_(prediction.flip(axes))
    return total.div_(4)


def load_model(weights, device):
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    model = ResidualUNet(saved["channels"], saved["blocks"], saved.get("block_kernel", "square"))
    model.load_state_dict(saved["model"], strict=True)
    return model.to(device).eval()


def choose_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=ROOT / "best.pt")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--tile", type=int, default=384)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()

    source, output = args.input.resolve(), args.output.resolve()
    if not source.exists():
        parser.error("input not found")
    if args.tile < 0 or args.threads < 1:
        parser.error("invalid arguments")
    base = source.parent
    files = [source]
    if source.is_dir():
        base = source
        files = sorted(p for p in source.rglob("*")
                       if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        if output.is_relative_to(base):
            parser.error("output inside input")
    if not files:
        parser.error("no images")
    targets = [output / path.relative_to(base).with_suffix(".png") for path in files]
    if len({str(path).casefold() for path in targets}) != len(targets):
        parser.error("duplicate output name")
    if set(files) & set(targets):
        parser.error("input/output overlap")

    torch.set_num_threads(args.threads)
    device = choose_device(args.device)
    model = load_model(args.weights, device)
    restore = restore_image if args.single else restore_tta
    for path, target in zip(files, targets):
        with Image.open(path) as image:
            blur = tensor_image(image)
        prediction = restore(model, blur, device, args.tile)
        if not torch.isfinite(prediction).all():
            raise RuntimeError("NaN/Inf")
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels(prediction).permute(1, 2, 0).numpy()).save(target)
        print(target)


if __name__ == "__main__":
    main()
