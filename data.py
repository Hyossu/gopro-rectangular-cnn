import hashlib
import io
import json
import os
import random
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def tensor_image(image):
    array = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(255)


def inspect_archive(archive_path):
    """Match blur/sharp by sequence and filename, including public train/test."""
    sides = {"blur": {}, "sharp": {}}
    with ZipFile(archive_path) as archive:
        signature = []
        for entry in archive.infolist():
            path = PurePosixPath(entry.filename)
            if entry.is_dir() or path.suffix.lower() != ".png" or path.parent.name not in sides:
                continue
            if path.is_absolute() or ".." in path.parts or "\\" in entry.filename:
                raise ValueError(f"Unexpected archive path: {entry.filename}")
            key = (path.parent.parent.as_posix(), path.name)
            if key in sides[path.parent.name]:
                raise ValueError(f"Duplicate pair: {key}")
            sides[path.parent.name][key] = entry.filename
            signature.append((entry.filename, entry.file_size, entry.CRC))
    blur, sharp = sides["blur"], sides["sharp"]
    if not blur or blur.keys() != sharp.keys():
        raise ValueError("The archive must contain matching blur/sharp PNG pairs.")
    pairs = []
    for key in sorted(blur):
        sequence = PurePosixPath(key[0]).name
        # Group adjacent sub-sequences from a recording, e.g. GOPR0868_*.
        recording = sequence.split("_", 1)[0]
        group = recording.upper() if recording.upper().startswith("GOPR") else key[0]
        pairs.append({"group": group, "blur": blur[key], "sharp": sharp[key]})
    digest = hashlib.sha256(json.dumps(sorted(signature)).encode()).hexdigest()
    return pairs, digest


def load_split(zip_path, split_path):
    manifest = json.loads(Path(split_path).read_text(encoding="utf-8"))
    pairs, digest = inspect_archive(zip_path)
    if digest != manifest["archive_id"]:
        raise ValueError("학습에 사용한 GOPRO_Large.zip과 파일 구성이 다릅니다.")
    train, validation = manifest["train"], manifest["validation"]
    if sorted(train + validation, key=lambda pair: pair["blur"]) != sorted(pairs, key=lambda pair: pair["blur"]):
        raise ValueError("split.json의 이미지 목록이 ZIP과 일치하지 않습니다.")
    if {pair["group"] for pair in train} & {pair["group"] for pair in validation}:
        raise ValueError("학습과 검증에 같은 영상이 들어 있습니다.")
    return manifest


class PairedImages(Dataset):
    def __init__(self, zip_path, pairs, patch=0, seed=42):
        self.zip_path = Path(zip_path)
        self.pairs = pairs
        self.patch = patch
        self.seed = seed
        self.archive = None
        self.pid = None

    def __len__(self):
        return len(self.pairs)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["archive"] = None
        state["pid"] = None
        return state

    def close(self):
        if self.archive is not None:
            self.archive.close()
            self.archive = None
            self.pid = None

    def read_image(self, name):
        if self.pid != os.getpid():
            self.close()
            self.archive = ZipFile(self.zip_path)
            self.pid = os.getpid()
        with Image.open(io.BytesIO(self.archive.read(name))) as image:
            return image.convert("RGB")

    def __getitem__(self, sample_number):
        rng = random.Random(f"{self.seed}/{sample_number}")
        index = rng.randrange(len(self.pairs)) if self.patch else sample_number
        pair = self.pairs[index]
        blur = self.read_image(pair["blur"])
        sharp = self.read_image(pair["sharp"])
        if blur.size != sharp.size:
            raise ValueError(f"Pair dimensions differ: {pair['blur']}")
        if self.patch:
            width, height = blur.size
            if min(width, height) < self.patch:
                raise ValueError("The patch exceeds an image's dimensions.")
            x, y = rng.randrange(width - self.patch + 1), rng.randrange(height - self.patch + 1)
            box = (x, y, x + self.patch, y + self.patch)
            blur, sharp = blur.crop(box), sharp.crop(box)
            for transform in (
                Image.Transpose.FLIP_LEFT_RIGHT,
                Image.Transpose.FLIP_TOP_BOTTOM,
                Image.Transpose.ROTATE_90,
            ):
                if rng.random() < 0.5:
                    blur, sharp = blur.transpose(transform), sharp.transpose(transform)
        return tensor_image(blur), tensor_image(sharp)
