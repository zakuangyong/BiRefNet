import argparse
from pathlib import Path
import sys

import torch
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.birefnet import BiRefNet
from utils import check_state_dict


def build_transform(image_size):
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def iter_image_paths(input_dir: Path):
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for path in sorted(input_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in valid_exts:
            yield path


def predict_single(model, image_path: Path, transform, device: str):
    image = Image.open(image_path).convert("RGB")
    original_size = image.size
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(input_tensor)[-1].sigmoid().cpu()[0].squeeze(0)

    mask = transforms.ToPILImage()(pred).convert("L")
    mask = mask.resize(original_size, Image.Resampling.BILINEAR)

    rgba = image.convert("RGBA")
    rgba.putalpha(mask)
    return mask, rgba


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, help="Path to .pth checkpoint")
    parser.add_argument("--input", help="Path to a single input image")
    parser.add_argument("--input-dir", default="test/img", help="Directory of input images for batch inference")
    parser.add_argument("--output-dir", default="test/output", help="Directory for batch outputs")
    parser.add_argument("--mask-out", default="mask.png", help="Output mask path for single-image mode")
    parser.add_argument("--cutout-out", default="cutout.png", help="Output RGBA image path for single-image mode")
    parser.add_argument("--size", type=int, default=768, help="Inference size")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = BiRefNet(bb_pretrained=False)
    state_dict = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    state_dict = check_state_dict(state_dict)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    transform = build_transform((args.size, args.size))

    if args.input:
        mask, rgba = predict_single(model, Path(args.input), transform, device)
        mask.save(args.mask_out)
        rgba.save(args.cutout_out)
        print("Saved mask to:", args.mask_out)
        print("Saved cutout to:", args.cutout_out)
        return

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    output_dir = Path(args.output_dir)
    mask_dir = output_dir / "mask"
    cutout_dir = output_dir / "cutout"
    mask_dir.mkdir(parents=True, exist_ok=True)
    cutout_dir.mkdir(parents=True, exist_ok=True)

    image_paths = list(iter_image_paths(input_dir))
    if not image_paths:
        raise FileNotFoundError(f"No images found in: {input_dir}")

    print(f"Using device: {device}")
    print(f"Found {len(image_paths)} images in: {input_dir}")

    for idx, image_path in enumerate(image_paths, start=1):
        mask, rgba = predict_single(model, image_path, transform, device)
        mask_path = mask_dir / f"{image_path.stem}_mask.png"
        cutout_path = cutout_dir / f"{image_path.stem}_cutout.png"
        mask.save(mask_path)
        rgba.save(cutout_path)
        print(f"[{idx}/{len(image_paths)}] Saved: {mask_path.name}, {cutout_path.name}")


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    main()
