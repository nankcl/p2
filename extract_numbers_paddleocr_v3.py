import argparse
import os
import re
from pathlib import Path

# Skip model host connectivity probe to reduce startup noise.
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

from paddleocr import PaddleOCR


def parse_args():
    parser = argparse.ArgumentParser(description="Extract digits from an image with PaddleOCR 3.x")
    parser.add_argument(
        "--image",
        default="plate_8.jpg",
        help="Path to the input image (default: plate_8.jpg)",
    )
    parser.add_argument(
        "--expect",
        default="",
        help="Optional expected digits for quick validation, e.g. 69",
    )
    return parser.parse_args()


def extract_digits(image_path: Path):
    ocr = PaddleOCR(
        lang="en",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        device="cpu",
        enable_mkldnn=False,
        enable_hpi=False,
        enable_cinn=False,
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_recognition_model_name="en_PP-OCRv5_mobile_rec",
    )

    results = ocr.predict(str(image_path))
    all_texts = []
    all_digits = []

    for item in results:
        texts = item.get("rec_texts") or []
        all_texts.extend(texts)
        for text in texts:
            digits = re.sub(r"\D+", "", text)
            if digits:
                all_digits.append(digits)

    return all_texts, "".join(all_digits)


def main():
    args = parse_args()
    image_path = Path(args.image)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    texts, digits = extract_digits(image_path)

    print(f"image: {image_path}")
    print(f"raw_texts: {texts}")
    print(f"digits: {digits}")

    if args.expect:
        print(f"expect: {args.expect}")
        print("match: YES" if digits == args.expect else "match: NO")


if __name__ == "__main__":
    main()
