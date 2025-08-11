from PIL import Image, ImageDraw, ImageFont
from deep_translator import GoogleTranslator
import os
import easyocr
import numpy as np
import cv2
import torch
from collections import Counter

def upscale_image_cv2(img, target_height=500):
    """Simple OpenCV-based upscaling with denoising."""
    h, w = img.shape[:2]
    if h >= target_height:
        return img

    scale = target_height / h
    new_size = (int(w * scale), int(h * scale))
    resized = cv2.resize(img, new_size, interpolation=cv2.INTER_CUBIC)
    # Denoise
    cleaned = cv2.fastNlMeansDenoisingColored(resized, None, 10, 10, 7, 21)
    return cleaned

def preprocess_for_korean_ocr(image_path):
    """Comprehensive preprocessing for low-quality Korean text."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")

    # Upscale
    img = upscale_image_cv2(img, target_height=600)

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # CLAHE (improve contrast in shadows)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Sharpen
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(enhanced, -1, kernel)

    # Try adaptive thresholding (better for uneven lighting)
    binary = cv2.adaptiveThreshold(
        sharpened, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 15, 10
    )

    # Morphological clean-up
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

    # Convert back to BGR for EasyOCR
    result = cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)
    return result


def perform_ocr_multitry(image_path, reader):
    """Multi-pass OCR with different settings and preprocessing."""
    all_results = []

    # Try 1: Preprocessed image
    try:
        img = preprocess_for_korean_ocr(image_path)
        result = reader.readtext(
            img,
            decoder='beamsearch',
            width_ths=0.6,
            height_ths=0.4,
            text_threshold=0.5,
            low_text=0.4,
            link_threshold=0.4,
            add_margin=0.1,
            min_size=15,
            paragraph=False
        )
        all_results.extend([(det, text, conf) for det, text, conf in result if conf > 0.1])
    except Exception as e:
        print(f"[OCR] Pass 1 failed: {e}")

    # Try 2: Original image at higher sensitivity
    try:
        result = reader.readtext(
            image_path,
            decoder='greedy',
            text_threshold=0.3,
            low_text=0.3,
            link_threshold=0.3,
            add_margin=0.1,
            min_size=10,
            width_ths=0.5,
            height_ths=0.3
        )
        all_results.extend([(det, text, conf) for det, text, conf in result if conf > 0.05])
    except Exception as e:
        print(f"[OCR] Pass 2 failed: {e}")

    # Try 3: Grayscale + inverted (for white text on dark)
    try:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            img_inv = cv2.bitwise_not(img)
            result = reader.readtext(img_inv, text_threshold=0.4, min_size=10, decoder='greedy')
            # Invert detection coordinates only, not text
            all_results.extend([(det, text, conf) for det, text, conf in result if conf > 0.08])
    except Exception as e:
        print(f"[OCR] Pass 3 (inverted) failed: {e}")

    # Deduplicate: Group by approximate location
    final_detections = []
    seen_boxes = []

    for det, text, conf in sorted(all_results, key=lambda x: -x[2]):  # Sort by confidence
        coords = np.array(det).reshape(-1, 2)
        center = np.mean(coords, axis=0)
        is_duplicate = False

        for seen_center, _ in seen_boxes:
            if np.linalg.norm(center - seen_center) < 20:  # 20px threshold
                is_duplicate = True
                break

        if not is_duplicate:
            seen_boxes.append((center, text))
            final_detections.append((det, text))

    print(f"[OCR] Found {len(final_detections)} unique text blocks after multi-pass.")
    return final_detections


def get_font(image, text, width, height):
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=1)
    x = y = 0

    for size in range(1, 100):
        try:
            new_font = ImageFont.load_default(size=size)
            bbox = draw.textbbox((0, 0), text, font=new_font)
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]

            if w > width or h > height:
                break

            font = new_font
            x = (width - w) // 2 - bbox[0]
            y = (height - h) // 2 - bbox[1]

        except Exception:
            break

    return font, x, y


def add_discoloration(color, strength=20):
    r, g, b = [min(255, c + strength) for c in color[:3]]
    if r > 240 and g > 240 and b > 240:
        r = g = b = 240
    return (r, g, b)


def get_background_color(image, x_min, y_min, x_max, y_max):
    image = image.convert('RGBA')
    margin = 8
    crop_box = (
        max(x_min - margin, 0),
        max(y_min - margin, 0),
        min(x_max + margin, image.width),
        min(y_max + margin, image.height),
    )
    edge_region = image.crop(crop_box)

    pixels = list(edge_region.getdata())
    opaque_pixels = [pixel[:3] for pixel in pixels if pixel[3] > 0]

    if not opaque_pixels:
        bg_color = (255, 255, 255)
    else:
        bg_color = Counter(opaque_pixels).most_common(1)[0][0]

    return add_discoloration(bg_color)


def get_text_fill_color(background_color):
    luminance = (0.299 * background_color[0] +
                 0.587 * background_color[1] +
                 0.114 * background_color[2]) / 255
    return "black" if luminance > 0.5 else "white"


def replace_text_with_translation(image_path, translated_texts, text_boxes):
    image = Image.open(image_path).convert("RGBA")
    canvas = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    for (text_box, translated) in zip(text_boxes, translated_texts):
        if not translated:
            continue

        coords = np.array(text_box[0])
        x_coords = coords[:, 0]
        y_coords = coords[:, 1]
        x_min, x_max = int(min(x_coords)), int(max(x_coords))
        y_min, y_max = int(min(y_coords)), int(max(y_coords))

        pad = 3
        x_min = max(0, x_min - pad)
        y_min = max(0, y_min - pad)
        x_max = min(image.width, x_max + pad)
        y_max = min(image.height, y_max + pad)

        bg_color = get_background_color(image, x_min, y_min, x_max, y_max)
        draw.rectangle(((x_min, y_min), (x_max, y_max)), fill=bg_color)

        font, x_offset, y_offset = get_font(canvas, translated, x_max - x_min, y_max - y_min)
        draw.text(
            (x_min + x_offset, y_min + y_offset),
            translated,
            fill=get_text_fill_color(bg_color),
            font=font
        )

    result = Image.alpha_composite(image, canvas)
    return result.convert("RGB")


# ================================
# Main Execution
# ================================

if __name__ == "__main__":
    print("[INIT] Loading Korean OCR model...")
    reader = easyocr.Reader(['ko'], model_storage_directory='model')

    translator = GoogleTranslator(source='ko', target='en')

    input_folder = 'input'
    output_folder = 'output'
    debug_folder = 'debug_ocr'

    os.makedirs(input_folder, exist_ok=True)
    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(debug_folder, exist_ok=True)

    supported_exts = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(supported_exts)]

    if not image_files:
        print(f"[ERROR] No images in '{input_folder}'. Add test images.")
    else:
        for filename in image_files:
            try:
                print(f"\n[INFO] Processing: {filename}")
                image_path = os.path.join(input_folder, filename)

                # Perform robust OCR
                text_boxes = perform_ocr_multitry(image_path, reader)

                if not text_boxes:
                    print(f"[FAILED] No text detected in {filename}")
                    continue

                # Visualize detections
                debug_img = cv2.imread(image_path)
                for (coords, text) in text_boxes:
                    pts = np.array(coords, np.int32).reshape((-1, 2))
                    cv2.polylines(debug_img, [pts], True, (0, 255, 0), 2)
                    cv2.putText(debug_img, text, (pts[0][0], pts[0][1] - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
                debug_path = os.path.join(debug_folder, f"debug_{filename}")
                cv2.imwrite(debug_path, debug_img)
                print(f"[DEBUG] OCR visualization saved to {debug_path}")

                # Translate
                translated_texts = []
                for _, text in text_boxes:
                    try:
                        cleaned = text.strip()
                        if not cleaned:
                            translated = ""
                        else:
                            translated = translator.translate(cleaned)
                    except Exception as e:
                        print(f"[ERROR] Translation failed for '{text}': {e}")
                        translated = cleaned
                    translated_texts.append(translated)

                # Replace text
                result_image = replace_text_with_translation(image_path, translated_texts, text_boxes)

                # Save
                base, ext = os.path.splitext(filename)
                output_path = os.path.join(output_folder, f"{base}-translated{ext}")
                result_image.save(output_path)
                print(f"[SUCCESS] Translated image saved to {output_path}")

            except Exception as e:
                print(f"[CRITICAL] Failed to process {filename}: {e}")