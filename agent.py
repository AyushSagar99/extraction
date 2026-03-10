"""
AI Agent: send a prompt and PDF file(s) to Gemini and get a response.
No frontend — use via CLI or import run_agent().
"""

import json
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ClientError

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
# Use API model ID (see https://ai.google.dev/gemini-api/docs/models)
DEFAULT_MODEL = "gemini-3.1-flash-lite-preview"

# Prompt: extract products from first 10 pages — product image + data below → one JSON object per product
PROMPT_EXTRACT_PRODUCTS_10_PAGES = """You are analyzing a product catalog PDF. Use ONLY the first 10 pages of the document.

IMPORTANT: You MUST process and return products from EVERY page from 1 to 10. Do not skip any page. Work in order: include all products from page 1, then all from page 2, then 3, 4, 5, 6, 7, 8, 9, and 10. If a page has no product grid (e.g. cover or contents), omit that page from the array but still process the next pages. Do not stop early; the response must cover all 10 pages.

For each product on those pages:
1. Identify each product IMAGE (photo/illustration of the product).
2. Identify the product DATA that appears directly BELOW that image (name, size, code/SKU, price/MRP, CPQ, collection, etc.).
3. Map each product image to its corresponding data block. One image + one data block = one product.

Output a JSON array. Each element must be an object with exactly these keys (use empty string "" when a value is not found):

- "sku": product code / SKU (e.g. "S-3152")
- "product_name": full product name (e.g. "Plates Dinner")
- "size": size description if present (e.g. "10.2" (26.0 cm)")
- "cpq": CPQ value if present, else ""
- "mrp": MRP/price if present (e.g. "359"), else ""
- "page_number": integer page number (1–10) where this product appears
- "image_path": path in format smartbin/products/images/page{NN}_block{NN}.png — use two-digit page (e.g. 04) and two-digit block index on that page (e.g. 01 for first product, 02 for second). Example: "smartbin/products/images/page04_block01.png"
- "image_verified": false (boolean)
- "collection": collection name if present, else ""
- "bbox": object with normalized coordinates of the product IMAGE ONLY (the product photo, not the text below). Every value must be between 0.0 and 1.0 (fraction of page):
  - "x": left edge of the product image (0.0 = left of page, 1.0 = right)
  - "y": top edge of the product image (0.0 = top of page, 1.0 = bottom)
  - "w": width of the product image as fraction of page width
  - "h": height of the product image as fraction of page height
  Use decimals like 0.2, 0.5, 0.75. Never use pixel values or numbers greater than 1.

Rules:
- Process ONLY pages 1–10. Ignore everything after page 10.
- Return products from every page 1 through 10 that contains a product grid (do not stop after page 4 or 5).
- Number blocks per page starting from 01 (first product on page = block01, second = block02, etc.).
- bbox must tightly frame only the product image (the product photo). The bbox is used to crop that region; wrong coordinates produce wrong crops.
- Return ONLY valid JSON: a single array of objects. No markdown code fences, no explanation before or after.
- If the PDF uses different field names (e.g. "Code", "Price"), map them to sku, mrp, etc.
"""

# Prompt for a single page (used when extracting page-by-page to guarantee all 10 pages)
PROMPT_EXTRACT_ONE_PAGE = """You are analyzing a product catalog PDF. Extract products from PAGE {page_num} ONLY (this is 1-based: page 1 is the first page).

For each product on that page:
1. Identify each product IMAGE (photo/illustration of the product).
2. Identify the product DATA that appears directly BELOW that image (name, size, code/SKU, price/MRP, CPQ, collection, etc.).
3. Map each product image to its corresponding data block. One image + one data block = one product.

Output a JSON array. Each element must be an object with exactly these keys (use empty string "" when a value is not found):

- "sku": product code / SKU
- "product_name": full product name
- "size": size description if present, else ""
- "cpq": CPQ value if present, else ""
- "mrp": MRP/price if present, else ""
- "page_number": """ + "{page_num}" + """ (integer, this page only)
- "image_path": path in format smartbin/products/images/page{page_num_02}_blockNN.png — use two-digit block index (01, 02, 03, ...). Example: smartbin/products/images/page{page_num_02}_block01.png
- "image_verified": false (boolean)
- "collection": collection name if present, else ""
- "bbox": object with normalized coordinates (0.0–1.0 only): "x", "y", "w", "h" as fractions of page (e.g. 0.2, 0.5). The bbox must tightly frame only the product image (the product photo). Never use pixel values or numbers > 1.

Rules:
- Look ONLY at page """ + "{page_num}" + """. Ignore all other pages.
- Number blocks on this page from 01 (first product = block01, second = block02, etc.).
- bbox: use only decimals between 0.0 and 1.0 (e.g. 0.25 for one-quarter). Wrong values produce wrong cropped images.
- Return ONLY valid JSON: a single array of objects. No markdown code fences, no explanation. If the page has no products, return [].
"""


def run_agent(prompt: str, pdf_paths: list[str | Path], model: str = DEFAULT_MODEL) -> str:
    """
    Send prompt and PDF file(s) to Gemini and return the text response.

    Args:
        prompt: User prompt/question.
        pdf_paths: List of paths to PDF files.
        model: Gemini model ID (default: gemini-3.1-flash-lite-preview).

    Returns:
        Response text from Gemini.

    Raises:
        ValueError: If API key is missing or no PDFs provided.
        FileNotFoundError: If a PDF path does not exist.
    """
    if not GEMINI_API_KEY:
        raise ValueError(
            "Set GEMINI_API_KEY (or GOOGLE_API_KEY) in your environment or .env file. "
            "Get a key at https://aistudio.google.com/apikey"
        )

    if not pdf_paths:
        raise ValueError("At least one PDF path is required.")

    for p in pdf_paths:
        path = Path(p)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected PDF file, got: {path}")

    client = genai.Client(api_key=GEMINI_API_KEY)

    # Upload PDFs via Files API so Gemini can reference them
    uploaded = []
    for p in pdf_paths:
        path = Path(p).resolve()
        f = client.files.upload(file=path, config=types.UploadFileConfig(mime_type="application/pdf"))
        uploaded.append(f)

    # Build content: prompt + uploaded files (can pass file objects directly)
    contents = [prompt] + uploaded

    max_retries = 5
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
            )
            break
        except ClientError as e:
            if e.code != 429 or attempt == max_retries - 1:
                raise
            # Parse "Please retry in X.XXs" from error message
            delay = 30
            msg = getattr(e, "message", None) or str(e)
            match = re.search(r"retry in (\d+(?:\.\d+)?)\s*s", msg, re.I)
            if match:
                delay = max(1, int(float(match.group(1))))
            print(f"Rate limited (429). Retrying in {delay}s (attempt {attempt + 1}/{max_retries})...", file=sys.stderr)
            time.sleep(delay)

    if not response.text:
        return response.candidates[0].content.parts[0].text if response.candidates else "(No text in response)"
    return response.text


def extract_products_10_pages(
    pdf_paths: list[str | Path],
    model: str = DEFAULT_MODEL,
    parse_json: bool = True,
) -> str | list[dict]:
    """
    Run the product-extraction prompt on the first 10 pages of the given PDF(s).
    Returns JSON string, or if parse_json=True a list of product dicts matching the schema.
    """
    prompt = PROMPT_EXTRACT_PRODUCTS_10_PAGES
    raw = run_agent(prompt, pdf_paths, model=model)
    if not parse_json:
        return raw
    parsed = _parse_products_json(raw)
    return parsed if parsed is not None else raw


def _parse_products_json(raw: str) -> list[dict] | None:
    """Strip markdown code fence if present and parse JSON array of products. Returns None on parse failure."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def extract_products_10_pages_per_page(
    pdf_paths: list[str | Path],
    model: str = DEFAULT_MODEL,
    max_pages: int = 10,
) -> list[dict]:
    """
    Extract products by calling the model once per page (pages 1 through max_pages).
    Guarantees coverage of all pages at the cost of multiple API calls.
    """
    all_products: list[dict] = []
    for n in range(1, max_pages + 1):
        prompt = PROMPT_EXTRACT_ONE_PAGE.format(page_num=n, page_num_02=f"{n:02d}")
        raw = run_agent(prompt, pdf_paths, model=model)
        page_products = _parse_products_json(raw)
        if page_products is not None:
            all_products.extend(page_products)
    return all_products


def crop_product_images_from_pdf(
    pdf_path: str | Path,
    products: list[dict],
    images_dir: str | Path,
    max_pages: int = 10,
) -> int:
    """
    Crop per-product images using bounding boxes returned in products JSON.

    Each product dict must include:
    - page_number: 1-based page index
    - image_path: used for the output file name (only the last path segment is used)
    - bbox: {"x", "y", "w", "h"} normalized 0–1 relative to page width / height.
    """
    import fitz  # PyMuPDF

    pdf_path = Path(pdf_path).resolve()
    images_dir = Path(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)
    count = 0
    try:
        for prod in products:
            try:
                page_number = int(prod.get("page_number", 0))
                bbox = prod.get("bbox")
                image_path = prod.get("image_path")
            except Exception:
                continue
            if not page_number or not bbox or not image_path:
                continue
            if page_number < 1 or page_number > max_pages or page_number > len(doc):
                continue
            page = doc[page_number - 1]
            rect_page = page.rect
            pw = rect_page.width
            ph = rect_page.height
            try:
                x = float(bbox.get("x", 0.0))
                y = float(bbox.get("y", 0.0))
                w = float(bbox.get("w", 0.0))
                h = float(bbox.get("h", 0.0))
            except Exception:
                continue
            # Normalize to 0-1: Gemini sometimes returns pixels or 0-1000 scale
            if x > 1 or y > 1 or w > 1 or h > 1:
                # Assume x,y,w,h in pixels (or same scale as page)
                x = x / pw if x > 1 else x
                y = y / ph if y > 1 else y
                w = w / pw if w > 1 else w
                h = h / ph if h > 1 else h
            x = min(max(x, 0.0), 1.0)
            y = min(max(y, 0.0), 1.0)
            w = min(max(w, 0.0), 1.0)
            h = min(max(h, 0.0), 1.0)
            if w <= 0 or h <= 0:
                continue

            # Expand crop a bit so the full product is visible:
            # - pad more on top (move upwards)
            # - small padding on sides and bottom
            pad_x = 0.05
            pad_top = 0.15
            pad_bottom = 0.05

            x_left = max(0.0, x - pad_x)
            x_right = min(1.0, x + w + pad_x)
            y_top = max(0.0, y - pad_top)
            y_bottom = min(1.0, y + h + pad_bottom)

            if x_right <= x_left or y_bottom <= y_top:
                continue

            x0 = rect_page.x0 + x_left * pw
            y0 = rect_page.y0 + y_top * ph
            x1 = rect_page.x0 + x_right * pw
            y1 = rect_page.y0 + y_bottom * ph
            rect = fitz.Rect(x0, y0, x1, y1)
            try:
                # Render at higher resolution to improve image quality
                zoom = 3.0
                mat = fitz.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat, clip=rect)
            except Exception:
                continue
            name = Path(str(image_path)).name or f"page{page_number:02d}_crop{count + 1:02d}.png"
            out_path = images_dir / name
            try:
                pix.save(out_path)
                count += 1
            except Exception:
                continue
    finally:
        doc.close()
    return count


def main():
    """CLI: python agent.py \"Your prompt\" file1.pdf [file2.pdf ...]
    Or:   python agent.py --extract-products [--output FILE] [--images-dir DIR] file1.pdf [--raw]"""
    args = sys.argv[1:]
    if not args:
        print("Usage: python agent.py \"Your prompt\" file1.pdf [file2.pdf ...]", file=sys.stderr)
        print("   or: python agent.py --extract-products [--output FILE] [--images-dir DIR] file1.pdf [--raw]", file=sys.stderr)
        sys.exit(1)

    if args[0] == "--extract-products":
        # Parse: --extract-products [--output FILE] [--images-dir DIR] [--per-page] [--raw] file1.pdf [file2.pdf ...]
        rest = args[1:]
        output_file = None
        images_dir = None
        raw_only = False
        per_page = False
        pdf_paths = []
        i = 0
        while i < len(rest):
            if rest[i] == "--output" and i + 1 < len(rest):
                output_file = rest[i + 1]
                i += 2
                continue
            if rest[i] == "--images-dir" and i + 1 < len(rest):
                images_dir = rest[i + 1]
                i += 2
                continue
            if rest[i] == "--per-page":
                per_page = True
                i += 1
                continue
            if rest[i] == "--raw":
                raw_only = True
                i += 1
                continue
            pdf_paths.append(rest[i])
            i += 1
        if not pdf_paths:
            print("Usage: python agent.py --extract-products [--output FILE] [--images-dir DIR] [--per-page] [--raw] file1.pdf ...", file=sys.stderr)
            sys.exit(1)
        output_file = output_file or "output/products.json"
        images_dir = images_dir or "smartbin/products/images"
        try:
            if per_page:
                result = extract_products_10_pages_per_page(pdf_paths)
            else:
                result = extract_products_10_pages(pdf_paths, parse_json=not raw_only)
            if isinstance(result, list):
                # Save JSON to file
                out_path = Path(output_file)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)
                print(f"Saved {len(result)} products to {out_path}", file=sys.stderr)
                # Crop per-product images using bbox info
                try:
                    img_count = crop_product_images_from_pdf(pdf_paths[0], result, images_dir, max_pages=10)
                    print(f"Cropped {img_count} product images to {images_dir}", file=sys.stderr)
                except Exception as e:
                    print(f"Image cropping skipped: {e}", file=sys.stderr)
                print(json.dumps(result, indent=2, ensure_ascii=False))
            else:
                print(result)
        except (ValueError, FileNotFoundError) as e:
            print(str(e), file=sys.stderr)
            sys.exit(1)
        return

    if len(args) < 2:
        print("Usage: python agent.py \"Your prompt\" file1.pdf [file2.pdf ...]", file=sys.stderr)
        sys.exit(1)

    prompt, pdf_paths = args[0], args[1:]
    try:
        result = run_agent(prompt, pdf_paths)
        print(result)
    except (ValueError, FileNotFoundError) as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
