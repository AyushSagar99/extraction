# AI Agent (Gemini + PDF)

Send a **prompt** and **PDF file(s)** to Google Gemini and get a text response. No frontend — use from the CLI or by importing the agent.

## Setup

1. **Python 3.10+** required.

2. **Create a virtual environment and install dependencies:**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **API key:** Get a key from [Google AI Studio](https://aistudio.google.com/apikey), then either:
   - Copy `.env.example` to `.env` and set `GEMINI_API_KEY=your_key`, or
   - Export in your shell: `export GEMINI_API_KEY=your_key`

## Usage

### CLI

```bash
python agent.py "Your prompt here" file1.pdf [file2.pdf ...]
```

**Examples:**

```bash
python agent.py "Summarize the main points" report.pdf
python agent.py "Compare the two documents" doc1.pdf doc2.pdf
python agent.py "List all action items from these PDFs" meeting1.pdf meeting2.pdf
```

### As a module

```python
from agent import run_agent

response = run_agent(
    prompt="Summarize this document",
    pdf_paths=["/path/to/document.pdf"],
)
print(response)
```

Optional: pass a different model name (default is `gemini-2.0-flash`):

```python
response = run_agent("Explain the conclusion", ["paper.pdf"], model="gemini-1.5-pro")
```

### Product extraction (first 10 pages, catalog → JSON + images)

Extract products from the **first 10 pages** of a catalog PDF: each product = one image + the data block below it. Writes:

- **JSON file** with `sku`, `product_name`, `size`, `cpq`, `mrp`, `page_number`, `image_path`, `image_verified`, `collection` (default: `output/products.json`).
- **Images folder** with product images from the PDF, named `pageNN_blockMM.<ext>` (default: `smartbin/products/images/`).

**CLI:**

```bash
# Default: saves JSON to output/products.json and images to smartbin/products/images/
python agent.py --extract-products Servewell_HoReCa_2023.pdf

# Custom paths
python agent.py --extract-products --output my_products.json --images-dir my_images Servewell_HoReCa_2023.pdf

# Guarantee all 10 pages: run the model once per page (10 API calls), then merge
python agent.py --extract-products --per-page Servewell_HoReCa_2023.pdf

# Raw model output only (no file write, no image extraction)
python agent.py --extract-products Servewell_HoReCa_2023.pdf --raw
```

If you only get products from a few pages (e.g. 4 and 5), the model may be stopping early or treating earlier pages as non-catalog. Use **`--per-page`** to run one extraction per page (pages 1–10) and merge results so you get coverage for all 10 pages.

**From code:**

```python
from agent import extract_products_10_pages

# Returns list of dicts (parsed JSON)
products = extract_products_10_pages(["catalog.pdf"])
for p in products:
    print(p["sku"], p["product_name"], p["image_path"])

# Raw string output
raw = extract_products_10_pages(["catalog.pdf"], parse_json=False)
```

The prompt used for this is in `agent.PROMPT_EXTRACT_PRODUCTS_10_PAGES` and in `prompts/extract_products_10_pages.txt`.

## Notes

- At least one PDF is required. Multiple PDFs are supported.
- PDFs are uploaded via the Gemini Files API (up to 50 MB per file).
- The agent uses the `gemini-2.0-flash` model by default; override with the `model` argument when calling `run_agent()`.
