from pathlib import Path
import json
import re
import pymupdf

path = Path("data/raw/ContextLedger_Procurement_Policy.pdf")
chunks = []

with pymupdf.open(path) as pdf:
    for page_number, page in enumerate(pdf, start=1):
        # These margins exclude the repeated header and footer in this sample PDF.
        area = pymupdf.Rect(0, 65, page.rect.width, page.rect.height - 70)
        text = page.get_text("text", clip=area)

        # Split before each numbered heading. Skip the page title and overview.
        for section in re.split(r"(?m)(?=^\d+\.\d+\s)", text)[1:]:
            heading, body = section.strip().split("\n", 1)
            chunks.append({
                "source": path.name,
                "page": page_number,
                "heading": " ".join(heading.split()),
                "content": " ".join(body.split())
            })

expected = [f"{p}.{s}" for p in range(1, 4) for s in range(1, 4)]
actual = [chunk["heading"].split()[0] for chunk in chunks]
if actual != expected or not all(chunk["content"] for chunk in chunks):
    raise ValueError(f"Unexpected section layout. Found {actual}, expected {expected}.")

output = Path("data/processed/procurement_chunks.json")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")

for chunk in chunks:
    print(f"Page {chunk['page']} | {chunk['heading']}")
print(f"Saved {len(chunks)} sections to {output}")
