"""Convert src/rul_pipeline.py (percent-cell format) into notebooks/rul_fd001_paper.ipynb.

Cells start with "# %%" (code) or "# %% [markdown]" (markdown, every line prefixed by "# ").
Usage:  python src/py_to_ipynb.py
Then run the notebook with:  jupyter nbconvert --to notebook --execute --inplace notebooks/rul_fd001_paper.ipynb
"""
import re
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / "src" / "rul_pipeline.py").read_text(encoding="utf8")

cells = []
for block in re.split(r"^# %%", src, flags=re.M)[1:]:
    header, _, body = block.partition("\n")
    if header.strip() == "[markdown]":
        text = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.strip().splitlines())
        cells.append(nbformat.v4.new_markdown_cell(text))
    else:
        cells.append(nbformat.v4.new_code_cell(body.strip("\n")))

nb = nbformat.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"}})
out = ROOT / "notebooks" / "rul_fd001_paper.ipynb"
out.parent.mkdir(exist_ok=True)
nbformat.write(nb, out)
print(f"wrote {out} with {len(cells)} cells")
