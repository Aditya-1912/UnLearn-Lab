"""Execute the delivered notebook without modifying the tracked artifact."""

import tempfile
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from build_notebook import verify

doc = verify()
doc.cells[1].source = doc.cells[1].source.replace('PROFILE = "full"', 'PROFILE = "smoke"')
with tempfile.TemporaryDirectory() as d:
    NotebookClient(
        doc, timeout=600, kernel_name="python3", resources={"metadata": {"path": d}}
    ).execute()
    assert any(
        "PASS | verified profile smoke" in out.get("text", "") for out in doc.cells[-1].outputs
    )
    dest = Path("runs/notebook-smoke.ipynb")
    dest.parent.mkdir(exist_ok=True)
    nbformat.write(doc, dest)
    print("PASS", dest)
