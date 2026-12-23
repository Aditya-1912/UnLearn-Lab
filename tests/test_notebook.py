from scripts.build_notebook import verify


def test_notebook_source():
    doc = verify()
    assert 'PROFILE = "full"' in doc.cells[1].source
    for cell in doc.cells:
        if cell.cell_type == "code":
            compile(cell.source, "cell", "exec")
