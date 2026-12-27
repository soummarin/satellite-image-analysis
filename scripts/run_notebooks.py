"""Execute notebooks from clean kernels and save their real outputs.

python scripts/run_notebooks.py            run all ten
python scripts/run_notebooks.py 03 07      run some
"""

from __future__ import annotations

import sys
import time

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

from terrascope.utils.paths import project_root

if __name__ == "__main__":
    failed = []
    for path in sorted((project_root() / "notebooks").glob("[0-9]*.ipynb")):
        if sys.argv[1:] and path.name[:2] not in sys.argv[1:]:
            continue
        book = nbformat.read(path, as_version=4)
        for cell in book.cells:
            if cell.cell_type == "code":
                cell.outputs, cell.execution_count = [], None
        start = time.time()
        try:
            NotebookClient(
                book, timeout=1800, resources={"metadata": {"path": str(path.parent)}}
            ).execute()
            nbformat.write(book, path)
            print(
                f"{path.name}: ok, {time.time() - start:.0f} s, {path.stat().st_size / 1e3:.0f} kB"
            )
        except CellExecutionError as err:
            failed.append(path.name)
            print(f"{path.name}: FAILED\n{str(err)[-1500:]}")
    sys.exit(1 if failed else 0)
