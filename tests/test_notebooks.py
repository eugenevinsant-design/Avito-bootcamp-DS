import ast
import nbformat
import pytest
from src.paths import ROOT


@pytest.mark.parametrize('filename',['deep_eda.ipynb','eda_ranking.ipynb'])
def test_notebook_structure(filename):
    nb = nbformat.read(ROOT/'notebooks'/filename,as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == 'code':
            ast.parse(cell.source)
            assert cell.execution_count is None
            assert not cell.outputs


def test_ranking_notebook_math():
    import numpy as np
    import pandas as pd
    nb = nbformat.read(ROOT/'notebooks'/'eda_ranking.ipynb',as_version=4)
    namespace = {'np':np,'pd':pd}
    for cell in nb.cells:
        if cell.cell_type == 'code' and (cell.source.startswith('def ndcg_at_k(') or cell.source.startswith('# ---- Sanity test 1:')):
            exec(compile(cell.source,'eda_ranking.ipynb','exec'),namespace)
    assert 'score_const' in namespace
    assert 0 < namespace['score_const'] < 1
