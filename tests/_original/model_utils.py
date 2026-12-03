"""Verbatim copy of the softmax that the original HateXplain's explanation path applies to every logits row.

Source: Models/utils.py, lines 122-130 (``softmax``)
        (https://github.com/hate-alert/HateXplain, commit 01d742279dac941981f53806154481c0e15ee686, "01d7422").
Licence: MIT (see third_party/HateXplain/LICENSE).

``testing_with_rational.py`` imports it (line 12) and applies it to each row of logits (lines 212-214), for the
full posts and for both contrast inputs: a row whose softmax holds a NaN becomes ``[0.0, 1.0, 0.0]``. The
function is copied unchanged, trailing spaces included; only the ``numpy`` import is written out. Test oracle
only: product code never imports it.
"""
import numpy as np


def softmax(x):
    """Compute softmax values for each sets of scores in x."""
    e_x = np.exp(x - np.max(x))
    temp=e_x / e_x.sum(axis=0) # only difference
    
    if np.isnan(temp).any()==True:
        return [0.0,1.0,0.0]
    else:
        return temp    
