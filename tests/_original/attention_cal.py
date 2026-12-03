"""Adapted copy of the ground-truth attention aggregation of the original HateXplain code.

Source: Preprocess/attentionCal.py, lines 10-13 (``softmax``) and 26-55 (``aggregate_attention``)
        (https://github.com/hate-alert/HateXplain, commit 01d742279dac941981f53806154481c0e15ee686, "01d7422").
Licence: MIT (see third_party/HateXplain/LICENSE).

``softmax`` is copied unchanged. ``aggregate_attention`` keeps only its softmax branch (plan Task 4); its other
lines are copied unchanged, and the source lines named here are adapted:

- the ``sigmoid`` branch (lines 38-41) is removed, so the softmax branch starts with ``if`` instead of ``elif``
  (line 42);
- the ``neg_softmax`` and ``raw``/``individual`` branches (lines 46-51) are removed;
- the ``decay(...)`` call (line 53) becomes ``raise NotImplementedError``;
- the helpers ``neg_softmax``, ``sigmoid`` and ``decay`` are left out, and of the imports (lines 1-2) only
  ``import numpy as np`` is kept.

None of this changes the result with ``type_attention='softmax'`` and no decay, the setting of every original
configuration. Test oracle only: product code never imports it.
"""
import numpy as np


def softmax(x):
    """Compute softmax values for each sets of scores in x."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0)


def aggregate_attention(at_mask,row,params):
    """input: attention vectors from 2/3 annotators (at_mask), row(dataframe row), params(parameters_dict)
       function: aggregate attention from different annotators.
       output: aggregated attention vector"""
    
    
    #### If the final label is normal or non-toxic then each value is represented by 1/len(sentences)
    if(row['final_label'] in ['normal','non-toxic']):
        at_mask_fin=[1/len(at_mask[0]) for x in at_mask[0]]
    else:
        at_mask_fin=at_mask
        #### Else it will choose one of the options, where variance is added, mean is calculated, finally the vector is normalised.   
        if (params['type_attention']=='softmax'):
            at_mask_fin=int(params['variance'])*at_mask_fin
            at_mask_fin=np.mean(at_mask_fin,axis=0)
            at_mask_fin=softmax(at_mask_fin)
    if(params['decay']==True):
         raise NotImplementedError("decay is not part of this oracle")

    return at_mask_fin
