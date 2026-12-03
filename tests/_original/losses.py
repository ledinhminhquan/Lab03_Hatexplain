"""Verbatim copy of the attention-loss helpers of the original HateXplain code.

Source: Models/utils.py, lines 134-164 (``cross_entropy``, ``masked_cross_entropy``)
        (https://github.com/hate-alert/HateXplain, commit 01d742279dac941981f53806154481c0e15ee686, "01d7422").
Licence: MIT (see third_party/HateXplain/LICENSE).

Copied unchanged; only the ``torch`` imports are added so the functions can be called.
Test oracle only: product code never imports it.
"""
import torch
import torch.nn as nn


def cross_entropy(input1, target, size_average=True):
    """ Cross entropy that accepts soft targets
    Args:
         pred: predictions for neural network
         targets: targets, can be soft
         size_average: if false, sum is returned instead of mean

    Examples::

        input = torch.FloatTensor([[1.1, 2.8, 1.3], [1.1, 2.1, 4.8]])
        input = torch.autograd.Variable(out, requires_grad=True)

        target = torch.FloatTensor([[0.05, 0.9, 0.05], [0.05, 0.05, 0.9]])
        target = torch.autograd.Variable(y1)
        loss = cross_entropy(input, target)
        loss.backward()
    """
    logsoftmax = nn.LogSoftmax(dim=0)
    return torch.sum(-target * logsoftmax(input1))
    # if size_average:
    #     return torch.mean(torch.sum(-target * logsoftmax(input), dim=1))
    # else:
    #     return torch.sum(torch.sum(-target * logsoftmax(input), dim=1))


def masked_cross_entropy(input1,target,mask):
    cr_ent=0
    for h in range(0,mask.shape[0]):
        cr_ent+=cross_entropy(input1[h][mask[h]],target[h][mask[h]])
    
    return cr_ent/mask.shape[0]
