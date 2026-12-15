"""Causality, state reset and shape checks independent of the performance criteria."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from attitude_learning.lstm import LENGTHS, WindowLSTM
from attitude_learning.mlp_data import padded_windows
from attitude_learning.phase5_scenarios import History


@pytest.mark.parametrize("length",LENGTHS)
def test_lstm_states(length):
    model=WindowLSTM(length)
    assert sum(p.numel() for p in model.parameters())==5603
    x=torch.randn(3,length,9)
    z=torch.zeros(1,len(x),32)
    expected=model.head(model.rnn(x,(z,z))[0][:,-1])
    assert expected.shape==(3,3)
    model(torch.randn_like(x))
    torch.testing.assert_close(model(x),expected,atol=0,rtol=0)
    torch.testing.assert_close(model(x[:1])[0],expected[0],atol=1e-6,rtol=0)
    with pytest.raises(ValueError):
        model(x[:,:-1])


@pytest.mark.parametrize("length",LENGTHS)
def test_windows(length):
    cfg=dict(model=dict(history_len=length),sampling=dict(stride=1,padding="first"))
    for start in (0,3000):
        x=np.arange(60*9).reshape(60,9)+start
        live=History(SimpleNamespace(config=cfg))
        reference=np.stack([x[np.maximum(0,np.arange(i-length+1,i+1))].ravel() for i in range(len(x))])
        np.testing.assert_array_equal(reference,padded_windows(x,length,1))
        np.testing.assert_array_equal(reference,[live.push(row) for row in x])
        # Modifying all future inputs cannot affect the earlier windows.
        x[26:]=-1
        np.testing.assert_array_equal(reference[:26],padded_windows(x,length,1)[:26])
