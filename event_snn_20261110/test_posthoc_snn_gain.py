"""Small CPU-only math and native-guard tests; no dataset inference."""
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
import posthoc_snn_gain as gain


class Probe(nn.Module):
    def forward(self, x, mode='fixed'):
        assert mode == 'fixed' and x.shape[1] == 20
        total = x.sum((1, 2))
        # Nonlinear threshold demonstrates that SNN gain acts on inputs.
        return torch.stack((total, (x >= 2.).float().sum((1, 2))), dim=1)


def main():
    torch.set_num_threads(1)
    fine = np.zeros((2, 80, 1), dtype=np.uint16)
    fine[:, ::4, 0] = 1
    native = gain.aggregate_to_native(fine)
    assert native.dtype == np.float32 and native.shape == (2,20,1) and np.all(native == 1)
    model = Probe().eval()
    logits = gain.infer(model, fine, 1., 1, 'cpu', 2)
    half = gain.infer(model, fine, .5, 1, 'cpu', 2)
    assert np.array_equal(logits, np.array([[20,0],[20,0]],dtype=np.float32))
    assert np.array_equal(half, np.array([[40,20],[40,20]],dtype=np.float32))
    labels = np.array([0,0], dtype=np.int64)
    assert gain.check_clean_replay(logits, labels, logits.copy(), labels.copy()) == 0.
    for mutation in ('logit','label','shape'):
        wrong = logits.copy(); wrong_labels = labels.copy()
        if mutation == 'logit': wrong[0,0] += 1e-3
        if mutation == 'label': wrong_labels[0] = 1
        if mutation == 'shape': wrong = wrong[:1]
        try: gain.check_clean_replay(logits, labels, wrong, wrong_labels)
        except ValueError: pass
        else: raise AssertionError('Expected native replay guard failure: ' + mutation)
    with tempfile.TemporaryDirectory(prefix='posthoc_test_', dir=Path(__file__).resolve().parent) as tmp:
        path = Path(tmp)/'prediction.npz'; gain.save_prediction(path, logits, labels)
        before = path.read_bytes()
        try: gain.save_prediction(path, half, labels)
        except FileExistsError: pass
        else: raise AssertionError('Prediction file was overwritten')
        assert path.read_bytes() == before
    print('20-bin aggregation, input-only 1/p gain, native identity guard and no-overwrite passed')


if __name__ == '__main__': main()
