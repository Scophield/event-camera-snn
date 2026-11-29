"""Small deterministic mathematical checks; does not run inference."""
import numpy as np
import posthoc_gain_stats as s


def test_bootstrap():
    # Three fixed seed-pair differences, averaged within each record first.
    delta = np.array([[1, 0, -1], [1, 1, 0], [0, 0, 0], [-1, 0, 1]], dtype=float)
    v = np.stack([delta.mean(1), np.ones(4)*.25], axis=1)
    point, lo, hi = s.bootstrap_contrasts(v, repetitions=53, seed=9)
    rng = np.random.RandomState(9)
    draws = np.stack([v[rng.randint(0, 4, 4)].mean(0) for _ in range(53)])
    assert np.allclose(point, v.mean(0)) and np.allclose(lo, np.percentile(draws, 2.5, axis=0))
    assert np.allclose(hi, np.percentile(draws, 97.5, axis=0))
    subjects = np.array([24, 24, 24, 25])
    point, lo, hi = s.bootstrap_contrasts(v, subjects, repetitions=53, seed=9)
    rng = np.random.RandomState(9); grouped = [v[subjects==u] for u in np.unique(subjects)]
    draws = np.stack([np.concatenate([grouped[j] for j in rng.randint(0, 2, 2)]).mean(0) for _ in range(53)])
    assert np.allclose(point, v.mean(0)) and np.allclose(lo, np.percentile(draws, 2.5, axis=0))
    assert np.allclose(hi, np.percentile(draws, 97.5, axis=0))
    # Unequal subject sizes make pooled-record means differ from equal-subject means.
    assert not np.isclose(point[0], np.mean([x[:,0].mean() for x in grouped]))


def test_metrics_and_oracles():
    labels = np.array([0,0,0,1]); logits = np.array([[3,0],[2,1],[0,1],[1,0]], dtype=np.float32)
    correct, accuracy, balanced = s.cell_metrics(logits, labels)
    assert correct.tolist() == [True, True, False, False] and accuracy == .5 and np.isclose(balanced, 1/3)
    bias = np.array([.3,-.7], dtype=np.float32)
    assert np.array_equal(s.ann_oracle_logits(logits,bias,1.), logits.astype(np.float64))
    expected = (logits.astype(np.float64)-bias.astype(np.float64))/.25+bias.astype(np.float64)
    assert np.array_equal(s.ann_oracle_logits(logits,bias,.25), expected)
    assert not np.allclose(expected, logits.astype(np.float64)/.25)
    cnn = ((logits-bias)/.5+bias).astype(np.float32)
    assert np.array_equal(s.checked_cnn_oracle(cnn, logits, bias, .5), cnn.astype(np.float64))
    try: s.checked_cnn_oracle(cnn + 1., logits, bias, .5)
    except ValueError: pass
    else: raise AssertionError('Bad CNN oracle accepted')


if __name__ == '__main__':
    test_bootstrap(); test_metrics_and_oracles()
    print('Paired record/cluster bootstrap, balanced accuracy and oracle arithmetic passed')
