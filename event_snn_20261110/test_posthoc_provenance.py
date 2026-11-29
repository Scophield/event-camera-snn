"""Fixture-only provenance checks for annotated and fresh checkpoint paths."""
import tempfile
from pathlib import Path

from posthoc_snn_gain import checkpoint_provenance, sha256


def main():
    with tempfile.TemporaryDirectory(prefix='posthoc_provenance_', dir=Path(__file__).resolve().parent) as tmp:
        run = Path(tmp)
        (run/'best.pt').write_bytes(b'fresh best payload')
        (run/'run.json').write_bytes(b'fresh run payload')
        fresh = {'replay_metadata': {'provenance': {'runtime_engine_sha256': 'known'}}}
        got = checkpoint_provenance(run, fresh)
        assert got == {'checkpoint_sha256': sha256(run/'best.pt'),
                       'original_best_sha256': sha256(run/'best.pt'),
                       'run_json_sha256': sha256(run/'run.json'), 'sidecar_sha256': None}
        (run/'best_replay.pt').write_bytes(b'legacy enriched payload')
        (run/'run_replay.json').write_bytes(b'legacy sidecar payload')
        legacy = {'replay_metadata': {'provenance': {'original_best_sha256': 'recorded-best',
                                                     'run_json_sha256': 'recorded-run'}}}
        got = checkpoint_provenance(run, legacy)
        assert got == {'checkpoint_sha256': sha256(run/'best_replay.pt'),
                       'original_best_sha256': 'recorded-best', 'run_json_sha256': 'recorded-run',
                       'sidecar_sha256': sha256(run/'run_replay.json')}
    print('Fresh and annotated legacy provenance selection passed')


if __name__ == '__main__': main()
