"""Synthetic coverage of the signal quality report."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

_DATASETS_DIR = str(Path(__file__).resolve().parents[1] / 'scripts' / 'datasets')
if _DATASETS_DIR not in sys.path:
    sys.path.insert(0, _DATASETS_DIR)

import compare_signal_quality as quality


def fixture_file(folder, dataset='HBN', order=(0, 1, 2), starts=(0, 1), labels=('EC', 'EO'),
                 scale=1, subject='sub-1', layout='26'):
    folder = folder / dataset
    folder.mkdir(parents=True)
    path = folder / 'sub-1_ses-1_preprocessed.npz'
    rng = np.random.default_rng(42)
    data = rng.normal(size=(4, 3, 250))[list(starts)][:, order] * scale
    np.savez(path, data=data, data_unit='uV', sfreq=250,
             channel_names=np.array(['Cz', 'F3', 'O1'])[list(order)],
             window_start_sec=starts, window_end_sec=np.array(starts)+1, labels=labels)
    meta = dict(dataset_name=dataset, subject_id=subject, layout=layout,
                requested_window_sec=1, window_qc=dict(total=4, kept=len(starts)),
                bad_channel_info=dict(repaired_channels={}, bad_channels=[]),
                channel_info=dict(virtual_interpolated_channels=[]),
                ica=dict(performed=False, removed=[]))
    path.with_suffix('.metadata.json').write_text(json.dumps(meta))
    return dict(path=path, kept=len(starts), seconds=1)


def test_reorder_and_align(tmp_path):
    left = fixture_file(tmp_path/'a')
    right = fixture_file(tmp_path/'b', order=(2, 0, 1), starts=(1, 2), labels=('EO', 'EC'), scale=2)
    row, nodes, states = quality.paired_metrics(left, right, 'HBN')
    assert row['paired_windows'] == 1 and row['window_jaccard'] == pytest.approx(1/3)
    assert row['waveform_r'] == pytest.approx(1)
    assert row['right_rms_uv'] == pytest.approx(2*row['left_rms_uv'])
    assert row['fc_edge_mae'] == pytest.approx(0)
    assert len(nodes) == 3 and states[0]['state'] == 'EO'
    assert row['delta_alpha_relative'] == pytest.approx(0)


def test_reject_duplicate_and_mismatched_state(tmp_path):
    left = fixture_file(tmp_path/'a')
    right = fixture_file(tmp_path/'b', labels=('EO', 'EC'))
    row, nodes, _ = quality.paired_metrics(left, right, 'HBN')
    assert not nodes and row['state_mismatch'] == 2
    invalid = fixture_file(tmp_path/'bad', starts=(0, 0), labels=('EO', 'EO'))
    with pytest.raises(ValueError, match='Duplicate'):
        quality.load_signal(invalid)


def test_tdbrain_comparisons_and_inventory(tmp_path):
    old, new = tmp_path/'old', tmp_path/'new'
    fixture_file(old, quality.TD31)
    fixture_file(new, quality.TD31)
    fixture_file(new, quality.TD32)
    fixture_file(old, 'MODMA')
    dest, status = quality.run({'26': (old, new)}, tmp_path/'output')
    assert status == 0
    rows = pd.read_csv(dest/'recordings.csv')
    assert rows.status.value_counts().to_dict() == dict(paired=2, missing_left=1, missing_right=1)
    assert set(rows.comparison) == {'old_vs_new', 'new_3.1_vs_3.2'}
    assert len(pd.read_csv(dest/'channels.csv')) == 6
    assert len(pd.read_csv(dest/'states.csv')) == 4
    assert len(pd.read_csv(dest/'summary.csv')) == 2


def test_duplicate_run_is_not_silently_selected(tmp_path):
    fixture_file(tmp_path/'a', layout='native')
    fixture_file(tmp_path/'b', layout='native')
    with pytest.raises(ValueError, match='Duplicate recording'):
        quality.index_tree(tmp_path, 'native', 'new', [], [])


def test_legacy_mixed_requires_native_channels(tmp_path):
    from preprocess_datasets import NATIVE_CHANNELS

    record = fixture_file(tmp_path, quality.TD31, layout='mixed')
    path = record['path'].with_suffix('.metadata.json')
    meta = json.loads(path.read_text())
    meta['channel_info']['channel_names'] = list(NATIVE_CHANNELS[quality.TD31])
    path.write_text(json.dumps(meta))
    errors = []
    assert quality.index_tree(tmp_path, 'native', 'old', [], errors)
    assert not errors
    meta['channel_info']['channel_names'][0] = 'unexpected'
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='No usable'):
        quality.index_tree(tmp_path, 'native', 'old', [], errors)
    assert 'channel set' in errors[0]['error']
