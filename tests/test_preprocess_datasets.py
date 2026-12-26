"""Regression coverage for batch preprocessing and shared signal processing."""
from pathlib import Path
import sys

import mne
import numpy as np
import pytest

_DATASETS_DIR = str(Path(__file__).resolve().parents[1] / 'scripts' / 'datasets')
if _DATASETS_DIR not in sys.path:
    sys.path.insert(0, _DATASETS_DIR)

from eeg_universal import Settings, bad_channel_repair, clean_raw, preprocess_raw, load_blocks
from preprocess_datasets import settings_for, source_mappings, modma_labels


def recording(seconds=6):
    names = ['Fp1', 'Fp2', 'F3', 'F4', 'Cz', 'P3', 'P4', 'Oz']
    x = np.random.default_rng(4).normal(0, 5e-6, (len(names), 250 * seconds))
    raw = mne.io.RawArray(x, mne.create_info(names, 250, 'eeg'), verbose=False)
    raw.set_montage('standard_1020')
    return raw


@pytest.mark.parametrize('dataset', ['MODMA', 'HBN'])
def test_reference_layout(dataset):
    assert settings_for(dataset, 2).online_reference == ('Cz',)
    assert not settings_for(dataset, 2, 'native').online_reference
    assert source_mappings('26')[dataset]['Cz'] == 'Cz'


def test_reference_protection_and_late_dropout():
    raw = recording(50)
    raw._data[4] = 0
    raw._data[1, -2500:] = 0
    info = bad_channel_repair(raw, Settings(online_reference=('Cz',), bad_z_threshold=100))
    assert info['protected_reference_channels'] == ['Cz']
    assert np.all(raw._data[4] == 0)
    assert info['local_repairs'][0]['start'] == 10000
    assert 'Cz' not in info['local_repairs'][0]['sources']
    assert np.std(raw._data[1, -2500:]) > 0
    assert 'Cz' in bad_channel_repair(raw, Settings())['bad_channels']


def test_deferred_interpolation_and_notch():
    raw = recording()
    raw._data[4] = 0
    raw._data[2, 100] = np.nan
    cfg = Settings(use_ica=False, channels=tuple(raw.ch_names + ['FCz']),
                   interpolate_missing=True, bandpass_high=80, notch_freqs=(50, 60, 125))
    cleaned, info = clean_raw(raw, cfg)
    assert info['notch_applied_hz'] == [50, 60]
    channels = info['channel_info']
    assert 'Cz' not in channels['virtual_interpolated_channels'][0]['sources']
    assert channels['nonfinite_per_channel']['F3'] == 1
    assert np.isnan(raw._data[2, 100])
    np.testing.assert_allclose(cleaned.get_data().mean(axis=0), 0, atol=1e-18)
    raw._data[2, 101] = np.inf
    with pytest.raises(ValueError, match='Nonfinite'):
        clean_raw(raw, cfg)


def test_event_codes_and_retention(tmp_path, monkeypatch):
    import eeg_universal as eu
    raw = recording()
    path = tmp_path / 'events.tsv'
    path.write_text('onset\tduration\tevent_code\n0\t2\t11\n2\t4\t12\n')
    blocks = load_blocks(path, raw, 'EC')
    monkeypatch.setattr(eu, 'window_qc', lambda x, cfg: (np.array([False, True, False]), {}))
    out, meta = preprocess_raw(raw, Settings(use_ica=False), event_blocks=blocks)
    assert out['event_codes'].tolist() == [12]
    assert meta['window_qc']['status'] == 'LOW_RETENTION'


def test_table_labels(tmp_path):
    import pandas as pd
    folder = tmp_path / 'modma'
    folder.mkdir()
    path = folder / 'subjects_information_EEG_128channels_resting_test.xlsx'
    pd.DataFrame({'subject id': ['02020001'], 'type': ['HC']}).to_excel(path, index=False)
    assert modma_labels(tmp_path) == {'02020001': 'HEALTHY'}


def test_proxy_requires_two_reliable_channels():
    from eeg_universal import remove_ocular
    raw = recording()
    _, info = remove_ocular(raw, Settings(ica_mode='auto'), excluded=['Fp1'])
    assert info['mode'] == 'frontal_proxy' and not info['performed']

