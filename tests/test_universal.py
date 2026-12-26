"""Synthetic tests; no private EEG dataset files needed."""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import mne
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eeg_universal import Settings, preprocess_raw, harmonize_raw, make_windows, pearson_fc, load_raw, load_blocks
from channel_layout import resolve_target_names, STANDARD_26, STANDARD_64, spatial_subset


def make_raw(channels=8, sfreq=250., seconds=12.):
    t = np.arange(round(sfreq*seconds)) / sfreq
    x = np.stack([5e-6 * np.sin(2*np.pi*(8+i)*t + i/3) for i in range(channels)])
    # Standard-1020 named EEG channels let montage and EOG tests run.
    names = STANDARD_26[:channels]
    info = mne.create_info(names, sfreq, 'eeg')
    return mne.io.RawArray(x, info, verbose='ERROR')


@pytest.mark.parametrize('channels,target,seconds',[(8,4,1.0),(8,8,2.0),(8,3,0.7),(1,1,1.3),(8,6,0.02)])
def test_shaping(channels,target,seconds):
    raw = make_raw(channels=channels, seconds=12.)
    cfg = Settings(channel_count=target, window_seconds=seconds, use_ica=False)
    arrays, info = preprocess_raw(raw, cfg)
    assert arrays['data'].shape[1:] == (target, round(seconds * 250))
    assert arrays['fc'].shape == (len(arrays['data']), target, target)
    assert len(arrays['channel_names']) == target
    assert np.allclose(np.diagonal(arrays['fc'], axis1=1, axis2=2), 0)
    assert np.allclose(arrays['window_end_sec']-arrays['window_start_sec'],
                       round(seconds*250)/250)
    assert np.all(np.isfinite(arrays['data']))
    assert np.all(np.isfinite(arrays['fc']))
    json.loads(str(arrays['metadata_json']))


def test_event_boundaries_and_stride():
    raw = make_raw(seconds=12.)
    cfg = Settings(channels=tuple(STANDARD_26[:4]), window_seconds=1.5,
                   stride_seconds=0.5, use_ica=False)
    a, _ = preprocess_raw(raw, cfg, event_blocks=[(0., 4., 'EO'), (6., 12., 'EC')])
    assert all(e <= 4 or s >= 6 for s,e in zip(a['window_start_sec'],a['window_end_sec']))
    assert set(a['labels']) == {'EO','EC'}
    assert 'block_000' not in a['event_block_ids'][a['labels']=='EC']


def test_shared_cleaning_preserves_each_window_result():
    from dataclasses import replace
    from eeg_universal import clean_raw, window_cleaned_raw

    raw = make_raw(channels=4)
    initial = Settings(use_ica=False)
    cleaned, provenance = clean_raw(raw, initial)
    blocks = [(0., 5., 'EO'), (6., 12., 'EC')]
    for seconds, samples in ((0.5, 125), (1., 250), (2., 500)):
        cfg = replace(initial, window_seconds=seconds, stride_seconds=seconds)
        shared, meta = window_cleaned_raw(cleaned, cfg, provenance, event_blocks=blocks)
        separate, expected_meta = preprocess_raw(raw, cfg, event_blocks=blocks)
        assert meta == expected_meta
        assert shared['data'].shape[-1] == samples
        for name in separate:
            np.testing.assert_array_equal(shared[name], separate[name])


def test_batch_layout_preserves_recorded_native_channels():
    import sys
    datasets_dir = str(Path(__file__).resolve().parents[1] / 'scripts' / 'datasets')
    if datasets_dir not in sys.path:
        sys.path.insert(0, datasets_dir)
    from preprocess_datasets import settings_for, source_mappings

    for dataset, count in {'PRED_CT': 64, 'HBN': 128, 'MODMA': 128, 'LEMON': 61, 'TDBRAIN': 26, 'TDBRAIN_V3_2': 26}.items():
        native = settings_for(dataset, 0.5, 'native')
        assert len(native.channels) == count and len(set(native.channels)) == count
        assert not native.interpolate_missing
        if dataset in ('HBN', 'MODMA'):
            assert native.channels == tuple(f'E{i}' for i in range(1, 129))
        fixed = settings_for(dataset, 0.5, '26')
        assert fixed.channels == tuple(STANDARD_26)
        assert fixed.interpolate_missing == (dataset == 'LEMON')
    lemon = settings_for('LEMON', 1., 'native').channels
    assert {'AF7', 'AF8', 'AFz', 'PO9', 'PO10'}.issubset(lemon)
    assert 'VEOG' not in lemon and 'FCz' not in lemon
    assert source_mappings('native') == {}


def test_discover_includes_tdbrain_v3_2(tmp_path):
    import sys
    datasets_dir = str(Path(__file__).resolve().parents[1] / 'scripts' / 'datasets')
    if datasets_dir not in sys.path:
        sys.path.insert(0, datasets_dir)
    from preprocess_datasets import discover

    raw_root = tmp_path / 'raw_data'
    (raw_root / 'ds003478/sub-001/eeg').mkdir(parents=True)
    (raw_root / 'ds003478/sub-001/eeg/sub-001_task-Rest_run-01_eeg.set').write_bytes(b'')
    (raw_root / 'ds005505/sub-001/eeg').mkdir(parents=True)
    (raw_root / 'ds005505/sub-001/eeg/sub-001_task-RestingState_eeg.set').write_bytes(b'')
    (raw_root / 'modma/EEG_128channels_resting_lanzhou_2015/data').mkdir(parents=True)
    (raw_root / 'modma/EEG_128channels_resting_lanzhou_2015/data/02010001.mat').write_bytes(b'')
    (raw_root / 'MPI_LEMON_EEG/EEG_Raw_BIDS_ID').mkdir(parents=True)
    (raw_root / 'MPI_LEMON_EEG/EEG_Raw_BIDS_ID/sub-010001.tar.gz').write_bytes(b'')
    rel = Path('sub-87999321/ses-1/eeg/sub-87999321_ses-1_task-restEC_eeg.bdf')
    for folder in ('TDBRAIN_Dataset_V3_1', 'TDBRAIN_Dataset_V3_2'):
        bdf = raw_root / folder / rel
        bdf.parent.mkdir(parents=True)
        bdf.write_bytes(b'')
    index = tmp_path / 'index.csv'
    index.write_text(
        'TDBRAIN_ID,sessID,formal_status,task,bdf_relative_path,file_available\n'
        f'sub-87999321,1,MDD,restEC,{rel.as_posix()},1\n',
        encoding='utf-8',
    )

    records = discover(raw_root, index)
    by_dataset = {r.dataset: r for r in records if r.dataset.startswith('TDBRAIN')}
    assert set(by_dataset) == {'TDBRAIN', 'TDBRAIN_V3_2'}
    assert by_dataset['TDBRAIN'].source == raw_root / 'TDBRAIN_Dataset_V3_1' / rel
    assert by_dataset['TDBRAIN_V3_2'].source == raw_root / 'TDBRAIN_Dataset_V3_2' / rel
    assert by_dataset['TDBRAIN_V3_2'].state == 'Eyes Closed'
    assert by_dataset['TDBRAIN_V3_2'].diagnosis == 'MDD'
    assert by_dataset['TDBRAIN_V3_2'].skip is None


def test_missing_default_error():
    cfg = Settings(channels=('Fp1','Fp2','Cz'), use_ica=False)
    with pytest.raises(ValueError, match='Missing EEG channels'):
        harmonize_raw(make_raw(2), cfg)


def test_missing_with_explicit_interpolation():
    cfg = Settings(channels=('Fp1','Fp2','Cz'), interpolate_missing=True, use_ica=False)
    raw, details = harmonize_raw(make_raw(4), cfg)
    assert raw.ch_names == ['Fp1','Fp2','Cz']
    assert details['virtual_interpolated_channels'][0]['channel'] == 'Cz'


def test_numeric_npz_roundtrip(tmp_path):
    raw = make_raw(channels=4)
    p=tmp_path/'sample.npz'
    np.savez(p,data=raw.get_data()*1e6, sfreq=250.,channel_names=raw.ch_names)
    loaded=load_raw(p)
    np.testing.assert_allclose(raw.get_data(),loaded.get_data())


def test_cli_creates_unique_default_runs_with_json(tmp_path, monkeypatch):
    import eeg_universal

    dataset_root = tmp_path / 'Dataset'
    dataset_root.mkdir()
    monkeypatch.setattr(eeg_universal, 'DEFAULT_OUTPUT_ROOT', dataset_root, raising=False)
    source = tmp_path / 'sub-01.npz'
    raw = make_raw(channels=4)
    np.savez(source, data=raw.get_data() * 1e6, sfreq=250., channel_names=raw.ch_names)
    args = ['--input-file', str(source), '--dataset-name', 'TEST', '--disable-ica',
            '--window-seconds', '1', '--target-channels', ','.join(raw.ch_names)]

    eeg_universal.main(args)
    eeg_universal.main(args)

    dated = list(dataset_root.iterdir())
    assert len(dated) == 1
    local_date = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d')
    assert dated[0].name == f'preprocess_4_{local_date}'
    runs = sorted((dated[0] / 'TEST').iterdir())
    assert len(runs) == 2
    for run in runs:
        config = json.loads((run / 'preprocessing_config.json').read_text(encoding='utf8'))
        assert config['dataset_name'] == 'TEST'
        assert config['training_channels'] == config['output_channels'] == 4
        assert config['settings']['window_seconds'] == 1
        assert config['settings']['channels'] == raw.ch_names
        manifest = json.loads((run / 'manifest.json').read_text(encoding='utf8'))
        assert len(manifest) == 1 and manifest[0]['status'] == 'OK'
        output = Path(manifest[0]['file'])
        sidecar = Path(manifest[0]['metadata_json'])
        assert output.parent == sidecar.parent == run
        with np.load(output, allow_pickle=False) as npz:
            assert json.loads(sidecar.read_text(encoding='utf8')) == json.loads(npz['metadata_json'].item())

    # An interrupted or older run may have an NPZ with only embedded metadata.
    output = runs[0] / 'sub-01_preprocessed.npz'
    sidecar = output.with_suffix('.metadata.json')
    sidecar.unlink()
    timestamp = output.stat().st_mtime_ns
    eeg_universal.main([*args, '--output-dir', str(runs[0])])
    assert output.stat().st_mtime_ns == timestamp
    assert sidecar.is_file()
    manifest = json.loads((runs[0] / 'manifest.json').read_text(encoding='utf8'))
    assert manifest[0]['status'] == 'SKIP'


def test_cli_tdbrain_uses_26_outputs_in_64_channel_training_folder(tmp_path, monkeypatch):
    import eeg_universal

    dataset_root = tmp_path / 'Dataset'
    dataset_root.mkdir()
    monkeypatch.setattr(eeg_universal, 'DEFAULT_OUTPUT_ROOT', dataset_root)
    source = tmp_path / 'sub-01.npz'
    raw = make_raw(channels=26, seconds=4)
    np.savez(source, data=raw.get_data() * 1e6, sfreq=250., channel_names=raw.ch_names)
    eeg_universal.main(['--input-file', str(source), '--dataset-name', 'TDBRAIN',
                        '--training-channels', '64', '--disable-ica'])

    (config_path,) = dataset_root.glob('preprocess_64_*/TDBRAIN/*/preprocessing_config.json')
    config = json.loads(config_path.read_text(encoding='utf8'))
    assert config['training_channels'] == 64
    assert config['output_channels'] == 26
    assert config['settings']['channels'] == STANDARD_26
    (output,) = config_path.parent.glob('*.npz')
    with np.load(output, allow_pickle=False) as npz:
        assert npz['data'].shape[1] == 26
        assert list(npz['channel_names']) == STANDARD_26


def test_invalid_settings_and_unsupported_expansion():
    with pytest.raises(ValueError):
        Settings(window_seconds=-1.)
    with pytest.raises(ValueError):
        Settings(channel_count=0)
    with pytest.raises(ValueError):
        harmonize_raw(make_raw(4), Settings(channel_count=5))


def test_harmonized_old_adapters(monkeypatch):
    # Configuration resolved dynamically at module import; no actual dataset reading.
    from importlib.util import spec_from_file_location, module_from_spec
    base=Path(__file__).resolve().parents[1] / 'scripts' / 'datasets'
    monkeypatch.setenv('EEG_TARGET_CHANNELS','26')
    monkeypatch.setenv('EEG_WINDOW_SECONDS','1.25')
    for filename, expected in [('PREDCT_FINAL.py','COMMON_64'),('HBN_FINAL.py','COMMON_64'),
                               ('MODMA_FINAL.py','COMMON_64'),('TDBRAIN_FINAL.py','EEG_26')]:
        spec=spec_from_file_location('_test_'+filename.replace('.','_'),base/filename)
        mod=module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert getattr(mod,expected)==STANDARD_26
        assert mod.WINDOW_SECONDS==1.25
        assert mod.TARGET_SFREQ==250.
        if filename in ['MODMA_FINAL.py','HBN_FINAL.py']:
            assert len(mod.COMMON64_TO_HYDROCEL)==26


def test_layout_count_presets():
    assert resolve_target_names(STANDARD_64,STANDARD_64)==STANDARD_64
    assert len(spatial_subset(STANDARD_64,32))==32
    assert len(set(spatial_subset(STANDARD_64,32)))==32


def test_original_modma_window_samples(monkeypatch):
    # Detect time-index drift when duration * sfreq is not an integer.
    import importlib.util
    monkeypatch.setenv('EEG_TARGET_CHANNELS','26')
    monkeypatch.setenv('EEG_WINDOW_SECONDS','0.733')
    for filename in ['MODMA_FINAL.py','TDBRAIN_FINAL.py']:
        spec=importlib.util.spec_from_file_location('_dynamic_'+filename.replace('.','_'),
                                                     Path(__file__).resolve().parents[1] / 'scripts' / 'datasets' / filename)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        raw=make_raw(channels=8)
        expected=list(module.COMMON_64 if filename.startswith('MODMA') else module.EEG_26)
        # Build a 26-channel signal for the native 26-channel path.
        sfreq=250.
        x=np.tile(raw.get_data()[0:1],(len(expected),1))
        raw=mne.io.RawArray(x,mne.create_info(expected, sfreq, 'eeg'),verbose='ERROR')
        data,starts,ends,*rest=module.make_one_second_ec_windows(raw)
        actual=round(module.WINDOW_SECONDS * sfreq)/sfreq
        assert data.shape[1:] == (26,round(module.WINDOW_SECONDS*sfreq))
        np.testing.assert_allclose(ends-starts,actual)
        np.testing.assert_allclose(starts,np.arange(len(starts))*actual)


def test_hydrocel_129_channel_selection(monkeypatch):
    import importlib.util
    base=Path(__file__).resolve().parents[1] / 'scripts' / 'datasets'
    for request in ('80','129','native'):
        monkeypatch.setenv('EEG_TARGET_CHANNELS',request)
        spec=importlib.util.spec_from_file_location('test_hbn_'+request,base/'HBN_FINAL.py')
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        n=129 if request=='native' else int(request)
        assert len(mod.COMMON_64)==n
        assert len(set(mod.COMMON64_TO_HYDROCEL.values()))==n


def test_zero_duration_annotation_rejected():
    raw=make_raw(4)
    raw.set_annotations(mne.Annotations([0.,2.],[0.,0.],['EO','EC']))
    with pytest.raises(ValueError, match='instantaneous markers'):
        load_blocks(None,raw,'Unknown')
