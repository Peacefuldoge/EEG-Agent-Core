"""Batch the local resting EEG releases through the Core pipeline."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from itertools import groupby, repeat
import json
from pathlib import Path
import re
import shutil
import sys
import tarfile
from tempfile import TemporaryDirectory, mkdtemp

import mne
import numpy as np
import pandas as pd

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
for _p in (str(_REPO_ROOT), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import HBN_FINAL as hbn
import MODMA_FINAL as modma
import PREDCT_FINAL as predct
import TDBRAIN_FINAL as tdbrain
from channel_layout import STANDARD_26, STANDARD_64
from eeg_agent.reproducibility import environment_info, json_write_atomic, sha256_file
from eeg_universal import PREPROCESS_VERSION, Settings, clean_raw, load_raw, window_cleaned_raw


ROOT = Path('D:/ZZZ/Dataset')
INDEX = _REPO_ROOT.parent / 'EEG_Preprocess_old/TDBRAIN_MDD_HC_EC_MDD_EO_index.csv'
MONTAGE = 'colin27_1020'
EC, EO = 'Eyes Closed', 'Eyes Open'
LINE = {'PRED_CT': 60, 'HBN': 60, 'MODMA': 50, 'TDBRAIN': 50, 'TDBRAIN_V3_2': 50, 'LEMON': 50}
TDBRAIN_DATASETS = {'TDBRAIN': 'TDBRAIN_Dataset_V3_1', 'TDBRAIN_V3_2': 'TDBRAIN_Dataset_V3_2'}
HYDROCEL_MAPPING = {'HBN': hbn.ORIGINAL_COMMON64_TO_HYDROCEL, 'MODMA': modma.ORIGINAL_COMMON64_TO_HYDROCEL}
# Recorded scalp channels in LEMON BrainVision order. VEOG is retained by
# the cleaner as an auxiliary channel, outside the EEG output and FC graph.
LEMON_CHANNELS = (
    'Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5', 'FC1', 'FC2', 'FC6',
    'T7', 'C3', 'Cz', 'C4', 'T8', 'CP5', 'CP1', 'CP2', 'CP6', 'AFz', 'P7', 'P3',
    'Pz', 'P4', 'P8', 'PO9', 'O1', 'Oz', 'O2', 'PO10', 'AF7', 'AF3', 'AF4', 'AF8',
    'F5', 'F1', 'F2', 'F6', 'FT7', 'FC3', 'FC4', 'FT8', 'C5', 'C1', 'C2', 'C6',
    'TP7', 'CP3', 'CPz', 'CP4', 'TP8', 'P5', 'P1', 'P2', 'P6', 'PO7', 'PO3', 'POz', 'PO4', 'PO8',
)
HYDROCEL_CHANNELS = tuple(f'E{i}' for i in range(1, 129))
NATIVE_CHANNELS = {'PRED_CT': STANDARD_64, 'HBN': HYDROCEL_CHANNELS, 'MODMA': HYDROCEL_CHANNELS,
                   'LEMON': LEMON_CHANNELS, 'TDBRAIN': STANDARD_26, 'TDBRAIN_V3_2': STANDARD_26}


@dataclass(frozen=True)
class Recording:
    dataset: str
    source: Path
    subject: str
    state: str | None = None
    diagnosis: str | None = None
    skip: str | None = None


def modma_labels(root):
    files = list((root / 'modma').rglob('subjects_information_EEG_128channels_resting*.xlsx'))
    if not files:
        return None
    if len(files) != 1:
        raise ValueError('Ambiguous MODMA subject tables')
    table = pd.read_excel(files[0], dtype=str, usecols=['subject id', 'type'])
    labels = {}
    for subject, group in table.itertuples(index=False, name=None):
        subject = str(subject).strip().zfill(8)
        if subject in labels or group not in ('MDD', 'HC'):
            raise ValueError(f'Invalid MODMA row for {subject}')
        labels[subject] = 'HEALTHY' if group == 'HC' else 'MDD'
    return labels


def discover(root: Path, index: Path, datasets=None) -> list[Recording]:
    dirs = {
        'PRED_CT': (root / 'ds003478', 'sub-*/eeg/*_task-Rest_run-*_eeg.set'),
        'HBN': (root / 'ds005505', 'sub-*/eeg/*_task-RestingState_eeg.set'),
        'MODMA': (root / 'modma/EEG_128channels_resting_lanzhou_2015/data', '*.mat'),
        'LEMON': (root / 'MPI_LEMON_EEG/EEG_Raw_BIDS_ID', 'sub-*.tar.gz'),
    }
    records = []
    for dataset, (directory, pattern) in dirs.items():
        if datasets and dataset not in datasets:
            continue
        if dataset == 'MODMA':
            labels = modma_labels(root)
            if labels is None and datasets:
                raise FileNotFoundError('MODMA resting subject table required for batch processing')
        sources = sorted(directory.glob(pattern))
        if not sources:
            raise ValueError(f'No {dataset} input found in {directory}')
        for source in sources:
            subject = source.name.split('_')[0].removesuffix('.tar.gz').removesuffix('.mat')
            if dataset == 'MODMA':
                diagnosis = labels[subject] if labels is not None else modma.diagnosis_from_filename(source)[0]
                records.append(Recording(dataset, source, subject, EC, diagnosis))
                continue
            skip = None
            if dataset == 'PRED_CT' and source.name == 'sub-107_task-Rest_run-02_eeg.set':
                first = source.with_name(source.name.replace('run-02', 'run-01'))
                if (sha256_file(first.with_suffix('.fdt')) == sha256_file(source.with_suffix('.fdt'))
                        and predct.sidecar_paths(first)['events'].read_bytes()
                        == predct.sidecar_paths(source)['events'].read_bytes()):
                    skip = 'Duplicate waveform and events of run-01'
            records.append(Recording(dataset, source, subject, skip=skip))
    if datasets and not set(datasets).intersection(TDBRAIN_DATASETS):
        return records
    with index.open(encoding='utf-8-sig', newline='') as stream:
        tdbrain_rows = list(csv.DictReader(stream))
    for dataset, folder in TDBRAIN_DATASETS.items():
        if datasets and dataset not in datasets:
            continue
        directory = root / folder
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for row in tdbrain_rows:
            source = directory / row['bdf_relative_path']
            state = {'restEC': EC, 'restEO': EO}[row['task']]
            skip = 'Indexed BDF is unavailable' if not source.is_file() else None
            records.append(Recording(dataset, source, row['TDBRAIN_ID'], state, row['formal_status'], skip))
        if not any(r.dataset == dataset and not r.skip for r in records):
            raise ValueError(f'{dataset} index contains no locally available recordings')
    return sorted(records, key=lambda r: (tuple(LINE).index(r.dataset), r.source))


def read_lemon(source: Path, work: Path):
    subject = source.name.removesuffix('.tar.gz')
    expected = {f'{subject}/RSEEG/{subject}.{extension}' for extension in ('vhdr', 'vmrk', 'eeg')}
    with tarfile.open(source, mode='r|gz') as archive:
        for member in archive:
            if member.name in expected and member.isfile():
                with archive.extractfile(member) as incoming, (work / Path(member.name).name).open('wb') as outgoing:
                    shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
                expected.remove(member.name)
                if not expected:
                    break
    if expected:
        raise ValueError(f'Missing BrainVision files in {source.name}: {sorted(expected)}')
    for extension in ('vhdr', 'vmrk'):
        path = work / f'{subject}.{extension}'
        content = re.sub(rb'(?m)^DataFile=[^\r\n]+', f'DataFile={subject}.eeg'.encode(), path.read_bytes())
        if extension == 'vhdr':
            content = re.sub(rb'(?m)^MarkerFile=[^\r\n]+', f'MarkerFile={subject}.vmrk'.encode(), content)
        path.write_bytes(content)
    raw = mne.io.read_raw_brainvision(work / f'{subject}.vhdr', preload=False, verbose='ERROR')
    markers = []
    for onset, description in zip(raw.annotations.onset, raw.annotations.description):
        code = description.replace(' ', '').split('/')[-1]
        if code in ('S200', 'S210'):
            markers.append((float(onset - raw.first_time), EO if code == 'S200' else EC))
    blocks = []
    for state, group in groupby(markers, key=lambda marker: marker[1]):
        onsets = [onset for onset, _ in group]
        splits = np.flatnonzero(np.diff(onsets) > 2.25) + 1
        for block in np.split(onsets, splits):
            blocks.append((float(block[0]), float(block[-1] + 2), state))
    if not blocks:
        raise ValueError('No LEMON eyes-open/eyes-closed markers')
    end = raw.n_times / raw.info['sfreq']
    return raw, [(start, min(stop, blocks[i + 1][0] if i + 1 < len(blocks) else end, end), state)
                 for i, (start, stop, state) in enumerate(blocks)]


def blocks_from_table(table, end: float):
    return [(max(0., row.start_sec), min(end, row.end_sec), row.event_label, int(row.event_code)) for row in table.itertuples()]


def predct_blocks(source: Path, raw, min_window: float):
    end = raw.n_times / raw.info['sfreq']
    table = predct.load_event_blocks(predct.sidecar_paths(source)['events'], end, raw=raw,
                                     min_block_sec=min_window)
    return blocks_from_table(table, end)


def prepare(recording: Recording, work: Path, shortest_window: float):
    dataset, source = recording.dataset, recording.source
    if dataset == 'LEMON':
        raw, blocks = read_lemon(source, work)
        return raw, blocks, MONTAGE
    if dataset == 'MODMA':
        data, sfreq, names, _ = modma.load_modma_mat(source)
        info = mne.create_info(names, sfreq, 'eeg')
        raw = mne.io.RawArray(modma.convert_input_to_volts(data), info, verbose='ERROR')
    else:
        raw = load_raw(source)
    end = raw.n_times / raw.info['sfreq']
    if dataset == 'PRED_CT':
        raw.rename_channels({name: predct.normalize_channel_name(name) for name in raw.ch_names})
        blocks = None  # STATUS validation needs cleaned posterior EEG.
    elif dataset == 'HBN':
        blocks = blocks_from_table(hbn.load_hbn_rest_blocks(hbn.sidecar_paths(source)['events'], end), end)
    else:
        blocks = [(0., end, recording.state)]
    if dataset in TDBRAIN_DATASETS:
        tdbrain.validate_and_prepare_channel_types(raw)
    return raw, blocks, 'GSN-HydroCel-129' if dataset in HYDROCEL_MAPPING else MONTAGE


def settings_for(dataset: str, window: float, layout: str = '26', ica_mode='real_eog') -> Settings:
    channels = {'26': STANDARD_26, 'native': NATIVE_CHANNELS[dataset]}[layout]
    return Settings(window_seconds=window, stride_seconds=window, channels=tuple(channels),
                    online_reference=('Cz',) if layout == '26' and dataset in HYDROCEL_MAPPING else (),
                    ica_mode=ica_mode,
                    ica_proxy_channels=('E22', 'E9') if layout == 'native' and dataset in HYDROCEL_MAPPING
                    else ('Fp1', 'Fp2'),
                    notch_freqs=(LINE[dataset],), interpolate_missing=layout == '26' and dataset == 'LEMON')


def source_mappings(layout: str):
    if layout == 'native':
        return {}
    return {dataset: {channel: mapping[channel] for channel in STANDARD_26}
            for dataset, mapping in HYDROCEL_MAPPING.items()}


def save_window(recording: Recording, output: Path, work: Path, arrays: dict, metadata: dict) -> dict:
    source = recording.source
    base = source.name.removesuffix('.tar.gz') if recording.dataset == 'LEMON' else source.stem
    destination = output / recording.dataset / f'{base}_preprocessed.npz'
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = destination.with_suffix('.metadata.json')
    metadata.update({'subject_id': recording.subject, 'dataset_name': recording.dataset,
                     'source_file': str(source), 'formal_status': recording.diagnosis})
    count = len(arrays['data'])
    arrays.update(subject_ids=np.repeat(recording.subject, count), run_ids=np.repeat(base, count),
                  dataset_names=np.repeat(recording.dataset, count), source_file=np.asarray(str(source)),
                  metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False, default=str)))
    if recording.diagnosis:
        arrays['diagnosis_labels'] = np.repeat(recording.diagnosis, count)
        arrays['diagnosis_ids'] = np.full(count, int(recording.diagnosis == 'MDD'), dtype=np.int8)
    staged_npz = work / destination.name
    np.savez_compressed(staged_npz, **arrays)
    staged_metadata = work / metadata_path.name
    json_write_atomic(staged_metadata, metadata)
    staged_npz.replace(destination)
    staged_metadata.replace(metadata_path)
    return {'status': 'OK', 'file': str(destination), 'metadata_json': str(metadata_path), 'windows': count}


def process(recording: Recording, run: Path, outputs: dict[float, Path], layout: str, mapping, ica_mode='real_eog'):
    dataset = recording.dataset
    shortest = min(outputs)
    with TemporaryDirectory(prefix='.work_', dir=run) as temp:
        work = Path(temp)
        raw, blocks, montage = prepare(recording, work, shortest)
        cleaned, details = clean_raw(raw, settings_for(dataset, shortest, layout, ica_mode),
                                     montage=montage, source_map=mapping)
        del raw
        if dataset == 'PRED_CT':
            blocks = predct_blocks(recording.source, cleaned, shortest)
        two_second_blocks = blocks
        if dataset == 'PRED_CT' and 2. in outputs and shortest < 2.:
            two_second_blocks = predct_blocks(recording.source, cleaned, 2.)
        for window, output in outputs.items():
            cfg = settings_for(dataset, window, layout, ica_mode)
            intervals = two_second_blocks if window == 2. else blocks
            valid_blocks = [block for block in intervals if block[1] - block[0] + 1e-9 >= window]
            try:
                arrays, metadata = window_cleaned_raw(cleaned, cfg, details, event_blocks=valid_blocks)
                if arrays['data'].shape[1:] != (len(cfg.channels), round(window * cfg.target_sfreq)):
                    raise ValueError(f'Unexpected EEG shape: {arrays["data"].shape}')
                metadata['layout'] = layout
                result = save_window(recording, output, work, arrays, metadata)
                del arrays
            except Exception as exc:
                result = {'status': 'ERROR', 'error': f'{type(exc).__name__}: {exc}'}
            yield window, result


def run_record(recording: Recording, run: Path, outputs: dict[float, Path], layout: str, mappings, ica_mode='real_eog'):
    if recording.skip:
        return [(seconds, {'status': 'SKIP'}) for seconds in outputs]
    try:
        return list(process(recording, run, outputs, layout, mappings.get(recording.dataset), ica_mode))
    except Exception as exc:
        return [(seconds, {'status': 'ERROR', 'error': f'{type(exc).__name__}: {exc}'}) for seconds in outputs]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT)
    parser.add_argument('--tdbrain-index', type=Path, default=INDEX)
    parser.add_argument('--layout', choices=('26', 'native'), default='26',
                        help='Use the standard 26 channels or each dataset’s native EEG channels')
    parser.add_argument('--window-seconds', type=float, nargs='+', default=[2.],
                        help='One or more non-overlapping window lengths in seconds (default: 2)')
    parser.add_argument('--datasets', nargs='+', choices=tuple(LINE), default=list(LINE))
    parser.add_argument('--ica-mode', choices=['none', 'real_eog', 'auto', 'proxy'], default='real_eog')
    parser.add_argument('--jobs', type=int, default=1, help='Number of recording workers (default: 1)')
    parser.add_argument('--smoke', action='store_true', help='Run one available recording per dataset')
    parser.add_argument('--dry-run', action='store_true', help='Show input counts without writing output')
    parser.add_argument('--output-base', type=Path, help='Override the dated default output directory')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    windows = list(dict.fromkeys(args.window_seconds))
    if any(not np.isfinite(seconds) or round(seconds * 250) < 2 for seconds in windows):
        parser.error('--window-seconds must be finite and span at least two samples at 250 Hz')
    records = [r for r in discover(args.data_root.resolve() / 'raw_data', args.tdbrain_index.resolve(), args.datasets)
               if r.dataset in args.datasets]
    mappings = source_mappings(args.layout)
    channel_counts = {name: len(settings_for(name, min(windows), args.layout).channels) for name in args.datasets}
    for dataset in args.datasets:
        matches = [r for r in records if r.dataset == dataset]
        print(f'{dataset}: {channel_counts[dataset]} channels, {sum(not r.skip for r in matches)} inputs, '
              f'{sum(bool(r.skip) for r in matches)} skipped')
    if args.dry_run:
        return 0
    if args.smoke:
        records = [next(r for r in records if r.dataset == dataset and not r.skip) for dataset in args.datasets]
    date = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d')
    base = (args.output_base or args.data_root / f'preprocess_{args.layout}_{date}').resolve()
    base.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix='smoke_' if args.smoke else 'run_', dir=base))
    print(f'Output directory: {run}', flush=True)
    outputs = {seconds: run / f'window_{seconds:g}s' if len(windows) > 1 else run for seconds in windows}
    json_write_atomic(run / 'preprocessing_config.json', {
        'preprocess_version': PREPROCESS_VERSION,
        'created_utc': datetime.now(timezone.utc).isoformat(), 'layout': args.layout,
        'training_channels': 26 if args.layout == '26' else channel_counts,
        'jobs': args.jobs,
        'raw_data_root': str(args.data_root.resolve() / 'raw_data'),
        'tdbrain_index': str(args.tdbrain_index.resolve()), 'smoke': args.smoke,
        'window_settings': [{'window_seconds': seconds, 'output': str(output),
                             'datasets': {name: asdict(settings_for(name, seconds, args.layout, args.ica_mode)) for name in args.datasets}}
                            for seconds, output in outputs.items()],
        'source_mappings': {name: mappings[name] for name in args.datasets if name in mappings},
        'environment': environment_info(),
    })
    results = []
    arguments = (records, repeat(run), repeat(outputs), repeat(args.layout), repeat(mappings), repeat(args.ica_mode))
    if args.jobs == 1:
        collect_results(records, map(run_record, *arguments), channel_counts, run, results)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            collect_results(records, executor.map(run_record, *arguments), channel_counts, run, results)
    return int(any(row['status'] == 'ERROR' for row in results))


def collect_results(records, outcomes_by_record, channel_counts, run, results):
    for i, (record, outcomes) in enumerate(zip(records, outcomes_by_record, strict=True), 1):
        identity = {**asdict(record), 'source': str(record.source)}
        for seconds, outcome in outcomes:
            row = {**identity, 'window_seconds': seconds, 'channels': channel_counts[record.dataset], **outcome}
            results.append(row)
            print(f'{i}/{len(records)} {seconds:g}s {record.dataset} {record.source.name}: {row["status"]}'
                  f' {row.get("windows", row.get("error", record.skip or ""))}', flush=True)
        json_write_atomic(run / 'manifest.json', results)


if __name__ == '__main__':
    raise SystemExit(main())
