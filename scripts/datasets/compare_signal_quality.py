"""Compare EEG-Agent-Core batch outputs without modifying any source files.

Run python compare_signal_quality.py --help. Only matching retained windows enter
paired signal metrics. Coverage and retention include records without a match.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import json
from time import monotonic
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
from scipy.signal import periodogram


ROOT = Path('D:/ZZZ/Dataset')
TD31, TD32 = 'TDBRAIN', 'TDBRAIN_V3_2'
GROUP = ['comparison', 'layout', 'seconds', 'dataset']
BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13),
         'beta': (13, 30), 'gamma': (30, 45)}


def progress(items, stage):
    """Report completed items even when a caller skips an unmatched pair."""
    start = last = monotonic()
    total = len(items)
    print(f'[{stage}] 0/{total}', flush=True)
    for done, item in enumerate(items, 1):
        yield item
        now = monotonic()
        if done == total or now - last >= 10:
            print(f'[{stage}] {done}/{total} ({done/total:.1%}) elapsed {now-start:.0f}s',
                  flush=True)
            last = now


def index_tree(folder, layout, version, inventory, errors):
    records = {}
    print(f'[scan {layout} {version}] {folder}', flush=True)
    paths = sorted(folder.rglob('*_preprocessed.npz'))
    for path in progress(paths, f'index {layout} {version}'):
        try:
            sidecar = path.with_suffix('.metadata.json')
            if sidecar.exists():
                meta = json.loads(sidecar.read_text(encoding='utf-8-sig'))
            else:
                with np.load(path, allow_pickle=False) as z:
                    meta = json.loads(str(z['metadata_json']))
            dataset = meta['dataset_name']
            source_layout = str(meta.get('layout', layout))
            # The legacy native batch labelled these three subsets as mixed.
            # load_signal and paired_metrics still check actual shape and channel names.
            if (version == 'old' and layout == 'native' and source_layout == 'mixed'
                    and dataset in ('LEMON', 'PRED_CT', TD31)):
                import sys
                _this_dir = str(Path(__file__).resolve().parent)
                if _this_dir not in sys.path:
                    sys.path.insert(0, _this_dir)
                from preprocess_datasets import NATIVE_CHANNELS
                names = meta['channel_info']['channel_names']
                if sorted(names) != sorted(NATIVE_CHANNELS[dataset]):
                    raise ValueError('Legacy mixed channel set does not match native layout')
            elif source_layout != layout:
                raise ValueError('Layout does not match input option')
            qc = meta['window_qc']
            kept, total = int(qc['kept']), int(qc['total'])
            if not 0 < kept <= total:
                raise ValueError('Invalid QC counts')
            bad = meta['bad_channel_info']
            virtual = [c['channel'] for c in meta['channel_info']['virtual_interpolated_channels']]
            references = bad.get('protected_reference_channels', [])
            repaired = list(bad['repaired_channels'])
            ica = meta['ica']
            row = dict(version=version, source_layout=source_layout, algorithm=meta.get('preprocess_version', 'legacy'),
                       layout=layout, seconds=float(meta['requested_window_sec']), dataset=dataset,
                       subject=str(meta['subject_id']), run=path.stem.removesuffix('_preprocessed'),
                       diagnosis=meta.get('formal_status') or '', path=str(path),
                       total=total, kept=kept, retention=kept / total, low_retention=kept / total < .5,
                       bad_count=len(bad['bad_channels']), repaired='|'.join(repaired),
                       unresolved='|'.join(bad.get('unresolved_channels', [])),
                       protected='|'.join(references), virtual='|'.join(virtual),
                       local_repairs=len(bad['local_repairs']) if 'local_repairs' in bad else None,
                       ica_performed=ica['performed'], ica_removed=len(ica['removed']),
                       ica_reason=ica.get('reason', ''), ica_mode=ica.get('mode', 'legacy'))
            key = (row['seconds'], dataset, row['run'])
        except Exception as exc:
            errors.append(dict(path=str(path), error=str(exc)))
            continue
        if key in records:
            raise ValueError(f'Duplicate recording {key}. Specify one run directory: {folder}')
        records[key] = row
        inventory.append(row)
    if not records:
        raise ValueError(f'No usable *_preprocessed.npz files under {folder}')
    return records


def comparisons(old, new):
    # New releases with no legacy baseline still appear as unpaired inventory.
    for key in sorted(old.keys() | new.keys()):
        yield 'old_vs_new', key, old.get(key), new.get(key)
    for version, records in [('old', old), ('new', new)]:
        if not any(k[1] == TD32 for k in records):
            continue
        for seconds, run in sorted({(s, r) for s, ds, r in records if ds in (TD31, TD32)}):
            key = (seconds, TD31, run)
            yield version + '_3.1_vs_3.2', key, records.get(key), records.get((seconds, TD32, run))


def load_signal(record):
    with np.load(record['path'], allow_pickle=False) as z:
        fs = float(z['sfreq'])
        names = z['channel_names'].astype(str).tolist()
        x = z['data']
        starts, ends = z['window_start_sec'], z['window_end_sec']
        labels = z['labels'].astype(str)
        if str(z['data_unit']) not in ('uV', 'µV', 'μV'):
            raise ValueError('Expected microvolts')
        if not np.isfinite(fs) or fs <= 120 or len(set(names)) != len(names):
            raise ValueError('Unsupported sample rate or duplicate channels')
        expected = (record['kept'], len(names), round(fs * record['seconds']))
        if x.shape != expected or len(names) < 2 or not np.isfinite(x).all():
            raise ValueError(f'Invalid signal (expected {expected}, got {x.shape}) or nonfinite samples')
        if any(v.shape != (len(x),) for v in (starts, ends, labels)):
            raise ValueError('Window metadata shape mismatch')
        times = np.column_stack((starts, ends)) * fs
        if not np.allclose(times, np.rint(times), atol=.001, rtol=0):
            raise ValueError('Window times off sample grid')
        spans = np.rint(times).astype(np.int64)
        if np.any(spans[:, 1] - spans[:, 0] != x.shape[2]):
            raise ValueError('Window length does not match timestamps')
        mapping = {(a, b, label): i for i, ((a, b), label) in enumerate(zip(spans, labels))}
        if len(mapping) != len(x):
            raise ValueError('Duplicate time and state keys')
        return x, fs, names, mapping


def features(x, fs, line):
    """Arrays are window x channel x sample, values in microvolts."""
    rms = np.sqrt(np.mean(x * x, axis=-1))
    f, psd = periodogram(x, fs, window='hann', detrend=False, scaling='density', axis=-1)
    df = fs / x.shape[-1]

    def power(lo, hi):
        return psd[..., (f >= lo) & (f < hi)].sum(axis=-1) * df

    total = power(1, 45)
    result = dict(rms_uv=rms, ptp_uv=np.ptp(x, axis=-1), flat_fraction=(rms < .05),
                  over200_fraction=(np.abs(x).max(axis=-1) > 200),
                  power_1_45_uv2=total, line_uv2=power(line - 1, line + 1.00001))
    for band, (lo, hi) in BANDS.items():
        result[band + '_relative'] = np.divide(power(lo, hi), total,
                                              out=np.full_like(total, np.nan), where=total > 0)
    return result


def paired_metrics(left, right, dataset, block_size=32):
    a, fs, names, ia = load_signal(left)
    b, fs_b, other, ib = load_signal(right)
    if fs != fs_b or set(names) != set(other):
        raise ValueError('Sampling rate or channel set differs')
    permutation = [other.index(n) for n in names]
    keys = sorted(ia.keys() & ib.keys())
    times = {k[:2] for k in ia} & {k[:2] for k in ib}
    counts = dict(paired_windows=len(keys), left_only_windows=len(a)-len(keys),
                  right_only_windows=len(b)-len(keys), state_mismatch=len(times - {k[:2] for k in keys}),
                  window_jaccard=len(keys) / len(ia.keys() | ib.keys()),
                  line_hz=60 if dataset in ('HBN', 'PRED_CT') else 50)
    if not keys:
        return counts, [], []
    states = np.asarray([k[2] for k in keys])
    pieces = defaultdict(list)
    fc = defaultdict(list)
    i, j = np.triu_indices(len(names), 1)
    for offset in range(0, len(keys), block_size):
        part = keys[offset:offset+block_size]
        x = a[[ia[k] for k in part]].astype(float)
        y = b[[ib[k] for k in part]][:, permutation].astype(float)
        normalized = []
        for side, signal in [('left', x), ('right', y)]:
            signal -= signal.mean(axis=-1, keepdims=True)
            for name, values in features(signal, fs, counts['line_hz']).items():
                pieces[side + '_' + name].append(values)
            norm = np.linalg.norm(signal, axis=-1, keepdims=True)
            normalized.append(np.divide(signal, norm, out=np.zeros_like(signal), where=norm > 0))
        u, v = normalized
        corr = (u * v).sum(axis=-1)
        corr[(~u.any(axis=-1)) | (~v.any(axis=-1))] = np.nan
        pieces['waveform_r'].append(corr)
        pieces['rmse_uv'].append(np.sqrt(((x-y)**2).mean(axis=-1)))
        first = u @ u.transpose(0, 2, 1)
        second = v @ v.transpose(0, 2, 1)
        diff = np.abs(first - second)
        diag = np.arange(len(names))
        diff[:, diag, diag] = 0
        pieces['fc_node_mae'].append(diff.sum(axis=-1) / (len(names)-1))
        fc['fc_edge_mae'].append(diff[:, i, j].mean(axis=1))
        fc['fc_diff_sq'].append((diff[:, i, j]**2).sum(axis=1))
        fc['fc_left_sq'].append((first[:, i, j]**2).sum(axis=1))
    values = {k: np.concatenate(v) for k, v in pieces.items()}
    edges = {k: np.concatenate(v) for k, v in fc.items()}

    def summarize(mask):
        out = {}
        for k, arr in values.items():
            selected = arr[mask]
            finite = selected[np.isfinite(selected)]
            if not finite.size:
                out[k] = np.nan
            elif k.endswith('_fraction'):
                out[k] = float(finite.mean())
            else:
                out[k] = float(np.median(finite))
        for k in list(out):
            if k.startswith('left_'):
                metric = k[5:]
                out['delta_' + metric] = out['right_' + metric] - out[k]
        return out

    def group(mask):
        base = edges['fc_left_sq'][mask].sum()
        return dict(summarize(mask), paired_windows=int(mask.sum()),
                    fc_edge_mae=edges['fc_edge_mae'][mask].mean(),
                    fc_relative_l2=np.sqrt(edges['fc_diff_sq'][mask].sum()/base) if base else np.nan)

    counts.update(group(np.ones(len(keys), dtype=bool)))
    channels = [dict(channel=n, **summarize((slice(None), c))) for c, n in enumerate(names)]
    by_state = [dict(state=s, **group(states == s)) for s in np.unique(states)]
    return counts, channels, by_state


def summarize_pairs(frame):
    valid = frame[frame.status == 'paired']
    if valid.empty:
        return pd.DataFrame(columns=GROUP + ['subjects'])
    metrics = ['left_retention', 'right_retention', 'delta_retention', 'window_jaccard',
               'waveform_r', 'rmse_uv', 'fc_edge_mae', 'fc_relative_l2']
    for col in valid:
        if col.startswith('delta_') and col != 'delta_retention':
            metrics.extend(['left_' + col[6:], 'right_' + col[6:], col])
    # Each subject contributes once even with multiple sessions or runs.
    subjects = valid.groupby(GROUP + ['subject'])[metrics].median().reset_index()
    grouped = subjects.groupby(GROUP)
    result = grouped.size().rename('subjects').to_frame()
    for q, suffix in ((.25, '_q25'), (.5, '_median'), (.75, '_q75')):
        result = result.join(grouped[metrics].quantile(q).add_suffix(suffix))
    return result.reset_index()


def run(inputs, output):
    inventory, errors, pairs = [], [], []
    output.mkdir(parents=True, exist_ok=True)
    dest = Path(mkdtemp(prefix=datetime.now().strftime('quality_%Y%m%d_%H%M%S_'), dir=output))
    print('Report:', dest, flush=True)
    tasks = []
    for layout, (old_dir, new_dir) in inputs.items():
        if old_dir.resolve() == new_dir.resolve():
            raise ValueError('Old and new paths must differ')
        old = index_tree(old_dir, layout, 'old', inventory, errors)
        new = index_tree(new_dir, layout, 'new', inventory, errors)
        tasks.extend((layout, *entry) for entry in comparisons(old, new))
    if errors:
        print(f'Index errors: {len(errors)}. See errors.csv', flush=True)
        pd.DataFrame(errors).to_csv(dest/'errors.csv', index=False, encoding='utf-8-sig')
    inv = pd.DataFrame(inventory)
    inv.to_csv(dest/'inventory.csv', index=False, encoding='utf-8-sig')
    inv.groupby(['version', 'algorithm', 'layout', 'seconds', 'dataset']).agg(
        recordings=('run', 'size'), subjects=('subject', 'nunique'), windows=('kept', 'sum'),
        median_retention=('retention', 'median'), below_half=('low_retention', 'sum'),
        ica_runs=('ica_performed', 'sum'), ica_removed=('ica_removed', 'sum'),
        median_bad_channels=('bad_count', 'median')).reset_index().to_csv(
            dest/'inventory_summary.csv', index=False, encoding='utf-8-sig')
    print(f'{len(inventory)} files, {sum(bool(a and b) for *_, a, b in tasks)} candidate pairs', flush=True)
    with (dest/'channels.csv').open('w', encoding='utf-8-sig', newline='') as channels, (
            dest/'states.csv').open('w', encoding='utf-8-sig', newline='') as states:
        for layout, comparison, (seconds, dataset, recording), left, right in progress(tasks, 'compare'):
            key = dict(comparison=comparison, layout=layout, seconds=seconds, dataset=dataset,
                       run=recording, subject=(left or right)['subject'])
            row = dict(key)
            pairs.append(row)
            for side, item in [('left', left), ('right', right)]:
                if item:
                    for name in ('dataset', 'diagnosis', 'kept', 'total', 'retention', 'path', 'algorithm'):
                        row[side + '_' + name] = item[name]
            if not left or not right:
                row['status'] = 'missing_left' if not left else 'missing_right'
                continue
            row['delta_retention'] = right['retention'] - left['retention']
            row['diagnosis_changed'] = left['diagnosis'] != right['diagnosis']
            try:
                if left['subject'] != right['subject']:
                    raise ValueError('Subject mismatch')
                stats, nodes, labels = paired_metrics(left, right, dataset)
            except Exception as exc:
                row.update(status='error', error=str(exc))
                errors.append(dict(path=left['path'] + ' vs ' + right['path'], error=str(exc)))
                continue
            row.update(stats, status='paired' if nodes else 'no_common_windows')
            for stream, rows in [(channels, nodes), (states, labels)]:
                if rows:
                    pd.DataFrame([dict(key, **r) for r in rows]).to_csv(
                        stream, header=stream.tell() == 0, index=False)
    print('[summary] Writing reports', flush=True)
    frame = pd.DataFrame(pairs)
    frame.to_csv(dest/'recordings.csv', index=False, encoding='utf-8-sig')
    coverage = frame.groupby(GROUP + ['status']).size().unstack(fill_value=0)
    coverage.to_csv(dest/'coverage.csv', encoding='utf-8-sig')
    summarize_pairs(frame).to_csv(dest/'summary.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(errors, columns=['path', 'error']).to_csv(dest/'errors.csv', index=False, encoding='utf-8-sig')
    status = frame.status.value_counts().to_dict()
    manifest = dict(inputs=inputs, status=status, errors=len(errors),
                    paired_windows=int(frame.get('paired_windows', pd.Series(dtype=float)).sum()),
                    scope='Only present NPZ files. Missing on both sides cannot be counted.')
    (dest/'comparison.json').write_text(json.dumps(manifest, indent=2, default=str), encoding='utf8')
    print(status, 'errors:', len(errors))
    return dest, 1 if errors or not status.get('paired') else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--layout', choices=['26', 'native', 'both'], default='both')
    for layout in ('26', 'native'):
        for version in ('old', 'new'):
            parser.add_argument(f'--{version}-{layout}', type=Path, help='Batch folder or single run directory')
    args = parser.parse_args()
    inputs = {}
    for layout, date in [('26', '20261210'), ('native', '20261211')]:
        if args.layout not in ('both', layout):
            continue
        old = getattr(args, 'old_' + layout) or args.root / f'preprocess_{layout}_{date}'
        new = getattr(args, 'new_' + layout) or args.root / f'preprocess_{layout}_v2'
        for folder in (old, new):
            if not folder.is_dir():
                parser.error(f'Missing {folder}. Select an existing run explicitly. See --help.')
        inputs[layout] = old, new
    return run(inputs, args.output or args.root/'preprocessing_comparison')[1]


if __name__ == '__main__':
    raise SystemExit(main())
