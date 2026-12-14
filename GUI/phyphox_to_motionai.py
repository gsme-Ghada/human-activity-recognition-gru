"""Convert a ZIP exported by the MotionAI Sensors phyphox experiment.
Usage: python phyphox_to_motionai.py /path/to/export.zip
Also accepts an extracted folder containing both CSV tables.
"""
import argparse
from pathlib import Path
import io
import zipfile
import numpy as np
import pandas as pd


def convert(source):
    source = Path(source).expanduser()
    tables = []
    if source.is_dir():
        blobs = [(str(p), p.read_bytes()) for p in source.rglob('*.csv')]
    else:
        with zipfile.ZipFile(source) as archive:
            blobs = [(n, archive.read(n)) for n in archive.namelist() if n.lower().endswith('.csv') and not n.startswith('__MACOSX/') and archive.getinfo(n).file_size < 20_000_000]
    for name, blob in blobs:
        try:
            df = pd.read_csv(io.BytesIO(blob), encoding='utf-8-sig')
            df.columns = [str(c).strip().lower() for c in df.columns]
            tables.append(df)
        except (ValueError, UnicodeError, pd.errors.ParserError):
            continue
    def stream(prefix):
        cols = ['time_s'] + [f'{prefix}_{a}' for a in 'xyz']
        matches = [d for d in tables if set(cols).issubset(d.columns)]
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one {prefix} table. Use the MotionAI Sensors experiment and CSV (comma, decimal point).')
        d = matches[0][cols].apply(pd.to_numeric, errors='coerce').dropna().sort_values('time_s').drop_duplicates('time_s')
        a = d.to_numpy(float)
        if len(a)<2 or not np.isfinite(a).all():
            raise ValueError(f'Insufficient valid {prefix} samples.')
        dt = np.diff(a[:,0]); hz = 1/np.median(dt)
        if hz<40 or dt.max()>.25:
            raise ValueError(f'{prefix}: {hz:.1f} Hz or excessive gaps. Record again at 50 Hz or higher.')
        print(f'{prefix}: {len(a)} readings, {hz:.1f} Hz')
        return a
    a, g = stream('acc'), stream('gyro')
    start, end = max(a[0,0],g[0,0]), min(a[-1,0],g[-1,0])
    if end-start < 5.02:
        raise ValueError('Both sensors must overlap for at least 5 seconds; record 10–20 seconds continuously.')
    if end-start > 300:
        raise ValueError('Record no more than five minutes.')
    # Align on common experiment timestamps, without independently resetting the two clocks.
    t = np.arange(start,end+1e-10,.02)
    v = np.column_stack([np.interp(t,s[:,0],s[:,j]) for s in (a,g) for j in (1,2,3)])
    out = source.parent / (source.stem + '_motionai.csv')
    pd.DataFrame(np.column_stack([t-start,v]), columns=['time_s','acc_x','acc_y','acc_z','gyro_x','gyro_y','gyro_z']).to_csv(out,index=False,float_format='%.9f')
    print(f'Saved: {out} ({len(t)} rows)')
    return out

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('source',help='phyphox ZIP or extracted folder'); args=p.parse_args()
    try: convert(args.source)
    except (OSError, ValueError, zipfile.BadZipFile) as e: p.exit(1,f'Error: {e}\n')
