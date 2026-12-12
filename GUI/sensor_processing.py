"""Prepare real phone recordings for the UCI HAR network, without fitting a new scaler."""
import io
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import median_filter

CLASSES = ['Walking','Upstairs','Downstairs','Sitting','Standing','Laying']
CHANNELS = [f'{kind}_{axis}' for kind in ('body_acc','body_gyro','total_acc') for axis in 'xyz']
RAW = ['time_s'] + [f'acc_{a}' for a in 'xyz'] + [f'gyro_{a}' for a in 'xyz']
WINDOW, HOP, RATE = 128, 64, 50
MAX_ROWS = 60000


def scaler(root):
    p = Path(root) / 'processed'
    try:
        m = np.load(p/'scaler_mean_full.npy', allow_pickle=False).reshape(1,1,9)
        s = np.load(p/'scaler_std_full.npy', allow_pickle=False).reshape(1,1,9)
    except (OSError, ValueError) as e:
        raise ValueError('Missing or invalid full-training scaler in processed/. Copy both scaler .npy files.') from e
    if not np.isfinite(m).all() or not np.isfinite(s).all() or (s <= 0).any():
        raise ValueError('Invalid scaler values.')
    return m, s


def numeric(x):
    try: a = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as e: raise ValueError('All sensor values must be numeric.') from e
    if not np.isfinite(a).all(): raise ValueError('Recording contains missing or infinite values.')
    return a


def raw_to_signals(rows, acc_unit='m/s2', gyro_unit='deg/s'):
    a = numeric(rows)
    if a.ndim != 2 or a.shape[1] != 7 or not 2 <= len(a) <= MAX_ROWS:
        raise ValueError('Raw recording must contain time_s and six sensor columns (2–60000 rows).')
    if acc_unit not in ('m/s2','g') or gyro_unit not in ('deg/s','rad/s'):
        raise ValueError('Choose valid accelerometer and gyroscope units.')
    t = a[:,0] - a[0,0]
    dt = np.diff(t)
    if (dt <= 0).any(): raise ValueError('Timestamps must be strictly increasing, in seconds.')
    if t[-1] < 5: raise ValueError('Record at least 5 seconds; 10–20 seconds is recommended.')
    if t[-1] > 300: raise ValueError('Limit each recording to five minutes.')
    hz = float(1/np.median(dt))
    if hz < 40 or dt.max() > .25:
        raise ValueError(f'Insufficient sensor coverage ({hz:.1f} Hz; largest gap {dt.max():.2f} s). Use at least 40 Hz and avoid interruptions.')
    v = a[:,1:].copy()
    if acc_unit == 'm/s2': v[:,:3] /= 9.80665
    if gyro_unit == 'deg/s': v[:,3:] *= np.pi/180
    # Filter on a uniform source-rate grid before downsampling, then resample to 50 Hz.
    source_hz = min(400., hz)
    source_t = np.arange(0,t[-1]+1e-9,1/source_hz)
    v = np.column_stack([np.interp(source_t,t,v[:,i]) for i in range(6)])
    v = median_filter(v, size=(3,1), mode='nearest')
    v = sosfiltfilt(butter(3,min(20.,source_hz*.45),fs=source_hz,output='sos'),v,axis=0)
    grid = np.arange(0,source_t[-1]+1e-9,1/RATE)
    v = np.column_stack([np.interp(grid,source_t,v[:,i]) for i in range(6)])
    total, gyro = v[:,:3],v[:,3:]
    gravity = sosfiltfilt(butter(3,.3,fs=RATE,output='sos'),total,axis=0)
    return np.concatenate([total-gravity,gyro,total],axis=1), hz


def read_csv(blob, mode, acc_unit, gyro_unit):
    try: df = pd.read_csv(io.BytesIO(blob), sep=None, engine='python', encoding='utf-8-sig')
    except Exception as e: raise ValueError('Cannot read CSV. Use the downloadable column template.') from e
    df.columns = [str(c).strip().lower() for c in df.columns]
    if len(df)>MAX_ROWS: raise ValueError('CSV exceeds 60,000 rows.')
    expected = RAW if mode=='raw' else CHANNELS
    missing = [c for c in expected if c not in df.columns]
    if missing: raise ValueError('Missing CSV columns: '+', '.join(missing)+'. Download the matching template.')
    v = numeric(df[expected].to_numpy())
    if mode=='raw': return raw_to_signals(v,acc_unit,gyro_unit)
    if mode not in ('filtered','scaled'): raise ValueError('Unsupported input mode.')
    return v, 50.


def prepare(signals, root, already_scaled=False):
    x=numeric(signals)
    if x.ndim != 2 or x.shape[1]!=9 or not WINDOW<=len(x)<=15001:
        raise ValueError('Expected 128–15001 rows with nine channels at 50 Hz.')
    starts=np.arange(0,len(x)-WINDOW+1,HOP,dtype=int)
    windows=np.stack([x[i:i+WINDOW] for i in starts])
    if not already_scaled:
        m,s=scaler(root); windows=(windows-m)/s  # std already includes epsilon in project notebook
    if not np.isfinite(windows).all(): raise ValueError('Scaling produced invalid values.')
    return windows.astype(np.float32),starts
