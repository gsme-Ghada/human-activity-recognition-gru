import argparse
import csv
import io
import os
from pathlib import Path
import numpy as np
from flask import Flask, render_template, request, jsonify, Response, send_file, abort
from sensor_processing import CLASSES, CHANNELS, RAW, RATE, WINDOW, raw_to_signals, read_csv, prepare, scaler
from predictor import Registry

ROOT=Path(os.environ.get('HAR_PROJECT_ROOT',Path(__file__).resolve().parent.parent)).expanduser().resolve()
app=Flask(__name__)
app.config['MAX_CONTENT_LENGTH']=12*1024*1024
registry=Registry(ROOT)
test_cache={}

def test_data():
    folder=ROOT/'processed'
    xp,yp=folder/'X_test.npy',folder/'y_test.npy'
    stamp=tuple((q.stat().st_mtime_ns,q.stat().st_size) for q in (xp,yp))
    x=np.load(xp,allow_pickle=False); y=np.load(yp,allow_pickle=False).reshape(-1)
    if x.ndim!=3 or x.shape[1:]!=(128,9) or len(x)!=len(y) or not len(y) or not np.isin(y,np.arange(6)).all():
        raise ValueError('Invalid UCI test arrays.')
    return x.astype(np.float32,copy=False),y,stamp

def evaluation(key,path,name,reference):
    if reference is not None:
        x,y,stamp=reference
        try:
            signature=(path,path.stat().st_mtime_ns,stamp)
            if signature not in test_cache:
                pr=registry.predict(key,x)
                test_cache[signature]=float((pr.argmax(axis=1)==y).mean())
            return dict(accuracy=test_cache[signature],source='UCI test · evaluated',samples=len(y))
        except Exception:
            app.logger.exception('UCI evaluation failed for %s',key)
    saved=registry.metrics(key,path,name)
    acc=saved.get('seed_accuracy') if saved else None
    return dict(accuracy=acc,source='Saved test metric' if acc is not None else 'Unavailable',samples=None)


@app.get('/')
def home(): return render_template('index.html')

@app.get('/api/status')
def status():
    try: scaler(ROOT); ready=True
    except ValueError: ready=False
    return jsonify(models=registry.status(),scaler_ready=ready,classes=CLASSES,channels=CHANNELS,rate=RATE,window=WINDOW)

@app.get('/api/plot/<key>/<kind>')
def plot(key,kind):
    p,name=registry.discover().get(key,(None,None))
    if p is None or kind not in ('curves','confusion'): abort(404)
    if key=='baseline': filename=p.stem+('_curves.png' if kind=='curves' else '_cm_counts.png')
    elif key=='original': filename='final_test_confusion_matrix.png' if kind=='confusion' else 'gru_final_curves.png'
    else: filename=p.stem+'_curves.png' if kind=='curves' else f'test_{name}_seed42_confusion.png'
    target=p.parent/filename
    if not target.is_file(): abort(404)
    return send_file(target,mimetype='image/png')

@app.get('/api/template/<mode>')
def template(mode):
    if mode not in ('raw','filtered','scaled'): return jsonify(error='Unknown format'),400
    return Response(','.join(RAW if mode=='raw' else CHANNELS)+'\n',mimetype='text/csv',headers={'Content-Disposition':f'attachment; filename=motionai_{mode}_template.csv'})

@app.post('/api/predict')
def predict():
    try:
        if request.is_json: raise ValueError('Upload a CSV file; live recording has been removed.')
        mode=request.form.get('mode','raw')
        actual=request.form.get('actual','')
        if actual and actual not in CLASSES: raise ValueError('Unknown actual activity.')
        f=request.files.get('file')
        if f is None or not f.filename: raise ValueError('Choose a CSV file.')
        signals,hz=read_csv(f.read(),mode,request.form.get('acc_unit','m/s2'),request.form.get('gyro_unit','rad/s'))
        entries=registry.discover()
        keys=[k for k,(path,name) in entries.items() if path is not None]
        if not keys: raise ValueError('No trained models found in Results/.')
        try: reference=test_data()
        except (OSError,ValueError,TypeError): reference=None
        windows,starts=prepare(signals,ROOT,already_scaled=mode=='scaled')
        result=[]; errors={k:'Model file not found' for k,(path,name) in entries.items() if path is None}
        for k in dict.fromkeys(keys):
            try:
                p=registry.predict(k,windows); mean=p.mean(axis=0); labels=p.argmax(axis=1)
                path,name=entries[k]
                ev=evaluation(k,path,name,reference)
                match=float((labels==CLASSES.index(actual)).mean()) if actual else None
                result.append(dict(model=k,test_accuracy=ev['accuracy'],test_source=ev['source'],test_samples=ev['samples'],window_match=match,activity=CLASSES[int(mean.argmax())],confidence=float(mean.max()),probabilities=mean.tolist(),timeline=[dict(start_s=float(t/RATE),end_s=float((t+WINDOW)/RATE),activity=CLASSES[int(y)],confidence=float(pr.max())) for t,y,pr in zip(starts,labels,p)],window_counts=np.bincount(labels,minlength=6).tolist()))
            except Exception as e:
                app.logger.exception('Prediction failed for %s',k); errors[k]=str(e)[:400]
        if not result: return jsonify(error='No available model could predict. '+ '; '.join(errors.values()),model_errors=errors),422
        # Downsample for display only; model saw every input window.
        stride=max(1,len(signals)//400); idx=np.arange(0,len(signals),stride)
        return jsonify(results=result,actual=actual or None,model_errors=errors,windows=len(windows),samples=len(signals),duration_s=len(signals)/RATE,source_hz=hz,mode=mode,signals=dict(time=(idx/RATE).tolist(),values=signals[idx].tolist(),channels=CHANNELS),warning='Phone preprocessing approximates UCI HAR; real-world accuracy has not been established.' if mode=='raw' else 'Use only correctly ordered UCI-compatible signals. Confidence is not measured accuracy.')
    except (ValueError,TypeError,KeyError) as e: return jsonify(error=str(e)),400

@app.errorhandler(413)
def too_large(e): return jsonify(error='File or recording exceeds 12 MB.'),413

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='MotionAI local inference server')
    parser.add_argument('--host',default='127.0.0.1'); parser.add_argument('--port',type=int,default=5001)
    parser.add_argument('--https',action='store_true',help='Development self-signed TLS (may not be trusted by phone)')
    parser.add_argument('--cert'); parser.add_argument('--key'); args=parser.parse_args()
    if bool(args.cert)!=bool(args.key): parser.error('Provide both --cert and --key')
    ssl=(args.cert,args.key) if args.cert else 'adhoc' if args.https else None
    print('Project root:',ROOT)
    app.run(host=args.host,port=args.port,ssl_context=ssl,debug=False)
