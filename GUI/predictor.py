"""Discover only final, locally saved models. No training and no invented scores."""
import json
import threading
from pathlib import Path
import numpy as np
import pandas as pd

LABELS={'baseline':'Simple GRU','original':'Original GRU','old_relu':'CNN-GRU','gru_attention':'CNN-GRU + Attention','improved':'Selected improved model'}

class Registry:
    def __init__(self,root):
        self.root=Path(root); self.results=self.root/'Results'; self.cache={}; self.lock=threading.RLock()

    def discover(self):
        files=sorted(self.results.rglob('*.keras')) if self.results.exists() else []
        # The advanced run is preferred over earlier experiment outputs. Use validation selection, not test score.
        selections=[]
        for p in sorted(self.results.rglob('selection.json')):
            try:
                info=json.loads(p.read_text()); winner=info['winner']
                if not isinstance(winner,str) or not winner.replace('_','').replace('-','').isalnum(): continue
                m=p.parent/f'final_{winner}_seed42.keras'
                if m.is_file(): selections.append((p,m,winner))
            except (OSError,ValueError,KeyError,TypeError): continue
        def rank(p):
            s=str(p).lower(); return (2 if 'policy' in s else 1 if 'advanced' in s or 'har_final_results' in s else 0, p.stat().st_mtime)
        choice=max(selections,key=lambda a:rank(a[0])) if selections else None
        def find(*names):
            hits=[p for p in files if p.name in names]
            return max(hits,key=rank) if hits else None
        def control(name):
            target=choice[0].parent/f'final_{name}_seed42.keras' if choice else None
            return target if target and target.is_file() else find(f'final_{name}_seed42.keras')
        entries={
            'baseline':(find('baseline_seed42_final.keras'),'simple_gru'),
            'original':(find('gru_final.keras','GRU_ReLU_final_all_development.keras'),'GRU_ReLU'),
            'old_relu':(control('old_relu') or find('cnn_gru_final_all_development.keras'),'old_relu'),
            'gru_attention':(control('gru_attention'),'gru_attention'),
            'improved':(choice[1],choice[2]) if choice else (None,None),
        }
        return entries

    def metrics(self,key,path,name):
        if path is None: return None
        folder=path.parent
        try:
            if key=='original':
                d=json.loads((folder/'final_test_result.json').read_text())
                return {'accuracy':d['test_accuracy'],'macro_precision':d['test_macro_precision'],'macro_recall':d['test_macro_recall'],'macro_f1':d['test_macro_f1'],'n':1,'seed_accuracy':d['test_accuracy']}
            csv=folder/('baseline_final_test_results.csv' if key=='baseline' else 'final_test_metrics.csv')
            d=pd.read_csv(csv); d=d[d.model==name]
            if d.empty: return None
            cols=['accuracy','macro_precision','macro_recall','macro_f1']; out={c:float(d[c].mean()) for c in cols}; out['n']=len(d)
            out['sd']=float(d.accuracy.std()) if len(d)>1 else None
            row=d[d.seed==42];out['seed_accuracy']=float(row.iloc[0].accuracy) if len(row) else None
            return out
        except (OSError,ValueError,KeyError,TypeError,IndexError): return None

    def status(self):
        return [dict(id=k,title=LABELS[k],architecture=n,available=p is not None,file=str(p.relative_to(self.root)) if p else None,metrics=self.metrics(k,p,n)) for k,(p,n) in self.discover().items()]

    def predict(self,key,windows):
        p,name=self.discover().get(key,(None,None))
        if p is None: raise ValueError('Model file is not available: '+key)
        with self.lock:
            if p not in self.cache:
                import tensorflow as tf
                # All known project architectures use built-in Keras layers.
                m=tf.keras.models.load_model(str(p),compile=False,safe_mode=True)
                if tuple(m.input_shape[1:])!=(128,9) or m.output_shape[-1]!=6: raise ValueError('Unexpected model input/output dimensions.')
                self.cache[p]=m
            prob=np.asarray(self.cache[p].predict(windows,batch_size=64,verbose=0),dtype=float)
        if prob.shape!=(len(windows),6) or not np.isfinite(prob).all() or (prob<0).any() or not np.allclose(prob.sum(1),1,atol=1e-3): raise ValueError('Invalid model probability output.')
        return prob
