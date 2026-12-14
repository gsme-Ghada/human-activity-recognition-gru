import sys
from pathlib import Path
import tempfile
import unittest
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sensor_processing import raw_to_signals,prepare,read_csv,RAW,CHANNELS
from predictor import Registry

class CoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        p=self.root/'processed';p.mkdir();np.save(p/'scaler_mean_full.npy',np.zeros((1,1,9)));np.save(p/'scaler_std_full.npy',np.ones((1,1,9)))
    def tearDown(self):self.tmp.cleanup()
    def test_raw_window(self):
        t=np.arange(0,10,.02);rows=np.column_stack([t,np.sin(t*4),np.zeros_like(t),np.full_like(t,9.80665),np.sin(t)*20,np.zeros_like(t),np.zeros_like(t)])
        x,hz=raw_to_signals(rows);w,starts=prepare(x,self.root)
        self.assertEqual(w.shape[1:],(128,9));self.assertEqual(w.dtype,np.float32);self.assertTrue(np.isfinite(w).all());self.assertAlmostEqual(hz,50)
        self.assertAlmostEqual(float(np.median(x[:,8])),1,places=3); self.assertTrue((np.diff(starts)==64).all())
    def test_csv_validation(self):
        x=np.ones((128,9));blob=(','.join(CHANNELS)+'\n'+'\n'.join(','.join(map(str,r)) for r in x)).encode()
        z,hz=read_csv(blob,'filtered','g','rad/s');np.testing.assert_array_equal(x,z)
        with self.assertRaises(ValueError):read_csv(b'time_s,acc_x\n0,1\n','raw','g','rad/s')
        with self.assertRaises(ValueError):raw_to_signals(np.zeros((400,7)))
    def test_registry(self):
        p=self.root/'Results'/'advanced_cnn_gru_search';p.mkdir(parents=True);(p/'selection.json').write_text(json.dumps({'winner':'multiscale_bigru_attention_pool'}));(p/'final_multiscale_bigru_attention_pool_seed42.keras').touch();(p/'final_old_relu_seed42.keras').touch();(p/'final_test_metrics.csv').write_text('model,seed,accuracy,macro_precision,macro_recall,macro_f1\nmultiscale_bigru_attention_pool,42,0.94,0.95,0.94,0.94\nmultiscale_bigru_attention_pool,43,0.96,0.97,0.96,0.96\n')
        models={m['id']:m for m in Registry(self.root).status()};self.assertEqual(list(models),['baseline','original','improved']);self.assertTrue(models['improved']['available']);self.assertFalse(models['baseline']['available']);self.assertAlmostEqual(models['improved']['metrics']['accuracy'],.95); (p/'selection.json').unlink(); self.assertTrue(Registry(self.root).status()[2]['available'])

if __name__=='__main__':unittest.main()
