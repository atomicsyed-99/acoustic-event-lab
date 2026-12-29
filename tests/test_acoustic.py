import cmath
import math
from pathlib import Path
import random
import tempfile
import unittest
from acoustic import (RATE, FRAME, HOP, fft, frames, spectrogram, mfcc, features,
                      synth, make_split, fit, predict, evaluate, write_wav, read_wav)

class AcousticTests(unittest.TestCase):
    def test_fft_matches_reference_dft(self):
        x=[1.,4.,-2.,3.,.5,0.,-1.,2.]
        expected=[sum(v*cmath.exp(-2j*math.pi*k*i/len(x)) for i,v in enumerate(x)) for k in range(len(x))]
        for a,b in zip(fft(x),expected): self.assertAlmostEqual(abs(a-b),0,places=10)

    def test_fft_peak(self):
        n=256; x=[math.sin(2*math.pi*17*i/n) for i in range(n)]
        z=fft(x)
        self.assertEqual(max(range(n//2),key=lambda k:abs(z[k])),17)

    def test_invalid_fft_and_frames(self):
        for x in ([],[1,2,3]):
            with self.assertRaises(ValueError): fft(x)
        with self.assertRaises(ValueError): frames([0.]*10)
        with self.assertRaises(ValueError): frames([0.]*FRAME,hop=0)

    def test_shapes(self):
        x=[0.]*RATE
        p=spectrogram(x)
        self.assertEqual(len(p),1+(RATE-FRAME)//HOP)
        self.assertEqual(len(p[0]),FRAME//2+1)
        self.assertEqual(len(mfcc(p[0])),8)
        self.assertEqual(len(features(x)["spectral"]),19)

    def test_silence_finite(self):
        for group in features([0.]*RATE).values():
            self.assertTrue(all(math.isfinite(v) for v in group))

    def test_split_independence(self):
        a=make_split(1,2); b=make_split(2,2)
        self.assertEqual(a,make_split(1,2))
        self.assertTrue({i for i,_,_ in a}.isdisjoint(i for i,_,_ in b))

    def test_knn_and_metrics(self):
        rows=[("steady",[0.,0.]),("dropout",[4.,1.]),("sweep",[8.,2.])]
        model=fit(rows)
        self.assertEqual(predict(model,[.1,.1],1),"steady")
        self.assertEqual(evaluate(model,rows,1)["accuracy"],1)
        with self.assertRaises(ValueError): predict(model,[0.],1)

    def test_wav_roundtrip(self):
        x=synth("dropout",random.Random(1))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"signal.wav"
            write_wav(p,x)
            got=read_wav(p)
            self.assertEqual(len(got),RATE)
            self.assertLess(max(abs(a-b) for a,b in zip(x,got)),1/32768)

    def test_input_nonfinite(self):
        with self.assertRaises(ValueError): features([math.nan]*RATE)

if __name__=="__main__": unittest.main()
