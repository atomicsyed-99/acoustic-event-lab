# Revision exercise: 30 minutes
1. For N=256 at Fs=4,000 Hz, calculate the bin spacing and the nearest bin to 250 Hz. What happens if the frequency lies between bins?
2. Run the test suite and inspect one generated dropout WAV. Trace the call from signal to prediction. Explain why volume alone is not a reliable fault detector.
3. Add a third kNN method with only the final three spectral features (centroid mean/std and log RMS std). Use independent development and validation seeds, choose k there, and freeze it.
4. Evaluate all methods on a NEW clean and stress split. Report overall accuracy and dropout recall and inspect the failure cases. Don't tune on the original stress seed 109 and call it held-out.

**Answer key:** bin width = 4000/256 = 15.625 Hz; 250 Hz is bin 16. Off-bin energy spreads into adjacent bins; Hann taper reduces leakage, not eliminates it. The existing spectral method misses eight stress dropouts and nine stress sweeps. Ablation results are unknown until measured.

**Pass:** reproduce the original scores, explain one confusion row, and add a real test for the third feature group plus new held-out metrics.
