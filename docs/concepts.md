# Audio feature engineering: intuition, math, and checks

## 1. Sampling and loudness
A 4 kHz waveform has 4,000 samples per second. In this study each 1 s clip has 4,000 signed amplitudes. Nyquist frequency is half the sample rate (2 kHz); signals above that frequency alias into the represented range. This deliberately low rate is appropriate for simulated diagnostics, not a claim about speech or music quality. The WAV parser checks sampling rate, channels and sample width rather than silently treating 16 kHz as 4 kHz.
RMS = sqrt(mean(x²)), a scalar amplitude measure. Zero crossing rate counts sign changes between adjacent samples. Both discard ordering: two signals can have a similar RMS and crossing rate yet differ in where their energy vanishes or shifts. The generator draws target RMS from the same distribution for all three labels, then adds independent noise.

## 2. Fourier transform
For N samples, X[k] = sum(n=0..N-1) x[n] exp(-2π i kn/N). Each term measures the correlation with a complex sinusoid. A real-valued bin-centered sinusoid produces symmetric peaks at bins k and N-k. At sample rate Fs, bin k corresponds to k Fs/N hertz. Our FFT test compares against the direct mathematical DFT. Radix-2 decimation splits even/odd indices recursively, combines with complex twiddle factors, and costs O(N log N) instead of O(N²).
A whole-clip transform loses temporal information; the same energy can occur at different times.

## 3. Short-time Fourier transform
Split into overlapping 256-sample frames with a 128-sample hop: 64 ms of context, stepping 32 ms. For a 4,000-sample clip the number of complete frames is floor((4000-256)/128)+1 = 30. Hann taper w[n] = (1 - cos(2πn/(N-1)))/2 reduces discontinuities at frame edges. Take magnitude squared of each FFT coefficient as unnormalized power. The diagram shows a fixed relative dB range per clip, with low frequencies at the bottom; it is not a calibrated sound pressure plot.
A stationary signal produces a horizontal ridge; a sweep makes it move; a dropout weakens a time segment.

## 4. Mel and cepstral features
The mel mapping used here is m(f)=2595 log10(1+f/700). Space 18 boundaries uniformly in m; their overlapping triangles make 16 weighted energy bands. Take a floor-protected logarithm of each band. Compute DCT-II coefficients c[k] = sum_i log(E_i) cos(π k(i+0.5)/16), k=1..8. Excluding c0 makes the representation less tied to overall amplitude. This simplified MFCC recipe omits orthonormal scaling, pre-emphasis and liftering. It is not identical to all common libraries. The frame power is floored to keep silence finite.
Summarize the eight coefficients by mean and population standard deviation, then append mean and standard deviation of spectral centroid and standard deviation of log frame RMS (19 features total). Note that this feature pool loses exact temporal sequence: it captures variation, not where a fault occurred.

## 5. Fair k-nearest-neighbor comparison
For feature d, normalize with (x_d - μ_train,d)/max(σ_train,d, 1e-9); using all splits to compute μ or σ leaks evaluation information. kNN finds the k nearest training points by squared Euclidean distance and votes; ties resolve by distance sum then label. Try k = 1,3,5,7 only on validation, favoring smaller k when accuracy ties. Freeze k and normalization for the test and stress sets.
Confusion matrices index actual label then predicted label. Accuracy is summed diagonal / samples. Recall per event is that label's true positives / number of actual samples. Dropout recall matters more than majority accuracy if the goal is fault detection.

## 6. Evaluate a real system later
A classifier's strong clean score can disguise failure under distribution shift. The stress generator has louder noise, shorter dropouts and smaller sweeps. The spectral model is better than a two-feature baseline but its dropout recall falls from 29/30 to 22/30. We cannot attribute the difference to MFCCs alone because the spectral feature group also includes centroid and log-energy statistics.
Measure an ablation on new independent splits: MFCC-only vs energy-variation-only vs all features. Add an explicit unknown/review class. Then test actual authorized hardware recordings with device-level splits. AST and BEATs are learned audio models; unlike our fixed feature pipeline, they learn representations and need a separate training/evaluation design.
