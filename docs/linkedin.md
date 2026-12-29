A waveform can hide a fault that a spectrogram reveals.

In my latest AI-assisted engineering revision lab, I explored how FFTs, mel-frequency features and k-nearest neighbors can distinguish steady diagnostic signals, missing sections and frequency sweeps. On synthetic held-out clips, a time-domain baseline reached 50% accuracy, while time-frequency features reached 98.9%. Under stronger noise, the scores were 32.2% and 81.1%.

The important lesson: even the stronger model missed eight of 30 noisy dropouts. Good metrics mean looking at failure modes, not only one accuracy score.

The lab includes original Python code, nine tests, charts, and reproducible teaching notes. These are synthetic results, not real voice- or hardware-quality claims.

#AudioAI #SignalProcessing #AIEngineering
