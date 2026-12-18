# V2X Neural RX

## v2.0.0 · CRC-triggered neural retry

At 180 km/h and 10 dB, a checksum-triggered second pass recovered **389 of 467** missed blocks in simulation. The median retry took **42.81 ms** on a Tesla T4. The current implementation misses the 0.5 ms slot target.

[Research report](v2/README.md) · [Run in Colab](https://colab.research.google.com/github/mohammedkhadirkhadrijk8-max/v2x-neural-rx/blob/main/v2/V2X_CRC.ipynb) · [Signal sweep](v2/trials.csv) · [Latency samples](v2/latency.csv)

![Simulated error rates and measured latency](v2/results.png)

# Earlier study · Pilot interpolation and failure overlap

[Discuss CRC-triggered retries on the NVIDIA Aerial Forum](https://forums.developer.nvidia.com/t/sionna-phy-v2x-benchmark-at-180-km-h-would-a-crc-triggered-neural-retry-help/392642) · [Failure overlap data](overlap.csv)

[Open the benchmark in Colab](https://colab.research.google.com/github/mohammedkhadirkhadrijk8-max/v2x-neural-rx/blob/main/V2X_paired.ipynb) · [CPU data](pilot.csv) · [Statistics](pilot_summary.csv)

**Does a learned receiver still help at highway speeds when the conventional receiver interpolates between pilots?** This independent 6G research project uses NVIDIA Sionna PHY and PyTorch to measure how much the answer depends on the baseline.

## Paired GPU results

![Error rates by speed, with independent vertical scales](benchmark.png)

At 120 km/h the neural receiver reduced errors from 3,760 with nearest interpolation to 94. **Linear interpolation decoded all 30,720 blocks correctly.** Its two-sided exact 95% upper BLER limit is 0.012%. The neural receiver's BLER was 0.306% (95% interval 0.247–0.374%).

At 180 km/h linear still had fewer errors overall, 480 versus 563. But the receivers failed on different blocks. Neural decoding recovered 418 of the 480 linear failures, and linear recovered 501 neural failures. Only 62 defeated both.

**Could a second pass help?** A hypothetical selector with perfect failure detection would reach 62/30,720 (0.202% BLER) at 180 km/h. This is an oracle bound computed from known labels. A practical follow-up would add CRC-based detection and measure missed errors, extra overhead and tail latency. The benchmark has no CRC gate.

[Per-block results](gpu.csv) · [Paired tests and intervals](gpu_summary.csv) · [Failure overlap](overlap.csv)

The T4 trained one model in 181.1 seconds. ONNX Runtime CPU and fused PyTorch FP32 GPU agreed within 0.000021 maximum absolute logit difference on synthetic inputs at batch sizes 1 and 4. TensorRT execution remains untested.

## Simulation

A vehicle sends one uplink stream to four receive antennas at 7 GHz. The normalized CDL-C channel has 100 ns RMS delay spread. Each slot has 14 OFDM symbols and 64 active tones at 30 kHz spacing. Full pilots occupy symbols 2 and 11. Each rate-1/2 LDPC codeword carries 1,536 information bits using 16-QAM.

| Receiver | Processing |
| --- | --- |
| Nearest | Least squares at pilots, nearest interpolation, LMMSE equalization and APP demapping |
| Linear | Same chain with linear interpolation |
| Neural | Five dilated residual blocks, 376,644 parameters, direct soft-bit prediction from complex samples, known pilots and noise power |

All three share the same transmitted bits, received samples and LDPC decoder per trial. The network trains on random bit labels across roughly 18–150 km/h and −2 to 14 dB. Evaluation uses coded blocks at 10 dB. The 180 km/h case tests extrapolation beyond training speeds.

## Why the baseline matters

The initial CPU study changed only the interpolation method. Counts are failed blocks out of 512 at each speed.

| Speed | Nearest | Linear |
| ---: | ---: | ---: |
| 60 km/h | 0 | 0 |
| 120 km/h | 55 | 0 |
| 180 km/h | 192 | 9 |

At 120 km/h, zero observed errors still allows up to 0.718% BLER at the upper end of a two-sided 95% exact interval. These CPU trials establish the importance of interpolation. They contain no neural predictions.

## Reproduce

1. Open the notebook on a fresh Colab T4. Run through section 1 for the pilot. CPU reference versions were Sionna PHY 2.2.1 and PyTorch 2.14.1. Device-specific random streams can change the counts.
2. Section 2 trains for 2,500 steps and saves the exact pilots and model together. Keep both when reloading. The receiver uses a fixed pilot feature map.
3. Section 3 uses `FULL=True` for three independent evaluation seeds per speed with 10,240 blocks per seed. Save the nine CSV files before ending the runtime.
4. Section 4 benchmarks the neural forward pass using CUDA events. It excludes capture, transfers, decoding and scheduling. Batch size measures independent slots. The 0.5 ms reference is an engineering target.
5. For local analysis with Python 3, run the following commands from the repository root.

```sh
python3 -m pip install pandas scipy
python3 -m unittest
python3 analyze.py pilot.csv
# Run separately against a single training run's full evaluation files
python3 analyze.py paired_*_700[123].csv
```

The primary comparison is neural versus linear at 120 km/h. Positive delta means more errors than linear. Wins and losses count discordant blocks. The two-sided exact McNemar test conditions on their sum. Confidence bounds are individual binomial intervals. Other speeds are exploratory. Repeat training to quantify between-model variation.

## Scope and next experiments

This is a simulated vehicle-to-infrastructure link with ideal synchronization. It omits intra-symbol interference, real traffic and hardware radio capture. It does not implement a complete NR PUSCH chain. Next experiments include channel-covariance interpolation learned from separate data, alternate pilot patterns, and measurement of the full decoding path.

Related work includes [DeepRx](https://arxiv.org/abs/2005.01494), [Sionna](https://github.com/NVlabs/sionna) and the [Sionna Research Kit neural receiver](https://github.com/NVlabs/sionna-rk/tree/main/plugins/neural_receiver). This is an independent project with no claim of NVIDIA sponsorship.

## GPU timing

Tesla T4, PyTorch 2.14.1+cu130, Sionna 2.2.1. One batch-one run used 50 warmups followed by 500 timed iterations per mode.

| Forward pass | Median (ms) | p99 (ms) |
| --- | ---: | ---: |
| Eager FP32 | 2.202 | 4.431 |
| Fused FP32 | 1.229 | 2.454 |
| Fused FP16 | 1.373 | 3.011 |
| Fused FP16 with CUDA Graph replay | 0.264 | 0.267 |

CUDA Graph replay reuses static GPU buffers. The eager and graph modes exclude input transfers. In a separate batch sweep, p99 was 0.264 ms for one slot, 0.358 ms for two and 0.611 ms for four. These times vary across sessions. In a 2,048-block precision check, both fused precisions had 9 block errors. Equal counts alone do not guarantee identical decisions.

## Inspect the GPU evidence

Run these from the repository root with the dependencies in requirements.txt.

```sh
python3 extract.py V2X_paired.ipynb > replay.csv
python3 analyze.py replay.csv
python3 overlap.py
python3 plot.py
```

The notebook archives each trial as compressed triples of error flags in nearest, linear and neural order. The extractor checks the SHA-256 digest for each group and reconstructs block indices. To run a different Eb/N₀, update the archive format and extractor together. This version assumes 10 dB.
