# v2.0.0 · Can a checksum trigger a useful second pass?

At 180 km/h and 10 dB, linear decoding missed 467 of 30,720 simulated blocks. A CRC16 check triggered a neural retry on those 467 blocks. It recovered **389 (83.30%)** and rejected the other 78. The block error rate fell from **1.520% to 0.254%**. The retry path took **42.81 ms** at the median on a Colab Tesla T4, far beyond the 0.5 ms slot reference.

[Run in Colab](https://colab.research.google.com/github/mohammedkhadirkhadrijk8-max/v2x-neural-rx/blob/v2.0.0/v2/V2X_CRC.ipynb) · [45 trial records](trials.csv) · [400 timing samples](latency.csv)

![Block error rates at 180 km/h and synchronized T4 latency](results.png)

## Signal sweep

Each cell shows erroneous blocks before → after the second pass. Counts include rejected blocks. Denominators apply separately to each speed. Compare rates across rows because 10 dB has more samples.

| Eb/N₀ | Blocks per speed | 60 km/h | 120 km/h | 180 km/h |
|---:|---:|---:|---:|---:|
| 4 dB | 4,608 | 0 → 0 | 38 → 2 | 1,091 → 100 |
| 6 dB | 4,608 | 0 → 0 | 1 → 0 | 396 → 31 |
| 8 dB | 4,608 | 0 → 0 | 0 → 0 | 147 → 19 |
| 10 dB | 30,720 | 0 → 0 | 0 → 0 | 467 → 78 |
| 12 dB | 4,608 | 0 → 0 | 0 → 0 | 65 → 6 |

At 4 dB and 180 km/h, 23.68% of blocks required neural inference, compared with 1.52% at 10 dB. No undetected errors appeared in 147,456 blocks. A finite sample cannot rule out CRC collisions. All runs use one trained network, with three channel seeds per condition. The 10 dB recovery counts were 126/145, 131/154 and 132/168.

## Receiver and training

This simulated vehicle-to-infrastructure uplink uses 7 GHz, a CDL-C channel with 100 ns delay spread, four receive antennas, 30 kHz subcarrier spacing, two pilot symbols and 16-QAM. Each rate-1/2 LDPC codeword contains 1,520 payload bits and 16 CRC bits. Eb/N₀ uses the nominal code rate including CRC. The earlier experiment used 1,536 payload bits and different weights and trials. Its oracle estimate is a separate reference.

1. Estimate the channel with linear pilot interpolation, equalize with LMMSE, demap and LDPC-decode.
2. Check the CRC. On failure only, apply the neural receiver to the same received grid and LDPC-decode again.
3. Accept the retry if its CRC passes. Otherwise flag rejection and count the unresolved error. Ground truth enters only the scoring and sanity checks.

Training used 2,500 batches of 128, AdamW, mixed precision and Eb/N₀ sampled from −2 to 14 dB. The speed range was 5–41.67 m/s, so 180 km/h lies outside training. Training took 186.9 s. The archived model and pilots have SHA-256 digest `52f7f27d38bd89d647aed658fd998167f703db8e3a8ac9bada4bf3c6e65972ad`. The checkpoint is stored privately. The notebook trains fresh weights.

## Batch-one latency in milliseconds

| Path | Median | p95 | p99 |
|---|---:|---:|---:|
| Linear decode | 22.20 | 31.49 | 36.22 |
| Linear decode and CRC pass | 22.57 | 35.07 | 39.28 |
| First decode, CRC failure and neural retry | 42.81 | 64.64 | 69.34 |
| Neural forward pass alone | 1.86 | 2.68 | 3.06 |

The eager PyTorch benchmark replays one passing and one failing GPU-resident example at 4 dB and 180 km/h. Each path has 10 warmups and 100 measured calls in fixed interleaved order. Wall time includes Python dispatch and CUDA synchronization. It excludes transmission, channel generation, host transfers and retransmissions. These percentiles describe runtime variation on fixed inputs. Production latency and energy savings remain unmeasured. The earlier CUDA Graph results cover a different, optimized forward pass.

## Reproduction

Run the notebook on a CUDA GPU. The recorded session used PyTorch 2.14.1+cu130, Sionna PHY 2.2.1 and a Tesla T4. Colab reported an h5py conflict with its preinstalled TensorFlow packages. This benchmark uses PyTorch. Hardware and library changes can affect numerical results. Save the generated checkpoint before closing the runtime.

To check the archived measurements without a GPU, install the repository requirements and run `python3 v2/report.py` from the repository root. It checks trial accounting and sample counts, prints aggregated results and regenerates the figure.
