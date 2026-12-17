"""Restore a saved benchmark's per-block error flags without executing notebook code."""
import base64
import hashlib
import json
import sys
import zlib
from pathlib import Path
import pandas as pd
import numpy as np
from analyze import summarize


def extract(path):
    frames = []
    for cell in json.loads(Path(path).read_text())['cells']:
        for output in cell.get('outputs', []):
            for line in ''.join(output.get('text', [])).splitlines():
                if not line.startswith('TRIAL '):
                    continue
                _, speed, seed, count, checksum, encoded = line.split()
                raw = zlib.decompress(base64.b64decode(encoded, validate=True))
                if hashlib.sha256(raw).hexdigest() != checksum:
                    raise ValueError('Corrupt trial')
                flags = np.frombuffer(raw, dtype=np.uint8).reshape(int(count), 3)
                frame = pd.DataFrame(flags, columns=['nearest','linear','neural'])
                frames.append(frame.assign(kmh=int(speed), seed=int(seed), ebno=10, block=np.arange(len(frame))))
    if not frames:
        raise ValueError('Run the TRIAL archive cell and save the notebook with outputs')
    data = pd.concat(frames, ignore_index=True)
    summarize(data)
    return data


if __name__ == '__main__':
    print(extract(sys.argv[1]).to_csv(index=False), end='')
