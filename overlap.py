"""Measure potential fallback gains. This oracle sees true errors, unavailable in deployment."""
import pandas as pd
from analyze import summarize


def overlap(data):
    summarize(data)
    out = []
    for (speed, db), group in data.groupby(['kmh', 'ebno']):
        linear = group.linear.astype(bool)
        neural = group.neural.astype(bool)
        both = int((linear & neural).sum())
        rescued = int((linear & ~neural).sum())
        out.append(dict(kmh=speed, ebno=db, blocks=len(group),
                        both_fail=both, neural_only_correct=rescued,
                        linear_only_correct=int((~linear & neural).sum()),
                        both_correct=int((~linear & ~neural).sum()),
                        oracle_bler=both/len(group),
                        oracle_neural_call_fraction=linear.mean()))
    return pd.DataFrame(out)


if __name__ == '__main__':
    print(overlap(pd.read_csv('gpu.csv')).to_csv(index=False), end='')
