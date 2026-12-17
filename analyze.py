"""Validate per-block CSVs and compute paired receiver statistics."""
import sys
import pandas as pd
from scipy.stats import binomtest


def summarize(data):
    keys = ['kmh', 'ebno', 'seed', 'block']
    methods = ['nearest', 'linear']
    if 'neural' in data:
        methods.append('neural')
    if data.empty or data[keys + methods].isna().any().any():
        raise ValueError('Empty or incomplete results')
    if data.duplicated(keys).any():
        raise ValueError('Duplicate trials. Pass each evaluation seed only once.')
    if not data[methods].isin([0, 1]).all().all():
        raise ValueError('Expected binary error flags')
    rows = []
    for (speed, db), group in data.groupby(keys[:2]):
        ref = group.linear.astype(bool)
        for method in methods:
            err = group[method].astype(bool)
            n, k = len(err), int(err.sum())
            lo, hi = binomtest(k, n).proportion_ci()
            wins, losses = int((ref & ~err).sum()), int((err & ~ref).sum())
            p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.
            rows.append(dict(kmh=speed, ebno=db, receiver=method, blocks=n,
                             errors=k, bler=k/n, lower95=lo, upper95=hi,
                             delta_vs_linear=(losses-wins)/n, wins=wins,
                             losses=losses, paired_p=p if method!='linear' else None))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    files = sys.argv[1:] or ['pilot.csv']
    trials = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    print(summarize(trials).to_csv(index=False, float_format='%.9g'), end='')
