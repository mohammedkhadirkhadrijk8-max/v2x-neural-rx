"""Validate recorded Colab trials and regenerate the v2 figure."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
d = pd.read_csv(root / 'trials.csv')
lat = pd.read_csv(root / 'latency.csv')
assert set(d.kmh) == {60, 120, 180} and set(d.db) == {4, 6, 8, 10, 12}
assert d.seed.is_unique and (d.groupby(['kmh', 'db']).size() == 3).all()
assert d.blocks.sum() == 147456 and (d.blocks == d.db.map(lambda x: 10240 if x == 10 else 1536)).all()
assert (d.iloc[:, 4:] >= 0).all().all()
assert (d.calls <= d.linear_errors).all() and (d.linear_errors <= d.blocks).all()
assert (d.rescued <= d.calls).all()
assert (d.linear_errors == d.rescued + d.final_errors).all()
assert (d.final_errors == d.rejected + d.undetected).all()
assert set(lat.path) == {'linear', 'network', 'pass', 'retry'}
assert len(lat) == 400 and (lat.ms > 0).all()
assert not lat.duplicated(['path','repeat']).any() and set(lat.repeat) == set(range(100))
s = d.groupby(['kmh', 'db']).sum().drop(columns='seed')
q = lat.groupby('path').ms.quantile([.5, .95, .99]).unstack()
print(s.to_string(), q.to_string(), sep='\n')
plt.style.use('dark_background')
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
fig.patch.set_facecolor('#10151a')
for ax in (a, b):
    ax.set_facecolor('#10151a')
    ax.spines[:].set_visible(False)
    ax.grid(alpha=.12)
    ax.set_axisbelow(True)
v = s.loc[180]
for key, name, color in [('linear_errors','Linear','#85bbff'),('final_errors','CRC + neural retry','#d4ff00')]:
    a.plot(v.index, v[key] / v.blocks * 100, 'o-', label=name, color=color, lw=2)
a.set(yscale='log', xticks=v.index, xlabel='Eb/N₀ (dB)', ylabel='Block error rate (%) • log scale')
a.set_title('180 km/h   /   Paired block errors', loc='left', pad=15)
a.legend(frameon=False)
for percentile, label, color in [(.95,'p95','#516679'),(.5,'Median','#d4ff00')]:
    b.barh(['Neural only','Linear','CRC pass','Retry'],q.loc[['network','linear','pass','retry'],percentile],label=label,color=color,height=.55)
b.set_title('Tesla T4   /   One block at a time', loc='left', pad=15)
b.set_xlabel('Synchronized wall time (ms)')
b.legend(frameon=False,loc='lower right')
fig.savefig(root / 'results.png', dpi=150)
