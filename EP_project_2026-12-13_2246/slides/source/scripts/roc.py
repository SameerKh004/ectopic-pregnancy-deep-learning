import sys, json
sys.path.insert(0, '/home/claude/work')
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
import ep_study as S
br = S.load_brazil('/home/claude/work/zip_stage/EP_deep_learning_project/data/brazil_ectopic.xlsx')
dev, test = train_test_split(br, test_size=0.2, stratify=br.ectopic, random_state=2026)
cols = ['risk', 'symptoms', 'tvus', 'hcg']
m = make_pipeline(ColumnTransformer([('oh', OneHotEncoder(handle_unknown='ignore'), cols)]), LogisticRegression(C=1.0, max_iter=5000))
m.fit(dev[cols], dev.ectopic)
p = m.predict_proba(test[cols])[:, 1]
print('TVUS order', S.TVUS)
print('n test', len(test), 'EP', int(test.ectopic.sum()), 'AUROC', round(roc_auc_score(test.ectopic, p), 4))
inc_names = [t for t in S.TVUS]
print(inc_names)
fpr, tpr, thr = roc_curve(test.ectopic, p)
out = {'fpr': fpr.round(5).tolist(), 'tpr': tpr.round(5).tolist(), 'thr': thr.round(5).tolist(), 'auc': float(roc_auc_score(test.ectopic, p))}
json.dump(out, open('/home/claude/work/fig_data/roc_lr.json', 'w'))
# predicted risk distribution by outcome (for an illustration of ranking)
print('pred quantiles EP', np.quantile(p[test.ectopic == 1], [0, .1, .25, .5, .75, .9, 1]).round(3))
print('pred quantiles no EP', np.quantile(p[test.ectopic == 0], [0, .5, .9, .95, .99, 1]).round(4))
for f, t, h in zip(fpr, tpr, thr): print(round(f, 4), round(t, 4), round(h, 4))
inc = test.tvus.isin(S.INCONCLUSIVE_TVUS).values
yi, pi = test.ectopic.values[inc], p[inc]
fi, ti, hi = roc_curve(yi, pi)
print('inconclusive n', inc.sum(), 'EP', yi.sum(), 'AUROC', round(roc_auc_score(yi, pi), 4))
out['inc'] = {'fpr': fi.round(5).tolist(), 'tpr': ti.round(5).tolist(), 'auc': float(roc_auc_score(yi, pi))}
json.dump(out, open('/home/claude/work/fig_data/roc_lr.json', 'w'))
for f, t, h in zip(fi, ti, hi): print(round(f, 4), round(t, 4), round(h, 4))
print('--- EP rate by first-scan finding, all 2,495 women')
g = br.groupby('tvus').ectopic.agg(['count', 'sum'])
for k, r in g.iterrows(): print(k, S.TVUS[k], int(r['count']), int(r['sum']), f"{100*r['sum']/r['count']:.1f}%")
inc_all = br.tvus.isin(S.INCONCLUSIVE_TVUS)
print('inconclusive all', int(inc_all.sum()), int(br.ectopic[inc_all].sum()))
print('--- test set by finding')
g = test.groupby('tvus').ectopic.agg(['count', 'sum'])
for k, r in g.iterrows(): print(k, S.TVUS[k], int(r['count']), int(r['sum']))
