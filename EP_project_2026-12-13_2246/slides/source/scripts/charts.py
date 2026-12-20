import json, math
R = json.load(open('/home/claude/work/fig_data/roc_lr.json'))
out = {}
P = 420
def roc_path(f, t):
    return 'M ' + ' L '.join(f'{x*P:.1f} {P - y*P:.1f}' for x, y in zip(f, t))
out['roc_all'] = roc_path(R['fpr'], R['tpr'])
out['roc_all_area'] = roc_path(R['fpr'], R['tpr']) + f' L {P} {P} L 0 {P} Z'
out['roc_inc'] = roc_path(R['inc']['fpr'], R['inc']['tpr'])
# example operating point: threshold 0.5 on all test women
out['op'] = (round(0.0109 * P, 1), round(P - 0.881 * P, 1))
# log-loss curves
W, H, YMAX = 640, 400, 4.0
def ll_path(fn, ps):
    pts = []
    for p in ps:
        v = fn(p)
        if v <= YMAX: pts.append(f'{p*W:.1f} {H - v/YMAX*H:.1f}')
    return 'M ' + ' L '.join(pts)
ps = [i / 400 for i in range(1, 400)]
out['ll_ep'] = ll_path(lambda p: -math.log(p), ps)
out['ll_no'] = ll_path(lambda p: -math.log(1 - p), ps)
out['ll_pts'] = {k: (round(p*W, 1), round(H - v/YMAX*H, 1)) for k, p, v in [('ep90', .9, -math.log(.9)), ('ep10', .1, -math.log(.1)), ('no02', .02, -math.log(.98))]}
# calibration illustration: observed = sigmoid(b * logit(pred))
def cal_path(b):
    pts = []
    for i in range(1, 200):
        p = i / 200
        lo = math.log(p / (1 - p)); o = 1 / (1 + math.exp(-b * lo))
        pts.append(f'{p*P:.1f} {P - o*P:.1f}')
    return 'M ' + ' L '.join(pts)
out['cal_deep'] = cal_path(0.74)
out['cal_lr'] = cal_path(1.16)
# example: deep model says 90% -> observed
o90 = 1 / (1 + math.exp(-0.74 * math.log(9)))
out['cal_ex'] = {'pred': 0.9, 'obs': round(o90, 3), 'xy': (round(0.9*P, 1), round(P - o90*P, 1))}
json.dump(out, open('/home/claude/work/fig_data/charts.json', 'w'))
print({k: (v if len(str(v)) < 80 else str(v)[:80] + '...') for k, v in out.items()})
