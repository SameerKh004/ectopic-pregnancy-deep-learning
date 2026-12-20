import sys
from PIL import Image, ImageDraw, ImageFont
import numpy as np
src, out = sys.argv[1], sys.argv[2]

def inpaint(arr, mask, r=5):
    """Replace masked pixels by the median of unmasked pixels in a (2r+1)^2 window."""
    res = arr.copy()
    H, W = mask.shape
    for y, x in zip(*np.nonzero(mask)):
        y0, y1, x0, x1 = max(0, y - r), min(H, y + r + 1), max(0, x - r), min(W, x + r + 1)
        win = arr[y0:y1, x0:x1].reshape(-1, 3)
        ok = ~mask[y0:y1, x0:x1].reshape(-1)
        if ok.any():
            res[y, x] = np.median(win[ok], axis=0)
    return res

def line_mask(shape, pts, width=4):
    m = Image.new('L', (shape[1], shape[0]), 0)
    ImageDraw.Draw(m).line(pts, fill=255, width=width, joint='curve')
    return np.asarray(m) > 0

# 1-2: BruceBlaus normal / ectopic halves (CC BY-SA 4.0)
bb = Image.open(f'{src}/f_ep/img/im-000.png').convert('RGB')
nm = bb.crop((0, 0, 478, 500))
ImageDraw.Draw(nm).rectangle((466, 232, 478, 266), fill=(255, 255, 255))
nm.save(f'{out}/illus_normal.png')
ec = bb.crop((464, 0, 960, 500))
ImageDraw.Draw(ec).rectangle((0, 0, 18, 215), fill=(255, 255, 255))
ec.save(f'{out}/illus_ectopic.png')

# 3: coloured gestational sac ultrasound (CC BY-SA 3.0): scan area only, label leader lines removed
gs = Image.open(f'{src}/f_gsac/img/im-000.png').convert('RGB')
a = np.asarray(gs).astype(int)
bottom = next(y for y in range(250, a.shape[0]) if a[y].mean() > 245)
a = a[:bottom]
band = a[bottom - 30:bottom - 4]
sat = (band.max(axis=2) - band.min(axis=2)).mean(axis=0)
cols = [x for x in range(2, a.shape[1] - 2) if sat[x] > 40]
groups = []
for x in cols:
    if groups and x - groups[-1][-1] <= 2: groups[-1].append(x)
    else: groups.append([x])
print('sac leader-line columns', [(g[0], g[-1]) for g in groups])
m = np.zeros(a.shape[:2], bool)
for g in groups:
    m[150:, max(0, g[0] - 1):g[-1] + 2] = True
a = inpaint(a, m, r=4)
Image.fromarray(a.astype('uint8')).save(f'{out}/us_sac.png')

# 4: Heilman ectopic sac (CC BY-SA 3.0): drop the top annotation strip and the right ruler
he = Image.open(f'{src}/f_eleft/img/im-000.png').convert('RGB')
he.crop((0, 24, 438, 307)).save(f'{out}/us_ectopic.png')

# 5: Haggstrom blob sign (CC0): crop off the IUD labels, erase their cut leader lines, re-letter "follicle"
bl = np.asarray(Image.open(f'{src}/f_blob/img/im-000.png').convert('RGB')).astype(int)
m = line_mask(bl.shape, [(608, 132), (622, 62), (690, 62)]) | line_mask(bl.shape, [(527, 210), (607, 173), (700, 173)]) \
    | line_mask(bl.shape, [(512, 265), (645, 265)], width=7)
bl = inpaint(bl, m, r=5)
img = Image.fromarray(bl.astype('uint8')).crop((0, 0, 640, bl.shape[0]))
d = ImageDraw.Draw(img)
row = np.asarray(img).astype(int)[327].mean(axis=1)
x0 = next(x for x in range(480, 640) if row[x] > 180)
d.rectangle((x0 - 2, 306, 640, 349), fill=(0, 0, 0))
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 24)
tw = d.textlength('follicle', font=font)
d.rectangle((x0, 309, x0 + tw + 14, 345), fill=(210, 210, 210), outline=(70, 70, 70))
d.text((x0 + 7, 312), 'follicle', fill=(10, 10, 10), font=font)
img.save(f'{out}/us_blob.png')
for n in ['illus_normal', 'illus_ectopic', 'us_sac', 'us_ectopic', 'us_blob']:
    print(n, Image.open(f'{out}/{n}.png').size)
