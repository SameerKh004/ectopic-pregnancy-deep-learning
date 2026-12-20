"""Writes every slide of the deck into slides/project/slides/ and updates project/deck.json."""
import json, math, pathlib

ROOT = pathlib.Path('/home/claude/work/slides/project')
CH = json.load(open('/home/claude/work/fig_data/charts.json'))
A = {  # uploaded assets
    'normal': '/_blob/b30657e6a5b92ff8e3c68166bffa7ee8',
    'ectopic': '/_blob/5248cced7eeeffe7615faf8989e632e7',
    'sac': '/_blob/695584992857cd114c734ff50f0daa7d',
    'usep': '/_blob/6d8d5eccf44f23656c9c8dc2b4820d61',
    'blob': '/_blob/4e013a1693a9f331fc2b47c6e1049f1a',
    'demo': '/_blob/8ab53b5ec8dfb50d157124e1c24d5fdf',
}
SLIDES = {}


def catmull(pts):
    """Smooth path through points (Catmull-Rom as cubic Beziers)."""
    d = f'M {pts[0][0]:.1f} {pts[0][1]:.1f}'
    for i in range(len(pts) - 1):
        p0 = pts[i - 1] if i else pts[i]
        p1, p2 = pts[i], pts[i + 1]
        p3 = pts[i + 2] if i + 2 < len(pts) else p2
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d += f' C {c1[0]:.1f} {c1[1]:.1f}, {c2[0]:.1f} {c2[1]:.1f}, {p2[0]:.1f} {p2[1]:.1f}'
    return d


def head(sid, eyebrow, title, cls='c'):
    return (f'<section id="{sid}" class="{cls}" data-transition="fade">\n<div class="bar"></div>\n'
            f'<p class="eyebrow">{eyebrow}</p>\n<h2 class="t">{title}</h2>\n')


def tail(src, notes):
    s = f'<p class="src">{src}</p>\n' if src else ''
    assert len(notes) <= 4000, len(notes)
    return s + f'<aside>{notes}</aside>\n</section>\n'


# ---------------------------------------------------------------- cover art: a gestational sac drawn as a network
def sac_art(sid):
    cx, cy, rx, ry = 340, 350, 250, 208
    n = 14
    nodes = [(cx + rx * math.cos(2 * math.pi * k / n - 0.4), cy + ry * math.sin(2 * math.pi * k / n - 0.4)) for k in range(n)]
    chords = ''.join(f'<path d="M {nodes[k][0]:.1f} {nodes[k][1]:.1f} L {nodes[(k + 5) % n][0]:.1f} {nodes[(k + 5) % n][1]:.1f}"/>' for k in range(n))
    spokes = ''.join(f'<path d="M {nodes[k][0]:.1f} {nodes[k][1]:.1f} L 404 300"/>' for k in (0, 3, 6, 10))
    dots = ''.join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="10"/>' for x, y in nodes)
    return (f'<svg class="art" xmlns="http://www.w3.org/2000/svg" width="680" height="680" viewBox="0 0 680 680" '
            f'aria-label="A gestational sac drawn as a neural network: an oval ring of connected nodes around a small yolk sac and an embryo">'
            f'<defs><radialGradient id="{sid}g" cx="50%" cy="50%" r="50%"><stop offset="0%" stop-color="#90CAF9" stop-opacity="0.22"/>'
            f'<stop offset="100%" stop-color="#90CAF9" stop-opacity="0"/></radialGradient></defs>'
            f'<circle cx="{cx}" cy="{cy}" r="330" fill="url(#{sid}g)"/>'
            f'<ellipse cx="{cx}" cy="{cy}" rx="292" ry="250" fill="none" stroke="#90CAF9" stroke-opacity="0.4" stroke-width="3" stroke-dasharray="2 14" stroke-linecap="round"/>'
            f'<g fill="none" stroke="#90CAF9" stroke-opacity="0.22" stroke-width="2" opacity="1">{chords}<animate attributeName="opacity" from="0" to="1" dur="1.8s" begin="0s"/></g>'
            f'<g fill="none" stroke="#F48FB1" stroke-opacity="0.35" stroke-width="2" opacity="1">{spokes}<animate attributeName="opacity" from="0" to="1" dur="2.2s" begin="0s"/></g>'
            f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="#90CAF9" fill-opacity="0.07" stroke="#90CAF9" stroke-width="6" pathLength="1" stroke-dasharray="1" stroke-dashoffset="0">'
            f'<animate attributeName="stroke-dashoffset" from="1" to="0" dur="1.4s" begin="0s"/></ellipse>'
            f'<g fill="#0B2545" stroke="#90CAF9" stroke-width="4" opacity="1">{dots}<animate attributeName="opacity" from="0" to="1" dur="1.2s" begin="0s"/></g>'
            f'<g opacity="1"><circle cx="404" cy="300" r="54" fill="#F48FB1" fill-opacity="0.14" stroke="#F48FB1" stroke-width="6"/>'
            f'<ellipse cx="420" cy="388" rx="50" ry="21" transform="rotate(-18 420 388)" fill="#F48FB1" fill-opacity="0.85"/>'
            f'<animate attributeName="opacity" from="0" to="1" dur="2.4s" begin="0s"/></g></svg>\n')


# ---------------------------------------------------------------- 1 cover
SLIDES['cover'] = ('<section id="cover" class="dark cover" data-transition="fade">\n' + sac_art('cov') +
'''<p class="eyebrow">MSc in Artificial Intelligence · Deep learning project</p>
<div class="rule af" style="--i:1"></div>
<h1 class="a" style="--i:1">Deep learning for ectopic pregnancy prediction</h1>
<p class="sub a" style="--i:2">Phase 1 on public Brazilian data and a simulated Phase 2 for Afghan hospitals</p>
<p class="by a" style="--i:3">Sameer Khaliqi</p>
<p class="aff a" style="--i:4">Afghan International Islamic University · December 2026</p>
''' + tail('', 'Introduce yourself and the question: can deep learning predict ectopic pregnancy at a woman’s first visit, and how could such a model reach Afghan hospitals? The drawing on the right is a gestational sac, the fluid-filled sac a pregnancy grows in, drawn as a network of connected nodes: medicine and deep learning together. Plan of the talk: first the medicine (normal and ectopic pregnancy, the sac on ultrasound, why it matters and what doctors know at the first visit), then the study, how the models learn and how they are judged, the results of Phase 1 and of the simulated Phase 2, a live demo, and the conclusions.'))

# ---------------------------------------------------------------- 2 normal pregnancy
S = 600 / 478
def nh(x, y): return 16 + x * S, 14 + y * S
route = [(80, 135), (62, 100), (72, 74), (90, 64), (103, 78), (104, 110), (106, 140), (118, 156), (150, 168), (184, 176), (204, 192), (217, 214), (224, 232)]
route_d = catmull([(x * S, y * S) for x, y in route])
def badge(n, cx, cy, idx, cls=''):
    return f'<p class="badge {cls} fragment" data-fragment-index="{idx}" style="left:{cx - 23:.0f}px;top:{cy - 23:.0f}px">{n}</p>\n'
b1, b2, b3, b4 = nh(66, 140), nh(88, 38), nh(150, 128), ((356, 366))
ring_c = nh(227, 245)
SLIDES['normal'] = (head('normal', 'Background', 'A normal pregnancy implants inside the uterus') +
'''<div class="split">
<div class="steps">
<div class="step fragment" data-fragment-index="1"><p class="num">1</p><p class="stxt"><b>Ovulation.</b> An ovary releases an egg, and the fringes of the fallopian tube catch it.</p></div>
<div class="step fragment" data-fragment-index="2"><p class="num">2</p><p class="stxt"><b>Fertilisation.</b> Sperm meets the egg in the wide outer part of the tube, within about a day of ovulation.</p></div>
<div class="step fragment" data-fragment-index="3"><p class="num">3</p><p class="stxt"><b>Travel.</b> The embryo divides into a ball of cells as the tube carries it to the uterus over several days.</p></div>
<div class="step fragment" data-fragment-index="4"><p class="num rose">4</p><p class="stxt"><b>Implantation.</b> It burrows into the uterine lining, usually 8–10 days after ovulation, and starts making hCG. It grows inside a fluid-filled <b>gestational sac</b>.</p></div>
</div>
<div class="figbox ap" style="--i:1">
<img class="figimg" src="''' + A['normal'] + '''" alt="Medical illustration of the uterus, both fallopian tubes, the ovaries, cervix and vagina, with an embryo implanted in the wall of the uterine cavity">
<svg class="overlay fragment" data-fragment-index="3" xmlns="http://www.w3.org/2000/svg" width="600" height="628" viewBox="0 0 600 628" aria-label="Dashed route from the left ovary into the tube and along it into the uterine cavity">'''
f'<defs><marker id="nrm" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M 0 0 L 10 5 L 0 10 Z" fill="#C2185B"/></marker></defs>'
f'<path d="{route_d}" fill="none" stroke="#FFFFFF" stroke-width="9" stroke-linecap="round" stroke-linejoin="round" stroke-opacity="0.7"/>'
f'<path d="{route_d}" fill="none" stroke="#C2185B" stroke-width="5" stroke-dasharray="11 9" stroke-linecap="round" marker-end="url(#nrm)"/></svg>\n'
f'<div class="ring fragment" data-fragment-index="4" style="left:{ring_c[0] - 28:.0f}px;top:{ring_c[1] - 28:.0f}px;width:56px;height:56px"></div>\n'
+ badge(1, *b1, 1) + badge(2, *b2, 2) + badge(3, *b3, 3) + badge(4, *b4, 4, 'rose') +
'''</div>
</div>
''' + tail('Figure: BruceBlaus, CC BY-SA 4.0, Wikimedia Commons (cropped). Timing: Wilcox et al., N Engl J Med 1999.',
'Click four times; each click adds one step and its number on the drawing. 1: each month an ovary releases an egg, and the fringes at the end of the fallopian tube catch it. 2: fertilisation happens in the tube, in its wide outer part, within about a day. 3: the dashed line is the route: the embryo keeps dividing while the tube carries it towards the uterus. 4: usually 8 to 10 days after ovulation it implants in the lining of the uterus, the circled bead, and starts producing hCG, the hormone a pregnancy test measures. From then on it grows inside a fluid-filled sac, the gestational sac, which the next slide shows on ultrasound. Keep step 3 in mind: an ectopic pregnancy goes wrong there. The drawing is a published medical illustration by BruceBlaus, used under its free licence.'))

# ---------------------------------------------------------------- 3 gestational sac on ultrasound
U = 940 / 743
def uh(x, y): return 10 + x * U, 10 + y * U
sx0, sy0 = uh(74, 46); sx1, sy1 = uh(644, 330)
yc = uh(435, 232); yr = 62 * U
ex0, ey0 = uh(408, 266); ex1, ey1 = uh(528, 324)
SLIDES['sac'] = (head('sac', 'Background', 'On ultrasound, a pregnancy in the uterus shows a sac', 'c alt') +
f'''<div class="sacgrid">
<div>
<div class="usbox ap" style="--i:1">
<img class="usimg" src="{A['sac']}" alt="Transvaginal ultrasound at about 5 weeks: a dark oval gestational sac, with a small round yolk sac and a 3 mm embryo inside it, shaded blue, red and green">
<div class="ring sky fragment" data-fragment-index="1" style="left:{sx0 - 8:.0f}px;top:{sy0 - 8:.0f}px;width:{sx1 - sx0 + 16:.0f}px;height:{sy1 - sy0 + 16:.0f}px"></div>
<p class="uslab sky fragment" data-fragment-index="1" style="left:28px;top:16px">Gestational sac</p>
<div class="ring pink fragment" data-fragment-index="2" style="left:{yc[0] - yr - 8:.0f}px;top:{yc[1] - yr - 8:.0f}px;width:{2 * yr + 16:.0f}px;height:{2 * yr + 16:.0f}px"></div>
<p class="uslab pink fragment" data-fragment-index="2" style="left:668px;top:176px">Yolk sac</p>
<div class="ring mint fragment" data-fragment-index="3" style="left:{ex0 - 8:.0f}px;top:{ey0 - 8:.0f}px;width:{ex1 - ex0 + 16:.0f}px;height:{ey1 - ey0 + 16:.0f}px"></div>
<p class="uslab mint fragment" data-fragment-index="3" style="left:700px;top:432px">Embryo, 3 mm</p>
</div>
<p class="small under a" style="--i:3">A real scan at about 5 weeks, shaded to show its parts. Weeks are counted from the first day of the last period.</p>
</div>
<div class="timeline">
<div class="mile fragment" data-fragment-index="1"><p class="wk">4.5–5 WEEKS</p><p class="mt">Gestational sac</p><p class="md">A dark, fluid-filled circle with a bright rim inside the uterus.</p></div>
<div class="mile pink fragment" data-fragment-index="2"><p class="wk">5–5.5 WEEKS</p><p class="mt">Yolk sac</p><p class="md">A small ring inside the sac. A sac with a yolk sac in the uterus confirms the pregnancy is there.</p></div>
<div class="mile mint fragment" data-fragment-index="3"><p class="wk">ABOUT 6 WEEKS</p><p class="mt">Embryo and heartbeat</p><p class="md">The embryo appears beside the yolk sac, and its heart can be seen beating.</p></div>
</div>
</div>
''' + tail('Scan: X. Compagnion, M. Häggström (CC BY-SA 3.0), Wikimedia Commons. Timeline: Murugan et al., Ultrasonography 2020.',
'This is a real transvaginal ultrasound at about 5 weeks, shaded to show its parts. Click three times. First, the gestational sac: on ultrasound fluid looks black, so the sac is a dark circle with a bright rim. It appears at about 4.5 to 5 weeks, counted from the first day of the last period. Second, the yolk sac: a small ring inside the sac, from about 5 to 5.5 weeks. A sac with a yolk sac inside the uterus is the sign doctors use to confirm that the pregnancy is in the uterus; a sac alone can be confused with a small collection of fluid, called a pseudosac. Third, the embryo, here 3 mm between the plus marks; by about 6 weeks its heartbeat can be seen. Remember this picture: when no sac is seen in the uterus, the doctor cannot yet tell where the pregnancy is.'))

# ---------------------------------------------------------------- 4 ectopic pregnancy
E = 600 / 496
def eh(x, y): return 16 + x * E, 25 + y * E
def ring(cx, cy, d, cls, idx):
    return f'<div class="ring {cls} fragment" data-fragment-index="{idx}" style="left:{cx - d / 2:.0f}px;top:{cy - d / 2:.0f}px;width:{d}px;height:{d}px"></div>\n'
tA, tB, inter, ova, cerv = eh(48, 93), eh(124, 148), eh(259, 171), eh(52, 175), eh(272, 341)
bx, by = 124 * E, 148 * E
SLIDES['ectopic'] = (head('ectopic', 'Background', 'An ectopic pregnancy implants outside the uterus') +
'''<div class="split">
<div class="steps">
<div class="step fragment" data-fragment-index="1"><p class="num rose">1</p><p class="stxt"><b>About 97% are in a fallopian tube</b>, most often in its wide outer part.</p></div>
<div class="step fragment" data-fragment-index="2"><p class="num">2</p><p class="stxt"><b>Rare sites:</b> the ovary, the cervix, the part of the tube in the uterine wall, the abdomen or a caesarean scar.</p></div>
<div class="step fragment" data-fragment-index="3"><p class="num rose">3</p><p class="stxt"><b>A tube cannot stretch like the uterus.</b> As the pregnancy grows, the tube can burst and bleed inside the abdomen: an emergency.</p></div>
<p class="note warn a" style="--i:2;margin-top:12px">Risk is higher when the tubes are damaged: earlier pelvic infection, tubal surgery or a previous ectopic pregnancy.</p>
</div>
<div class="figbox ap" style="--i:1">
<img class="figimg" style="top:25px;height:605px" src="''' + A['ectopic'] + '''" alt="Medical illustration of the uterus and tubes with the sites of ectopic pregnancy marked: two in the fallopian tube, interstitial, ovarian and cervical">
<svg class="overlay fragment" data-fragment-index="3" style="top:25px;height:605px" xmlns="http://www.w3.org/2000/svg" width="600" height="605" viewBox="0 0 600 605" aria-label="A red glow around the tubal pregnancy with drops of blood below it, showing rupture and bleeding">'''
f'<defs><radialGradient id="rup" cx="50%" cy="50%" r="50%"><stop offset="0%" stop-color="#C2185B" stop-opacity="0.55"/><stop offset="100%" stop-color="#C2185B" stop-opacity="0"/></radialGradient></defs>'
f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="86" fill="url(#rup)"/>'
f'<g fill="#C2185B" fill-opacity="0.75"><circle cx="{bx - 22:.1f}" cy="{by + 78:.1f}" r="8"/><circle cx="{bx + 14:.1f}" cy="{by + 104:.1f}" r="6"/><circle cx="{bx - 34:.1f}" cy="{by + 124:.1f}" r="7"/><circle cx="{bx + 4:.1f}" cy="{by + 150:.1f}" r="5"/></g></svg>\n'
+ ring(*tA, 62, '', 1) + ring(*tB, 62, '', 1) + ring(*inter, 54, 'navy', 2) + ring(*ova, 54, 'navy', 2) + ring(*cerv, 54, 'navy', 2)
+ badge(1, 214, 160, 1, 'rose') + badge(2, 40, 286, 2) + badge(2, 386, 226, 2) + badge(2, 404, 452, 2) + badge(3, 200, 262, 3, 'rose') +
'''</div>
</div>
''' + tail('Figure: BruceBlaus, CC BY-SA 4.0, Wikimedia Commons (cropped). Sites: StatPearls, Ectopic Pregnancy (2026).',
'Here step 3 fails: the embryo implants before it reaches the uterus. Click three times. 1: about 97% of ectopic pregnancies are in a fallopian tube, most often in its wide outer part; the red circles mark two tubal sites. 2: rare sites, the dashed circles: the ovary, the cervix and the part of the tube that runs through the uterine wall (interstitial); the abdomen and caesarean scars are rarer still and not drawn. 3: the uterus is built to grow and a tube is not. As the pregnancy grows, the tube can burst and bleed into the abdomen, which is a surgical emergency. Risk is higher when the tubes have been damaged by infection, surgery or an earlier ectopic pregnancy: these are the items in the risk-factor input of my models.'))

# ---------------------------------------------------------------- 5 stakes
SLIDES['stakes'] = (head('stakes', 'Why ectopic pregnancy matters', 'Ectopic pregnancy is often missed, and it can kill', 'c alt') +
'''<div class="cards three">
<div class="card top a" style="--i:1"><p class="big">1–2%</p><p class="ctxt">of all pregnancies are ectopic</p><p class="small">StatPearls, 2026</p></div>
<div class="card toprose a" style="--i:2"><p class="big rose">No. 1</p><p class="ctxt">cause of maternal death in the first three months of pregnancy</p><p class="small">Mullany et al., 2023</p></div>
<div class="card top a" style="--i:3"><p class="big">6–16%</p><p class="ctxt">of pregnant women seen in emergency with bleeding or pain have one</p><p class="small">Murray et al., 2005</p></div>
</div>
<div class="band a" style="--i:4"><p class="bn">Up to half</p><p class="bt">of ectopic pregnancies seen in emergency departments are not recognised at the first assessment.</p></div>
''' + tail('Sources: StatPearls, Ectopic Pregnancy (2026); Mullany et al., Women’s Health 2023; Murray et al., CMAJ 2005.',
'Three numbers. One to two percent of all pregnancies are ectopic. Ruptured ectopic pregnancy is the leading cause of maternal death in the first trimester. Among pregnant women who come to an emergency department with bleeding or pain, 6 to 16 percent have one; the Brazilian data I use had 8.5 percent, inside that range. The key number for this project is the last one: in up to half of the women with an ectopic pregnancy who come to an emergency department, it is not recognised at the first assessment. That is the gap a first-visit prediction model tries to close.'))

# ---------------------------------------------------------------- 6 first visit
SLIDES['firstvisit'] = (head('firstvisit', 'Background', 'At the first visit, doctors have four clues') +
'''<div class="cards four">
<div class="card a" style="--i:1"><div class="chip"><x-icon name="Warning"></x-icon></div><h3 class="h3">Risk factor</h3><p class="txt">Earlier tubal damage, pelvic infection or infertility</p></div>
<div class="card a" style="--i:2"><div class="chip"><x-icon name="Activity"></x-icon></div><h3 class="h3">Symptoms</h3><p class="txt">Pain and bleeding, which are common in normal pregnancies too</p></div>
<div class="card a" style="--i:3"><div class="chip"><x-icon name="Search"></x-icon></div><h3 class="h3">Ultrasound</h3><p class="txt">A sac in the uterus, a sign outside it, or neither?</p></div>
<div class="card a" style="--i:4"><div class="chip"><x-icon name="Chart"></x-icon></div><h3 class="h3">hCG level</h3><p class="txt">The pregnancy hormone in the blood</p><p class="small" style="margin-top:12px">A sac in the uterus is seen 99% of the time once hCG reaches 3,510 mIU/mL</p></div>
</div>
<p class="note warn a" style="--i:5;margin-top:32px">When the first scan is inconclusive, the woman needs repeat hCG tests and scans over several days. A risk estimate at that first visit could show who needs close follow-up.</p>
''' + tail('Sources: Mullany et al., Women’s Health 2023; Connolly et al., Obstet Gynecol 2013.',
'What does a doctor know at the first visit? Four things, and they are exactly the four inputs of my models. A risk factor: earlier tubal damage, pelvic infection or infertility. Symptoms: pain and bleeding, which are not specific, because many normal pregnancies bleed too. The transvaginal ultrasound: is there a sac in the uterus, a sign outside it, or neither? And the hCG level: once hCG is high, a pregnancy in the uterus should be visible; one study found a sac 99% of the time by 3,510 mIU/mL. When the scan is inconclusive, the woman must come back for repeat tests over several days, which is hard for many women in Afghanistan. A good first-visit risk estimate could show who needs that close follow-up most. The next slide shows how often the first scan is inconclusive.'))

# ---------------------------------------------------------------- 7 first scan groups
def frow(label, pct, val, i):
    return (f'<div class="frow"><p class="fl">{label}</p><div class="track"><div class="fill" style="width:{pct}%;--i:{i}"></div></div>'
            f'<p class="fv">{val}</p></div>\n')
SLIDES['scan'] = (head('scan', 'Background · the first scan', 'One in four first scans is inconclusive', 'c alt') +
f'''<div class="scanrow">
<div class="scard a" style="--i:1">
<img src="{A['sac']}" alt="Ultrasound of a gestational sac with a yolk sac and embryo inside the uterus">
<p class="scap">Compagnion and Häggström, CC BY-SA 3.0</p>
<div class="sbody"><p class="sh blue">Sac inside the uterus</p>
''' + frow('Intrauterine sac', 0, '0%', 4) + f'''</div></div>
<div class="scard a" style="--i:2">
<img style="object-fit:contain;background:#000000" src="{A['blob']}" alt="Ultrasound of an inhomogeneous mass beside the ovary, labelled mass or blob, with blood, the ovary, a follicle and coagulated blood">
<p class="scap">M. Häggström, CC0, cropped</p>
<div class="sbody"><p class="sh rose">No sac seen: inconclusive</p>
''' + frow('Normal scan', 3.4, '3%', 5) + frow('Free fluid only', 15.1, '15%', 6) + frow('Adnexal mass only', 78.1, '78%', 7) + f'''</div></div>
<div class="scard a" style="--i:3">
<img src="{A['usep']}" alt="Ultrasound of a gestational sac beside the left ovary, outside the uterus, measured with calipers">
<p class="scap">J. Heilman, CC BY-SA 3.0, cropped</p>
<div class="sbody"><p class="sh navy">Signs outside the uterus</p>
''' + frow('Fluid and mass', 93.0, '93%', 8) + frow('Sac outside uterus', 100, '100%', 9) + frow('Heartbeat outside', 100, '100%', 10) +
'''</div></div>
<div class="hl fragment" data-fragment-index="1"></div>
<p class="hlpill fragment" data-fragment-index="1">617 of 2,495 women · 65 had an EP</p>
</div>
''' + tail('Bars: share of the women with each first-scan finding who had an EP, all 2,495 Brazilian women (Savaris, Harvard Dataverse 2021).',
'This slide shows why the first scan matters so much, using all 2,495 Brazilian women. The three pictures are real scans; the bars show, for each first-scan finding, the share of women who turned out to have an ectopic pregnancy. Left, a sac inside the uterus: 0 of 1,723 had one. Right, signs outside the uterus: free fluid together with a mass, 93% (107 of 115); a sac or a heartbeat outside the uterus, 100%, partly because in this dataset those findings also counted as proof of the diagnosis. The middle group is the hard one: no sac anywhere. A normal scan: 3% (14 of 413). Free fluid only: 15% (26 of 172). A mass only: 78% (25 of 32). Click once: 617 of the 2,495 women, one in four, had such an inconclusive first scan, and 65 of them had an ectopic pregnancy. In the test set this group is 107 women with 11 ectopic pregnancies. This is where a model can help most, so I report its results separately.'))

# ---------------------------------------------------------------- 8 question
ARROW = ('<svg class="arrow af" style="--i:3" xmlns="http://www.w3.org/2000/svg" width="120" height="80" viewBox="0 0 120 80" aria-label="Arrow">'
         '<path d="M 18 40 L 92 40" stroke="#0B2545" stroke-width="6" stroke-linecap="round"/><path d="M 80 24 L 104 40 L 80 56 Z" fill="#0B2545"/></svg>\n')
SLIDES['question'] = (head('question', 'The study', 'Can deep learning predict ectopic pregnancy at the first visit, and help Afghan hospitals?') +
'''<p class="lead a" style="--i:1;margin-bottom:36px">Afghanistan has one of the world’s highest maternal death rates: 521 per 100,000 live births in 2023.</p>
<div class="flow">
<div class="phase p1 a" style="--i:2;width:640px"><p class="ph">Phase 1 · Brazil</p><h3 class="h3">Real data</h3><p class="pt">2,495 women at an emergency unit. Five deep learning architectures against logistic regression, tested on 499 held-out women.</p></div>
''' + ARROW + '''<div class="phase p2 a" style="--i:4;flex:1"><p class="ph">Phase 2 · Afghanistan</p><h3 class="h3">Simulated, because Afghan records are not yet available</h3>
<div class="sub"><p class="tag2">A</p><p class="pt">Use the Phase 1 models unchanged</p></div>
<div class="sub"><p class="tag2">B</p><p class="pt">Recalibrate them with local records</p></div>
<div class="sub"><p class="tag2">C</p><p class="pt">Add local history variables by transfer learning</p></div>
</div>
</div>
''' + tail('Source: WHO, UNICEF, UNFPA, World Bank Group and UNDESA, Trends in maternal mortality 2000 to 2023 (2025).',
'My research question has two parts. First, on real data: can deep learning predict ectopic pregnancy from the four first-visit findings better than the classic method, logistic regression? That is Phase 1, on a public Brazilian dataset. Second: how would such a model reach Afghan hospitals, where maternal mortality is among the highest in the world, 521 deaths per 100,000 live births in 2023? That is Phase 2, with three steps: use the models unchanged (A), recalibrate them with a small number of local records (B), and add local history variables using transfer learning (C). Afghan patient records are not yet available to me, so Phase 2 is a simulation on a synthetic Afghan cohort, which I will explain.'))

# ---------------------------------------------------------------- 9 data
SLIDES['data'] = (head('data', 'Phase 1 data', '2,495 women seen at a Brazilian emergency unit') +
'''<div class="datagrid">
<div class="stats">
<div class="stat a" style="--i:1"><p class="sn rose n">212</p><p class="st">had an ectopic pregnancy (8.5%)</p></div>
<div class="stat a" style="--i:2"><p class="sm">1,996 · 499</p><p class="st">to develop the models (170 with EP) and to test them (42 with EP)</p></div>
<div class="stat a" style="--i:3"><p class="sm">107</p><p class="st">test women had an inconclusive first scan (11 with EP)</p></div>
</div>
<table class="tbl a" style="--i:2">
<tr><th style="width:30%">Input</th><th>Categories</th></tr>
<tr><td>Risk factor</td><td>Yes or no: previous tubal surgery or ectopic pregnancy, pelvic infection, infertility</td></tr>
<tr><td>Symptoms</td><td>None, bleeding, pain, or both</td></tr>
<tr><td>First ultrasound</td><td>Intrauterine pregnancy, normal, free fluid, adnexal mass, fluid and mass, ectopic sac, ectopic heartbeat</td></tr>
<tr><td>hCG</td><td>Positive test only, below 2,000, or 2,000 mIU/mL and above</td></tr>
</table>
</div>
''' + tail('Sources: Savaris, Harvard Dataverse 2021 (CC0 dataset); Link et al., Fertil Steril 2023.',
'Phase 1 uses a public, anonymised dataset from a teaching-hospital emergency unit in Brazil, released under a CC0 licence: 2,495 women in early pregnancy, 212 of whom had an ectopic pregnancy, 8.5%. Each woman has the four first-visit inputs in the table: the risk factor, symptoms, the first transvaginal ultrasound finding, and the hCG category. I split the women once, keeping the same share of ectopic pregnancies in both parts: 1,996 to develop the models and 499 to test them, never touched during development. 107 test women had an inconclusive first scan (a normal scan, free fluid only or a mass only), and 11 of them had an ectopic pregnancy: they are the hard cases.'))

# ---------------------------------------------------------------- 10 the five architectures
def arch_svg(kind, sid):
    W, H = 272, 130
    h = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" aria-label="{{}}">'
    if kind == 'mlp':
        xs, ns = [24, 100, 176, 248], [4, 5, 5, 1]
        L = [[(x, 65 if n == 1 else 16 + i * 98 / (n - 1)) for i in range(n)] for x, n in zip(xs, ns)]
        lines = ''.join(f'<path d="M {a[0]} {a[1]:.1f} L {b[0]} {b[1]:.1f}"/>' for l1, l2 in zip(L, L[1:]) for a in l1 for b in l2)
        cols = ['#0B2545', '#1565C0', '#1565C0', '#C2185B']
        nodes = ''.join(f'<circle cx="{x}" cy="{y:.1f}" r="9" fill="{c}"/>' for l, c in zip(L, cols) for x, y in l)
        return h.format('Fully connected layers: 4 inputs, two layers of 5 units, 1 output') + f'<g stroke="#9DB5D3" stroke-width="1.5">{lines}</g>{nodes}</svg>'
    if kind == 'resnet':
        s = h.format('Three blocks in a row, each with a shortcut arc that skips the block and adds back at a plus node')
        s += '<path d="M 4 82 L 260 82" stroke="#9DB5D3" stroke-width="4"/>'
        for x in (34, 112, 190):
            s += f'<path d="M {x - 12} 82 C {x - 12} 18, {x + 58} 18, {x + 58} 72" fill="none" stroke="#C2185B" stroke-width="3.5"/>'
            s += f'<rect x="{x}" y="60" width="42" height="44" rx="8" fill="#E3EDFA" stroke="#1565C0" stroke-width="3"/>'
            s += f'<circle cx="{x + 58}" cy="82" r="10" fill="#FCFDFF" stroke="#C2185B" stroke-width="3"/><path d="M {x + 52} 82 L {x + 64} 82 M {x + 58} 76 L {x + 58} 88" stroke="#C2185B" stroke-width="3"/>'
        return s + '</svg>'
    if kind == 'dcn':
        s = h.format('An input splits into a cross tower of three multiply nodes and a deep tower of three boxes, joined at the output')
        s += '<g fill="none" stroke="#9DB5D3" stroke-width="3"><path d="M 18 65 L 72 30 L 132 30 L 192 30 L 250 65"/><path d="M 18 65 L 72 94 L 132 94 L 192 94 L 250 65"/></g>'
        for x in (72, 132, 192):
            s += f'<circle cx="{x}" cy="30" r="15" fill="#FBE4EC" stroke="#C2185B" stroke-width="3"/><path d="M {x - 6} 24 L {x + 6} 36 M {x + 6} 24 L {x - 6} 36" stroke="#C2185B" stroke-width="3"/>'
            s += f'<rect x="{x - 15}" y="79" width="30" height="30" rx="6" fill="#E3EDFA" stroke="#1565C0" stroke-width="3"/>'
        return s + '<circle cx="18" cy="65" r="10" fill="#0B2545"/><circle cx="252" cy="65" r="11" fill="#C2185B"/></svg>'
    if kind == 'ft':
        s = h.format('Four input tokens joined by attention arcs that let every token look at every other')
        xs = [36, 96, 156, 216]
        for i in range(4):
            for j in range(i + 1, 4):
                a, b = xs[i], xs[j]
                s += f'<path d="M {a} 88 Q {(a + b) / 2} {88 - (b - a) * 0.62:.0f} {b} 88" fill="none" stroke="#C2185B" stroke-opacity="0.55" stroke-width="3"/>'
        for x in xs:
            s += f'<rect x="{x - 22}" y="88" width="44" height="34" rx="7" fill="#E3EDFA" stroke="#1565C0" stroke-width="3"/>'
        return s + '</svg>'
    if kind == 'tabnet':
        s = h.format('Three decision steps; in each, a mask picks a few of four input cells, shown in pink')
        s += f'<defs><marker id="{sid}" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M 0 0 L 10 5 L 0 10 Z" fill="#0B2545"/></marker></defs>'
        picks = [{0, 2}, {1}, {2, 3}]
        for k, x in enumerate((22, 112, 202)):
            for r in range(4):
                on = r in picks[k]
                s += f'<rect x="{x}" y="{10 + r * 28}" width="36" height="22" rx="5" fill="{"#C2185B" if on else "#E3EDFA"}" stroke="{"#C2185B" if on else "#B8C7DB"}" stroke-width="2.5"/>'
        s += f'<path d="M 64 63 L 104 63 M 154 63 L 194 63" stroke="#0B2545" stroke-width="3.5" marker-end="url(#{sid})"/>'
        return s + '</svg>'
ARCH = [('mlp', 'MLP', 'Layers of units, each connected to every unit of the next', '1,409'),
        ('resnet', 'ResNet', 'Blocks with shortcuts that add a correction, so deep stacks still train', '134,977'),
        ('dcn', 'DCN-V2', 'Cross layers multiply the facts together beside a deep tower', '6,209'),
        ('ft', 'FT-Transformer', 'Each fact becomes a token; self-attention mixes the tokens', '334,978'),
        ('tabnet', 'TabNet', 'Step by step, attention picks which facts to use', '6,729')]
cards = ''.join(f'<div class="arch a" style="--i:{k + 1}"><h3 class="an">{name}</h3>{arch_svg(kind, "tb" + kind)}<p class="ai">{idea}</p><p class="ap2">{w} weights</p></div>\n'
                for k, (kind, name, idea, w) in enumerate(ARCH))
SLIDES['models'] = (head('models', 'The study', 'I compared five deep learning architectures') +
'<div class="cards five">\n' + cards + '</div>\n'
'<p class="note a" style="--i:6;margin-top:28px">Each was tuned by trying its published default and 12 random settings, scored by 3-fold cross-validated log-loss. For comparison: logistic regression, gradient boosting and a lookup table.</p>\n'
+ tail('Sources: Gorishniy et al., NeurIPS 2021; He et al., CVPR 2016; Wang et al., WWW 2021; Arik and Pfister, AAAI 2021.',
'I chose five architectures that represent the main families of deep learning for tables of data; the pictures are simplified sketches. All of them first turn each category into a short list of learned numbers, an embedding. MLP: the basic network, layers of units where each unit connects to every unit of the next layer. ResNet: blocks with shortcuts, the pink arcs, so each block only adds a correction; this lets deep stacks train. DCN-V2: one tower multiplies the inputs together explicitly, the circles with crosses, beside an ordinary deep tower. FT-Transformer: each input becomes a token, and self-attention, the arcs, lets every token look at every other; it is the mechanism behind chatbots. TabNet, which I wrote from scratch: in each step an attention mask picks a few inputs, the pink cells. Each architecture was tuned by random search: its published default plus 12 random settings, scored by 3-fold cross-validated log-loss, and the best setting was retrained on all development women with three random seeds. The numbers are the learned weights of the selected settings. Comparators: logistic regression, gradient boosting and a lookup table.'))

# ---------------------------------------------------------------- 11 log-loss
pts = CH['ll_pts']
def plot_xy(x, y): return 110 + x, 64 + y
p90, p10 = plot_xy(*pts['ep90']), plot_xy(*pts['ep10'])
grid = ''.join(f'<path d="M 0 {400 - v * 100} L 640 {400 - v * 100}"/>' for v in range(5)) + ''.join(f'<path d="M {x} 0 L {x} 400"/>' for x in (0, 160, 320, 480, 640))
yt = ''.join(f'<p class="axl" style="left:40px;top:{64 + 400 - v * 100 - 16}px;width:52px;text-align:right">{v}</p>\n' for v in range(5))
xt = ''.join(f'<p class="axl" style="left:{110 + x - 40}px;top:474px;width:80px;text-align:center">{lab}</p>\n' for x, lab in zip((0, 160, 320, 480, 640), ('0%', '25%', '50%', '75%', '100%')))
SLIDES['learn'] = (head('learn', 'How the networks learn', 'Networks learn by lowering the log-loss') +
'''<div class="learn">
<div class="chartbox af" style="--i:1;width:840px;height:560px">
<p class="axt" style="left:0;top:0">Log-loss for one woman (lower is better)</p>
<svg style="position:absolute;left:90px;top:44px" xmlns="http://www.w3.org/2000/svg" width="680" height="440" viewBox="-20 -20 680 440" aria-label="Two curves of log-loss against the risk the model gave. For a woman with ectopic pregnancy the loss falls from about 4 at a risk near 2% to 0 at 100%. For a woman without, it rises from 0 at 0% to about 4 near 98%.">'''
f'<g stroke="#DCE4EF" stroke-width="2">{grid}</g>'
f'<path d="{CH["ll_no"]}" fill="none" stroke="#1565C0" stroke-width="6" stroke-linecap="round" pathLength="1" stroke-dasharray="1" stroke-dashoffset="0"><animate attributeName="stroke-dashoffset" from="1" to="0" dur="1.4s" begin="0s"/></path>'
f'<path d="{CH["ll_ep"]}" fill="none" stroke="#C2185B" stroke-width="6" stroke-linecap="round" pathLength="1" stroke-dasharray="1" stroke-dashoffset="0"><animate attributeName="stroke-dashoffset" from="1" to="0" dur="1.4s" begin="0s"/></path></svg>\n'
+ yt + xt +
'''<p class="axt" style="left:330px;top:512px">Risk the model gave her</p>
<div style="position:absolute;left:250px;top:80px;width:380px;display:flex;flex-direction:column;gap:12px">
<div class="key"><div class="sw rose"></div><p class="kt">She had an EP: −ln(risk)</p></div>
<div class="key"><div class="sw"></div><p class="kt">She had no EP: −ln(1 − risk)</p></div>
</div>
'''
f'<div class="ring fragment" data-fragment-index="1" style="left:{p90[0] - 16:.0f}px;top:{p90[1] - 16:.0f}px;width:32px;height:32px;background:#C2185B;border:4px solid #FCFDFF"></div>\n'
f'<p class="tag fragment" data-fragment-index="1" style="left:{p90[0] - 190:.0f}px;top:{p90[1] - 62:.0f}px">said 90% → 0.11</p>\n'
f'<div class="ring fragment" data-fragment-index="2" style="left:{p10[0] - 16:.0f}px;top:{p10[1] - 16:.0f}px;width:32px;height:32px;background:#C2185B;border:4px solid #FCFDFF"></div>\n'
f'<p class="tag fragment" data-fragment-index="2" style="left:{p10[0] + 20:.0f}px;top:{p10[1] - 64:.0f}px">said 10% → 2.30</p>\n'
'''</div>
<div class="why" style="gap:16px">
<div class="card a" style="--i:2"><p class="wt">1 · Training lowers it</p><p class="txt" style="font-size:24px">Batch by batch, every weight is nudged in the direction that lowers the average log-loss.</p></div>
<div class="card a" style="--i:3"><p class="wt">2 · It says when to stop</p><p class="txt" style="font-size:24px">Training stopped once the log-loss on held-back women had not improved for 15 epochs.</p></div>
<div class="card a" style="--i:4"><p class="wt">3 · It picks the tuning winner</p><p class="txt" style="font-size:24px">Each setting was scored by 3-fold cross-validated log-loss; the lowest won.</p></div>
<div class="band blue a" style="--i:5;margin-top:0;padding:18px 28px;gap:24px"><p class="bn" style="font-size:44px">0.29 → 0.061</p><p class="bt" style="font-size:24px">Guessing 8.5% for everyone, against the tuned MLP</p></div>
</div>
</div>
''' + tail('Log-loss is also called binary cross-entropy. Values: cross-validated log-loss on the 1,996 development women.',
'How do these networks learn? They need a score to improve, and that score is the log-loss. For each woman, take the probability the model gave to what really happened, and take minus its natural logarithm; then average over all women. The pink curve is for a woman who had an ectopic pregnancy. Click: if the model said 90%, her loss is only 0.11. Click: if it said 10%, her loss is 2.30, twenty times more. A confident mistake costs far more than a small one; at 1% it would cost 4.6. The blue curve is the same for a woman without an ectopic pregnancy. Training nudges every weight, batch by batch, to lower the average log-loss. In this study log-loss was used three times: to train the networks, to decide when to stop (early stopping, once the held-back log-loss had not improved for 15 epochs) and to pick the winning setting in tuning. Why not train on AUROC? Because AUROC only changes when two women swap places, so it gives no smooth signal to follow, and it ignores whether the percentages are right. For scale: a model that ignores the patient and says 8.5% to everyone scores 0.29; the tuned MLP scored 0.061.'))

# ---------------------------------------------------------------- 12 AUROC and calibration
def panel_plot(svg_inner, label, keys, frag_svg='', extra='', ytitle='', xtitle=''):
    yt = ''.join(f'<p class="axl" style="left:0;top:{50 + 340 - v * 340 - 16:.0f}px;width:78px;text-align:right">{lab}</p>\n' for v, lab in ((0, '0%'), (0.5, '50%'), (1, '100%')))
    xt = ''.join(f'<p class="axl" style="left:{94 + v * 340 - 40:.0f}px;top:398px;width:80px;text-align:center">{lab}</p>\n' for v, lab in ((0, '0%'), (0.5, '50%'), (1, '100%')))
    s = (f'<div class="plot">\n<svg style="position:absolute;left:84px;top:40px" xmlns="http://www.w3.org/2000/svg" width="360" height="360" viewBox="-10 -10 360 360" aria-label="{label}">'
         f'<g stroke="#DCE4EF" stroke-width="2"><path d="M 0 0 L 340 0 M 0 170 L 340 170 M 0 340 L 340 340 M 0 0 L 0 340 M 170 0 L 170 340 M 340 0 L 340 340"/></g>{svg_inner}</svg>\n')
    s += frag_svg + yt + xt + extra + f'<p class="axt" style="left:0;top:0">{ytitle}</p>\n<p class="axt" style="left:94px;top:432px">{xtitle}</p>\n'
    s += '<div style="position:absolute;left:470px;top:56px;width:290px;display:flex;flex-direction:column;gap:22px">\n' + keys + '</div>\n</div>\n'
    return s
roc_inner = (f'<path d="{CH["roc_all_area"]}" fill="#1565C0" fill-opacity="0.12"><animate attributeName="fill-opacity" from="0" to="0.12" dur="1.6s" begin="0s"/></path>'
             '<path d="M 0 340 L 340 0" stroke="#8A99AD" stroke-width="4" stroke-dasharray="10 9"/>'
             f'<path d="{CH["roc_all"]}" fill="none" stroke="#1565C0" stroke-width="6" stroke-linejoin="round" pathLength="1" stroke-dasharray="1" stroke-dashoffset="0"><animate attributeName="stroke-dashoffset" from="1" to="0" dur="1.3s" begin="0s"/></path>')
roc_frag = (f'<svg class="fragment" data-fragment-index="1" style="position:absolute;left:84px;top:40px" xmlns="http://www.w3.org/2000/svg" width="360" height="360" viewBox="-10 -10 360 360" aria-label="ROC curve for the 107 women with an inconclusive scan, lower than the curve for all women">'
            f'<path d="{CH["roc_inc"]}" fill="none" stroke="#C2185B" stroke-width="6" stroke-linejoin="round"/></svg>\n')
roc_keys = ('<div class="key"><div class="sw"></div><p class="kt">All 499 test women: <b>0.9925</b></p></div>\n'
            '<div class="key fragment" data-fragment-index="1"><div class="sw rose"></div><p class="kt">107 inconclusive scans: <b>0.909</b></p></div>\n'
            '<div class="key"><div class="sw grey"></div><p class="kt">Coin toss: 0.5</p></div>\n')
cx, cy = CH['cal_ex']['xy']
cal_inner = ('<path d="M 0 340 L 340 0" stroke="#0B2545" stroke-width="4" stroke-dasharray="10 9"/>'
             f'<path d="{CH["cal_lr"]}" fill="none" stroke="#1565C0" stroke-width="6" pathLength="1" stroke-dasharray="1" stroke-dashoffset="0"><animate attributeName="stroke-dashoffset" from="1" to="0" dur="1.3s" begin="0s"/></path>'
             f'<path d="{CH["cal_deep"]}" fill="none" stroke="#C2185B" stroke-width="6" pathLength="1" stroke-dasharray="1" stroke-dashoffset="0"><animate attributeName="stroke-dashoffset" from="1" to="0" dur="1.6s" begin="0s"/></path>')
cal_extra = (f'<div class="ring fragment" data-fragment-index="2" style="left:{84 + 10 + cx - 15:.0f}px;top:{40 + 10 + cy - 15:.0f}px;width:30px;height:30px;background:#C2185B;border:4px solid #FCFDFF"></div>\n'
             '')
cal_keys = ('<div class="key"><div class="sw dash"></div><p class="kt">Honest: slope 1</p></div>\n'
            '<div class="key"><div class="sw"></div><p class="kt">Logistic regression: slope 1.16, a little timid</p></div>\n'
            '<div class="key"><div class="sw rose"></div><p class="kt">Deep models: slope 0.70–0.77, too extreme</p></div>\n'
            '<div class="key fragment" data-fragment-index="2"><div class="sw rose" style="width:24px;height:24px;border-radius:50%"></div><p class="kt">At 90% said, about 84% truly have an EP</p></div>\n')
SLIDES['judge'] = (head('judge', 'How the models are judged', 'Good models rank well and give honest percentages') +
'''<div class="two">
<div class="panel a" style="--i:1">
<h3 class="h3">AUROC: ranking</h3>
<p class="small">Pick one woman with EP and one without. AUROC is the chance the model gives the woman with EP the higher risk.</p>
''' + panel_plot(roc_inner, 'Real ROC curve of logistic regression on the 499 test women: it rises almost straight up to catch most ectopic pregnancies with very few false alarms. A dashed diagonal marks a coin toss.', roc_keys, roc_frag, '', 'EPs caught', 'False alarms →') +
'''</div>
<div class="panel a" style="--i:2">
<h3 class="h3">Calibration: honest percentages</h3>
<p class="small">On the dashed diagonal, risks are honest: of women told 20%, about 20% have an EP.</p>
''' + panel_plot(cal_inner, 'Calibration curves against the diagonal: the deep-model curve is flatter than the diagonal (too extreme), the logistic regression curve slightly steeper (a little timid).', cal_keys, '', cal_extra, 'Share who had an EP', 'Risk the model gave →') +
'''</div>
</div>
''' + tail('Left: logistic regression, Phase 1 test set. Right: curves drawn from the Phase 1 calibration slopes, for illustration.',
'Two questions decide whether a risk model is good. Left: AUROC, the area under the ROC curve. Imagine picking one woman with an ectopic pregnancy and one without: AUROC is the chance that the model gives the first one the higher risk. 0.5 is a coin toss, the dashed diagonal; 1 is perfect. The curve shows, for every alarm threshold, the share of ectopic pregnancies caught (up) against the share of false alarms (across). This is the real curve of logistic regression on the 499 test women: AUROC 0.9925, almost a perfect corner. For example, an alarm at 50% risk caught 37 of the 42 ectopic pregnancies with 5 false alarms among 457 women. Click: on the 107 women with an inconclusive scan the curve sags, AUROC 0.909; that is the honest, hard test. Right: calibration. AUROC only checks the order; calibration checks whether the percentages are true. The calibration slope measures the tilt: 1 is honest, below 1 means too extreme. The deep models had slopes of 0.70 to 0.77. Click: when such a model says 90%, about 84% really have an ectopic pregnancy. Logistic regression had 1.16, slightly timid. The right-hand curves are drawn from those slopes as an illustration. A third check, observed over expected, compares the number of ectopic pregnancies that happened with the number the model predicted; 1 is right.'))

# ---------------------------------------------------------------- 13 Phase 1 AUROC
def X(v): return (v - 0.96) / 0.04 * 1000
def strip(lo, hi, v, col, lr=0.9925, anim=''):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="72" viewBox="0 0 1000 72" aria-label="AUROC {v} with 95% interval {lo} to {hi}">'
            '<path d="M 1 0 L 1 72 M 250 0 L 250 72 M 500 0 L 500 72 M 750 0 L 750 72 M 999 0 L 999 72" stroke="#DCE4EF" stroke-width="2"/>'
            f'<path d="M {X(lr):.1f} 0 L {X(lr):.1f} 72" stroke="#5A6B80" stroke-width="3" stroke-dasharray="8 7"/>'
            f'<path d="M {X(lo):.1f} 36 L {X(hi):.1f} 36" stroke="{col}" stroke-opacity="0.35" stroke-width="9" stroke-linecap="round"/>'
            f'<circle cx="{X(v):.1f}" cy="36" r="14" fill="{col}" stroke="#F5F8FC" stroke-width="3"/></svg>')
P1 = [('MLP', 0.9926, 0.9851, 0.9979, '#1565C0', '0.9926', ''), ('Logistic regression', 0.9925, 0.9854, 0.9979, '#5A6B80', '0.9925', 'lr'),
      ('DCN-V2', 0.9876, 0.9767, 0.9956, '#1565C0', '0.9876', ''), ('FT-Transformer', 0.9868, 0.9718, 0.9972, '#1565C0', '0.9868', ''),
      ('ResNet', 0.9838, 0.9690, 0.9950, '#C2185B', '0.9838 · worse', 'worse'), ('TabNet', 0.9837, 0.9670, 0.9947, '#C2185B', '0.9837 · worse', 'worse')]
rows = ''
for k, (name, v, lo, hi, col, lab, cls) in enumerate(P1):
    dl = 'dl lr' if cls == 'lr' else 'dl'
    dv = 'dv lr' if cls == 'lr' else 'dv'
    sty = ' style="color:#C2185B"' if cls == 'worse' else ''
    rows += f'<div class="drow al" style="--i:{k + 1}"><p class="{dl}">{name}</p>{strip(lo, hi, v, col)}<p class="{dv}"{sty}>{lab}</p></div>\n'
ticks = ''.join(f'<p class="tick" style="left:{x - 50}px">{t}</p>' for x, t in zip((0, 250, 500, 750, 1000), ('0.96', '0.97', '0.98', '0.99', '1.00')))
SLIDES['p1auroc'] = (head('p1auroc', 'Phase 1 results', 'No deep model beat logistic regression') +
'<div class="dot-rows">\n' + rows + '</div>\n<div class="ticks">' + ticks + '</div>\n' +
'''<p class="lead a" style="--i:7;margin-top:18px">Test AUROC on 499 women (42 with EP), with 95% bootstrap intervals; the dashed line is logistic regression. ResNet and TabNet were significantly worse; no deep model was significantly better.</p>
''' + tail('Phase 1 test set; tuned networks, seed 0; 95% intervals from 1,000 bootstrap resamples.', 'This is the main Phase 1 result. Each dot is the AUROC on the 499 test women; the bar around it is its 95% bootstrap interval, the range we would expect if we repeated the study; the dashed line marks logistic regression at 0.9925. The tuned MLP reached 0.9926, essentially a tie. DCN-V2 (0.9876), FT-Transformer (0.9868), ResNet (0.9838) and TabNet (0.9837) were lower. To test the differences I resampled the 499 women 1,000 times and compared each model with logistic regression on the same resamples: ResNet and TabNet were significantly worse, because their whole interval for the difference stayed below zero, and no deep model was significantly better. Why? With only four categorical inputs there are just 168 possible patients, and logistic regression already captures most of the signal. This agrees with a systematic review that found no performance benefit of machine learning over logistic regression for clinical prediction models.'))

# ---------------------------------------------------------------- 14 Phase 1 calibration and tuning
SLIDES['p1calib'] = (head('p1calib', 'Phase 1 results', 'Deep models were overconfident, and tuning did not help', 'c alt') +
'''<table class="tbl a" style="--i:1">
<tr><th style="width:28%">Model</th><th style="width:22%;text-align:right">AUROC, inconclusive scans</th><th style="width:20%;text-align:right">Calibration slope</th><th style="width:30%;text-align:right">Test AUROC, 3 seeds: default → tuned</th></tr>
<tr class="hlrow"><td>Logistic regression</td><td>0.909</td><td>1.16</td><td>not tuned</td></tr>
<tr><td>MLP</td><td>0.907</td><td>0.74</td><td>0.9919 → 0.9927</td></tr>
<tr><td>ResNet</td><td>0.858</td><td>0.74</td><td>0.9766, default kept</td></tr>
<tr><td>DCN-V2</td><td>0.917</td><td>0.70</td><td>0.9902 → 0.9909</td></tr>
<tr><td>FT-Transformer</td><td>0.823</td><td>0.77</td><td>0.9903 → 0.9880</td></tr>
<tr><td>TabNet</td><td>0.890</td><td>0.76</td><td>0.9909 → 0.9760</td></tr>
</table>
<p class="note a" style="--i:2;margin-top:28px">A calibration slope below 1 means the risks are too extreme. With only 170 ectopic pregnancies to learn from, most differences between settings are noise.</p>
''' + tail('Phase 1 test set, 499 women; inconclusive scans: 107 women, 11 with EP.', 'Three more findings from Phase 1. First, the hard cases: on the 107 test women with an inconclusive first scan, AUROC falls to about 0.82 to 0.92 for every model, and logistic regression, highlighted, is again among the best. With only 11 ectopic pregnancies in this group, the intervals are 0.15 to 0.37 wide, so no model can be ranked there. Second, calibration: every deep model had a calibration slope of about 0.70 to 0.77, which means its risks are too extreme, too close to 0 or 1; logistic regression was slightly underconfident at 1.16. Third, tuning: random search lowered the cross-validated log-loss for four architectures, but on the test set, averaged over three seeds, it raised AUROC only for the MLP and DCN-V2, by under 0.001, and lowered it for FT-Transformer and TabNet. For ResNet no setting beat the default. With 170 ectopic pregnancies for development, most differences between settings are noise, so the search partly fitted that noise.'))

# ---------------------------------------------------------------- 15 synthetic cohort
SLIDES['synth'] = (head('synth', 'Phase 2, simulated', 'No Afghan records yet, so I built a synthetic cohort') +
'''<div class="flow" style="gap:0;align-items:center">
<div style="display:flex;flex-direction:column;gap:24px;width:700px">
<div class="phase p1 a" style="--i:1"><p class="ph">Kabul history · Atta et al., 2021</p><p class="pt">457 women in Kabul maternity hospitals: 159 with ectopic pregnancy, 298 controls. A generator reproduces their history.</p></div>
<div class="phase p1 a" style="--i:2"><p class="ph">First-visit findings · Brazil</p><p class="pt">Risk factor, symptoms, scan and hCG copied from the 499 held-out Brazilian women with the same outcome.</p></div>
</div>
''' + ARROW.replace('--i:3', '--i:3') + '''<div class="phase p2 a" style="--i:4;flex:1"><p class="ph">Each synthetic Afghan woman</p><h3 class="h3">Outcome, Kabul history and first-visit findings, with her true risk known exactly</h3><p class="pt">All 24 published Kabul figures fall inside their 95% intervals. Two settings: 8.5% ectopic pregnancy, as in Brazil, and 15%, assumed.</p></div>
</div>
''' + tail('Sources: Atta et al., Research Square 2021 (preprint); Prentice and Pyke, Biometrika 1979; D’Orazio et al., Statistical Matching, 2006.',
'Phase 2 needs Afghan data, which I do not have yet, so I built a synthetic Afghan cohort. The history part comes from the Kabul case-control study by Atta and colleagues: 457 women in five Kabul maternity hospitals, 159 with ectopic pregnancy. My generator reproduces their published tables: all 24 published proportions, means and odds ratios fall inside their 95% confidence intervals. The first-visit findings are copied from the 499 held-out Brazilian women with the same outcome, so no Phase 1 model has seen them. The two blocks are linked only through the outcome, the standard assumption of statistical matching, and a previous ectopic pregnancy forces the risk factor to yes. Because I built the data, each woman’s true risk is known exactly: that gives a ceiling, the oracle, to judge every model against. Two settings: 8.5% ectopic pregnancy, the real Brazilian rate, and 15%, an assumed hospital where women arrive later and sicker; 15% was not measured anywhere. Every number from here on is simulated.'))

# ---------------------------------------------------------------- 16 Step A
SLIDES['stepa'] = (head('stepa', 'Phase 2, simulated', 'Step A: still good at ranking, but risks too low at 15% EP') +
'''<table class="tbl a" style="--i:1">
<tr><th style="width:31%">Phase 1 model, unchanged</th><th style="width:21%;text-align:right">AUROC</th><th style="width:24%;text-align:right">Observed / expected, 8.5% EP</th><th style="width:24%;text-align:right">Observed / expected, 15% EP</th></tr>
<tr class="hlrow"><td>Logistic regression</td><td>0.9925</td><td>0.97</td><td>1.10</td></tr>
<tr><td>MLP</td><td>0.9926</td><td>0.98</td><td>1.09</td></tr>
<tr><td>ResNet</td><td>0.9843</td><td>1.00</td><td>1.11</td></tr>
<tr><td>DCN-V2</td><td>0.9879</td><td>1.03</td><td>1.15</td></tr>
<tr><td>FT-Transformer</td><td>0.9874</td><td>1.07</td><td>1.17</td></tr>
<tr><td>TabNet</td><td>0.9840</td><td>0.91</td><td>1.04</td></tr>
</table>
<p class="note warn a" style="--i:2;margin-top:28px">Observed / expected above 1 means the model predicted too few ectopic pregnancies: at 15% EP, every model underestimated risk, by 4–17%.</p>
''' + tail('Synthetic Afghan test cohorts of 50,000 women each. Best possible AUROC with these four inputs: 0.998.',
'Step A asks: what happens if we take the Phase 1 models to an Afghan hospital and change nothing? On 50,000 synthetic Afghan women they still rank women well: AUROC is almost the same as in Brazil, against a best possible value of 0.998 with these inputs. The problem is calibration. The observed-to-expected ratio divides the number of ectopic pregnancies that really happened by the number the model predicted, the sum of its risks; it should be 1. At 8.5% ectopic pregnancy, as in Brazil, it is close to 1. In the 15% setting every model predicts too few: observed exceeded expected by 4 to 17%. So the risks a doctor would read off are too low. That is what recalibration with local records should fix: Step B.'))

# ---------------------------------------------------------------- 17 Step B
def sy(v): return 180 - (v - 1) * 300
XB = {50: 259, 100: 435, 200: 611, 500: 844, 1000: 1021}
mlp = {50: (0.739, 0.2408, 1.4915), 100: (0.889, 0.3204, 1.4066), 200: (0.952, 0.6067, 1.1887), 500: (0.982, 0.834, 1.102), 1000: (0.995, 0.887, 1.078)}
lrb = {50: 0.752, 100: 0.855, 200: 0.983, 500: 0.984, 1000: 1.004}
band = 'M ' + ' L '.join(f'{XB[n]} {sy(mlp[n][2]):.1f}' for n in XB) + ' L ' + ' L '.join(f'{XB[n]} {sy(mlp[n][1]):.1f}' for n in reversed(list(XB))) + ' Z'
mline = 'M ' + ' L '.join(f'{XB[n]} {sy(mlp[n][0]):.1f}' for n in XB)
lline = 'M ' + ' L '.join(f'{XB[n]} {sy(lrb[n]):.1f}' for n in XB)
mdots = ''.join(f'<circle cx="{XB[n]}" cy="{sy(mlp[n][0]):.1f}" r="9" fill="#1565C0"/>' for n in XB)
xl = ''.join(f'<p class="axl" style="left:{x + 60 - 60}px;top:436px;width:120px;text-align:center">{lab}</p>\n' for x, lab in ((70, 'Unchanged'), (259, '50'), (435, '100'), (611, '200'), (844, '500'), (1021, '1,000')))
yl = ''.join(f'<p class="axl" style="left:0;top:{sy(v) - 16:.0f}px;width:48px;text-align:right">{v:.1f}</p>\n' for v in (1.5, 1.0, 0.5))
SLIDES['stepb'] = (head('stepb', 'Phase 2, simulated', 'Step B: recalibration needs about 500 local records', 'c alt') +
'''<div style="display:grid;grid-template-columns:1180px minmax(0,1fr);gap:40px;align-items:start">
<div class="chartbox af" style="--i:1;width:1180px;height:520px">
<svg style="position:absolute;left:60px;top:0" xmlns="http://www.w3.org/2000/svg" width="1100" height="420" viewBox="0 0 1100 420" aria-label="Calibration slope of the MLP after recalibration with 50 to 1,000 local records, 15% setting. With 50 records the slope ranges from 0.24 to 1.49; with 500 records from 0.83 to 1.10; with 1,000 from 0.89 to 1.08. The mean approaches the ideal of 1, as does logistic regression.">'''
'<g stroke="#DCE4EF" stroke-width="2"><path d="M 0 30 L 1100 30 M 0 330 L 1100 330 M 160 0 L 160 420"/></g>'
f'<path d="{band}" fill="#90CAF9" fill-opacity="0.45"><animate attributeName="fill-opacity" from="0" to="0.45" dur="1.6s" begin="0s"/></path>'
'<path d="M 0 180 L 1100 180" stroke="#0B2545" stroke-width="3" stroke-dasharray="10 8"/>'
'<path d="M 844 0 L 844 420" stroke="#C2185B" stroke-width="4" stroke-dasharray="6 6"/>'
f'<path d="{lline}" fill="none" stroke="#8A99AD" stroke-width="5" pathLength="1" stroke-dasharray="1" stroke-dashoffset="0"><animate attributeName="stroke-dashoffset" from="1" to="0" dur="1.6s" begin="0s"/></path>'
f'<path d="{mline}" fill="none" stroke="#1565C0" stroke-width="6" pathLength="1" stroke-dasharray="1" stroke-dashoffset="0"><animate attributeName="stroke-dashoffset" from="1" to="0" dur="1.4s" begin="0s"/></path>'
f'{mdots}<circle cx="70" cy="{sy(0.748):.1f}" r="11" fill="#1565C0"/><circle cx="70" cy="{sy(1.205):.1f}" r="10" fill="#8A99AD"/></svg>\n'
+ yl + xl +
'''<p class="axt" style="left:330px;top:478px">Local records used to recalibrate (log scale)</p>
<p class="tag" style="left:924px;top:14px">500 records</p>
</div>
<div style="display:flex;flex-direction:column;gap:22px">
<div class="key a" style="--i:2"><div class="sw band"></div><p class="kt">MLP, 5th–95th percentile of 20 repeats</p></div>
<div class="key a" style="--i:3"><div class="sw"></div><p class="kt">MLP, mean</p></div>
<div class="key a" style="--i:4"><div class="sw grey"></div><p class="kt">Logistic regression, mean</p></div>
<div class="key a" style="--i:5"><div class="sw dash"></div><p class="kt">Ideal calibration slope of 1</p></div>
<p class="note a" style="--i:6">With 50–200 records the slope still swings widely. From 500 it settles: 0.83–1.10 for the MLP.</p>
</div>
</div>
''' + tail('Synthetic Afghan setting with 15% EP; 20 recalibrations at each size.',
'Step B recalibrates each Phase 1 model with a small number of local records. Recalibration keeps the model’s order of women and refits two numbers on the local data: one moves all risks up or down, the other stretches or squeezes them. I refitted on 50 to 1,000 local women, 20 times each, in the 15% setting. The chart shows the calibration slope, where 1 is ideal. The blue dot on the left is the unchanged MLP at 0.75; the grey dot is unchanged logistic regression at 1.21. With 50 records the recalibrated slope can land anywhere from 0.24 to 1.49: with too few records recalibration makes the model worse as often as better. The band narrows as the records grow; at 500 records the 5th to 95th percentile is 0.83 to 1.10, and all the models, logistic regression included, behave alike. So the practical message for Afghan hospitals is: collect about 500 local records, roughly 75 ectopic pregnancies at a 15% rate, before trusting a recalibrated model.'))

# ---------------------------------------------------------------- 18 transfer learning diagram
tarrows = ('<defs><marker id="tah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M 0 0 L 10 5 L 0 10 Z" fill="#0B2545"/></marker></defs>'
           '<g fill="none" stroke="#0B2545" stroke-width="5" marker-end="url(#tah)"><path d="M 334 115 L 422 115"/><path d="M 994 115 C 1046 115, 1046 196, 1084 204"/><path d="M 1174 220 L 1252 220"/></g>')
tbranch = ('<defs><marker id="tbh" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M 0 0 L 10 5 L 0 10 Z" fill="#C2185B"/></marker></defs>'
           '<g fill="none" stroke="#C2185B" stroke-width="5" stroke-dasharray="12 8" marker-end="url(#tbh)"><path d="M 334 335 L 422 335"/><path d="M 994 335 C 1046 335, 1046 246, 1084 238"/></g>')
SLIDES['transfer'] = (head('transfer', 'Phase 2, simulated', 'Step C: transfer learning reuses the Phase 1 network') +
'''<div class="tdiag">
<svg class="af" style="--i:2;position:absolute;left:0;top:0" xmlns="http://www.w3.org/2000/svg" width="1664" height="430" viewBox="0 0 1664 430" aria-label="Arrows: first-visit facts into the Phase 1 network, then to a plus node, then to the risk">''' + tarrows + '''</svg>
<svg class="fragment" data-fragment-index="1" style="position:absolute;left:0;top:0" xmlns="http://www.w3.org/2000/svg" width="1664" height="430" viewBox="0 0 1664 430" aria-label="Dashed arrows: history variables into the new branch, then to the plus node">''' + tbranch + '''</svg>
<div class="tbox a" style="--i:1;left:0;top:40px;width:334px;height:150px"><p class="tt">First-visit facts</p><p class="td">Risk factor, symptoms, scan, hCG</p></div>
<div class="tbox p1 a" style="--i:2;left:430px;top:20px;width:564px;height:190px"><p class="tt">Phase 1 network, trained in Brazil</p><p class="td">Keeps what it learned; fine-tuned slowly, at one tenth of its learning rate</p></div>
<div class="tbox fragment" data-fragment-index="1" style="left:0;top:250px;width:334px;height:170px"><p class="tt">Kabul history</p><p class="td">8 variables, such as age, past abortion, surgery and a previous EP</p></div>
<div class="tbox new fragment" data-fragment-index="1" style="left:430px;top:240px;width:564px;height:190px"><p class="tt">New history branch</p><p class="td">Embeddings → 32 units → 1 output. Starts at zero, so training begins exactly at the Phase 1 model</p></div>
<p class="plus ap" style="--i:3;left:1084px;top:175px">+</p>
<div class="tbox out a" style="--i:4;left:1260px;top:140px;width:404px;height:160px"><p class="tt">Risk of EP</p><p class="td">Phase 1 score plus the branch’s correction</p></div>
</div>
<div class="tcompare fragment" data-fragment-index="2">
<div class="card top" style="padding:22px 28px"><p class="h3" style="font-size:28px">Transfer</p><p class="txt">Start from the Phase 1 network and fine-tune it with the new branch on local records.</p></div>
<div class="card" style="padding:22px 28px;border-top:8px solid #8A99AD"><p class="h3" style="font-size:28px">From scratch</p><p class="txt">Same architecture and settings, random starting weights, local records only.</p></div>
</div>
''' + tail('Branch learning rate 0.001; Phase 1 part at one tenth of its tuned learning rate. The same design works for all five architectures.',
'Step C asks how to add new local variables, the Kabul history, when local records are few. Transfer learning keeps the whole Phase 1 network, which already knows how the four first-visit facts relate to ectopic pregnancy. Click: a small new branch reads the eight history variables: age, gravidity, parity, previous abortion, previous surgery, previous ectopic pregnancy, residence and occupation. Its output is added to the Phase 1 network’s score, the logit. The branch’s last layer starts at zero, so on day one the model is exactly the Phase 1 model and can only move on from there. During fine-tuning the old network moves slowly, at one tenth of its tuned learning rate, and the new branch learns faster, at 0.001. Click: the alternative, from scratch, trains the same architecture from random weights on the local records only. Think of an experienced doctor who moves to a new hospital: she learns its local patterns faster than a new graduate.'))

# ---------------------------------------------------------------- 19 Step C
C = [('TabNet', 0.9681, 0.9926, '+0.0245'), ('ResNet', 0.9778, 0.9953, '+0.0175'), ('DCN-V2', 0.9887, 0.9936, '+0.0049'),
     ('FT-Transformer', 0.9939, 0.9955, '+0.0016'), ('MLP', 0.9927, 0.9933, '+0.0006')]
def dumb(a, b):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="72" viewBox="0 0 1000 72" aria-label="From scratch {a}, transfer {b}">'
            '<path d="M 1 0 L 1 72 M 250 0 L 250 72 M 500 0 L 500 72 M 750 0 L 750 72 M 999 0 L 999 72" stroke="#DCE4EF" stroke-width="2"/>'
            f'<path d="M {X(0.9929):.1f} 0 L {X(0.9929):.1f} 72" stroke="#5A6B80" stroke-width="3" stroke-dasharray="8 7"/>'
            f'<path d="M {X(0.998):.1f} 0 L {X(0.998):.1f} 72" stroke="#0B2545" stroke-width="3" stroke-dasharray="2 7"/>'
            f'<path d="M {X(a):.1f} 36 L {X(b):.1f} 36" stroke="#1565C0" stroke-opacity="0.4" stroke-width="7"/>'
            f'<circle cx="{X(a):.1f}" cy="36" r="13" fill="#F5F8FC" stroke="#1565C0" stroke-width="4"/>'
            f'<circle cx="{X(b):.1f}" cy="36" r="14" fill="#1565C0"><animate attributeName="cx" from="{X(a):.1f}" to="{X(b):.1f}" dur="1.2s" begin="0s"/></circle></svg>')
crow = ''.join(f'<div class="drow al" style="--i:{k + 1}"><p class="dl">{n}</p>{dumb(a, b)}<p class="dv up">{g}</p></div>\n' for k, (n, a, b, g) in enumerate(C))
SLIDES['stepc'] = (head('stepc', 'Phase 2, simulated', 'Step C: transfer learning beat training from scratch', 'c alt') +
'''<div class="keys a" style="--i:1;margin-bottom:18px">
<div class="key"><div class="sw" style="width:28px;height:28px;border-radius:50%;background:#F5F8FC;border:4px solid #1565C0;box-sizing:border-box"></div><p class="kt">From scratch on 1,200 local records</p></div>
<div class="key"><div class="sw" style="width:28px;height:28px;border-radius:50%"></div><p class="kt">Transfer from the Phase 1 network</p></div>
<div class="key"><div class="sw grey"></div><p class="kt">Logistic regression, local (0.9929)</p></div>
<div class="key"><div class="sw dash"></div><p class="kt">Best possible (0.998)</p></div>
</div>
<div class="dot-rows">
''' + crow + '</div>\n<div class="ticks">' + ticks + '''</div>
<p class="lead a" style="--i:7;margin-top:14px">AUROC with 1,200 local records (about 100 with EP), mean of 3 repeats. At 5,000 records the gap mostly closes, and the Kabul history adds at most 0.004 AUROC on inconclusive scans.</p>
''' + tail('Synthetic Afghan test cohort with 8.5% EP, 50,000 women; local records drawn from a separate synthetic pool.', 'Step C retrains with local data, now including the Kabul history variables. With 1,200 local records, the planned Phase 2 sample size with about 100 ectopic pregnancies, I compared two ways to build each architecture: training from scratch on the local records (open circles) or transfer learning (filled circles), which slide from scratch to transfer as the slide arrives. Transfer won for all five architectures, by up to 0.0245 AUROC for TabNet and 0.0175 for ResNet, the two that are hardest to train on little data. Transfer models were also better calibrated. With 5,000 records the gap mostly closes. One honest caveat: the Kabul history factors carry little extra information, at most 0.004 AUROC on inconclusive scans even for the best possible model, so the gain comes mostly from adapting to the new setting, not from the new variables.'))

# ---------------------------------------------------------------- 20 demo
SLIDES['demo'] = (head('demo', 'Live demo', 'Let’s try the trained models on a patient') +
f'''<div class="demogrid">
<img class="shot ap" style="--i:1" src="{A['demo']}" alt="Screenshot of the live demo page: the woman’s risk factor, symptoms, first ultrasound and hCG are chosen on the left, and the six models’ predicted risks are shown on the right, 57.3% for the MLP and 50.2% for logistic regression">
<div>
<h3 class="h3 a" style="--i:2;margin-bottom:22px">Enter a woman’s four findings</h3>
<div class="dl2">
<div class="dli a" style="--i:3"><div class="dot"></div><p class="dt">The five networks run in the browser from their saved weights: 484,302 numbers, plus logistic regression.</p></div>
<div class="dli a" style="--i:4"><div class="dot"></div><p class="dt">Its Phase 2 section scores synthetic Afghan women against their true risk and reruns Step B live.</p></div>
<div class="dli a" style="--i:5"><div class="dot"></div><p class="dt">Works offline: EP_live_demo.html</p></div>
<div class="dli a" style="--i:6"><div class="dot"></div><p class="dt">For teaching, not for clinical use.</p></div>
</div>
</div>
</div>
''' + tail('', 'Now the live demo. Switch to EP_live_demo.html, which runs without internet. These are the real trained models: the page holds every weight of the five networks from my Colab run, plus the logistic regression, and computes each prediction in the browser; it reproduces the test results to four decimals. Suggested order: Clear ectopic signs (all models near 99%); Intrauterine pregnancy seen (all below 0.3%); Inconclusive scan with no risk factor (about 1 to 3%); Inconclusive scan with a risk factor (the models disagree, 36 to 73%: this grey zone is exactly where prediction is hard; 12 Brazilian women had these findings and 7 had an ectopic pregnancy). Then take a patient from the audience. Next, scroll to the Phase 2 section, which uses the synthetic Afghan cohorts. Click Scenario B, then Pick a random woman: compare her true risk, known because the data are synthetic, with each model’s risk from the four findings and with history. The whole-cohort table shows Step A (the unchanged models, against the best possible) and the Step C logistic regressions. Finally run Step B with 50 local records, then with 500: the 5th to 95th range of the calibration slope narrows from very wide to roughly 0.8 to 1.1. The five Step C deep models appear after loading phase2_models.json from the export notebook.'))

# ---------------------------------------------------------------- 21 limitations
LIM = [('Phase 2 is a simulation', 'Built from 499 Brazilian women and published Kabul figures, not from Afghan patients.'),
       ('One Brazilian hospital', 'Other hospitals may record findings differently.'),
       ('Few events', '42 ectopic pregnancies in the test set, 11 among inconclusive scans: wide intervals.'),
       ('Late Kabul controls', 'The Kabul controls were women at 28 weeks of pregnancy or more.'),
       ('A preprint', 'The Kabul study is not peer reviewed, and four printed values had to be corrected.'),
       ('Coarse inputs', 'Exact hCG values and ultrasound detail were not available as inputs.')]
lc = ''.join(f'<div class="card {"toprose" if k == 0 else "top"} a" style="--i:{k + 1};padding:26px 30px 28px"><h3 class="h3">{t}</h3><p class="txt">{d}</p></div>\n' for k, (t, d) in enumerate(LIM))
SLIDES['limits'] = (head('limits', 'Limitations', 'What this study cannot tell us yet') + '<div class="cards three">\n' + lc + '</div>\n' +
'<div class="band a" style="--i:7"><p class="bn">No Afghan patients</p><p class="bt">were studied: any clinical use needs validation on real Afghan records.</p></div>\n' +
tail('', 'Be clear about what the results cannot show. Phase 2 is a simulation: its findings repeat the patterns of 499 Brazilian women and the published Kabul figures, so it shows how the methods behave, not how they would perform on real Afghan patients. Phase 1 rests on one Brazilian hospital, with few events: 42 ectopic pregnancies in the test set and only 11 among the inconclusive scans, so the intervals are wide. In that dataset a sac or heartbeat outside the uterus also counted as proof of the diagnosis, which makes every AUROC look high. The Kabul controls were women at 28 weeks of pregnancy or more, not women presenting early, so their history may differ from that of early-pregnancy patients. The Kabul study is a preprint, and four of its printed values conflict with its own percentages and had to be corrected. And the inputs are coarse: hCG in three categories and a single ultrasound finding.'))

# ---------------------------------------------------------------- 22 conclusion
SLIDES['conclusion'] = ('''<section id="conclusion" class="accent" data-transition="fade">
<p class="eyebrow">Conclusion</p>
<h2 class="stmt">On four first-visit inputs, deep learning matched logistic regression but did not beat it.</h2>
<div class="answers">
<div class="ans a" style="--i:2"><p class="al3">Phase 1</p><p class="at">The tuned MLP tied logistic regression (AUROC 0.9926 against 0.9925); no deep model was better.</p></div>
<div class="ans a" style="--i:3"><p class="al3">Step A</p><p class="at">Unchanged, the models still rank well, but underestimate risk where ectopic pregnancy is commoner.</p></div>
<div class="ans a" style="--i:4"><p class="al3">Step B</p><p class="at">About 500 local records are needed before a recalibrated model can be trusted.</p></div>
<div class="ans a" style="--i:5"><p class="al3">Step C</p><p class="at">With 1,200 local records, transfer learning beat training from scratch for all five architectures.</p></div>
</div>
''' + tail('', 'To conclude. On the real Brazilian data, with four first-visit inputs, deep learning matched logistic regression but did not beat it: the tuned MLP tied it, and two architectures were significantly worse. The simulated Phase 2 turns this into a plan for Afghan hospitals: the Brazilian models rank women well even unchanged, but their risks need recalibration where ectopic pregnancy is more common; about 500 local records are needed for that; and when local data are few, transfer learning from the Phase 1 network beats training from scratch. Remember that Phase 2 is a simulation: it shows how the methods behave, not how they perform on Afghan patients.'))

# ---------------------------------------------------------------- 23 next steps
SLIDES['nextsteps'] = (head('nextsteps', 'Next steps', 'What Afghan hospitals need next') +
'''<div class="cards three">
<div class="card top a" style="--i:1"><p class="num" style="margin:0 0 18px">1</p><h3 class="h3">Collect local records</h3><p class="txt">At least 500 first-visit records with their outcomes, with ethics approval and partner hospitals.</p></div>
<div class="card top a" style="--i:2"><p class="num" style="margin:0 0 18px">2</p><h3 class="h3">Recalibrate, then transfer</h3><p class="txt">Recalibrate the Phase 1 model first; fine-tune it by transfer learning as records grow.</p></div>
<div class="card top a" style="--i:3"><p class="num" style="margin:0 0 18px">3</p><h3 class="h3">Record richer inputs</h3><p class="txt">Exact hCG values and their change, ultrasound detail and symptom timing: the history variables added little.</p></div>
</div>
<div class="band a" style="--i:4"><p class="bn">Then</p><p class="bt">validate the model on real Afghan patients before any clinical use, and check every number in this study on Afghan data.</p></div>
''' + tail('', 'What should happen next? First, collect local records: at least 500 first-visit records with their outcomes, which needs ethics approval and partner hospitals. Second, follow the order the simulation supports: recalibrate the Phase 1 model first, then fine-tune it by transfer learning as more records arrive. Third, record richer inputs than the Kabul history variables: exact hCG values and how they change over 48 hours, ultrasound detail and symptom timing, since the history added little. And finally, validate the model on real Afghan patients before it is used for any clinical decision.'))

# ---------------------------------------------------------------- 24 thanks
SLIDES['thanks'] = ('<section id="thanks" class="dark cover" data-transition="fade">\n' + sac_art('thx') +
'''<p class="eyebrow">Thank you</p>
<div class="rule af" style="--i:1"></div>
<h1 class="a" style="--i:1">Questions?</h1>
<p class="sub a" style="--i:2">Live demo: EP_live_demo.html, which runs offline in any browser</p>
<p class="by a" style="--i:3">Sameer Khaliqi</p>
<p class="aff a" style="--i:4">Code, results and paper: EP_deep_learning_project.zip</p>
''' + tail('', 'Thank the audience and the examiners and invite questions. Likely questions and short answers. Why not more inputs? The public data has only these four first-visit inputs. Why is the MLP tied with logistic regression? With four categorical inputs there are only 168 possible patients, and a main-effects model already captures nearly everything. Why are the AUROCs so high? In the Brazilian data a sac or heartbeat outside the uterus also counted as proof; the honest test is the inconclusive-scan group. What is log-loss and why use it? The average of minus the log of the probability given to what happened; it is smooth, so networks can learn from it, and it rewards honest percentages. Are the demo models real? Yes: the page carries every trained weight from the Colab run and reproduces the test results to four decimals. Is Phase 2 real Afghan evidence? No, it is a simulation that shows how the methods behave and how many local records are needed. Can the demo take Afghan data? It takes the synthetic Afghan cohorts, or any file with the same columns, and shows every model against the true risk; real Afghan records could be loaded the same way once they exist, though they have no known true risk.'))

# ---------------------------------------------------------------- 25 references
L1 = ['Atta N et al. Risk factors for ectopic pregnancy. Research Square 2021 (preprint).',
      'Savaris R. Ectopic pregnancy dataset. Harvard Dataverse 2021.',
      'Link CA et al. Fertil Steril 2023;119:78–86.',
      'Gorishniy Y et al. Deep learning for tabular data. NeurIPS 2021.',
      'He K et al. Deep residual learning. CVPR 2016.',
      'Wang R et al. DCN V2. The Web Conference 2021.',
      'Arik SÖ, Pfister T. TabNet. AAAI 2021.',
      'Christodoulou E et al. J Clin Epidemiol 2019;110:12–22.',
      'Grinsztajn L et al. Tabular data benchmark. NeurIPS 2022.',
      'Prentice RL, Pyke R. Biometrika 1979;66:403–411.',
      'D’Orazio M et al. Statistical matching. Wiley 2006.']
L2 = ['StatPearls. Ectopic pregnancy. 2026.',
      'Mullany K et al. Women’s Health 2023;19.',
      'Murray H et al. CMAJ 2005;173:905–912.',
      'Connolly A et al. Obstet Gynecol 2013;121:65–70.',
      'Wilcox AJ et al. N Engl J Med 1999;340:1796–1799.',
      'Murugan VA et al. Ultrasonography 2020;39:178–189.',
      'WHO et al. Trends in maternal mortality 2000 to 2023. 2025.']
SLIDES['refs'] = (head('refs', 'References', 'Sources and figure credits') +
'<div class="refs">\n<div class="refcol"><p class="rh">The study</p>\n' + ''.join(f'<p class="ref">{r}</p>\n' for r in L1) +
'</div>\n<div class="refcol"><p class="rh">Background</p>\n' + ''.join(f'<p class="ref">{r}</p>\n' for r in L2) +
'<div class="credits"><p class="rh">Figures, Wikimedia Commons</p><p class="ref">Uterus illustrations: BruceBlaus, CC BY-SA 4.0. Five-week scan: X. Compagnion and M. Häggström, CC BY-SA 3.0. Tubal ectopic scan: J. Heilman, CC BY-SA 3.0. Blob sign: M. Häggström, CC0. All cropped; rings, numbers and labels added.</p></div>\n'
'</div>\n</div>\n' +
tail('', 'The study sources are on the left: the Kabul case-control study, the Brazilian dataset and its paper, the five architectures, the review on machine learning against logistic regression, and the two methods behind the synthetic cohort. The background sources, cited on each slide, are on the right, with the credits for the medical figures and scans, which are used under their free licences.'))

ORDER = ['cover', 'normal', 'sac', 'ectopic', 'stakes', 'firstvisit', 'scan', 'question', 'data', 'models', 'learn', 'judge',
         'p1auroc', 'p1calib', 'synth', 'stepa', 'stepb', 'transfer', 'stepc', 'demo', 'limits', 'conclusion', 'nextsteps', 'thanks', 'refs']
assert set(ORDER) == set(SLIDES), set(ORDER) ^ set(SLIDES)
import re
from notes_v2 import NOTES
assert set(NOTES) == set(ORDER), set(NOTES) ^ set(ORDER)
for sid in ORDER:
    n = NOTES[sid]
    assert len(n) <= 4000 and '<' not in n and '&' not in n, sid
    SLIDES[sid], k = re.subn(r'<aside>.*?</aside>', lambda m: f'<aside>{n}</aside>', SLIDES[sid], flags=re.S)
    assert k == 1, sid
for sid in ORDER:
    (ROOT / 'slides' / f'{sid}.html').write_text(SLIDES[sid])
deck = json.loads((ROOT / 'deck.json').read_text())
deck['order'] = ORDER
deck['sections'] = {
    's1': {'description': 'Title', 'start': 'cover'},
    's2': {'description': 'Background: normal and ectopic pregnancy, the gestational sac on ultrasound, why it matters and what the first visit shows', 'start': 'normal'},
    's3': {'description': 'The study: question, data, the five architectures, and how the models learn and are judged', 'start': 'question'},
    's4': {'description': 'Phase 1 results on the 499 held-out Brazilian women', 'start': 'p1auroc'},
    's5': {'description': 'Phase 2, simulated on a synthetic Afghan cohort', 'start': 'synth'},
    's6': {'description': 'Live demo, limitations, conclusions and references', 'start': 'demo'}}
deck['faces'] = {'montserrat': {'family': 'Montserrat', 'href': 'https://fonts.googleapis.com/css2?family=Montserrat:wght@500..800&display=swap'},
                 'open-sans': {'family': 'Open Sans', 'href': 'https://fonts.googleapis.com/css2?family=Open+Sans:wght@400;600;700&display=swap'}}
(ROOT / 'deck.json').write_text(json.dumps(deck, ensure_ascii=False, indent=1))
for sid in ORDER:
    t = SLIDES[sid]
    print(f'{sid:11s} {len(t.encode()):6d} bytes  svg max {max([len(x) for x in t.split("<svg")[1:]] or [0]):6d}')
