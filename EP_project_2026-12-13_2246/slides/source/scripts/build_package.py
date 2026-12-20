"""Builds the offline slides page, the slides PDF and the speaker notes for the zip."""
import base64, html, json, pathlib, re, subprocess, sys
from fontTools import subset
ROOT = pathlib.Path('/home/claude/work/slides/project')
OUT = pathlib.Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
assets = json.load(open('/home/claude/work/fig_data/assets.json'))
deck = json.loads((ROOT / 'deck.json').read_text())
order = deck['order']
css = (ROOT / 'deck.css').read_text()
slides = [(ROOT / 'slides' / f'{i}.html').read_text() for i in order]

def text_of(h):
    return html.unescape(re.sub(r'<[^>]+>', ' ', h))

# ---------- speaker notes
notes_md = ['# Speaker notes: Deep learning for ectopic pregnancy prediction', '', 'Sameer Khaliqi · 25 slides. The same notes are inside the deck.', '']
for k, (sid, s) in enumerate(zip(order, slides), 1):
    title = re.search(r'<h[12][^>]*>(.*?)</h[12]>', s, re.S)
    title = re.sub(r'\s+', ' ', text_of(title.group(1))).strip() if title else sid
    note = re.search(r'<aside>(.*?)</aside>', s, re.S)
    notes_md += [f'## {k}. {title}', '', html.unescape(note.group(1)).strip() if note else '', '']
(OUT / 'EP_speaker_notes.md').write_text('\n'.join(notes_md))

# ---------- fonts: subset to the characters the deck uses
chars = set(text_of(''.join(slides))) | set(chr(c) for c in range(32, 127)) | set('’“”–—→·×−≥≤…')
fonts = {}
for fam, path, axis in (('Montserrat', '/usr/share/fonts/truetype/google-fonts/ofl/montserrat/Montserrat[wght].ttf', '500 800'),
                        ('Open Sans', '/usr/share/fonts/truetype/google-fonts/ofl/opensans/OpenSans[wdth,wght].ttf', '400 700')):
    opts = subset.Options(); opts.layout_features = ['*']; opts.flavor = 'woff'
    f = subset.load_font(path, opts)
    sub = subset.Subsetter(opts); sub.populate(text=''.join(sorted(chars))); sub.subset(f)
    tmp = OUT / f'_{fam.replace(" ", "")}.woff'
    subset.save_font(f, str(tmp), opts)
    fonts[fam] = (base64.b64encode(tmp.read_bytes()).decode(), axis)
    print(fam, tmp.stat().st_size, 'bytes')
    tmp.unlink()
face_css = ''.join(f"@font-face{{font-family:'{fam}';src:url(data:font/woff;base64,{b64}) format('woff');font-weight:{ax};font-style:normal}}\n" for fam, (b64, ax) in fonts.items())


ICONS = {
 'Warning': '<path d="M12 3 L22 20 H2 Z"/><path d="M12 9 V14"/><circle cx="12" cy="17.2" r="0.6"/>',
 'Activity': '<path d="M2 12 H6 L9 4 L15 20 L18 12 H22"/>',
 'Search': '<circle cx="10.5" cy="10.5" r="6.5"/><path d="M15.5 15.5 L21 21"/>',
 'Chart': '<path d="M3 21 H21"/><path d="M6 18 V11 M11.5 18 V5 M17 18 V13" stroke-width="3"/>',
}
def icons(h):
    return re.sub(r'<x-icon name="(\w+)"></x-icon>', lambda m: '<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="#1565C0" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + ICONS[m.group(1)] + '</svg>', h)

def inline_images(h):
    def rep(m):
        p = assets[m.group(1)]
        return 'src="data:image/png;base64,' + base64.b64encode(open(p, 'rb').read()).decode() + '"'
    return re.sub(r'src="/_blob/([0-9a-f]+)"', rep, h)

base_css = """*{margin:0}
h1{font-size:96px;font-weight:600}h2{font-size:64px;font-weight:600}h3{font-size:44px;font-weight:600}
p,li,h1,h2,h3,td,th{overflow-wrap:break-word}
table{width:100%;border-collapse:separate;border-spacing:0;border:solid #0003;border-width:2px 0 0 2px}
th,td{padding:.35em .6em;text-align:left;border:solid #0003;border-width:0 2px 2px 0}
x-shape,x-icon,x-embed{display:block}
aside{display:none!important}
"""

# ---------- offline presenter page
num_slides = []
for k, s in enumerate(slides, 1):
    num_slides.append(re.sub(r'<section ', f'<section data-num="{k}" ', icons(inline_images(s)), count=1))
viewer_css = """html,body{margin:0;height:100%;background:#071A31;overflow:hidden;font:32px/1.2 sans-serif}
#stage{position:absolute;left:50%;top:50%;width:1920px;height:1080px}
#stage>section{display:none;position:absolute;left:0;top:0;width:1920px;height:1080px;overflow:hidden;box-sizing:border-box;isolation:isolate}
#stage>section.active{display:block}
#stage>section.cover.active,#stage>section.accent.active{display:flex}
#stage>section.c::after{content:attr(data-num)}
#bar{position:fixed;left:0;right:0;bottom:0;display:flex;justify-content:space-between;align-items:center;padding:6px 14px;font:13px/1.2 Arial,sans-serif;color:#9FB3CC;background:rgba(7,26,49,.0);opacity:0;transition:opacity .3s}
body:hover #bar{opacity:1}
#notes{position:fixed;left:3%;right:3%;bottom:44px;max-height:38%;overflow:auto;background:rgba(7,26,49,.94);color:#E8EEF7;font:18px/1.45 Arial,sans-serif;padding:16px 20px;border-radius:10px;display:none;white-space:pre-wrap}
body.shownotes #notes{display:block}
"""
script = r"""
(function(){
var slides=[].slice.call(document.querySelectorAll('#stage>section'));
var groups=slides.map(function(s){
  var fr=[].slice.call(s.querySelectorAll('.fragment')), map={}, keys=[], g=[];
  fr.forEach(function(f){var k=f.getAttribute('data-fragment-index'); if(k===null){g.push([f]);return;} if(!map[k]){map[k]=[];keys.push(+k);} map[k].push(f);});
  keys.sort(function(a,b){return a-b;});
  return keys.map(function(k){return map[k];}).concat(g);
});
var step=slides.map(function(){return 0;}), cur=0;
function apply(i){groups[i].forEach(function(grp,k){grp.forEach(function(f){f.classList.toggle('visible',k<step[i]);f.classList.toggle('current-fragment',k===step[i]-1);});});}
function show(i){
  slides.forEach(function(s,k){s.classList.toggle('active',k===i);});
  cur=i; apply(i);
  [].forEach.call(slides[i].querySelectorAll('svg'),function(s){try{s.setCurrentTime(0);}catch(e){}});
  document.getElementById('pg').textContent=(i+1)+' / '+slides.length;
  var a=slides[i].querySelector('aside'); document.getElementById('notes').textContent=a?a.textContent:'';
  history.replaceState(null,'','#'+(i+1));
}
function next(){if(step[cur]<groups[cur].length){step[cur]++;apply(cur);}else if(cur<slides.length-1){show(cur+1);}}
function prev(){if(step[cur]>0){step[cur]--;apply(cur);}else if(cur>0){show(cur-1);}}
document.addEventListener('keydown',function(e){
  var k=e.key;
  if(k==='ArrowRight'||k==='PageDown'||k===' '||k==='Enter'||k==='ArrowDown'){e.preventDefault();next();}
  else if(k==='ArrowLeft'||k==='PageUp'||k==='Backspace'||k==='ArrowUp'){e.preventDefault();prev();}
  else if(k==='Home'){show(0);}else if(k==='End'){show(slides.length-1);}
  else if(k==='n'||k==='N'){document.body.classList.toggle('shownotes');}
  else if(k==='f'||k==='F'){if(document.documentElement.requestFullscreen)document.documentElement.requestFullscreen();}
});
document.getElementById('stage').addEventListener('click',function(e){if(e.clientX>window.innerWidth*0.3)next();else prev();});
function fit(){var s=Math.min(window.innerWidth/1920,window.innerHeight/1080);document.getElementById('stage').style.transform='translate(-50%,-50%) scale('+s+')';}
window.addEventListener('resize',fit); fit();
var h=parseInt(location.hash.slice(1),10); show(h>0&&h<=slides.length?h-1:0);
})();
"""
page = ('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Deep learning for ectopic pregnancy prediction · slides</title>\n<style>\n' + face_css + base_css + css + '\n' + viewer_css + '</style></head>\n<body>\n<div id="stage">\n'
        + '\n'.join(num_slides) + '</div>\n<div id="notes"></div>\n<div id="bar"><span>→ or click: next step · ← back · N: speaker notes · F: full screen</span><span id="pg"></span></div>\n<script>' + script + '</script>\n</body></html>\n')
(OUT / 'EP_slides_offline.html').write_text(page)
print('offline page', len(page.encode()) // 1024, 'KB')

# ---------- print page for the PDF: every reveal step shown, animations at their end
print_slides = []
for k, s in enumerate(slides, 1):
    s = re.sub(r'class="([^"]*\bfragment\b[^"]*)"', lambda m: f'class="{m.group(1)} visible"', s)
    s = re.sub(r'<animate\b[^>]*/>', '', s)
    s = re.sub(r'<section ', f'<section data-num="{k}" ', icons(inline_images(s)), count=1)
    print_slides.append(s)
print_css = """@page{size:1920px 1080px;margin:0}
html,body{margin:0;padding:0;font:32px/1.2 sans-serif}
body>section{width:1920px;height:1080px;overflow:hidden;box-sizing:border-box;position:relative;isolation:isolate;break-after:page;page-break-after:always}
section.c::after{content:attr(data-num)}
*{animation:none!important;transition:none!important}
"""
pp = ('<!DOCTYPE html><html><head><meta charset="utf-8"><style>' + face_css + base_css + css + '\n' + print_css + '</style></head><body>'
      + '\n'.join(print_slides) + '</body></html>')
(OUT / '_print.html').write_text(pp)
