"""Rebuild SUMMARY.pdf from SUMMARY.md. Needs Google Chrome and: pip install markdown"""
import markdown, subprocess, base64, os, tempfile
os.chdir(os.path.dirname(os.path.abspath(__file__))); T = tempfile.mkdtemp()
t = open('SUMMARY.md').read(); im = lambda n: 'data:image/png;base64,' + base64.b64encode(open(n, 'rb').read()).decode()
W = {'figures/1_nanosurf_scores.png': 78, 'figures/18_faint_examples.png': 36, 'figures/15_other_labs.png': 34}          # width in % of the page
h = markdown.markdown(t, extensions=['tables', 'sane_lists'])
for n, w in W.items(): h = h.replace(f'src="{n}"', f'src="{im(n)}" style="width:{w}%"')
css='''@page{size:A4;margin:9mm 13mm}body{font:8.1pt/1.25 Helvetica,Arial;color:#191919}h1{font-size:14pt;margin:0 0 3pt}h2{font-size:10pt;margin:7pt 0 2pt;break-after:avoid}p{margin:2pt 0 3pt}ul,ol{margin:2pt 0;padding-left:13pt}li{margin:1pt 0}table{border-collapse:collapse;margin:3pt 0;width:100%}td,th{border-bottom:.5pt solid #ddd;padding:1.4pt 5pt;text-align:left}tr{break-inside:avoid}figure{margin:5pt 0;break-inside:avoid}figcaption{font-size:7.6pt;color:#666}img{display:block;margin:2pt auto}p>em{color:#555;font-style:normal;font-size:7.6pt}code{font-size:8pt;background:#eef;padding:0 2pt}a{color:#257de0;text-decoration:none}h3{font-size:8.6pt;margin:4pt 0 1pt;break-after:avoid}h2#references+p,h2:last-of-type+p{font-size:7pt;line-height:1.25}'''
p=T+'/sum.html'; open(p,'w').write(f'<!doctype html><meta charset=utf-8><title>AFM scan quality</title><style>{css}</style>{h}')
subprocess.run(['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome','--headless=new','--disable-gpu','--no-pdf-header-footer','--user-data-dir='+T+'/chr','--print-to-pdf='+os.path.abspath('SUMMARY.pdf'),'file://'+p],stderr=subprocess.DEVNULL,timeout=90)
print('SUMMARY.pdf rebuilt')
