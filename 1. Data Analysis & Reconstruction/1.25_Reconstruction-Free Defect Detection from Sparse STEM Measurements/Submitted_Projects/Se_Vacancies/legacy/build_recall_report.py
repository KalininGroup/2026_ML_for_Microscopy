"""Write a provisional recall comparison in actual Times New Roman, 12 pt."""
import html
import json
import os
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, PageBreak
import pymupdf

root=Path(__file__).resolve().parent
out=root/'deliverables'; out.mkdir(exist_ok=True)
summary=json.loads((root/'results/recall_comparison/summary.json').read_text())
calibration=json.loads((root/'recall_calibration.json').read_text())
verification=json.loads((root/'results/recall_comparison/verification.json').read_text())
assert verification['status']=='PASS'
fonts=Path(os.environ.get('TNR_FONT_DIR','C:/Windows/Fonts'))
pdfmetrics.registerFont(TTFont('TNR12',str(fonts/'times.ttf')))
pdfmetrics.registerFont(TTFont('TNR12Bold',str(fonts/'timesbd.ttf')))
normal=ParagraphStyle('body',fontName='TNR12',fontSize=12,leading=14,spaceAfter=7)
heading=ParagraphStyle('heading',parent=normal,fontName='TNR12Bold',spaceBefore=5)
names={'current_direct':'Current direct','sparse_consensus_rescue':'Sparse rescue','harmonic_baseline':'Harmonic'}
roles={'development':'Development: frames 1-3','expanded':'Previous diagnostics: frames 6-25','fresh':'Fresh diagnostics: frames 26-35'}
passed=all(r['precision_not_lower_than_current'] for r in summary if r['method']=='sparse_consensus_rescue' and r['role']!='development')
decision='The frozen candidate preserves or improves aggregate precision and raises recall in both diagnostic groups.' if passed else 'The frozen candidate does not preserve aggregate precision in both diagnostic groups. Keep the previous detector as the default; report this attempt as exploratory.'
sections=[
('Sparse WSe2 detection: additive recall study','Sakibul Islam Sazzad | Challenge 1.25 | Provisional CPU results'),
('Question and decision',decision+' These are descriptive file-level diagnostics, not an official test or evidence of independent-acquisition generalization.'),
('Matched protocol','All methods use exactly 212,992 measured pixels per 1024 x 1024 image (20.3125%), from the same saved block-8, seed-125 mask. Current direct threshold is 3.5; harmonic threshold is 3.0, both retained from the previous development calibration. One-to-one center matching uses a 5-pixel tolerance and 8-pixel suppression.'),
('Development-only rule','Keep every existing direct prediction. Add only lattice-site candidates more than 8 pixels from the core, with measured-residual scores at sigma 2, 2.5 and 3 pixels of at least 1.5, 3.6 and 3.7. Rank additions by the sum of the two broad scores; apply suppression. The 280-trial development search required at least 10 extra true positives, at least 95% marginal precision and no aggregate precision loss. Single-scale rescue failed this constraint. No diagnostic labels were used for selection.'),
]
story=[]; web=['<!doctype html><meta charset="utf-8"><title>Provisional recall comparison</title><style>body,p,h1,h2,table,td,th{font-family:"Times New Roman";font-size:12pt;line-height:1.2}body{max-width:950px;margin:36px auto}table{border-collapse:collapse}td,th{padding:6px;border:1px solid #aaa}h2{font-weight:bold}</style>']
for title,text in sections:
    story += [Paragraph(title,heading),Paragraph(html.escape(text),normal)]
    web += ['<h2>'+html.escape(title)+'</h2><p>'+html.escape(text)+'</p>']
for role in ['expanded','fresh']:
    story.append(Paragraph(roles[role],heading))
    data=[['Method','TP / FP / FN','Precision','Recall','Error px']]
    for r in summary:
        if r['role']==role:
            data.append([names[r['method']],f"{r['tp']} / {r['fp']} / {r['fn']}",f"{100*r['precision']:.2f}%",f"{100*r['recall']:.2f}%",f"{r['localization_error_px']:.3f}"])
    table=Table(data,colWidths=[104,132,83,75,70])
    table.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'TNR12'),('FONTNAME',(0,0),(-1,0),'TNR12Bold'),('FONTSIZE',(0,0),(-1,-1),12),('LEADING',(0,0),(-1,-1),14),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e0ecec')),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
    story += [table,Spacer(1,5)]
    web += ['<h2>'+roles[role]+'</h2><table>']
    for row in data: web.append('<tr>'+''.join('<td>'+html.escape(c)+'</td>' for c in row)+'</tr>')
    web.append('</table>')
story.append(PageBreak())
tail=[
('What improved and what can fail','The core score at a narrow spatial scale can miss broader intensity deficits. Consensus at two broader scales offers a conservative rescue, but lattice background errors, strain, edge contrast and poorly supported measurements can still cause misses or false positives. Scores are heuristic, not calibrated defect probabilities. Development selection over 280 rules risks overfitting; aggregate precision preservation is not a per-image or statistical guarantee.'),
('Stronger reconstruction comparator','Harmonic reconstruction completes intensity residuals around the same measured-only periodic background, using four-neighbor averaging with measured values restored each iteration (maximum 250 iterations; tolerance 1e-5). The completed actual image is scored at the same lattice sites. It is an iterative comparator, not FSHNet. No reference source or weights enter inference.'),
('Verification and data scope','Verified 105 official source files against the pinned dataset listing; 35 image files are byte-distinct. Independent maximum-cardinality matching checks all 99 metric rows. Additive core preservation, identical observation hashes and bitwise invariance to unmeasured-pixel randomization are checked. Frames 4-5 remain an earlier checkpoint. No tiling or invented acquisition IDs are used. Byte-distinct files may still share acquisitions.'),
('Labels and unresolved settings','Author documentation describes background and two defect-related segmentation classes. Exact chemical meanings of the two non-background colors are unresolved; scoring uses the supplied class-0 box centers. Official sampling masks, grouped experimental splits and physical pixel calibration remain unavailable. This study uses a clearly labeled provisional mask. Recall improvements at this one budget do not establish gains at lower budgets.'),
('Runtime and reproducibility','Single-run CPU timings are saved in local models.json files. Multiscale feature time includes common fitting; fresh-frame totals also include harmonic reconstruction, while cached prior-frame totals do not. These totals are not a fair method-speed comparison. No speedup or real-time claim is made. Fetch data with ./fetch_data.ps1 -Recall, then ./complete_recall.ps1 -Recompute. The cleared recall_project.ipynb runs the same entry point and verification; local executed outputs remain private.'),
('Sources and publication','Images: gary23ai/EMSeek, revision 8f4a987c78af743098459e5d467f2c1b5f5c11b3, atomic_defects/WSe2. Author dataset: doi:10.5281/zenodo.18340509; Chen, Yuan and You, doi:10.1126/sciadv.aed0583. Sampling geometry reference: icthrm/Sparse-Sampling-Reconstruction (ICCV 2021); independently implemented. The public repository contains original code, cleared notebooks and written reports only. No raw/derived pixel images, masks or result arrays are uploaded. No outreach or challenge submission is performed.'),
]
for title,text in tail:
    story += [Paragraph(title,heading),Paragraph(html.escape(text),normal)]
    web += ['<h2>'+html.escape(title)+'</h2><p>'+html.escape(text)+'</p>']
path=out/'recall-report.pdf'
SimpleDocTemplate(str(path),pagesize=letter,leftMargin=36,rightMargin=36,topMargin=28,bottomMargin=28).build(story)
pdf=pymupdf.open(path)
assert len(pdf)==2, f'{len(pdf)} pages; shorten text, retain 12 pt'
spans=0
for number,page in enumerate(pdf):
    assert not page.get_images(full=True)
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines',[]):
            for span in line['spans']:
                if span['text'].strip():
                    assert abs(span['size']-12)<.02 and 'TimesNewRoman' in span['font']
                    spans+=1
    (out/'previews').mkdir(exist_ok=True)
    page.get_pixmap(matrix=pymupdf.Matrix(1.2,1.2)).save(out/'previews'/f'recall-report-page-{number+1}.png')
(out/'recall-report.html').write_text('\n'.join(web),encoding='utf-8')
(out/'recall-font-verification.json').write_text(json.dumps(dict(pages=len(pdf),font='Times New Roman',size_pt=12,verified_spans=spans),indent=2))
(out/'project-summary.pdf').write_bytes(path.read_bytes())
print(decision)
print(f'Wrote {path}: {len(pdf)} pages, {spans} Times New Roman 12 pt spans')
