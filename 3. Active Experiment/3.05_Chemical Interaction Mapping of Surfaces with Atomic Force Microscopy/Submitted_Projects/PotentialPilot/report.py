"""doc-forge pipeline for the A4 paper. Uses a private Word instance for PDF export."""
import os
import re
import sys
import shutil
from pathlib import Path
root=Path(os.environ.get('DOCFORGE_HOME','D:/work/doc-forge'))
if (root/'src').exists():
    sys.path.insert(0,str(root/'src'))
from docforge.pipeline import ArtifactRef, PipelineRunner, PipelineSpec, Registry, StageResult
from docx import Document
from docx.shared import Mm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
import fitz


names=['schematic','energy','budget','stress']
files={k:k+'.png' for k in names}
files.update(word='PotentialPilot.docx',pdf='PotentialPilot.pdf')


def manuscript(ctx):
    doc=Document()
    doc.core_properties.author='Ming-Yu Guo'
    doc.core_properties.title='PotentialPilot: FM-AFM on CoPc/Au(111)'
    sec=doc.sections[0]
    sec.page_width,sec.page_height=Mm(210),Mm(297)
    sec.left_margin=sec.right_margin=Mm(13)
    sec.top_margin=sec.bottom_margin=Mm(14)
    normal=doc.styles['Normal']
    normal.font.name = 'Times New Roman'
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = Pt(12.2)
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    page = OxmlElement('w:fldSimple')
    page.set(qn('w:instr'), 'PAGE')
    footer._p.append(page)
    variables = re.compile(r'Δf|(?<![A-Za-z])[IUWFxyz](?![A-Za-z])|\s*\[\d+\]')
    def text(s, heading=False, break_page=False, title=False, byline=False, caption=False):
        p = doc.add_paragraph()
        p.paragraph_format.page_break_before = break_page
        if heading or title:
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(4)
        if title or byline:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if title:
            p.paragraph_format.line_spacing = Pt(17)
        spans = []
        offset = 0
        if caption:
            prefix = re.match(r'Figure \d+\. ', s)
            if prefix:
                spans.append((prefix.group(), False))
                offset = prefix.end()
        bibliography = s.startswith('[')
        for match in variables.finditer(s):
            value=match.group()
            if bibliography and value.lstrip().startswith('['):
                continue
            spans.append((s[offset:match.start()], False))
            if value=='Δf':
                spans.extend([('Δ',False),('f',True)])
            elif value.lstrip().startswith('['):
                spans.append((value.strip()[1:-1], 'cite'))
            else:
                spans.append((value, True))
            offset = match.end()
        spans.append((s[offset:], False))
        for value, italic in spans:
            if not value:
                continue
            r = p.add_run(value)
            r.italic = italic is True
            if italic=='cite':
                r.font.superscript=True
            r.bold = heading or title or (caption and bool(re.fullmatch(r'Figure \d+\. ', value)))
            r.font.size = Pt(16 if title else 11 if heading else 9.5 if caption else 10.5)
    def pic(k):
        p=doc.add_paragraph()
        p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing=1.
        p.add_run().add_picture(str(ctx.output_path(files[k])),width=Mm(176 if k in ('energy','schematic') else 184))
    text('PotentialPilot: recovering 3D interaction maps from fast FM-AFM scans',title=True)
    text('Ming-Yu Guo | Sun Yat-sen University',byline=True)
    text('Microscopy Hackathon 3 · Challenge 3.5',byline=True)
    text('Abstract',True)
    text('Fast frequency-modulation atomic force microscopy (FM-AFM) trades scan time against distortion from feedback lag and drift. In a simulation driven by measured cobalt phthalocyanine on Au(111) data, PotentialPilot combines phase and drive, refines the scan locally, and registers a short return scan. At the same simulated acquisition time (54.72 s), its local interaction-energy error was 0.514 meV versus 2.173 meV for fast raster. Separate controls identify phase correction as the main contributor in clean scans and registration as important under severe drift.')
    text('Introduction',True)
    text('A force-map reconstruction begins with the frequency shift Δf, which reflects the tip–sample interaction. Short dwells can leave the phase-locked loop responding to the previous position [1]. Longer dwells reduce this bias but consume the same time at smooth and sharply varying positions. We used an experimental CoPc/Au(111) frequency-shift volume [2] and a TipVoxel-based simulator [3] to separate feedback lag, sampling allocation and drift.')
    pic('schematic')
    text('Figure 1. PotentialPilot measurement geometry. The exploded planes show measured equilibrium Δf at three relative heights [2], with contrast scaled separately. Plane spacing is proportional to relative height; the apparatus, substrate and sampling geometry are illustrative.',caption=True)
    text('Results',True)
    text('The two-state Kalman observer corrects phase lag before the feedback loop settles. A coarse grid with phase correction already reduced the local error to 0.541 meV. The full controller reached 0.514 meV at the same 54.72 s with 4,364 commands, versus 4,392 for fast raster. The central feature is recovered while the streaks visible in the fast raster are reduced (Figure 2).')
    pic('energy')
    text('Figure 2. Local interaction energy W at z = 0 Å. The reference and reconstructions share one colour scale; absolute error is shown separately. The error metric pools 48 × 48 sites across 21 heights.',caption=True)
    text('Results (continued)',True,True)
    text('A 0.252 s stationary probe selects a 12, 16 or 25 ms dwell. High-curvature cells receive additional samples, and a short near-surface revisit constrains three-axis drift [4]. After subtracting the Au background, we use Sader–Jarvis inversion [5]. We score local energy W after subtracting the tangent at 4 Å: W(z) = U(z) − U(4 Å) − (4 Å − z) F(4 Å). This measures the near-surface shape; the error in integrated Au-relative energy U still lies near 10 meV in the clean comparison.')
    pic('budget')
    text('Figure 3. Acquisition time versus local and integrated energy error. At 27.07 s, PotentialPilot reaches 0.620 meV in W, versus 0.986 meV for slow raster at 155.16 s. The simulation charges dwell and vertical settling; lateral travel and flyback are excluded.',caption=True)
    text('At a common 120 s cap, PotentialPilot led nine benchmark policies in all three stress cases. Its severe-stress error was 1.209 meV; removing registration raised it to 2.214 meV. A separate fixed 12 ms dwell reached 0.958 meV with 9,439 commands versus 4,541, identifying a trade-off between command count and accuracy. Across five held-out seeds, 90% intervals covered 88.3–89.2% on this field.')
    pic('stress')
    text('Figure 4. Noise and drift. Left, mean local RMSE with one standard deviation (five seeds). Right, held-out interval coverage. Actual severe-stress times were 115.62 s for PotentialPilot and 97.56 s for slow raster.',caption=True)
    text('Conclusion and outlook',True)
    text('Correcting feedback lag gives the largest gain when the scan is clean; a return scan is valuable once drift dominates. The comparison uses a full scan of one experimental field as its reference. The next test is a matched-time run on an instrument, including lateral travel, followed by replication across independently acquired fields.')
    text('References and availability',True)
    text('[1] Miyata and Fukuma, Beilstein J. Nanotechnol. 9, 1844 (2018), 10.3762/bjnano.9.176. [2] Dogan et al., Zenodo (2026), 10.5281/zenodo.25105350 (CC BY-NC 4.0). [3] TipVoxel 1.1, github.com/yunusedogan/TipVoxel.')
    text('[4] Follin et al., Rev. Sci. Instrum. 83, 083711 (2012), 10.1063/1.4738646. [5] Sader and Jarvis, Appl. Phys. Lett. 84, 1801 (2004), 10.1063/1.1667267. Literature checks used Valency MCP; OpenAI Codex assisted analysis and writing.')
    doc.save(ctx.output_path(files['word']))


def export(ctx):
    from win32com.client import DispatchEx
    app=DispatchEx('Word.Application')
    try:
        app.Visible=False
        app.DisplayAlerts=0
        doc=app.Documents.Open(str(ctx.output_path(files['word']).resolve()),ReadOnly=True,AddToRecentFiles=False)
        try:
            doc.ExportAsFixedFormat(str(ctx.output_path(files['pdf']).resolve()),17)
        finally:
            doc.Close(False)
    finally:
        app.Quit()
    with fitz.open(ctx.output_path(files['pdf'])) as pdf:
        print('Pages',len(pdf),flush=True)
        for page in pdf:
            print(page.number,page.rect,page.get_text()[-80:],flush=True)
            assert abs(page.rect.width-595.28)<1 and abs(page.rect.height-841.89)<1
            for b in page.get_text('dict')['blocks']:
                for line in b.get('lines',[]):
                    for s in line['spans']:
                        if s['text'].strip():
                            assert 'TimesNewRoman' in s['font'] and s['color']==0,s
        assert len(pdf)==2


class Stage:
    def __init__(self,fn,outputs):
        self.fn,self.outputs=fn,outputs
    def run(self,ctx):
        self.fn(ctx)
        return StageResult(tuple(ArtifactRef(k,'output',files[k]) for k in self.outputs))


def plots(ctx):
    from print_figures_release import maps,chart
    shutil.copyfile(Path('_tmp/afm-submit/afm-letter-schematic.png'),ctx.output_path(files['schematic']))
    maps(ctx.output_path(files['energy']),False)
    chart(ctx.output_path(files['budget']),False)
    chart(ctx.output_path(files['stress']),True)

if __name__=='__main__':
    registry=Registry()
    stages=[]
    for name,fn,outputs in [('plots',plots,names),('compile',manuscript,['word']),('export',export,['pdf'])]:
        registry.register_stage(name,Stage(fn,outputs))
        stages.append(dict(id=name,kind=name,produces=outputs,depends_on=[stages[-1]['id']] if stages else []))
    spec=PipelineSpec.from_dict(dict(schema='docforge.pipeline.v1',stages=stages,
                                     release=dict(required_artifacts=list(files),atomic=True)))
    dest=Path('_tmp/afm-submit/paper').resolve()
    result=PipelineRunner(registry).run(spec,Path.cwd(),output_dir=dest)
    print(result.report)
    if not result.success:
        raise RuntimeError(result.diagnostics)
    for key in ('word','pdf'):
        shutil.copyfile(dest/files[key],dest.parent/files[key])
