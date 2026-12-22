"""Единое оформление текста курсовой и контроль результата."""
from pathlib import Path
import os, shutil, subprocess
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt
import fitz

FONT = 'Times New Roman'
BASE = Path(__file__).with_name('Kursovaya_Kriushinskiy_DM')
def child(node, tag):
    e=node.find(qn('w:'+tag))
    if e is None:
        e=OxmlElement('w:'+tag)
        node.append(e)
    return e

def normalize(props):
    fonts=child(props,'rFonts')
    fonts.attrib.clear()
    for lang in ['ascii','hAnsi','eastAsia','cs']:
        fonts.set(qn('w:'+lang),FONT)
    for sz in ['sz','szCs']:
        child(props,sz).set(qn('w:val'),'26')

def format_doc(doc):
    for style in doc.styles:
        if style.type in (1,2):
            style.font.name=FONT
            style.font.size=Pt(13)
            normalize(style.element.get_or_add_rPr())
    for prop in doc.styles.element.iter(qn('w:rPr')):
        normalize(prop)
    for root in [doc.element,doc.sections[0].footer._element]:
        for run in root.iter(qn('w:r')):
            normalize(run.get_or_add_rPr())
    for a in doc.paragraphs:
        if a.text=='_'*73:
            a.runs[0].text='_'*66
        if a.paragraph_format.line_spacing and a.paragraph_format.line_spacing==Pt(14):
            a.paragraph_format.line_spacing=Pt(16)
    doc.save(str(BASE)+'.docx')

def export():
    source=str(BASE)+'.docx'
    checked=Document(source)
    runs=[r for r in checked.element.iter(qn('w:r')) if r.text]
    assert all(r.rPr.rFonts.get(qn('w:ascii'))==FONT and r.rPr.sz.val==Pt(13) for r in runs)
    print('Verified DOCX runs',len(runs))
    exe=shutil.which('libreoffice') or shutil.which('soffice') or r'C:\Program Files\LibreOffice\program\soffice.com'
    pdf=str(BASE)+'.pdf'
    Path(pdf).unlink(missing_ok=True)
    subprocess.run([exe,'--headless','--convert-to','pdf','--outdir',str(BASE.parent),source],check=True)
    with fitz.open(pdf) as f:
        fonts={}
        for i,page in enumerate(f,1):
            t=page.get_text().strip()
            print(i,len(t),t[:53].replace('\n',' '),t[-25:].replace('\n',' '))
            page.get_pixmap(matrix=fitz.Matrix(.5,.5))
            for block in page.get_text('dict',flags=0)['blocks']:
                for line in block.get('lines',[]):
                    for span in line['spans']:
                        key=(span['font'],round(span['size'],1))
                        fonts[key]=fonts.get(key,0)+len(span['text'])
        print('Fonts:',fonts)
        assert len(f)==40 and '2026' in f[0].get_text() and 'Содержание' in f[3].get_text()
        assert all(len(p.get_text())>300 for p in f)
        assert sum(len(p.get_images()) for p in f)>=8
        assert any('TimesNewRoman' in font.replace(' ','') and size==13 for font,size in fonts)
if __name__=='__main__':
    format_doc(Document(str(BASE)+'.docx'))
    export()
