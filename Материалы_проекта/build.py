from pathlib import Path
import os, subprocess, re, textwrap
from docx import Document
from docx.shared import Cm, Pt
from docx.enum.text import WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import fitz
import numpy as np
import pandas as pd
os.chdir(Path(__file__).resolve().parent)
student = 'Криушинский Д.М.'
title = ('Анализ затухания градиента в глубоких нейронных сетях на примере '
         'распознавания рукописных цифр (Optical Recognition of Handwritten Digits)')
teacher = 'Хайруллин И. Д.'
base = 'Kursovaya_Kriushinskiy_DM'
pages = Path('text.txt').read_text().strip().split('\n@\n')
assert len(pages)==26
def write(p, s, size, bold=False, font='Times New Roman', italic=False):
    r=p.add_run(s)
    r.font.name=font
    r.font.size=Pt(size)
    r.bold=bold
    r.italic=italic
    return r
def p(s='',size=14,align=3,bold=False,line=21,gap=5,indent=1.25,first=False,font='Times New Roman',italic=False):
    a=doc.add_paragraph()
    a.alignment=align
    f=a.paragraph_format
    f.space_after=Pt(gap)
    f.space_before=Pt(0)
    f.first_line_indent=Cm(indent if align==3 else 0)
    f.line_spacing=Pt(line)
    f.widow_control=False
    f.page_break_before=first
    write(a,s,size,bold,font,italic)
    return a
def form(s,align=0,b=False,g=5,sz=13,first=False):
    return p(s,sz,align,b,max(15,sz+2),g,0,first)

def head(i):
    form('МИНИСТЕРСТВО НАУКИ И ВЫСШЕГО ОБРАЗОВАНИЯ\nРОССИЙСКОЙ ФЕДЕРАЦИИ',1,True,3,13,i>1)
    form('федеральное государственное бюджетное образовательное учреждение\nвысшего образования',1,False,2,12)
    form('«УЛЬЯНОВСКИЙ ГОСУДАРСТВЕННЫЙ\nТЕХНИЧЕСКИЙ УНИВЕРСИТЕТ»',1,True,19,14)
    if i!=3:
        form('Факультет «Информационных систем и технологий»\nКафедра «Вычислительная техника»\nДисциплина «Системы искусственного интеллекта»',g=24)
def forms():
    head(1)
    form('КУРСОВОЙ ПРОЕКТ (РАБОТА)',1,True,16,16)
    form('Тема «'+title+'»',1,True,25,14)
    form('Выполнил студент   ____________________       / '+student+' /',g=0)
    form('подпись                                  инициалы, фамилия',1,False,16,10)
    form('Курс     4                                      Группа     УПАСбд-41',g=10)
    form('Направление подготовки  09.03.03 «Прикладная информатика»',g=15)
    form('Руководитель   старший преподаватель кафедры «Вычислительная техника»',g=0,sz=12)
    form('должность, учёная степень, учёное звание',1,False,4,10)
    form('Хайруллин Имиль Дамирович',1,False,0,14)
    form('фамилия, имя, отчество',1,False,18,10)
    for s in ['Дата сдачи', 'Дата защиты']:
        form(s+'   «____» ______________ 2026 г.',2,False,13)
    form('Оценка  _______________________',2,False,34)
    form('Ульяновск\n2026 г.',1,False,0,14)
    head(2)
    form('ЗАДАНИЕ НА КУРСОВОЙ ПРОЕКТ (РАБОТУ)',1,True,18,14)
    form('Студент     УПАСбд-41                        '+student,g=0)
    form('                         группа                                    фамилия, инициалы',g=10,sz=10)
    form('Тема проекта (работы) «'+title+'»',g=10)
    form('Срок сдачи законченной работы «____» ______________ 2026 г.',g=10)
    form('Исходные данные к работе — задание по дисциплине «Системы искусственного интеллекта», набор UCI Optical Recognition of Handwritten Digits.',g=10)
    form('Содержание пояснительной записки',b=True)
    form('1. Введение.\n2. Анализ предметной области и методов исследования.\n3. Реализация и проведение эксперимента.\n4. Тестирование сети и анализ результатов.\n5. Заключение.',g=12)
    form('Перечень графического материала',b=True)
    form('Образцы цифр, графики функций активации и производных, профили градиента, кривые потерь и точности, матрица ошибок и примеры ошибок распознавания.',g=24)
    form('Руководитель, ст. преподаватель кафедры ВТ   __________  / '+teacher+' /',sz=12,g=15)
    form('Студент                                        __________  / '+student+' /',g=12)
    form('«____» ______________ 2026 г.',2)
    head(3)
    form('ОТЗЫВ',1,True,5,16)
    form('руководителя на курсовой проект (работу)',1,True,19,14)
    form('Студент     '+student,g=12)
    form('Факультет ИСТ                     Группа УПАСбд-41                     Курс 4')
    form('Дисциплина «Системы искусственного интеллекта»')
    form('Тема проекта «'+title+'»',g=18)
    form('Руководитель оценивает актуальность темы, полноту решения поставленных задач, обоснованность методики, самостоятельность студента, качество анализа результатов и оформления работы. Указываются замечания и рекомендация по допуску к защите.',sz=11,g=10)
    for _ in range(10):
        form('_'*73,sz=12,g=7)
    form('Руководитель, ст. преподаватель кафедры ВТ   __________  / '+teacher+' /',sz=12,g=16)
    form('«____» ______________ 2026 г.',2)

def contents():
    form('Содержание',1,True,14,16,True)
    items=[('Введение',5)]
    for i,chunk in enumerate(pages,5):
        if i in (5,6):continue
        for j,s in enumerate(chunk.splitlines()):
            if j and not s.startswith('#'):continue
            items.append((s.lstrip('#'),i))
    items+=[('Приложение А. Листинг программы обучения',31),
            ('Приложение Б. Листинг программы визуализации',38)]
    for s,i in items:
        main=not s[0].isdigit()
        a=p(s,12 if not main else 13,0,main,17,3)
        f=a.paragraph_format
        f.left_indent=Cm(0 if main else .45)
        f.tab_stops.add_tab_stop(Cm(16.2),WD_TAB_ALIGNMENT.RIGHT,WD_TAB_LEADER.DOTS)
        write(a,'\t'+str(i),12,main)

def table(rows):
    n=len(rows[0])
    t=doc.add_table(rows=0,cols=n)
    t.style='Table Grid'
    t.autofit=False
    widths={2:[6.5,10],3:[7,4.75,4.75],4:[5,3.8,3.8,3.9],5:[3.1,3.4,3.1,3.4,3.5]}[n]
    for col,w in zip(t.columns,widths):col.width=Cm(w)
    for i,vals in enumerate(rows):
        for j,(c,v) in enumerate(zip(t.add_row().cells,vals)):
            c.width=Cm(widths[j])
            a=c.paragraphs[0]
            a.alignment=0 if n==2 or j==0 else 1
            f=a.paragraph_format
            f.line_spacing=Pt(15)
            f.space_before=Pt(2)
            f.space_after=Pt(2)
            write(a,v,12,i==0)
            if i==0:
                sh=OxmlElement('w:shd')
                sh.set(qn('w:fill'),'DFE8EF')
                c._tc.get_or_add_tcPr().append(sh)
    p('',4,0,False,5,0)

def body(num,data,shrink):
    lines=data.splitlines()
    heading=lines.pop(0)
    a=p(heading,15,1,True,19,10,0,True)

    while lines:
        s=lines.pop(0)
        if s.startswith('#'):p(s[1:],14,0,True,19,8)
        elif s.startswith('='):p(s[1:],13,1,False,19,8,font='Cambria Math')
        elif s.startswith('|'):
            rows=[s[1:].split(';')]
            while lines and lines[0].startswith('|'):
                rows.append(lines.pop(0)[1:].split(';'))
            table(rows)
        elif s.startswith('!'):
            name,w,cap=s[1:].split(';')
            a=doc.add_paragraph()
            a.alignment=1
            a.paragraph_format.space_after=Pt(2)
            a.paragraph_format.line_spacing=1.0
            a.add_run().add_picture(name+'.png',width=Cm(float(w)-shrink*.6))
            p(cap,12,1,False,15,8,italic=True)
        else:
            p(s,14-shrink*.5,3 if num!=30 else 0,False,21-shrink,5-shrink)

def listing():
    for path,start,bounds,names in [
        ('experiment.py',31,[0,26,48,81,102,122,145,181],
         ['Настройки и загрузка данных','Проверка данных и разделение по классам','Структура сети и прямой проход','Обратное распространение','Численная проверка','Цикл обучения','Выбор и тестирование модели']),
        ('figures.py',38,[0,32,61,82],['Подготовка изображений','Активации и градиенты','Метрики и матрица ошибок'])]:
        code=Path(path).read_text().splitlines()
        assert len(code)<=bounds[-1]
        for j,name in enumerate(names):
            p(('Приложение А' if start==31 else 'Приложение Б')+'   ·   '+path,13,2,True,18,10,0,True)
            p(name,15,0,True,20,10)
            for line in code[bounds[j]:bounds[j+1]]:
                p(line,9.5,0,False,14,0,0,font='Liberation Mono')
            if start==31 and j in [1,3,4,5]:
                tips={1:'Для каждой цифры сначала выбираются 76 строк валидации. После этого индексы перемешиваются внутри каждой части. Один раз сформированные массивы передаются всем моделям без повторного разделения.',
                3:'Список rms заполняется в порядке от последнего скрытого слоя к первому. Срез с шагом −1 восстанавливает прямой порядок, поэтому столбец g1 всегда обозначает ближайший к входу слой.',
                4:'Проверяемый вес возвращается к исходному значению до перехода к следующей матрице. Условие assert не даёт перейти к обучению при превышении порога расхождения.',
                5:'В нулевую эпоху обновлений нет. После каждой последующей эпохи выполняется отдельный обратный проход на фиксированных 256 изображениях без обновления параметров.'}
                p(tips[j],12,3,False,17,3)


stats=pd.read_csv('summary.csv')
cm=np.loadtxt('confusion.csv',delimiter=',')
assert cm.sum()==1797 and cm.trace()==1705
assert pd.read_csv('history.csv').shape[0]==936
assert np.allclose(np.load('probabilities.npy').sum(1),1)
assert abs(stats['mean'].max()-0.98245614)<1e-6
error=float(Path('check.txt').read_text())
assert error<1e-5
pages[13]=pages[13].replace('{error}',format(error*1e10,'.2f').replace('.',',')+' · 10⁻¹⁰')
r=stats[(stats['mode']=='relu-He') & (stats.depth==10)].iloc[0].r25
pages[18]=pages[18].replace('{r25}',format(r,'.4f').replace('.',','))
assert '{error}' not in pages[13] and '{r25}' not in pages[18]
sizes={}
for attempt in range(5):
    doc=Document()
    doc.core_properties.author=student
    doc.core_properties.last_modified_by=student
    doc.core_properties.title=title
    doc.core_properties.subject='Системы искусственного интеллекта'
    sec=doc.sections[0]
    sec.page_width,sec.page_height=Cm(21),Cm(29.7)
    sec.left_margin,sec.right_margin=Cm(3),Cm(1.5)
    sec.top_margin,sec.bottom_margin=Cm(2),Cm(2)
    sec.footer_distance=Cm(1)
    sec.different_first_page_header_footer=True
    normal=doc.styles['Normal']
    normal.font.name='Times New Roman'
    normal.font.size=Pt(13)
    foot=sec.footer.paragraphs[0]
    foot.alignment=1
    field=OxmlElement('w:fldSimple')
    field.set(qn('w:instr'),'PAGE')
    foot._p.append(field)
    forms()
    contents()
    for i,chunk in enumerate(pages,5):
        body(i,chunk,sizes.get(i,0))
    listing()
    from format_doc import format_doc
    format_doc(doc)
    subprocess.run(['libreoffice','--headless','--convert-to','pdf',base+'.docx'],check=True)
    with fitz.open(base+'.pdf') as pdf:
        raw=[page.get_text() for page in pdf]
        print('PAGES',len(raw),'adjustments',sizes)
        for i,v in enumerate(raw,1):
            print(i,len(v),v.strip()[:43].replace('\n',' '),v.strip()[-24:].replace('\n',' '))
        if len(raw)==40:
            assert '2026' in raw[0] and 'Ульяновск' in raw[0]
            assert 'Содержание' in raw[3] and 'Список' in raw[29]
            assert all(len(s)>320 for s in raw)
            assert all('Криушинский' in raw[j] for j in (0,1,2))
            assert 'Трофимов' not in ''.join(raw)
            assert sum(len(page.get_images()) for page in pdf)>=8
            break
        starts=[0]
        def norm(t):return ''.join(ch for ch in t.lower() if ch.isalnum())
        for chunk in pages:
            key=norm(chunk.splitlines()[0])[:21]
            starts.append(next(j for j in range(max(starts[-1]+1,4),len(raw)) if norm(raw[j]).startswith(key)))
        starts.append(next(j for j,s in enumerate(raw) if j>=30 and 'experiment.py' in s[:100]))
        for i in range(1,len(starts)-1):
            if starts[i+1]-starts[i]>1:sizes[i+4]=sizes.get(i+4,0)+1
else:
    raise RuntimeError('Проверить разметку страниц')
