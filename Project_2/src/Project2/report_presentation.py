"""Readable report tables and deterministic Pandoc PDF layout; no model operations."""
import math
import re
import textwrap


def fmt(value):
    if value is None:
        return 'NA'
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return 'NA'
        return f'{value:.2e}' if 0 < abs(value) < .001 else f'{value:.3f}'
    return str(value)


def table(headers, rows):
    def cell(value):
        return fmt(value).replace('|',r'\|').replace('\n',' ')
    return ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+[
        '| '+' | '.join(cell(v) for v in row)+' |' for row in rows]


def threshold_description(detail):
    if detail['method'] != 'frequency':
        return detail['manual_mapping'].replace('_',' ')
    count=detail['min_count']; proportion=detail['min_proportion']
    a=f'Minimum count: {count}' if count > 1 else 'Count threshold disabled'
    b=f'minimum observed proportion: {proportion:.1%}' if proportion > 0 else 'proportion threshold disabled'
    return a+'; '+b


def downstream_table(reviews, retained):
    """Use only the retained attempt's last review; never promote a rejected model's uses."""
    records=[r for r in reviews if r['attempt']==retained]
    record=records[-1] if records else None
    review=record.get('review') if record else None
    recommendations=review.get('downstream_recommendations') if review else None
    if not recommendations:
        return ['Downstream-use recommendations were not recorded for the retained attempt. No application-level suitability is inferred.', '']
    names={'suitable':'Suitable','limited':'Limited','not_recommended':'Not recommended'}
    lines=[f"Reviewer source: **{record['source']}**. These recommendations used training and validation evidence only; held-out test results were not supplied to this review.", '']
    lines+=table(['Downstream use','Suitability','Supporting evidence'],[
        (r['application'],names[r['suitability']],r['justification']) for r in recommendations])
    if record['source']!='openai':
        lines+=['','These recorded recommendations came from a demonstration or supplied source, not a live evidence-based assessment.']
    return lines+['']


PDF_HEADER=r'''
\usepackage{longtable,booktabs,array,graphicx}
\usepackage{float}
\usepackage{placeins}
\usepackage{caption}
\usepackage{etoolbox}
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.12}
\setlength{\LTpre}{5pt}
\setlength{\LTpost}{7pt}
\AtBeginEnvironment{longtable}{\fontsize{8.6}{10.3}\selectfont}
\captionsetup{font=small,labelfont=bf,skip=5pt}
\setlength{\textfloatsep}{10pt}
\setlength{\intextsep}{10pt}
\setlength{\emergencystretch}{3em}
\setkeys{Gin}{keepaspectratio}
\makeatletter
\def\fps@figure{H}
\makeatother
\makeatletter
\newcommand{\ReportNeedspace}[1]{\par\penalty-100\begingroup
\dimen@=#1\relax\dimen@ii=\pagegoal\advance\dimen@ii by-\pagetotal
\ifdim\dimen@>\dimen@ii\newpage\fi\endgroup}
\makeatother
'''


def ast_text(value):
    if isinstance(value,dict):
        if value.get('t') in ('Str','Code'):
            return value['c'] if value['t']=='Str' else value['c'][1]
        if value.get('t') in ('Space','SoftBreak','LineBreak'):
            return ' '
        return ast_text(value.get('c',[]))
    if isinstance(value,list):
        return ''.join(ast_text(v) for v in value)
    return ''


def table_columns(headers):
    """Explicit fractions sum to one; Pandoc subtracts padding before allocating widths."""
    n=len(headers)
    first=headers[0].lower() if headers else ''
    if n==2:
        return [.25,.75]
    if first=='candidate model':
        return [.18,.14,.68]
    if first=='downstream use':
        return [.23,.18,.59]
    if headers[:2]==['Variable','Method']:
        return [.18,.14,.32,.12,.12,.12]
    if n==8:
        return [.12,.20,.12,.12,.12,.12,.09,.11]
    if n==7:
        return [.16,.10,.15,.10,.15,.19,.15]
    if n==6 and 'Pair' in headers:
        return [.13,.29,.18,.13,.13,.14]
    if n==6 and 'Variable' in headers:
        return [.13,.23,.14,.10,.22,.18]
    if n==5 and 'Category' in headers:
        return [.13,.21,.42,.12,.12]
    if n==5 and first=='status':
        return [.17,.12,.14,.30,.27]
    if n==4 and 'Definition' in headers:
        return [.10,.18,.22,.50]
    if n==3:
        return [.34,.33,.33]
    return [1/n]*n


def prepare_pdf_ast(document):
    """Operate only on presentation AST, leaving saved Markdown and evidence unchanged."""
    def walk(value):
        if isinstance(value,list):
            for item in value: walk(item)
        elif isinstance(value,dict):
            if value.get('t')=='Table':
                data=value['c']; cells=data[3][1][0][1]
                headers=[ast_text(cell[4]).strip() for cell in cells]
                widths=table_columns(headers)
                # Right-align scalar numeric columns, preserving left alignment for prose/pairs.
                body_rows=[row for body in data[4] for row in body[3]]
                for i,column in enumerate(data[2]):
                    texts=[ast_text(row[1][i][4]).strip() for row in body_rows if i<len(row[1])]
                    numeric=bool(texts) and all(re.fullmatch(r'(?:NA|[+-]?[\d.,]+(?:e[+-]?\d+)?)(?: / (?:NA|[+-]?[\d.,]+(?:e[+-]?\d+)?))?',t,re.I) for t in texts)
                    column[0]={'t':'AlignRight' if numeric else 'AlignLeft'}
                    column[1]={'t':'ColWidth','c':widths[i]}
            if value.get('t')=='Image':
                attrs=value['c'][0][2]
                target=value['c'][2][0]
                height='68%' if 'bloodmnist' in target or target.endswith(('real_generated.png','nearest_training.png')) else '42%'
                attrs[:]=[p for p in attrs if p[0] not in ('width','height')]+[['width','95%'],['height',height]]
            for child in value.values(): walk(child)
    walk(document['blocks'])
    def raw(text): return {'t':'RawBlock','c':['latex',text]}
    blocks=[]
    original=document['blocks']
    for index,block in enumerate(original):
        if block.get('t')=='Header':
            level=block['c'][0]
            # Reserve only the start of a section, never a whole following table.
            # Longtable repeats its header and breaks between rows as needed.
            needed=60 if level==2 else 45
            if level==2:
                blocks.append(raw(r'\FloatBarrier'))
            if ast_text(block['c'][2])=='Reviewer decision':
                following=original[index+1:index+3]
                rationale=next((b for b in following if b.get('t')=='Div' and 'reviewer-rationale' in b['c'][0][1]),None)
                if rationale:
                    lines=len(textwrap.wrap(ast_text(rationale),width=100))
                    needed=min(600,90+14*lines)
            blocks.append(raw(r'\ReportNeedspace{'+str(needed)+'pt}'))
        if block.get('t')=='Table':
            rows=[row for body in block['c'][4] for row in body[3]]
            if len(rows)<=3:
                # Keep only genuinely compact tables whole; prose tables remain breakable.
                columns=block['c'][2]
                def row_lines(cells):
                    return max((len(textwrap.wrap(ast_text(cell[4]),width=max(8,int(columns[i][1]['c']*450/4.1)))) or 1
                                for i,cell in enumerate(cells)),default=1)
                lines=row_lines(block['c'][3][1][0][1])+sum(row_lines(row[1]) for row in rows)
                points=16+12*lines
                if points<=120:
                    blocks.append(raw(r'\ReportNeedspace{'+str(points)+'pt}'))
        # Bold table captions stay with the header and first row, not the entire table.
        if (block.get('t')=='Para' and block['c'] and block['c'][0].get('t')=='Strong'
                and index+1<len(original) and original[index+1].get('t')=='Table'):
            blocks.append(raw(r'\ReportNeedspace{60pt}'))
        if block.get('t')=='Div' and 'reviewer-rationale' in block['c'][0][1]:
            blocks += [raw(r'\begin{samepage}'),*block['c'][1],raw(r'\end{samepage}')]
        else:
            blocks.append(block)
    document['blocks']=blocks
    return document


def budget_table(manifest, plan):
    budget=manifest.get('budget',{})
    if budget.get('max_patience') is None:
        return []
    training=plan['training']
    return ['**User limits and retained settings**', '']+table(
        ['Constraint','User limit','Retained plan'],[
            ('Epochs per attempt',budget.get('max_epochs'),training['max_epochs']),
            ('Training seconds per attempt',budget.get('max_seconds'),training['max_seconds']),
            ('Early-stopping patience (epochs)',budget['max_patience'],training['patience'])])+['']
