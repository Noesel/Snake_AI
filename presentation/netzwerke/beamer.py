from pathlib import Path
import pickle
out=Path(__file__).parent
root=out.parents[1]/'experiments/long-comparison/runs/neat/20261129-182603_22f7/snapshots'
parts=['% Generated from recorded NEAT snapshots.']
for gen,score in [(0,'0.35'),(555,'23.60')]:
    with (root/f'generations_{gen:012d}/genome.pkl').open('rb') as f: g=pickle.load(f)['genome']
    edges=[(a,b,c.weight) for (a,b),c in g.connections.items() if c.enabled]
    used={a for a,b,w in edges if a<0}
    counts=[sum(-100<=k<=-1 for k in used),sum(-102<=k<=-101 for k in used),sum(-106<=k<=-103 for k in used),int(-107 in used),sum(-110<=k<=-108 for k in used)]
    parts.extend([rf'\begin{{frame}}[t]{{NEAT: Generation {gen}}}',rf'\KeyMsg{{Mean score {score}}}',rf'\KeyMsg{{{len(used)} active inputs}}',r'\KeyMsg{Three action outputs}',r'\begin{FIMCanvas}',rf'\node[anchor=west,text=FIMGray,font=\fontsize{{15}}{{18}}\selectfont] at (0.65,1.70) {{Mean evaluation score: {score} \quad | \quad {len(edges)} active connections}};',r'\node[anchor=west,text=FIMOrange,font=\bfseries\fontsize{17}{20}\selectfont] at (0.65,2.30) {Active inputs};'])
    for i,(count,label) in enumerate(zip(counts,['board cells','food offsets','heading','energy','danger'])):
        parts.append(rf'\node[anchor=west,text=FIMDark,font=\fontsize{{16}}{{20}}\selectfont] at (0.65,{2.70+i*.36:.2f}) {{{count} {label}}};')
    ys={-(i+1):2.05+i*.037 for i in range(110)}; ys.update({0:2.75,1:4.,2:5.25}); hidden=[n for n in g.nodes if n not in (0,1,2)]; ys.update({n:4.+i*.3 for i,n in enumerate(hidden)})
    for a,b,w in edges:
        if a not in ys or b not in ys: continue
        x1=3.5 if a<0 else 5.7; x2=8 if b in (0,1,2) else 5.7
        color='FIMGreen' if w>=0 else 'FIMRed'; opacity='.15' if gen==0 else '.80'; width='.3' if gen==0 else str(min(1.7,.5+abs(w)/20))
        parts.append(rf'\draw[{color},opacity={opacity},line width={width}pt] ({x1},{ys[a]:.3f}) -- ({x2},{ys[b]:.3f});')
    for i in range(110):
        k=-i-1; color='FIMBlue' if k in used else 'FIMLightGray'; parts.append(rf'\fill[{color}] (3.5,{ys[k]:.3f}) circle (0.013);')
    for n in hidden: parts.append(rf'\fill[FIMOrange] (5.7,{ys[n]:.3f}) circle (0.12);')
    for n,label in enumerate(['Left','Straight','Right']):
        parts.extend([rf'\fill[FIMBlue] (8,{ys[n]:.3f}) circle (0.12);',rf'\node[anchor=west,text=FIMDark,font=\fontsize{{15}}{{18}}\selectfont] at (8.18,{ys[n]:.3f}) {{{label}}};'])
    parts.extend([r'\node[anchor=west,text=FIMGray,font=\fontsize{12}{15}\selectfont] at (0.65,6.45) {Green: positive weight \quad Red: negative weight};',r'\end{FIMCanvas}',r'\note{Generation champion, evaluated on 20 fixed games.}',r'\end{frame}'])
parts.extend([r'\begin{frame}[t]{Policy Gradient Actor}',r'\KeyMsg{110 input features}',r'\KeyMsg{Two hidden layers of 64 neurons}',r'\KeyMsg{Three action logits}',r'\begin{FIMCanvas}'])
for x,title,detail,count in [(0.45,'Input','110 features',''),(2.85,'Hidden layer 1','64 neurons','7,104 parameters'),(5.25,'Hidden layer 2','64 neurons','4,160 parameters'),(7.65,'Output','3 logits','195 parameters')]:
    parts.extend([rf'\fill[FIMAlmostWhite] ({x},2.60) rectangle ({x+2.05},4.80);',rf'\fill[FIMOrange] ({x},2.60) rectangle ({x+2.05},3.12);',rf'\node[text=white,font=\bfseries\fontsize{{14}}{{17}}\selectfont] at ({x+1.025},2.86) {{{title}}};',rf'\node[text=FIMDark,font=\fontsize{{16}}{{19}}\selectfont] at ({x+1.025},3.75) {{{detail}}};'])
    if count: parts.append(rf'\node[text=FIMGray,font=\fontsize{{10}}{{12}}\selectfont] at ({x+1.025},4.30) {{{count}}};')
for x in [2.5,4.9,7.3]: parts.append(rf'\draw[-stealth,FIMBlue,line width=1.4pt] ({x+0.03},3.7)--({x+0.29},3.7);')
parts.extend([r'\node[text=FIMBlue,font=\fontsize{19}{23}\selectfont] at (5,5.70) {11,459 trainable actor parameters};',r'\end{FIMCanvas}',r'\note{Two fully connected tanh layers and a linear output. Counts include biases and exclude the critic.}',r'\end{frame}'])
(out/'network_slides.tex').write_text('\n'.join(parts)+'\n')
p=out/'main-staged.tex'; s=p.read_text(); p.write_text(s.replace('\\end{document}', '\\input{network_slides.tex}\n\n\\end{document}'))
