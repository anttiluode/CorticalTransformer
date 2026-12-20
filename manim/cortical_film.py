"""CorticalTransformer: From routing to self-regulation.

Render (from repo root):
    python -m manim -qh --media_dir manim/media manim/cortical_film.py CorticalFilm

Manim Community 0.19.x. Vector-only, no external assets, no LaTeX/audio.
Biological visuals are original schematic interpretations, not paper figures.
"""
from pathlib import Path
import sys
import math
import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parent))
from film_data import load, replay

BG = "#080E1B"
INK = "#E6F3F7"
DIM = "#8DA4B9"
EDGE = "#29465E"
CYAN = "#42E8EF"       # content, routing
GOLD = "#FFD278"       # contextual control, gain
VIOLET = "#BA9BFF"     # persistent state
RED = "#FF777F"        # discrepancy
GREEN = "#9EE9AD"      # successful outcome
PANEL = "#102134"


def pos(x, y):
    return np.array([x, y, 0.])


def text(s, size=28, color=INK, width=None):
    """Use Pango rather than LaTeX to keep Windows setup small."""
    t = Text(s, font_size=size, color=color, line_spacing=0.9)
    if width and t.width > width:
        t.scale_to_fit_width(width)
    return t


def at(s, x, y, size=28, color=INK, width=None):
    return text(s, size, color, width).move_to(pos(x, y))


def arrow(a, b, color=CYAN, width=3, buff=.09):
    return Arrow(a, b, buff=buff, color=color, stroke_width=width,
                 max_tip_length_to_length_ratio=.12)


def box(label, center, w=2.3, h=.76, color=CYAN, size=25):
    shell = RoundedRectangle(width=w, height=h, corner_radius=.13,
                             stroke_color=color, stroke_width=1.6,
                             fill_color=PANEL, fill_opacity=.92).move_to(center)
    label = text(label, size, INK, w-.20).move_to(center)
    return VGroup(shell, label)


def glow_node(center, color, r=.14):
    return VGroup(*[Circle(radius=r*f, stroke_width=0, fill_color=color,
                           fill_opacity=o).move_to(center)
                    for f,o in ((3,.035),(2,.07),(1.4,.15),(1,.95))])


def module(center, color=CYAN, scale=1.):
    """Orthographic cube glyph: a column-sized module, not a literal neuron."""
    w, h = .88, .68
    p = [pos(-w/2,-h/2), pos(w/2,-h/2), pos(w/2,h/2), pos(-w/2,h/2)]
    skew = pos(.22,.15)
    top = Polygon(p[3],p[2],p[2]+skew,p[3]+skew, stroke_color=color,
                  stroke_width=1.3,fill_color="#28455C",fill_opacity=1)
    right = Polygon(p[1],p[2],p[2]+skew,p[1]+skew,stroke_color=color,
                    stroke_width=1.3,fill_color="#173149",fill_opacity=1)
    face = Polygon(*p, stroke_color=color, stroke_width=1.5,
                   fill_color="#10283D",fill_opacity=1)
    tracks = VGroup(*[Line(pos(-.28,k),pos(.28,k),color=color,
                           stroke_opacity=.44,stroke_width=1) for k in (-.17,0,.17)])
    return VGroup(top,right,face,tracks,glow_node(ORIGIN,color,.055)).scale(scale).move_to(center)


def lattice(center=ORIGIN, scale=1.):
    """The actual 2x2x2 six-neighbor graph, drawn isometrically; self-edges implicit."""
    pts = {(x,y,z): center+scale*pos((x-.5)*3.2+(y-.5)*1.5,
                                     (z-.5)*2.1+(y-.5)*.8)
           for x in range(2) for y in range(2) for z in range(2)}
    links = {}
    for a in pts:
        for b in pts:
            if a < b and sum(abs(i-j) for i,j in zip(a,b))==1:
                links[a,b] = Line(pts[a],pts[b],color=EDGE,stroke_width=2.4)
    glyphs = {k:module(p,CYAN if k[2]==0 else "#75C4DC",scale*.90) for k,p in pts.items()}
    ordered = sorted(glyphs,key=lambda k:(-k[1],k[2],k[0]))
    return VGroup(*links.values(),*[glyphs[k] for k in ordered]),pts,glyphs


def pyramidal(center, scale=1., color=CYAN):
    """Stylized pyramidal silhouette. Branches are schematic."""
    c = center
    soma = Polygon(c+pos(-.15,-.12)*scale,c+pos(.15,-.12)*scale,
                   c+pos(0,.15)*scale,stroke_color=color,stroke_width=1.5,
                   fill_color=color,fill_opacity=.42)
    apical = Line(c+pos(0,.15)*scale,c+pos(0,1.05)*scale,color=color,stroke_width=2)
    dend = VGroup(*[Line(c+pos(0,.72)*scale,c+pos(i*.27,1.12)*scale,
                         color=color,stroke_width=1.4) for i in (-2,-1,1,2)])
    basal = VGroup(*[Line(c+pos(0,-.08)*scale,c+pos(i*.35,-.34)*scale,
                          color=color,stroke_width=1.4) for i in (-1,1)])
    axon = Line(c+pos(0,-.12)*scale,c+pos(0,-.75)*scale,color=color,stroke_width=1.7)
    return VGroup(soma,apical,dend,basal,axon)


class CorticalFilm(MovingCameraScene):
    def construct(self):
        self.camera.background_color = BG
        self.d = load()
        self.opening()
        self.geometry()
        self.column()
        self.control_lattice()
        self.brain_loop()
        self.memory()
        self.feedback_loop()
        self.evidence()
        self.future()

    def fade_scene(self, seconds=.55):
        visible = [m for m in self.mobjects if m is not self.camera.frame]
        if visible:
            self.play(*[FadeOut(m) for m in visible],run_time=seconds)

    def chapter(self, name, title, source=None):
        self.next_section(name)
        title_obj = text(title,42,INK,13.1).to_edge(UP,buff=.32)
        self.play(FadeIn(title_obj,shift=DOWN*.13),run_time=.6)
        if source:
            note = text(source,17,DIM,13.1).to_edge(DOWN,buff=.2)
            self.add(note)

    def caption(self,s,color=INK,y=-3.13,size=27):
        t = at(s,0,y,size,color,13.1)
        self.play(FadeIn(t,shift=UP*.08),run_time=.45)
        return t

    def pulse(self,a,b,color=CYAN,seconds=.55):
        path = Line(a,b)
        p = glow_node(a,color,.075)
        self.add(p)
        self.play(MoveAlongPath(p,path),run_time=seconds,rate_func=linear)
        self.play(FadeOut(p),run_time=.12)

    def graph_line(self, axes,xs,ys,color):
        points = [axes.c2p(x,y) for x,y in zip(xs,ys)]
        path = VMobject(stroke_color=color,stroke_width=3.5)
        path.set_points_as_corners(points)
        dots = VGroup(*[Dot(p,radius=.045,color=color) for p in points])
        return path,dots

    def tick_labels(self, axes, xs, ys):
        y_min=axes.y_range[0]
        x_min=axes.x_range[0]
        self.add(*[text(f"{x:g}",18,DIM).next_to(axes.c2p(x,y_min),DOWN,buff=.08)
                   for x in xs])
        self.add(*[text(f"{y:g}",18,DIM).next_to(axes.c2p(x_min,y),LEFT,buff=.12)
                   for y in ys])

    def chart_bars(self, rows, left, top, width, row_h=.57, label_w=2.55):
        """rows: (name, percent, color). Exact values, zero-based bars."""
        bars=[]; labels=[]
        for i,(name,v,color) in enumerate(rows):
            y=top-i*row_h
            label=text(name,22,INK,label_w-.12)
            label.move_to(pos(left,y),aligned_edge=LEFT)
            start=left+label_w
            bg=Rectangle(width=width,height=.19,stroke_width=0,
                         fill_color=EDGE,fill_opacity=.6).move_to(pos(start+width/2,y))
            bw=max(.003,width*v/100)
            bar=Rectangle(width=bw,height=.19,stroke_width=0,
                          fill_color=color,fill_opacity=1).move_to(pos(start+bw/2,y))
            value=at(f"{v:.1f}%",start+width+.44,y,24,color,.81)
            self.add(bg)
            labels += [label,value]; bars.append(bar)
        self.play(LaggedStart(*[GrowFromEdge(b,LEFT) for b in bars],lag_ratio=.14),
                  FadeIn(VGroup(*labels)),run_time=1.65)

    def opening(self):
        self.next_section("01_stack_to_lattice")
        # A quiet stack opens out into a spatial battery of computational cells.
        stack_nodes=VGroup(*[module(pos(0,-2.05+i*1.07),CYAN,1.22) for i in range(4)])
        links=VGroup(*[Line(stack_nodes[i].get_center(),stack_nodes[i+1].get_center(),
                             color=EDGE,stroke_width=3) for i in range(3)])
        label=at("TRANSFORMER",0,2.52,25,DIM)
        self.play(FadeIn(label),Create(links),
                  LaggedStart(*[FadeIn(m,scale=.65) for m in stack_nodes],lag_ratio=.19),
                  run_time=2.2)
        for i in range(3):
            self.pulse(stack_nodes[i].get_center(),stack_nodes[i+1].get_center(),seconds=.30)
        cap=self.caption("What if computation could travel sideways, too?",size=30)
        self.wait(1.3)
        net,points,glyphs=lattice(pos(0,-.10),1.25)
        self.play(FadeOut(VGroup(stack_nodes,links,label,cap)),FadeIn(net,scale=.78),run_time=1.8)
        # Multiple paths through real lattice edges, one hop at a time.
        for a,b in [((0,0,0),(1,0,0)),((1,0,0),(1,1,0)),((1,1,0),(1,1,1))]:
            self.pulse(points[a],points[b],seconds=.37)
        title=at("CORTICAL TRANSFORMER",0,3.04,55,INK,13.1)
        subtitle=at("From routing to learned self-regulation",0,-2.85,30,CYAN,12)
        claim=at("Research prototype  •  structural analogies, not a brain simulation",0,-3.45,18,DIM,13)
        self.play(FadeIn(title,shift=DOWN*.2),FadeIn(subtitle),FadeIn(claim),run_time=1.4)
        self.wait(2)
        # The camera enters a module before we reveal its hypothesized operations.
        self.camera.frame.save_state()
        self.play(self.camera.frame.animate.move_to(points[(1,0,1)]).set(width=3.3),run_time=1.6)
        self.fade_scene(.45)
        self.play(Restore(self.camera.frame),run_time=.45)

    def geometry(self):
        self.chapter("02_operations", "An operation can be carried by a direction",
                     "PortablePlatonicLLMoperations • Haxby et al. (2011) • Mante et al. (2013) • Carrillo-Reid et al. (2019)")
        # Two compiled SwiGLU units: conceptual m +/- d, not a biological neuron count.
        cue=box("cue",pos(-5.4,1.60),1.48,.68,GOLD)
        first=box("unit 1",pos(-3.55,2.0),1.55,.60,GOLD,23)
        second=box("unit 2",pos(-3.55,1.12),1.55,.60,GOLD,23)
        write=box("residual write",pos(-1.35,1.56),2.08,.75,CYAN,22)
        wires=VGroup(arrow(cue.get_right(),first.get_left(),GOLD),
                     arrow(cue.get_right(),second.get_left(),GOLD),
                     arrow(first.get_right(),write.get_left(),CYAN),
                     arrow(second.get_right(),write.get_left(),CYAN))
        self.play(FadeIn(cue),FadeIn(first),FadeIn(second),Create(wires),FadeIn(write),run_time=1.4)
        self.play(FadeIn(at("shared part  ±  operation contrast",-3.5,.42,24,INK,6.1)))
        # Honest measured typed-state result from PortablePlatonicLLMoperations README.
        number=at("27 / 33",3.42,1.85,70,CYAN)
        lab=at("paired crossovers on typed US states\nwith a frozen two-unit patch",3.42,.84,25,INK,6.2)
        self.play(FadeIn(number,scale=.82),FadeIn(lab),run_time=1.0)
        self.wait(2.2)
        self.fade_scene()
        # Two-dimensional geometry derived from the reported seed-1 ratios and cosines.
        # Magnitude of m is normalized separately for each pair.
        self.add(at("Transport the operation, not just the topic",0,3.40,40,INK,13))
        self.add(at("Seed 1 bridge geometry as reported in the supplied synthesis",0,2.78,22,DIM,13))
        for x,title,ratio,cosine,rotation,col in [
            (-4.65,"Source",.22,-.09,0,CYAN),
            (0,"Ridge",.59,.94,0,RED),
            (4.65,"Scaled Procrustes",.22,-.09,.57,GREEN)]:
            center=pos(x,-.25)
            right=pos(math.cos(rotation),math.sin(rotation))
            angle=math.acos(cosine)+rotation
            diff=pos(math.cos(angle),math.sin(angle))
            guide=VGroup(Line(center+LEFT*1.67,center+RIGHT*1.67,stroke_width=1,color=EDGE),
                         Line(center+DOWN*1.38,center+UP*1.45,stroke_width=1,color=EDGE))
            # Dot-ended vector arrows are drawn at actual angle and relative norm.
            m=arrow(center,center+right*1.59,GOLD,4,0)
            d=arrow(center,center+diff*1.59*ratio,col,4,0)
            ml=at("m",*(center+right*1.85)[:2],20,GOLD)
            dl=at("d",*(center+diff*(1.59*ratio+.22)+UP*.08)[:2],20,col)
            self.play(FadeIn(guide),FadeIn(at(title,x,1.97,26,col,4.2)),GrowArrow(m),
                      GrowArrow(d),FadeIn(ml),FadeIn(dl),run_time=.75)
            self.add(at(f"|d| / |m| = {ratio:.2f}     cos = {cosine:+.2f}",x,-1.98,20,INK,4.2))
        self.caption("An orthogonal map preserves the geometry; a ridge map need not.",color=GREEN,y=-2.79,size=24)
        self.add(at("Haxby: shared representational spaces across brains. Mante: context-dependent selection.\nCarrillo-Reid: small stimulated ensembles can recruit behavior. Analogies, not equivalence.",
                    0,-3.49,18,DIM,13.4))
        self.wait(3.2)
        self.fade_scene()

    def column(self):
        self.chapter("03_column", "A cortical column as a computational motif",
                     "König & Negrello (2026), The neuroscience of transformers • proposed mapping, not literal equations")
        # Original laminar cross-section: relative positions, not scale/anatomical morphology.
        layer_specs=[("L1",.43,"#254764"),("L2/3",.96,"#20364E"),
                     ("L4",.65,"#284C59"),("L5",1.14,"#233B53"),
                     ("L6a",.53,"#1C3048"),("L6b",.35,"#42355B")]
        y=2.32; lamina=[]; mid={}
        for name,h,col in layer_specs:
            yy=y-h/2
            rect=Rectangle(width=4.2,height=h,stroke_color=EDGE,stroke_width=1,
                           fill_color=col,fill_opacity=.92).move_to(pos(-3.55,yy))
            lab=at(name,-5.22,yy,22,INK)
            lamina += [rect,lab];mid[name]=yy;y-=h
        cells=VGroup(pyramidal(pos(-3.8,mid["L2/3"]-.09),.58),
                     pyramidal(pos(-2.87,mid["L5"]+.04),1.32),
                     pyramidal(pos(-4.42,mid["L5"]-.03),.93))
        self.play(FadeIn(VGroup(*lamina)),Create(cells),run_time=1.5)
        top=arrow(pos(-3.0,2.70),pos(-3.0,mid["L1"]),GOLD,3,0)
        k=arrow(pos(-6.48,mid["L2/3"]),pos(-3.95,mid["L2/3"]),CYAN,4,0)
        # L4 values ascend toward supragranular circuit.
        v=arrow(pos(-4.65,mid["L4"]-.12),pos(-4.65,mid["L2/3"]+.10),CYAN,3,0)
        feedback=at("Q",-2.70,2.5,23,GOLD)
        key=at("K",-6.16,mid["L2/3"]+.30,23,CYAN)
        val=at("V",-4.35,mid["L4"],23,CYAN)
        self.play(GrowArrow(top),GrowArrow(k),GrowArrow(v),FadeIn(VGroup(feedback,key,val)),run_time=1.0)
        # Explicit staging, normalized before payload.
        s1=box("1   Compatibility    QKᵀ",pos(2.83,1.80),6.02,.79,GOLD,27)
        s2=box("2   Competitive gain + null",pos(2.83,.56),6.02,.79,VIOLET,27)
        s3=box("3   Weight V → local MLP",pos(2.83,-.69),6.02,.79,CYAN,27)
        p1=at("Dendritic context × lateral keys",2.83,1.22,21,DIM,5.9)
        p2=at("Inhibitory competition before transmission",2.83,-.05,21,DIM,5.9)
        p3=at("Gated feedforward content and local recoding",2.83,-1.30,21,DIM,5.9)
        for a,b in ((s1,p1),(s2,p2),(s3,p3)):
            self.play(FadeIn(a,shift=RIGHT*.18),FadeIn(b),run_time=.95)
            self.wait(.45)
        # Interneuron markers: illustrative inhibitory normalization, not literal cell types.
        pv=glow_node(pos(-3.36,mid["L2/3"]-.21),VIOLET,.095)
        som=glow_node(pos(-2.38,mid["L2/3"]+.06),VIOLET,.095)
        self.play(FadeIn(pv),FadeIn(som),Indicate(s2[0],color=VIOLET),run_time=.85)
        formula=at("aᵢ = softplus(scoreᵢ − θ) / (σ + Σ softplus(scoreⱼ − θ))",
                   0,-2.35,25,CYAN,12.8)
        self.play(FadeIn(formula))
        # A concrete arithmetic example of the code's normalization. The payload is
        # not multiplied until after the competition. Null share is explicit.
        total=2+1+.5+1
        left=-5.4
        segments=VGroup()
        for v0,col,label in [(2,CYAN,"route 1"),(1,"#86BDD2","route 2"),(.5,"#43778D","route 3"),(1,VIOLET,"null")]:
            w=10.8*v0/total
            r=Rectangle(width=w,height=.27,fill_color=col,fill_opacity=1,stroke_width=0)
            r.move_to(pos(left+w/2,-2.89));left+=w;segments.add(r)
            self.add(at(f"{label} {100*v0/total:.0f}%",r.get_center()[0],-3.20,16,INK,w-.10))
        self.play(LaggedStart(*[GrowFromEdge(s,LEFT) for s in segments],lag_ratio=.15),run_time=1.25)
        self.wait(2.6)
        self.fade_scene()

    def control_lattice(self):
        self.chapter("04_lattice", "Separate the computation from its control",
                     "CorticalTransformer • Phase 2/3 • actual graph topology; signals below are explanatory")
        net,pts,glyphs=lattice(pos(-3.35,-.10),1.10)
        gate=box("context / query",pos(-3.35,2.45),3.12,.64,GOLD,24)
        self.play(FadeIn(net,scale=.85),FadeIn(gate),run_time=1.2)
        self.add(at("2×2×2 modules",-3.35,-2.40,26,CYAN))
        self.add(at("6-neighbor links + self\n4 synchronous settling cycles",-3.35,-2.95,21,DIM,6))
        path=[(0,0,0),(1,0,0),(1,0,1),(1,1,1)]
        self.pulse(gate.get_bottom(),pts[path[-1]],GOLD,.55)
        for a,b in zip(path,path[1:]):
            self.pulse(pts[a],pts[b],CYAN,.45)
        # Conceptual controller-only perturbation, same content.
        graph=VGroup(at("Controller input",3.32,2.08,30,GOLD),
                     at("Same content, different read direction",3.32,1.49,22,DIM,6.1))
        self.play(FadeIn(graph))
        origin=pos(3.30,.0)
        axes=VGroup(Line(origin+LEFT*1.88,origin+RIGHT*1.88,color=EDGE),
                    Line(origin+DOWN*1.0,origin+UP*1.21,color=EDGE))
        base=arrow(origin,origin+pos(1.42,.94),GOLD,4,0)
        self.play(Create(axes),GrowArrow(base))
        controlled=arrow(origin,origin+pos(.355,.235),GREEN,4,0)
        self.play(TransformFromCopy(base,controlled),run_time=.8)
        rotated=arrow(origin,origin+pos(1.70,-.06),RED,4,0)
        self.play(GrowArrow(rotated),run_time=.8)
        # Scores pulled from frozen_audit.json. Arrow angles illustrative.
        u=self.d["cue"]["uniform"];r=self.d["cue"]["direction_only"]
        self.play(FadeIn(at(f"{u:.1f}%   uniform 0.25×",3.32,-1.47,30,GREEN,6)),
                  FadeIn(at(f"{r:.1f}%   direction only",3.32,-2.06,30,RED,6)))
        self.add(at("Held layout; isolated controller; 3 seeds.\nThe scale invariance is partly built into RMSNorm.",
                    3.32,-2.82,20,DIM,6.2))
        self.wait(3.4)
        self.fade_scene()

    def brain_loop(self):
        self.chapter("05_L6b", "What maintains attention when the instruction disappears?",
                     "Zolnik, Eickholt, Molnár & Larkum (2026), The layer 6b theory of attention • perspective / hypothesis")
        # Cortex at left, higher-order thalamus at right. L6b has no direct
        # sensory arrow; convergence of contextual feedback and arousal does.
        cortex=RoundedRectangle(width=4.65,height=3.9,corner_radius=.15,stroke_color=EDGE,
                                fill_color=PANEL,fill_opacity=.85).move_to(pos(-3.25,.25))
        self.play(FadeIn(cortex),FadeIn(at("CORTEX",-3.25,2.45,23,DIM)))
        for y,name,col in [(1.48,"L1  apical tufts",GOLD),(.24,"L5  pyramidal cell",CYAN),(-1.21,"L6b",VIOLET)]:
            self.add(at(name,-4.58,y,22,col,2.0))
        cell=pyramidal(pos(-2.69,.13),1.36,CYAN)
        self.play(Create(cell))
        th=box("Higher-order\nthalamus",pos(3.90,.32),3.55,1.3,CYAN,27)
        self.play(FadeIn(th))
        upper=CurvedArrow(pos(-2.30,.65),pos(2.1,.71),angle=-.30,color=CYAN,
                          stroke_width=3.5,tip_length=.16)
        lower=CurvedArrow(pos(2.1,-.10),pos(-2.30,-.20),angle=-.30,color=CYAN,
                          stroke_width=3.5,tip_length=.16)
        self.play(Create(upper),Create(lower),FadeIn(at("cortico-thalamo-cortical loop",.1,1.18,20,CYAN,4.5)))
        n=glow_node(pos(-2.85,-1.25),GOLD,.13)
        p=glow_node(pos(-1.68,-1.25),VIOLET,.13)
        context=box("top-down context",pos(-5.05,2.78),3.0,.56,GOLD,19)
        arousal=box("neuromodulation",pos(-1.76,2.78),3.0,.56,GOLD,19)
        self.play(FadeIn(n),FadeIn(p),FadeIn(context),FadeIn(arousal),run_time=.85)
        c1=arrow(context.get_bottom(),n.get_center(),GOLD,2,.07)
        c2=arrow(arousal.get_bottom(),p.get_center(),GOLD,2,.07)
        self.play(GrowArrow(c1),GrowArrow(c2),run_time=.7)
        wake=arrow(n.get_center(),pos(-2.7,1.38),GOLD,3,.12)
        support1=arrow(p.get_center(),pos(-2.38,-.16),VIOLET,3,.10)
        support2=arrow(p.get_center(),th.get_bottom(),VIOLET,3,.12)
        self.play(GrowArrow(wake),GrowArrow(support1),GrowArrow(support2),run_time=1.0)
        self.add(at("trigger", -3.49,-1.77,20,GOLD))
        self.add(at("sustain",-1.27,-1.77,20,VIOLET))
        self.play(Indicate(th[0],color=VIOLET),Indicate(cell,color=GOLD),run_time=1.0)
        self.caption("Adult L6b receives little direct sensory thalamic drive.",GOLD,y=-2.52,size=24)
        self.caption("The theory proposes facilitating support for loops whose reciprocal synapses depress.",
                     VIOLET,y=-3.04,size=22)
        self.wait(3.5)
        self.fade_scene()
        # Qualitative, NOT digitized or measured biological traces.
        self.add(at("Two competing timescales",0,3.23,42,INK))
        ax=Axes(x_range=[0,5,1],y_range=[0,1.1,.25],x_length=9.9,y_length=3.65,
                tips=False,axis_config={"color":DIM,"stroke_width":1.5,"include_ticks":False}).move_to(pos(.1,.18))
        self.play(Create(ax))
        self.add(at("Repeated activation",.15,-2.20,22,DIM))
        self.add(at("relative synaptic drive",-4.1,2.39,21,DIM))
        xx=np.linspace(0,5,40)
        a,b=self.graph_line(ax,xx,1.02*np.exp(-.55*xx),CYAN)
        c,d=self.graph_line(ax,xx,.18+.78*(1-np.exp(-.95*xx)),VIOLET)
        self.play(Create(a),Create(c),run_time=2.0)
        self.add(at("CTC depression",3.60,-.81,25,CYAN))
        self.add(at("L6b facilitation",3.60,1.73,25,VIOLET))
        self.caption("Qualitative illustration of LAT, not digitized biological data.",DIM,y=-2.88,size=23)
        self.caption("Our Phase 3 memory is a leaky state, not a facilitating synapse.",INK,y=-3.45,size=21)
        self.wait(2.5)
        self.fade_scene()

    def memory(self):
        self.chapter("06_persistent_state", "Can an operation outlive its original cue?",
                     "Phase 3 • frozen same-model state transplant • distinct answers • 3 seeds")
        # Donor and recipient see different sensory histories. The state alone moves.
        left,_,_=lattice(pos(-4.05,.48),.57)
        right,_,_=lattice(pos(4.05,.48),.57)
        d=box("remember A",pos(-4.05,2.11),2.65,.63,VIOLET,24)
        r=box("remember B",pos(4.05,2.11),2.65,.63,GOLD,24)
        self.play(FadeIn(left),FadeIn(right),FadeIn(d),FadeIn(r),run_time=1.1)
        self.add(at("donor history",-4.05,-.90,22,DIM))
        self.add(at("recipient history",4.05,-.90,22,DIM))
        arc=CurvedArrow(pos(-2.58,1.70),pos(2.58,1.70),angle=-.25,
                        color=VIOLET,stroke_width=4,tip_length=.18)
        self.play(Create(arc))
        pulse=glow_node(arc.get_start(),VIOLET,.10)
        self.add(pulse);self.play(MoveAlongPath(pulse,arc),run_time=1.20);self.remove(pulse)
        new=box("now follows A",pos(4.05,2.11),2.65,.63,VIOLET,24)
        self.play(Transform(r,new),Indicate(right,color=VIOLET),run_time=.9)
        t=self.d["transfer"]
        self.add(at(f"{t['fast'][0]:.1f}%",0,.42,56,CYAN))
        self.add(at("fast state follows donor\nafter one trial",0,-.30,23,INK,4.1))
        self.caption("Only the stored controller state moves. New operands and weights stay fixed.",
                     y=-2.25,size=23)
        self.caption("No cross-model or biological transplant is claimed.",DIM,y=-2.85,size=20)
        self.wait(2.5)
        self.fade_scene()
        self.add(at("Persistence fades at different rates",0,3.33,42,INK))
        ax=Axes(x_range=[0,15,3],y_range=[0,100,25],x_length=9.5,y_length=3.8,
                tips=False,axis_config={"color":DIM,"stroke_width":1.3},
                x_axis_config={"include_numbers":False},
                y_axis_config={"include_numbers":False}).move_to(pos(.20,.15))
        self.play(Create(ax))
        self.tick_labels(ax,[0,3,6,9,12,15],[0,25,50,75,100])
        base=DashedLine(ax.c2p(0,50),ax.c2p(15,50),color=DIM,stroke_width=1.2)
        self.add(base,at("chance",5.50,.15,18,DIM))
        for arm,col in (("fast",CYAN),("slow",VIOLET)):
            line,dots=self.graph_line(ax,[1,3,5,15],t[arm],col)
            self.play(Create(line),FadeIn(dots),run_time=1.30)
        self.add(at("slow: engineered rule register",2.50,2.24,21,VIOLET,6.5))
        self.add(at("fast: recurrent spatial state",2.50,-.45,22,CYAN,6.5))
        self.add(at("Delay after cue (trials)",.40,-2.16,23,DIM))
        self.caption(f"128-trial silent accuracy: fast {self.d['horizon']['fast']:.1f}%  •  slow {self.d['horizon']['slow']:.1f}%",
                     y=-2.91,size=24)
        self.add(at("Slow retention is largely inherited from initialization; not demonstrated activity-dependent facilitation.",
                    0,-3.52,18,DIM,13.4))
        self.wait(3.4)
        self.fade_scene()

    def feedback_loop(self):
        self.chapter("07_error_driven_selection", "The world becomes the teacher",
                     "Phase 4A • binary latent rule • 4% reversal hazard • 18% corrupted feedback • no external rule cue")
        # The hidden world state is intentionally visible ONLY to the viewer.
        world=box("WORLD\nhidden rule A",pos(-4.65,1.62),3.76,1.12,RED,26)
        envnote=at("viewer sees it; controller does not",-4.65,.78,18,DIM,4.0)
        state=box("persistent belief  s",pos(3.60,2.02),4.12,.82,VIOLET,27)
        choose=box("choose A or B",pos(3.60,.78),3.60,.73,GOLD,25)
        body,points,_=lattice(pos(3.6,-.87),.48)
        body_label=at("frozen lattice",3.6,-2.17,22,CYAN)
        outcomes=box("outcome  r",pos(-4.65,-1.52),3.0,.73,RED,25)
        predict=box("prediction  p",pos(-.34,.78),3.04,.73,GOLD,25)
        err=box("error  e = r − p",pos(-.34,-1.52),3.34,.73,RED,24)
        self.play(FadeIn(world),FadeIn(envnote),FadeIn(state),FadeIn(choose),FadeIn(body),FadeIn(body_label),run_time=1.4)
        self.play(GrowArrow(arrow(state.get_bottom(),choose.get_top(),VIOLET)),
                  GrowArrow(arrow(choose.get_bottom(),points[(1,1,1)],GOLD)),run_time=.8)
        self.play(FadeIn(predict),GrowArrow(arrow(choose.get_left(),predict.get_right(),GOLD)),run_time=.8)
        self.play(FadeIn(outcomes),
                  GrowArrow(arrow(pos(-5.85,1.04),pos(-5.85,-1.16),RED)),
                  Create(Line(body.get_left(),pos(1.95,-2.27),color=CYAN,stroke_width=2.4)),
                  GrowArrow(arrow(pos(1.95,-2.27),pos(-3.45,-1.88),CYAN,2.4,0)),run_time=.8)
        self.play(FadeIn(err),GrowArrow(arrow(outcomes.get_right(),err.get_left(),RED)),
                  GrowArrow(arrow(predict.get_bottom(),err.get_top(),GOLD)),run_time=.8)
        ret=CurvedArrow(err.get_right(),state.get_left(),angle=-.42,
                        color=VIOLET,stroke_width=3.5,tip_length=.16)
        self.play(Create(ret),run_time=.9)
        self.caption("p = sigmoid(u·s)       s′ = retention·s + precision·u·e       u = 2a − 1",
                     color=VIOLET,y=-2.78,size=25)
        self.play(Transform(world,box("WORLD\nhidden rule B",pos(-4.65,1.62),3.76,1.12,RED,26)),
                  Indicate(outcomes[0],color=RED),run_time=1.0)
        self.caption("Predictive-coding analogy: weight surprise. Here it is binary outcome error, not sensory error.",
                     DIM,y=-3.31,size=21)
        self.wait(3.0)
        self.fade_scene()
        # Controlled replay: actual learned weights on a fixed action/outcome sequence.
        self.add(at("One surprise. Two possible worlds.",0,3.33,42,INK))
        self.add(at("Controlled replay of the learned seed-0 controller — action held at B",0,2.73,22,DIM,13))
        ax=Axes(x_range=[0,5,1],y_range=[-1.0,1.5,.5],x_length=9.4,y_length=3.8,
                tips=False,axis_config={"color":DIM,"stroke_width":1.4},
                x_axis_config={"include_numbers":False},
                y_axis_config={"include_numbers":False}).move_to(pos(.1,.01))
        self.play(Create(ax))
        self.tick_labels(ax,[0,1,2,3,4,5],[-1,-.5,0,.5,1,1.5])
        self.add(DashedLine(ax.c2p(0,0),ax.c2p(5,0),color=DIM,stroke_width=2))
        self.add(at("B preferred",5.29,1.65,21,VIOLET,1.8))
        self.add(at("A preferred",5.29,-1.26,21,GOLD,1.8))
        self.add(at("state s",-5.62,2.04,21,DIM))
        good=replay(self.d["weights"],False); bad=replay(self.d["weights"],True)
        a,b=self.graph_line(ax,range(6),good,GREEN)
        c,d=self.graph_line(ax,range(6),bad,RED)
        # Initial paths share the first contradiction; after that they diverge.
        self.play(Create(a),FadeIn(b),run_time=1.45)
        self.play(Create(c),FadeIn(d),run_time=1.45)
        self.add(at("one false alarm",3.78,2.06,24,GREEN))
        self.add(at("repeated contradictory outcomes",1.3,-1.85,23,RED,6.2))
        self.caption("Same prior, same first error. Accumulated evidence changes the decision.",y=-2.83,size=24)
        self.add(at("Synthetic yoked feedback replay; not a measured population trace.",0,-3.46,18,DIM))
        self.wait(3.2)
        self.fade_scene()

    def evidence(self):
        self.chapter("08_measurements", "Learning changes the response to error",
                     "Phase 4A receipt • 3 seed/body pairs • 512 × 256 test trials per seed • held spatial layout")
        d=self.d["tables"]["matched"]
        self.add(at("Correct latent rule", -3.08,2.39,30,CYAN,6.3))
        self.add(at("False switch after one isolated corruption",3.32,2.39,27,RED,6.3))
        arms=[("Untrained","untrained",DIM),("Fixed gain","fixed",CYAN),
              ("Adaptive","adaptive",VIOLET),("Bayesian","bayes",GREEN),("State reset","ablated",RED)]
        self.chart_bars([(name,d[key]["rule_accuracy"],col) for name,key,col in arms],
                        -6.68,1.60,3.03,.68,2.12)
        self.chart_bars([(name,d[key]["false_switch"],col) for name,key,col in arms],
                        .05,1.60,3.00,.68,2.12)
        self.caption("Learning helps. Adaptive gain trades fewer false switches for slower real reversals.",
                     y=-2.68,size=24)
        self.caption("Fixed and adaptive accuracy are nearly tied; Bayesian observer knows the world statistics.",
                     DIM,y=-3.19,size=21)
        self.wait(3.5)
        self.fade_scene()
        self.add(at("A true reversal needs accumulating evidence",0,3.33,42,INK,13))
        self.add(at("Measured recovery after a clean reversal",0,2.77,22,DIM))
        ax=Axes(x_range=[0,4,1],y_range=[0,100,25],x_length=9.6,y_length=3.65,
                tips=False,axis_config={"color":DIM,"stroke_width":1.4}).move_to(pos(.1,.18))
        self.play(Create(ax))
        self.tick_labels(ax,[0,1,2,3,4],[0,25,50,75,100])
        legend=VGroup()
        for i,(name,key,col) in enumerate(arms[:4]):
            path,dots=self.graph_line(ax,range(5),d[key]["curve"],col)
            self.play(Create(path),FadeIn(dots),run_time=.95)
            legend.add(VGroup(Line(LEFT*.20,RIGHT*.20,color=col,stroke_width=4),
                              text(name,20,INK)).arrange(RIGHT,buff=.13))
        legend.arrange(RIGHT,buff=.44).move_to(pos(0,-2.36))
        self.play(FadeIn(legend))
        self.caption(f"By trial 3, adaptive recovers on {d['adaptive']['curve'][3]:.1f}% of selected reversals.",VIOLET,y=-2.93,size=24)
        self.add(at("Event-conditioned curves; preceding correct action and subsequent clean feedback. Denominators differ.",
                    0,-3.54,17,DIM,13.2))
        self.wait(3.0)
        self.fade_scene()
        self.add(at("Persistence has a price",0,3.33,45,INK))
        noisy=self.d["tables"]["matched"];clean=self.d["tables"]["clean"]
        self.add(at("Training ecology: noisy",-3.2,2.40,31,CYAN,6.2))
        self.add(at("Frozen transfer: clean feedback",3.25,2.40,31,GOLD,6.4))
        for x,data in ((-6.65,noisy),(.05,clean)):
            self.chart_bars([(n,data[k]["rule_accuracy"],c) for n,k,c in arms[:4]],
                            x,1.51,3.0,.68,2.12)
        self.caption("A learned policy that was useful yesterday can be too conservative today.",
                     GOLD,y=-2.26,size=27)
        self.caption("Body execution is imperfect. This test is about evidence sensitivity, not personality.",
                     DIM,y=-2.96,size=22)
        self.add(at("Matched vs clean held-layout evaluation • no retraining",0,-3.55,18,DIM))
        self.wait(3.4)
        self.fade_scene()

    def future(self):
        self.chapter("09_frontier", "The next experiment: four different childhoods",
                     "Phase 4B is a proposed experiment — no results yet • Zolnik et al. link attention to precision weighting")
        # Two-factor design (hazard × reliability), common embodiment.
        for x,label,col in [(-3.25,"Reliable feedback",GREEN),(3.25,"Noisy feedback",RED)]:
            self.add(at(label,x,2.46,26,col,5.0))
        for y,label in [(1.10,"Stable world"),(-1.15,"Volatile world")]:
            self.add(at(label,-5.97,y,20,DIM,1.8))
            for x in (-3.25,3.25):
                net,_,_=lattice(pos(x,y),.51)
                halo=Circle(radius=.34,color=VIOLET,stroke_width=1.5).move_to(pos(x,y+.90))
                core=glow_node(halo.get_center(),VIOLET,.095)
                self.play(FadeIn(net,scale=.8),Create(halo),FadeIn(core),run_time=.65)
        self.caption("Same architecture. Different histories of errors. Test the same future evidence.",
                     size=24,y=-2.71)
        self.caption("Hypothesis: shared representations, individually learned control policies.",
                     color=GOLD,size=24,y=-3.20)
        self.wait(3)
        self.fade_scene()
        net,points,_=lattice(pos(0,-.36),1.35)
        self.play(FadeIn(net,scale=.72),run_time=1.7)
        for a,b,col in [((0,0,0),(1,0,0),CYAN),((1,0,0),(1,0,1),CYAN),
                        ((1,0,1),(1,1,1),GOLD),((1,1,1),(0,1,1),VIOLET)]:
            self.pulse(points[a],points[b],col,.40)
        self.play(FadeIn(at("Can a machine learn",0,2.85,48,INK,12.9)),
                  FadeIn(at("what deserves its attention?",0,2.10,53,GOLD,13)),run_time=1.35)
        self.add(at("CorticalTransformer  •  Antti Luode",0,-2.87,26,INK))
        self.add(at("github.com/anttiluode/CorticalTransformer",0,-3.40,20,CYAN))
        self.wait(4)
        self.fade_scene(1.15)
