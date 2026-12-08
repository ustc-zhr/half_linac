"""Read-only layout of the HALF P0 injector, in metres from the cathode."""
from dataclasses import dataclass

from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle


@dataclass(frozen=True)
class InjectorElement:
    name: str
    kind: str
    start: float
    end: float

    @property
    def center(self):
        return (self.start + self.end) / 2

    def description(self):
        if self.kind == 'Solenoid':
            return f'{self.name} · Solenoid field center · z = {self.start:g} m'
        if self.kind == 'Handoff':
            return f'{self.name} · z = {self.start:.9g} m → ALL_MAIN / C#1 entrance · s = 0 m'
        return f'{self.name} · {self.kind} field · z = {self.start:.9g}–{self.end:.9g} m'


def p0_layout():
    """Type-112 field extents from P0 ImpactT.in (SHA-256 a13f4500…), and aperture plane 264."""
    from half_linac.src.shared.digital_shadow.solenoid_map import COILS

    return (
        InjectorElement('DC gun', 'Gun', 0., .065),
        InjectorElement('Prebuncher', 'RF', .50, .70),
        InjectorElement('Buncher', 'RF', 1.01694, 2.3292399),
        InjectorElement('L01A', 'RF', 2.9025362, 5.9454308),
        InjectorElement('L01B', 'RF', 6.1565863, 9.1994809),
        *(InjectorElement(name, 'Solenoid', cm / 100, cm / 100) for name, (_, cm) in COILS.items()),
        InjectorElement('Plane 264', 'Handoff', 9.2994809, 9.2994809),
    )


def hit_region(elements, z, y, tolerance):
    if y is None or not -.96 <= y <= 1.15:
        return None
    # Prefer the symbol under the pointer over an adjacent symbol's hit padding.
    hits = []
    for index, e in enumerate(elements):
        if (e.kind == 'Solenoid') != (y < -.05):
            continue
        distance = max(e.start - z, z - e.end, 0)
        if distance <= tolerance:
            hits.append((distance, abs(z - e.center), index))
    return min(hits)[2] if hits else None


def draw_layout(ax, elements, selected, foreground, background):
    colors = {'Gun': '#dc8652', 'RF': '#a67ace', 'Solenoid': '#259c93', 'Handoff': '#bd923b'}
    ax.plot([0, elements[-1].end], [.22, .22], color=foreground, lw=.8, alpha=.55, zorder=0)
    lo, hi = ax.get_xlim()
    scale = ax.bbox.width / (hi - lo)
    labels = []
    for index, e in enumerate(elements):
        if e.end < lo or e.start > hi:
            continue
        color = colors[e.kind]
        edge = foreground if index == selected else color
        lw = 1.8 if index == selected else 1.
        if e.kind == 'Solenoid':
            ax.plot([e.center, e.center], [.04, -.28], color=color, lw=lw)
            ax.plot(e.center, -.28, 'o', ms=6, mfc=background, mec=edge, mew=lw)
        elif e.kind == 'Handoff':
            ax.plot([e.start, e.start], [-.12, .58], color=edge, lw=lw, linestyle='--')
            ax.plot(e.start, .22, '>', color=color, ms=5)
        else:
            ax.add_patch(Rectangle((e.start, .06), e.end - e.start, .32,
                                   facecolor=color, edgecolor=edge, lw=lw))
        coil = e.kind == 'Solenoid'
        if lo <= e.center <= hi:
            labels.append((index != selected, index, coil))
    # Keep the selected label and suppress collisions independently on each row.
    occupied = {True: [], False: []}
    renderer = ax.figure.canvas.get_renderer()
    for _, index, coil in sorted(labels):
        e = elements[index]
        x = (e.center - lo) * scale
        weight = 'bold' if selected == index else 'normal'
        width, _, _ = renderer.get_text_width_height_descent(e.name, FontProperties(size=8, weight=weight), False)
        half_width = width / 2 + 2
        if any(abs(x - center) < half_width + width for center, width in occupied[coil]):
            continue
        occupied[coil].append((x, half_width))
        ax.text(e.center, -.52 if coil else .55, e.name, ha='center',
                va='top' if coil else 'bottom', color=foreground, fontsize=8,
                fontweight=weight, clip_on=True)
