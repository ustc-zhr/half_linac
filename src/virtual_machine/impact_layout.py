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

    @property
    def schematic_half_height(self):
        if self.kind == 'Solenoid':
            return .43 if self.name in ('SM01', 'SL01-1', 'SL01-2') else .22
        return .32 if self.kind == 'Handoff' else .16

    def description(self):
        if self.kind == 'Solenoid':
            length_cm = (self.end - self.start) * 100
            return (f'{self.name} · Solenoid center z = {self.center:g} m · Body length ≈ {length_cm:g} cm'
                    f' · z ≈ {self.start:g}–{self.end:g} m')
        if self.kind == 'Handoff':
            return f'{self.name} · z = {self.start:.9g} m → ALL_MAIN / C#1 entrance · s = 0 m'
        return f'{self.name} · {self.kind} field · z = {self.start:.9g}–{self.end:.9g} m'


def p0_layout():
    """Type-112 field extents from P0 ImpactT.in (SHA-256 a13f4500…), and aperture plane 264."""
    from half_linac.src.shared.digital_shadow.solenoid_map import COILS

    # Operator estimates of the physical bodies used on the drawing.
    body_lengths_cm = {'SS01': 4, 'SS02': 4, 'SM01': 40, 'SL01-1': 40, 'SL01-2': 40}
    solenoids = []
    for name, length_cm in body_lengths_cm.items():
        _, center_cm = COILS[name]
        start = (center_cm - length_cm / 2) / 100
        end = (center_cm + length_cm / 2) / 100
        solenoids.append(InjectorElement(name, 'Solenoid', start, end))
    return (
        InjectorElement('DC gun', 'Gun', 0., .065),
        InjectorElement('Prebuncher', 'RF', .50, .70),
        InjectorElement('Buncher', 'RF', 1.01694, 2.3292399),
        InjectorElement('L01A', 'RF', 2.9025362, 5.9454308),
        InjectorElement('L01B', 'RF', 6.1565863, 9.1994809),
        *solenoids,
        InjectorElement('Plane 264', 'Handoff', 9.2994809, 9.2994809),
    )


def hit_region(elements, z, y, tolerance):
    if y is None or not -.96 <= y <= 1.15:
        return None
    hits = []
    for index, e in enumerate(elements):
        coil = e.kind == 'Solenoid'
        within_height = abs(y) <= e.schematic_half_height
        if not within_height and coil != (y < 0):
            continue
        distance = max(e.start - z, z - e.end, 0)
        if distance <= tolerance:
            # Prefer a visible body to a label, then the foreground RF at an overlap.
            hits.append((not within_height, distance, coil, abs(z - e.center), index))
    return min(hits)[-1] if hits else None


def draw_layout(ax, elements, selected, foreground, background):
    colors = {'Gun': '#dc8652', 'RF': '#a67ace', 'Solenoid': '#259c93', 'Handoff': '#bd923b'}
    ax.plot([0, elements[-1].end], [0, 0], color=foreground, lw=.8, alpha=.55, zorder=0)
    lo, hi = ax.get_xlim()
    scale = ax.bbox.width / (hi - lo)
    labels = []
    for index, e in enumerate(elements):
        if e.end < lo or e.start > hi:
            continue
        color = colors[e.kind]
        edge = foreground if index == selected else color
        lw = 1.8 if index == selected else 1.
        coil = e.kind == 'Solenoid'
        half = e.schematic_half_height
        if e.kind == 'Handoff':
            ax.plot([e.start, e.start], [-half, half], color=edge, lw=lw, linestyle='--')
            ax.plot(e.start, 0, '>', color=color, ms=5)
        else:
            ax.add_patch(Rectangle((e.start, -half), e.end - e.start, 2 * half,
                                   facecolor=color, edgecolor=edge, lw=lw, zorder=1 if coil else 2))
            if coil:
                ax.plot([e.start, e.end], [0, 0], color=background, lw=.8,
                        solid_capstyle='butt', zorder=1.1)
        if lo <= e.center <= hi:
            priority = (0 if index == selected else 1 if e.kind in ('Gun', 'Handoff')
                        else 2 if e.kind == 'RF' and e.end - e.start > 1 else 3)
            labels.append((priority, index, coil))
    # Keep the selected label and suppress collisions independently on each row.
    occupied = {True: [], False: []}
    renderer = ax.figure.canvas.get_renderer()
    for priority, index, coil in sorted(labels):
        e = elements[index]
        x = (e.center - lo) * scale
        weight = 'bold' if selected == index else 'normal'
        width, _, _ = renderer.get_text_width_height_descent(e.name, FontProperties(size=8, weight=weight), False)
        half_width = width / 2 + 2
        if priority <= 1:
            x = max(half_width, min(x, ax.bbox.width - half_width))
        elif x - half_width < 0 or x + half_width > ax.bbox.width:
            continue
        if any(abs(x - center) < half_width + width for center, width in occupied[coil]):
            continue
        occupied[coil].append((x, half_width))
        ax.text(lo + x / scale, -.52 if coil else .55, e.name, ha='center',
                va='top' if coil else 'bottom', color=foreground, fontsize=8,
                fontweight=weight, clip_on=True)
