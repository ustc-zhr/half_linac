"""Shared tracking plots. Renderers consume only beam_tracking_result_v1 data."""
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QComboBox, QLabel, QSplitter
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT

PROFILE_AXES = {'X profile': 'x', 'Y profile': 'y'}
PROJECTIONS = ('Screen', *PROFILE_AXES, 'X phase space', 'Y phase space', 'Time–energy')


class PlotToolbar(NavigationToolbar2QT):
    toolitems = tuple(item for item in NavigationToolbar2QT.toolitems
                      if item[0] in ('Home', 'Pan', 'Zoom', 'Save'))


class Plot(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.figure = Figure(figsize=(4, 3), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.ax = self.figure.add_subplot(111)
        self.toolbar = PlotToolbar(self.canvas, self, coordinates=False)
        self.toolbar.setToolButtonStyle(Qt.ToolButtonTextOnly)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)
        self.setMinimumSize(180, 150)

    def theme(self, dark):
        bg, fg = ('#10171c', '#d7e2ea') if dark else ('#fffdf9', '#314049')
        self.figure.set_facecolor(bg)
        self.ax.set_facecolor(bg)
        self.ax.tick_params(colors=fg, labelsize=8)
        self.ax.xaxis.label.set_color(fg)
        self.ax.yaxis.label.set_color(fg)
        self.ax.title.set_color(fg)
        for spine in self.ax.spines.values():
            spine.set_color(fg)
        self.toolbar.setStyleSheet(f'QToolButton {{ color: {fg}; background: {bg}; border: none; padding: 4px; font-size: 11px; }} QToolButton:checked {{ background: #35766c; }}')
        self.canvas.draw_idle()


def draw_curve(ax, name, curve, *, baseline=False):
    if 'error' in curve:
        ax.set_title('Unavailable: ' + curve['error'], fontsize=9, wrap=True)
        return
    labels = curve.get('labels', ['X', 'Y'])
    for index, (key, color) in enumerate((('x', '#45bfa9'), ('y', '#609fea'))):
        if key in curve:
            ax.plot(curve['s'], curve[key], '--' if baseline else '-', color=color,
                    label=labels[index] + (' baseline' if baseline else ''))
    ax.set_ylabel(f"{name} ({curve['unit']})")
    ax.set_xlabel('s (m)')
    ax.legend(fontsize=8)
    ax.grid(alpha=.15)


def draw_screen(ax, screen, projection='Screen'):
    if projection in PROFILE_AXES:
        draw_profile(ax, screen, PROFILE_AXES[projection])
        return
    data = screen if projection == 'Screen' else screen.get('projections', {}).get(projection, {})
    if 'image' in data:
        ax.imshow(data['image'], extent=data['extent'], origin='lower',
                  aspect='equal' if projection == 'Screen' else 'auto', cmap='viridis')
    else:
        ax.set_title('Unavailable: ' + data.get('error', screen.get('error', 'No projection output')),
                     fontsize=9, wrap=True)
    axes = data.get('axes', ('x (mm)', 'y (mm)'))
    ax.set_xlabel(axes[0])
    ax.set_ylabel(axes[1])


def draw_profile(ax, screen, plane):
    profile = screen.get('beam_profiles', {}).get(plane)
    ax.set_aspect('auto')
    ax.set_xlabel(f'{plane} (mm)')
    ax.set_ylabel('Particles / bin')
    if profile is None:
        ax.set_title(screen.get('error', 'No saved profile for this run'), fontsize=9, wrap=True)
        return
    edges = np.asarray(profile['bin_edges_mm'])
    ax.stairs(profile['counts'], edges, color='#42a79c', label='Particle counts')
    if profile['status'] == 'fitted':
        centers = (edges[:-1] + edges[1:]) * 0.5
        ax.plot(centers, profile['fitted_counts'], color='#d78a43', label='Gaussian fit')
        quality = profile['quality']['status']
        residual = profile['quality']['fit_residual']
        ax.set_title(f"Normalized fit residual {residual:.1%} · {quality.replace('_', ' ')}", fontsize=9)
    else:
        ax.set_title('Fit unavailable: ' + profile['error'], fontsize=9, wrap=True)
    ax.legend(fontsize=8)
    ax.grid(alpha=.15)


def gaussian_width_summary(screen):
    profiles = screen.get('beam_profiles', {})
    if not profiles:
        return ''
    widths = []
    for plane in ('x', 'y'):
        fit = profiles.get(plane, {})
        if fit.get('status') == 'fitted':
            warning = '' if fit['quality']['usable'] else f" ({fit['quality']['status'].replace('_', ' ')})"
            widths.append(f"{plane.upper()} {fit['sigma_mm']:.4g}{warning}")
        else:
            widths.append(f'{plane.upper()} unavailable')
    return 'Gaussian σ (mm): ' + ' · '.join(widths)


def screen_summary(screen):
    if 'image' not in screen:
        return 'Unavailable: ' + screen.get('error', 'No screen output')
    rows = []
    for label, x, y in (('Centroid', 'cx', 'cy'), ('RMS', 'sx', 'sy')):
        if x in screen and y in screen:
            rows.append(f'{label} (mm): X {screen[x]:.4g} · Y {screen[y]:.4g}')
    return '\n'.join(filter(None, (*rows, gaussian_width_summary(screen))))


class TrackingView(QWidget):
    """Archive viewer reusable independently of VM and DT controls."""
    def __init__(self, result, *, dark=False, parent=None):
        super().__init__(parent)
        self.result, self.dark = result, dark
        layout = QVBoxLayout(self)
        stages = result.get('stages', [])
        if stages:
            label = QLabel(' → '.join(f"{s['name']} · {s['status']}" for s in stages))
            label.setWordWrap(True)
            label.setTextFormat(Qt.PlainText)
            layout.addWidget(label)
        split = QSplitter(Qt.Horizontal)
        layout.addWidget(split, 1)
        for kind in ('curve', 'screen'):
            page = QWidget()
            box = QVBoxLayout(page)
            header = QHBoxLayout()
            choice = QComboBox()
            setattr(self, kind + '_choice', choice)
            header.addWidget(choice, 1)
            if kind == 'screen':
                self.projection = QComboBox()
                self.projection.addItems(PROJECTIONS)
                header.addWidget(self.projection)
            box.addLayout(header)
            plot = Plot()
            setattr(self, kind + '_plot', plot)
            box.addWidget(plot, 1)
            if kind == 'screen':
                self.screen_metrics = QLabel()
                self.screen_metrics.setTextFormat(Qt.PlainText)
                self.screen_metrics.setWordWrap(True)
                box.addWidget(self.screen_metrics)
            split.addWidget(page)
        self.curve_choice.addItems(list(result.get('curves', {})))
        if 'Beam Size' in result.get('curves', {}):
            self.curve_choice.setCurrentText('Beam Size')
        preferred = None
        for key, screen in result.get('screens', {}).items():
            self.screen_choice.addItem(f"{screen['name']} · {screen['s']:g} m", key)
            if preferred is None and 'image' in screen:
                preferred = key
        if preferred is not None:
            self.screen_choice.setCurrentIndex(self.screen_choice.findData(preferred))
        for choice in (self.curve_choice, self.screen_choice, self.projection):
            choice.currentIndexChanged.connect(self.redraw)
        self.redraw()

    def redraw(self):
        self.curve_plot.ax.clear()
        name = self.curve_choice.currentText()
        draw_curve(self.curve_plot.ax, name, self.result.get('curves', {}).get(name, {'error': 'No curves'}))
        self.screen_plot.ax.clear()
        screen = self.result.get('screens', {}).get(self.screen_choice.currentData(), {})
        draw_screen(self.screen_plot.ax, screen, self.projection.currentText())
        self.screen_metrics.setText(screen_summary(screen))
        for plot in (self.curve_plot, self.screen_plot):
            plot.toolbar.update()
            plot.toolbar.push_current()
            plot.theme(self.dark)


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    from PyQt5.QtWidgets import QApplication
    from half_linac.src.shared.runtime_state import read_runtime_state
    from half_linac.src.shared.digital_shadow.session import file_digest
    parser = argparse.ArgumentParser(description='View an archived VM or DT tracking run without a solver or IOC')
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    manifest = read_runtime_state(args.run / 'manifest.json')
    path = args.run / 'tracking-view.json'
    if manifest.get('artifacts', {}).get(path.name) != file_digest(path):
        parser.error('Tracking view failed the archive checksum check')
    result = read_runtime_state(path)
    if result.get('schema') != 'beam_tracking_result_v1':
        parser.error('Unsupported tracking result schema')
    app = QApplication([])
    window = TrackingView(result)
    window.setWindowTitle('Beam evolution · ' + args.run.name)
    window.resize(1100, 650)
    window.show()
    raise SystemExit(app.exec_())
