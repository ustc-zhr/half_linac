"""Transient nearest-sample readouts; no interpolation or plot-image changes."""
import numpy as np
from PyQt5.QtCore import QEvent, QObject, QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QPainter, QPen
from PyQt5.QtWidgets import QLabel, QWidget
from matplotlib.colors import to_hex

from half_linac.src.virtual_machine.workbench_data import format_number


class SampleOverlay(QWidget):
    """Qt-only guide and dots: never part of the saved Matplotlib figure."""
    def __init__(self, canvas):
        super().__init__(canvas)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.hide()

    def show_sample(self, plot, position, series, index):
        canvas, ax = plot.canvas, plot.ax
        ratio = canvas.devicePixelRatioF()
        self.setGeometry(canvas.rect())
        self.clip = QRectF(ax.bbox.x0 / ratio, canvas.height() - ax.bbox.y1 / ratio,
                          ax.bbox.width / ratio, ax.bbox.height / ratio)
        self.sample_x = ax.get_xaxis_transform().transform((position, 0))[0] / ratio
        self.foreground = QColor(to_hex(ax.yaxis.label.get_color()))
        self.background = QColor(to_hex(ax.get_facecolor()))
        self.points = []
        for line, (_, values) in zip(ax.lines, series):
            if not np.isfinite(values[index]):
                continue
            px, py = ax.transData.transform((position, values[index]))
            point = QPointF(px / ratio, canvas.height() - py / ratio)
            if self.clip.contains(point):
                self.points.append((point, QColor(to_hex(line.get_color()))))
        self.show()
        self.raise_()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setClipRect(self.clip)
        guide = QColor(self.foreground)
        guide.setAlpha(110)
        painter.setPen(QPen(guide, 1, Qt.DashLine))
        painter.drawLine(QPointF(self.sample_x, self.clip.top()),
                         QPointF(self.sample_x, self.clip.bottom()))
        painter.setPen(QPen(self.background, 1.2))
        for point, color in self.points:
            painter.setBrush(color)
            painter.drawEllipse(point, 4, 4)


class CurveReadout(QObject):
    def __init__(self, plot):
        super().__init__(plot.canvas)
        self.plot = plot
        self.overlay = SampleOverlay(plot.canvas)
        self.label = QLabel(plot.canvas)
        self.label.setObjectName('curveReadout')
        self.label.setTextFormat(Qt.PlainText)
        self.label.setWordWrap(True)
        self.label.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.label.hide()
        self.clear()
        plot.canvas.installEventFilter(self)
        plot.canvas.mpl_connect('motion_notify_event', self.motion)
        for event in ('axes_leave_event', 'figure_leave_event', 'button_press_event'):
            plot.canvas.mpl_connect(event, self.hide)
        plot.canvas.mpl_connect('draw_event', self.hide)

    def clear(self):
        self.positions = np.array([])
        self.series = []
        self.hide()

    def hide(self, *args):
        self.label.hide()
        self.overlay.hide()

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Leave, QEvent.Hide, QEvent.Resize):
            self.hide()
        # The metric explanation remains available on its selector. Suppress
        # the inherited canvas tooltip so it cannot cover the sample readout.
        if event.type() == QEvent.ToolTip and self.positions.size:
            return True
        return super().eventFilter(watched, event)

    def set_curve(self, curve, coordinate):
        self.clear()
        if 'error' in curve:
            return
        self.positions = np.asarray(curve.get('s', []), dtype=float)
        self.coordinate, self.unit = coordinate, curve.get('unit', '')
        labels = curve.get('labels', ['X', 'Y'])
        for index, key in enumerate(('x', 'y')):
            if key in curve:
                values = np.asarray(curve[key], dtype=float)
                if values.ndim == 1 and values.shape == self.positions.shape:
                    self.series.append((labels[index] if index < len(labels) else key.upper(), values))
        if self.positions.ndim != 1 or not self.series:
            self.clear()

    def motion(self, event):
        ax = self.plot.ax
        if (event.inaxes is not ax or event.xdata is None or not np.isfinite(event.xdata)
                or self.plot.toolbar.mode or event.button is not None or not self.series
                or not self.plot.canvas.isVisible()):
            self.hide()
            return
        low, high = sorted(ax.get_xlim())
        valid = (np.isfinite(self.positions) & (self.positions >= low) & (self.positions <= high)
                 & np.any([np.isfinite(values) for _, values in self.series], axis=0))
        indices = np.flatnonzero(valid)
        if not len(indices):
            self.hide()
            return
        distance = np.abs(self.positions[indices] - event.xdata)
        nearest = indices[distance == distance.min()]
        # Thin elements may share s in ELEGANT. At a tie, choose the recorded
        # sample closest vertically to the pointer, keeping both planes together.
        if len(nearest) > 1 and event.ydata is not None and np.isfinite(event.ydata):
            distances = np.asarray([np.abs(values[nearest] - event.ydata) for _, values in self.series])
            distances[~np.isfinite(distances)] = np.inf
            index = nearest[np.argmin(distances.min(axis=0))]
        else:
            index = nearest[0]
        lines = ['Displayed result · nearest sample',
                 f'{self.coordinate} = {format_number(self.positions[index])} m']
        lines.extend(f'{name}: {format_number(values[index])} {self.unit}'.rstrip()
                     for name, values in self.series)
        label, canvas = self.label, self.plot.canvas
        label.setText('\n'.join(lines))
        label.setMaximumWidth(max(80, canvas.width() - 16))
        label.adjustSize()
        # Matplotlib events use physical pixels and a bottom-left origin.
        ratio = canvas.devicePixelRatioF()
        x, y = event.x / ratio, canvas.height() - event.y / ratio
        left = x + 14 if x + 14 + label.width() < canvas.width() else x - 14 - label.width()
        top = y + 14 if y + 14 + label.height() < canvas.height() else y - 14 - label.height()
        self.overlay.show_sample(self.plot, self.positions[index], self.series, index)
        right, bottom = canvas.width() - label.width() - 4, canvas.height() - label.height() - 4
        candidates = [(left, top), (left, y - 14 - label.height()), (left, y + 14),
                      (4, 4), (right, 4), (4, bottom), (right, bottom)]
        rectangles = [QRectF(max(4, min(a, right)), max(4, min(b, bottom)),
                             label.width(), label.height()) for a, b in candidates]
        # Prefer the cursor-adjacent position, but keep the sampled dots visible.
        chosen = min(rectangles, key=lambda rect: sum(
            rect.adjusted(-6, -6, 6, 6).contains(point) for point, _ in self.overlay.points))
        label.move(round(chosen.x()), round(chosen.y()))
        label.show()
        label.raise_()
