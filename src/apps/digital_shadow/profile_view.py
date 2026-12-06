"""Screen-by-screen view of offline particle and camera fits."""
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from half_linac.src.shared.tracking.view import Plot


PAIRING_LABELS = {
    "vm_calculation_matched": "Same archived VM calculation",
    "snapshot_matched": "Same saved machine snapshot",
    "unpaired": "Different or unverified working points",
    "synthetic": "Synthetic image archive",
}


class ProfileReplayView(QWidget):
    def __init__(self, result, *, dark=False, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.setAttribute(Qt.WA_StyledBackground)
        self.screens = result["screens"]
        self.dark = dark
        layout = QVBoxLayout(self)
        identity = QLabel(
            f"{PAIRING_LABELS[result['pairing']]}\n"
            f"Particles · {result['model_run']}\n"
            f"Image · {result['image_run']} · {result['image_snapshot_id']}"
        )
        identity.setTextFormat(Qt.PlainText)
        identity.setWordWrap(True)
        layout.addWidget(identity)
        self.screen = QComboBox()
        self.screen.addItems([row["screen"] for row in self.screens])
        layout.addWidget(self.screen)
        graphs = QHBoxLayout()
        layout.addLayout(graphs, 1)
        self.plots = {}
        for plane in "xy":
            plot = Plot()
            self.plots[plane] = plot
            graphs.addWidget(plot, 1)
        self.details = QLabel()
        self.details.setTextFormat(Qt.PlainText)
        self.details.setWordWrap(True)
        layout.addWidget(self.details)
        self.screen.currentIndexChanged.connect(self.redraw)
        self.redraw()

    def redraw(self):
        index = self.screen.currentIndex()
        row = self.screens[index] if index >= 0 else {}
        planes = row.get("planes", {})
        lines = []
        blocked = {}
        for plane, plot in self.plots.items():
            ax = plot.ax
            ax.clear()
            ax.set_xlabel(f"{plane} from camera center (mm)")
            ax.set_ylabel("Relative signal")
            data = planes.get(plane)
            if data:
                axis = data["position_mm"]
                widths = []
                for key, label, color in (("model", "Model", "#259990"), ("observed", "Image", "#c77632")):
                    profile = data[key]
                    ax.plot(axis, profile["relative_signal"], color=color, label=label)
                    if "fit_relative" in profile:
                        ax.plot(axis, profile["fit_relative"], "--", color=color, label=f"{label} fit")
                    width = profile["sigma_mm"]
                    status = profile["status"].replace("_", " ")
                    text = f"{width:.4g} mm ({status})" if width is not None else profile.get("detail", status)
                    widths.append(f"{label} {text}")
                ax.legend(fontsize=8)
                ax.grid(alpha=.15)
                lines.append(f"{plane.upper()} · σ: {' · '.join(widths)} · Full particle RMS {data['particle_rms_mm']:.4g} mm")
                if "sigma_difference_mm" in data:
                    delta = data["sigma_difference_mm"]
                    if delta is not None:
                        lines.append(f"{plane.upper()} · Image − model σ {delta:+.4g} mm")
                    else:
                        for note in data["comparison_notes"]:
                            blocked.setdefault(note, []).append(plane.upper())
            else:
                ax.set_title("Profile unavailable", fontsize=10)
            plot.toolbar.update()
            plot.toolbar.push_current()
            plot.theme(self.dark)
        if planes:
            lines.append(f"Particles in frame {row['particles_in_frame_fraction']:.1%} · In ROI {row['particles_in_roi_fraction']:.1%}")
        if blocked:
            lines.append("σ difference unavailable · " + " · ".join(f"{'/'.join(p)} {note}" for note, p in blocked.items()))
        self.details.setText("\n".join(lines) or row.get("detail", "No saved images"))
