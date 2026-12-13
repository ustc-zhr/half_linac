"""Read-only details and bounded log tails for one tracking submission."""
from datetime import datetime, timezone
import json

from PyQt5.QtWidgets import QComboBox, QDialog, QHBoxLayout, QPlainTextEdit, QPushButton, QVBoxLayout

from half_linac.src.shared.runtime_state import read_runtime_state


def elapsed(status):
    try:
        start = datetime.fromisoformat(status['started_at'])
        end = datetime.fromisoformat(status['finished_at']) if status.get('finished_at') else datetime.now(timezone.utc)
        seconds = max(0, int((end - start).total_seconds()))
    except (KeyError, ValueError, TypeError):
        return ''
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f'{hours:d}:{minutes:02d}:{seconds:02d}' if hours else f'{minutes:d}:{seconds:02d}'


class JobDetails(QDialog):
    def __init__(self, root, status, parent=None):
        super().__init__(parent)
        self.root, self.status = root.resolve(), dict(status)
        self.setWindowTitle(f"Tracking job · {status['id'][:8]}")
        self.resize(760, 460)
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.files = QComboBox()
        row.addWidget(self.files, 1)
        refresh = QPushButton('Refresh')
        refresh.clicked.connect(self.refresh)
        row.addWidget(refresh)
        layout.addLayout(row)
        self.viewer = QPlainTextEdit()
        self.viewer.setReadOnly(True)
        layout.addWidget(self.viewer)
        self.files.currentIndexChanged.connect(self.show_file)
        self.refresh()

    def refresh(self):
        try:
            latest = read_runtime_state(self.root / 'tracking/status.json')
            if latest.get('id') == self.status['id']:
                self.status = latest
        except (OSError, ValueError):
            pass
        selected = self.files.currentData()
        self.files.blockSignals(True)
        self.files.clear()
        self.files.addItem('Job status and submitted parameters', None)
        logs = set()
        for relative in self.status.get('directories', []):
            directory = (self.root / relative).resolve()
            if directory.is_relative_to(self.root) and directory.is_dir():
                logs.update(path.resolve() for path in directory.rglob('*.log')
                            if path.resolve().is_relative_to(self.root))
        for path in sorted(logs):
            self.files.addItem(str(path.relative_to(self.root)), str(path))
        self.files.setCurrentIndex(max(0, self.files.findData(selected)))
        self.files.blockSignals(False)
        self.show_file()

    def show_file(self):
        path = self.files.currentData()
        if path is None:
            status = self.status
            text = '\n'.join(f'{label}: {status[key]}' for key, label in
                             [('id', 'Job'), ('phase', 'Status'), ('started_at', 'Started'),
                              ('finished_at', 'Finished'), ('updated_at', 'Last update')]
                             if status.get(key))
            text += '\n\n' + status.get('message', '')
            text += '\n\nSubmitted parameters:\n' + json.dumps(status.get('settings', {}), ensure_ascii=False, indent=2)
            if self.files.count() == 1:
                text += '\n\nNo engine log is available for this job yet.'
        else:
            try:
                with open(path, 'rb') as stream:
                    stream.seek(0, 2)
                    size = stream.tell()
                    stream.seek(max(0, size - 65536))
                    text = stream.read(65536).decode('utf-8', errors='replace')
                text = path + ('\n[Last 64 KiB]\n\n' if size > 65536 else '\n\n') + text
            except OSError as error:
                text = f'Cannot read {path}: {error}'
        self.viewer.setPlainText(text)
