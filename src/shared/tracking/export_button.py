"""Background run export shared by the operator GUIs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QFileDialog, QMessageBox, QPushButton

from .archive import export_run

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='run-export')


class ExportRunButton(QPushButton):
    def __init__(self, source, parent=None):
        super().__init__('Export run…', parent)
        self.source = source
        self.future = None
        self.timer = QTimer(self)
        self.timer.setInterval(150)
        self.timer.timeout.connect(self._poll)
        self.clicked.connect(self._choose)
        self.setToolTip('Export inputs, raw outputs, logs, dependencies and SHA-256 checksums to ZIP')

    def _choose(self):
        directory = self.source()
        if not directory or not (Path(directory) / 'manifest.json').is_file():
            QMessageBox.information(self, 'Export run', 'Select a finished run with a saved run directory.')
            return
        filename, _ = QFileDialog.getSaveFileName(self, 'Export complete run',
            str(Path.home() / (Path(directory).name + '.zip')), 'Run package (*.zip)')
        if not filename:
            return
        if not filename.lower().endswith('.zip'):
            filename += '.zip'
        self.setEnabled(False)
        self.setText('Exporting…')
        self.future = _executor.submit(export_run, directory, filename)
        self.timer.start()

    def _poll(self):
        if not self.future.done():
            return
        self.timer.stop()
        self.setText('Export run…')
        self.setEnabled(True)
        try:
            path = self.future.result()
        except Exception as error:
            QMessageBox.warning(self, 'Run export failed', str(error))
        else:
            QMessageBox.information(self, 'Run exported', str(path))
        self.future = None
