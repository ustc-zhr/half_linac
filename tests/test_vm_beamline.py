"""Schematic geometry and navigation remain separate from physical positions."""
import os
import unittest
from types import SimpleNamespace
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtWidgets import QApplication
from half_linac.src.virtual_machine.beamline_view import BeamlineView, schematic_spans
from half_linac.src.virtual_machine.impact_layout import p0_layout
from half_linac.src.virtual_machine.workbench_data import occurrences


class BeamlineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_compression_repeated_selection_and_navigation(self):
        elements = occurrences(dict(usedline=['Q','D','Q','W'], lattice={
            'Q': dict(TYPE='QUAD', L=0), 'D': dict(TYPE='DRIF', L=20),
            'W': dict(TYPE='WATCH', L=0)}))
        spans = schematic_spans(elements)
        self.assertTrue(spans[1][2])
        self.assertEqual(elements[2]['s'], 20)
        self.assertTrue(all(spans[i][1] < spans[i+1][0] for i in range(3)))
        selected = []
        view = BeamlineView(selected.append)
        view.resize(900,180); view.show()
        view.update_line(elements, 2, True, reset=True)
        self.app.processEvents()
        self.assertEqual(view._name(2), 'Q [2/2]')
        center = sum(spans[2][:2])/2
        event = SimpleNamespace(inaxes=view.ax, xdata=center, ydata=0, x=300, button=1)
        view._down(event); view._up(event)
        self.assertEqual(selected, [2])
        full = view.ax.get_xlim()
        view._scroll(SimpleNamespace(inaxes=view.ax,xdata=center,button='up'))
        self.assertLess(view.ax.get_xlim()[1]-view.ax.get_xlim()[0],full[1]-full[0])
        view.fit_line()
        self.assertEqual(view.ax.get_xlim(), full)
        view._down(event)
        view._move(SimpleNamespace(x=340))
        view._up(event)
        self.assertEqual(selected, [2])
        view.update_line(elements,2,False)
        self.assertEqual(elements[2]['s'],20)
        view.close()

    def test_p0_geometry_stage_navigation_and_overlapping_fields(self):
        injector = p0_layout()
        regions = {e.name: e for e in injector}
        self.assertEqual(regions['DC gun'].start, 0.)
        for name, start, end in [('SS01', .38, .42), ('SS02', .90, .94), ('SM01', 1.11, 1.51),
                                 ('SL01-1', 3.04, 3.44), ('SL01-2', 3.45, 3.85)]:
            self.assertEqual((regions[name].start, regions[name].end), (start, end))
        self.assertLess(regions['L01A'].start, regions['SL01-1'].center)
        self.assertLess(regions['SL01-2'].center, regions['L01A'].end)
        self.assertAlmostEqual(regions['Plane 264'].start - regions['L01B'].end, .100)
        downstream = occurrences(dict(usedline=['Q', 'D', 'Q'], lattice={
            'Q': dict(TYPE='QUAD'), 'D': dict(TYPE='DRIF', L=30)}))
        selected = []
        view = BeamlineView(selected.append, injector=injector)
        self.addCleanup(view.close)
        view.resize(1000, 155)
        view.show()
        self.app.processEvents()
        view.update_line(downstream, 2, True, reset=True)
        view.zoom_selection()
        downstream_limits = view.ax.get_xlim()
        view.stage_tabs.setCurrentIndex(0)
        patches = {p.get_x(): p for p in view.ax.patches}
        for e in injector:
            if e.kind == 'Handoff':
                continue
            patch = patches[e.start]
            self.assertAlmostEqual(patch.get_width(), e.end - e.start)
            self.assertAlmostEqual(patch.get_y() + patch.get_height() / 2, 0.)
        short_height = patches[regions['SS01'].start].get_height()
        self.assertEqual(patches[regions['SS02'].start].get_height(), short_height)
        for name, cavity in [('SM01', 'Buncher'), ('SL01-1', 'L01A'), ('SL01-2', 'L01A')]:
            coil = patches[regions[name].start]
            rf = patches[regions[cavity].start]
            self.assertGreater(coil.get_height(), max(short_height, rf.get_height()))
            self.assertLess(coil.get_zorder(), rf.get_zorder())
        self.assertIn('9.2994809 m', view.hint.text())
        self.assertIn('C#1 entrance', view.hint.text())

        def click(z, y):
            event = SimpleNamespace(inaxes=view.ax, xdata=z, ydata=y, x=320, button=1)
            view._down(event)
            view._up(event)
        click(3.24, 0)
        self.assertIn('L01A', view.hint.text())
        click(3.24, .32)
        self.assertIn('SL01-1', view.hint.text())
        click(.39, 0)
        self.assertIn('SS01 · Solenoid center z = 0.4 m · Body length ≈ 4 cm', view.hint.text())
        click(3.46, -.28)
        self.assertIn('SL01-2', view.hint.text())
        click(3.43, -.28)
        self.assertIn('SL01-1 · Solenoid center z = 3.24 m · Body length ≈ 40 cm', view.hint.text())
        self.assertIn('z ≈ 3.04–3.44 m', view.hint.text())
        view.zoom_selection()
        injector_limits = view.ax.get_xlim()
        view.update_line(downstream, 2, False)
        self.assertEqual(view.ax.get_xlim(), injector_limits)
        view.stage_tabs.setCurrentIndex(1)
        self.assertEqual(view.ax.get_xlim(), downstream_limits)
        self.assertEqual(view.selected, 2)
        self.assertEqual(selected, [])
        view.stage_tabs.setCurrentIndex(0)
        self.assertEqual(view.ax.get_xlim(), injector_limits)
        view.update_line([], None, True, reset=True)
        self.assertEqual(view.ax.get_xlim(), injector_limits)
        view.stage_tabs.setCurrentIndex(1)
        self.assertFalse(view.zoom_button.isEnabled())
