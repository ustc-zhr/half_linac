"""Disposable, synchronous subset of the HALF VM. Run only in a fresh process."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile

import numpy as np


QUADS = ("QL07", "QL08", "QL09")
SCREENS = ("PRF04", "PRF06")
HOST = "127.0.0.1"
HALF = Path(__file__).resolve().parents[3] / "half_linac"


def database(prefix, channels, templates):
    """Keep the channel allowlist independent of the machine configuration."""
    names, records = [], []

    def add(element, key, expected, template, macro):
        if channels[element][key] != expected:
            raise ValueError(f"Unexpected HALF VM channel for {element}.{key}")
        alias = prefix + expected
        record = (templates / template).read_text()
        record = record.replace(f"$({macro}RECORD)", prefix + str(len(names)))
        records.append(record.replace(f"$({key.upper()}ALIAS)", alias))
        names.append(alias)

    for quad in QUADS:
        add(quad, "K1", f"HALF:IN:AP:QUAD:{quad}:K1:ao", "quad.template", "")
    for screen in SCREENS:
        for key in ("sigx", "sigy"):
            add(screen, key, f"HALF:IN:FLAG:{screen}:{key}", f"flag_{key}.template", key.upper())
    names.append(prefix + "FROZEN")
    records.append(f'record(ao, "{names[-1]}") {{}}')
    return names, "\n".join(records)


def local_endpoint(host, port):
    return host == f"{HOST}:{port}" or (
        host == f"localhost:{port}" and socket.gethostbyname("localhost") == HOST
    )


def ca_environment(port, repeater):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("EPICS_CA", "EPICS_PVA"))}
    env.update(
        EPICS_CA_AUTO_ADDR_LIST="NO", EPICS_CA_ADDR_LIST=f"{HOST}:{port}",
        EPICS_CA_SERVER_PORT=str(port), EPICS_CA_REPEATER_PORT=str(repeater),
        EPICS_CAS_INTF_ADDR_LIST=HOST, EPICS_CAS_SERVER_PORT=str(port),
        EPICS_CAS_AUTO_BEACON_ADDR_LIST="NO", EPICS_CAS_BEACON_ADDR_LIST=f"{HOST}:{repeater}",
        EPICS_PVAS_INTF_ADDR_LIST=HOST, EPICS_PVAS_AUTO_BEACON_ADDR_LIST="NO",
    )
    return env


@contextmanager
def local_ioc(work, names):
    if "epics" in sys.modules:
        raise RuntimeError("Start a fresh Python process before initializing Channel Access")
    # No beacon discovery needed. Reserve a private repeater port for this short-lived client.
    with socket.socket(type=socket.SOCK_DGRAM) as sink:
        sink.bind((HOST, 0))
        with socket.socket() as tcp, socket.socket(type=socket.SOCK_DGRAM) as udp:
            tcp.bind((HOST, 0))
            port = tcp.getsockname()[1]
            udp.bind((HOST, port))
        env = ca_environment(port, sink.getsockname()[1])
        for key in set(os.environ) - set(env):
            del os.environ[key]
        os.environ.update(env)
        import epics

        proc = subprocess.Popen(["softIoc", "-S", "-d", "vm.db"], cwd=work)
        try:
            pvs = [epics.PV(name, auto_monitor=False) for name in names]
            for pv in pvs:
                if not pv.wait_for_connection(timeout=5) or not local_endpoint(pv.host, port):
                    raise RuntimeError(f"Unverified local IOC for {pv.pvname} at {pv.host}")
            if proc.poll() is not None:
                raise RuntimeError("Local softIoc stopped")
            yield pvs
        finally:
            try:
                epics.ca.finalize_libca()
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def put(pv, value):
    if pv.put(float(value), wait=True, timeout=3) != 1:
        raise RuntimeError(f"Failed to publish {pv.pvname}")


class HalfVM:
    def __init__(self, work, names, pvs):
        from half_linac.src.shared.elegant_backend import ElegantParser

        self.names, self.pvs, self.work = names, pvs, work
        source = HALF / "src/virtual_machine/half_elegant"
        for name in ("one_ini.ele", "lattice_ini.lte", "HALFpre_1A_main_n30000.dat",
                     "Sx_5um_10mm.sdds", "Sz_5um_10mm.sdds"):
            shutil.copyfile(source / "elegant" / name, work / name)
        self.state = json.loads((source / "halflinac.json").read_text())
        self.state["control"]["run_setup"]["sigma"] = "%s.sig"
        self.state["control"]["sdds_beam"]["sample_interval"] = "10"
        self.parser = ElegantParser(work / "lattice_ini.lte", work / "one_ini.ele", "ALL_MAIN",
                                    runtime_json_path=work / "state.json", elegant_dir=work)
        self.initial = np.array([float(self.state["lattice"][q]["K1"]) for q in QUADS])
        for pv, value in zip(pvs[:3], self.initial, strict=True):
            put(pv, value)
        put(pvs[-1], self.initial[2])
        np.testing.assert_array_equal(self.position(), self.initial)

    def position(self):
        return np.array([pv.get(use_monitor=False, timeout=3) for pv in self.pvs[:3]], dtype=float)

    def track(self, position):
        for q, value in zip(QUADS, position, strict=True):
            self.state["lattice"][q]["K1"] = str(float(value))
        (self.work / "state.json").write_text(json.dumps(self.state))
        self.parser.json_to_lte_ele(self.work / "lattice.lte", self.work / "one.ele")
        (self.work / "one.sig").unlink(missing_ok=True)
        subprocess.run(["elegant", "one.ele"], cwd=self.work, check=True, timeout=60,
                       stdout=subprocess.DEVNULL)
        data = subprocess.check_output(
            ["sddsprintout", "one.sig", "-column=ElementName", "-column=Sx,format=%22.15e",
             "-column=Sy,format=%22.15e", "-noLabels"], cwd=self.work, text=True, timeout=10)
        sizes = {row[0]: row[1:] for line in data.splitlines()
                 if (row := line.split()) and row[0] in SCREENS}
        values = np.array([sizes[s] for s in SCREENS], dtype=float).reshape(4) * 1e3
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("Invalid beam sizes")
        for pv, value in zip(self.pvs[3:7], values, strict=True):
            put(pv, value)
        return values


@contextmanager
def half_vm():
    config = HALF / "configs/machines/half/control_backends/vm.json"
    names, db = database("V17" + secrets.token_hex(6) + ":", json.loads(config.read_text())["channels"],
                         HALF / "src/softIOC/halflinac/db")
    with tempfile.TemporaryDirectory(prefix="gotacc-half-") as path:
        work = Path(path)
        (work / "vm.db").write_text(db)
        with local_ioc(work, names) as pvs:
            yield HalfVM(work, names, pvs)
