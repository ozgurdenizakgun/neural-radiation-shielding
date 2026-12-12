#!/usr/bin/env python3
"""Senaryoları Geant4 ile paralel koşar; kesilirse aynı komutla kaldığı yerden sürer.

Her senaryo iki adımdır: kısa bir ön koşu gürültüyü ve hızı ölçer, ardından hedef
gürültüye ulaşacak parçacık sayısı hesaplanıp asıl koşu yapılır. Ön koşu veri setine girmez.

data/raw/<id>/ : run.mac, run.h5, run.root, run.log, status.json
status.json yalnızca denetimden geçen (ya da kesin başarısız) senaryoda, en son ve atomik
olarak yazılır; yarım kalan bir koşu bu yüzden asla tamamlanmış sayılmaz.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import common

PROBE_PRIMARIES = {"gamma": 100_000, "neutron": 20_000}
MAX_ATTEMPTS = 2
SAFETY_MARGIN = 1.1  # ön koşudaki gürültü kestiriminin kendi belirsizliği için
PROBE_TIMEOUT_S = 900.0


class Interrupted(Exception):
    """Kullanıcı koşuyu durdurdu."""


def read_status(directory: Path, scenario: dict) -> dict | None:
    """Senaryonun geçerli kaydı; yoksa ya da başka ayarlarla üretilmişse None.

    Saklanan makro, bugünkü ayarların üreteceği makroyla karşılaştırılır. Böylece zırh,
    kaynak, ızgara veya demet değişince eski sonuç geçersizleşir; train/val/test etiketi
    gibi simülasyonu etkilemeyen değişiklikler ise koşuyu tekrarlatmaz.
    """
    try:
        record = json.loads((directory / "status.json").read_text())
        if record["status"] != "done":
            return record
        macro = (directory / "run.mac").read_text(encoding="utf-8")
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    complete = (directory / "run.h5").exists() and (directory / "run.root").exists()
    return record if complete and macro == macro_text(scenario, record["primaries"]) else None


def write_atomic(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def macro_text(scenario: dict, primaries: int) -> str:
    c = common
    layers = "\n".join(
        f"/shield/addLayer {layer['material']} {layer['slices'] * c.DZ_MM:g} mm "
        f"{layer['density_g_cm3']:g}"
        for layer in scenario["layers"]
    )
    return f"""\
{layers}
/grid/lateralVoxels {c.NXY} {c.NXY}
/grid/voxelSize {c.DXY_MM:g} {c.DXY_MM:g} {c.DZ_MM:g} mm
/grid/symmetry d4
/phantom/material G4_WATER
/phantom/depth {c.PHANTOM_SLICES * c.DZ_MM:g} mm
/run/initialize
/gps/particle {scenario['particle']}
/gps/ene/type Mono
/gps/ene/mono {scenario['energy_MeV']:.5f} MeV
/gps/pos/type Beam
/gps/pos/shape Circle
/gps/pos/centre 0 0 {c.SOURCE_Z_MM:g} mm
/gps/pos/radius {c.BEAM_RADIUS_MM:g} mm
/gps/direction 0 0 1
/run/beamOn {primaries}
"""


class Runner:
    def __init__(self, args: argparse.Namespace, lock_fd: int):
        self.args = args
        self.lock_fd = lock_fd
        self.binary = common.BUILD / "shieldsim"
        self.binary_hash = hashlib.sha256(self.binary.read_bytes()).hexdigest()[:16]
        self.environment = common.geant4_environment()
        self.stop = threading.Event()
        self._children: set[subprocess.Popen] = set()
        self._lock = threading.Lock()

    def status(self, scenario: dict) -> str:
        """done | failed | pending"""
        record = read_status(self.args.out / scenario["id"], scenario)
        return "pending" if record is None else record["status"]

    def simulate(
        self, scenario: dict, name: str, primaries: int, seed: int, timeout: float
    ) -> common.RunResult:
        directory = self.args.out / scenario["id"]
        (directory / f"{name}.mac").write_text(macro_text(scenario, primaries), encoding="utf-8")
        command = [
            str(self.binary), "-m", f"{name}.mac", "-o", name,
            "-t", str(self.args.threads), "-s", str(seed),
        ]  # fmt: skip
        with open(directory / f"{name}.log", "w", encoding="utf-8") as log:
            with self._lock:
                if self.stop.is_set():
                    raise Interrupted
                # Ayrı oturum: Ctrl-C yalnızca bu betiğe gelir, çocukları biz kapatırız.
                child = subprocess.Popen(
                    command, cwd=directory, env=self.environment, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True,
                    # Kilit çocuklara da geçer: koşucu kill -9 ile ölürse, yetim kalan
                    # Geant4 süreçleri bitene dek yeni koşucu aynı dosyalara yazamaz.
                    pass_fds=(self.lock_fd,),
                )  # fmt: skip
                self._children.add(child)
            try:
                code = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
                raise common.BadRun(f"{name}: {timeout:.0f} s zaman aşımı") from None
            finally:
                with self._lock:
                    self._children.discard(child)
        if self.stop.is_set():
            raise Interrupted
        if code != 0:
            raise common.BadRun(f"{name}: shieldsim {code} koduyla çıktı, bkz. {name}.log")
        return common.check_run(directory / f"{name}.h5", scenario, primaries)

    def attempt(self, scenario: dict, attempt: int) -> dict:
        particle = scenario["particle"]
        target = self.args.target_gamma if particle == "gamma" else self.args.target_neutron
        seed = scenario["seed"] + 2 * attempt

        n_probe = PROBE_PRIMARIES[particle]
        probe = self.simulate(scenario, "probe", n_probe, seed + 1, PROBE_TIMEOUT_S)
        rate = n_probe / (probe.wall_time_s * self.args.threads)  # parçacık / çekirdek-s

        n_target = n_probe * (probe.noise / target) ** 2 * SAFETY_MARGIN
        n_budget = rate * self.args.max_core_seconds
        primaries = max(math.ceil(min(n_target, n_budget)), n_probe)
        expected = primaries / rate / self.args.threads

        result = self.simulate(scenario, "run", primaries, seed, 3.0 * expected + 300.0)
        return {
            "status": "done",
            "primaries": primaries,
            "noise": result.noise,
            "noise_target": target,
            "budget_capped": n_target > n_budget,
            "rel_error": result.rel_error,
            "core_seconds": (probe.wall_time_s + result.wall_time_s) * self.args.threads,
            "seed": seed,
        }

    def process(self, scenario: dict) -> dict:
        directory = self.args.out / scenario["id"]
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "status.json").unlink(missing_ok=True)
        start = time.monotonic()
        errors: list[str] = []
        record: dict = {}
        for attempt in range(MAX_ATTEMPTS):
            try:
                record = self.attempt(scenario, attempt)
                break
            except Interrupted:
                raise
            except common.BadRun as error:
                errors.append(str(error))
            except Exception as error:  # tek senaryonun hatası bütün geceyi durdurmamalı
                errors.append(f"beklenmeyen {type(error).__name__}: {error}")
        else:
            record = {"status": "failed"}
        record |= {
            "id": scenario["id"],
            "binary_sha256": self.binary_hash,
            "threads": self.args.threads,
            "elapsed_s": time.monotonic() - start,
            "errors": errors,
        }
        for leftover in directory.glob("probe.*"):
            if record["status"] == "done":
                leftover.unlink()
        write_atomic(directory / "status.json", json.dumps(record, indent=1))
        return record

    def interrupt(self) -> None:
        with self._lock:
            self.stop.set()
            for child in self._children:
                child.terminate()


def execution_order(scenarios: list[dict]) -> list[dict]:
    """Gama ve nötronu oranlı karıştırır; erken durdurulan set de dengeli kalır."""
    groups: dict[str, list[dict]] = {}
    for scenario in scenarios:
        groups.setdefault(scenario["particle"], []).append(scenario)
    keyed = [
        ((i + 0.5) / len(group), scenario)
        for group in groups.values()
        for i, scenario in enumerate(group)
    ]
    return [scenario for _, scenario in sorted(keyed, key=lambda item: (item[0], item[1]["id"]))]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenarios", type=Path, default=common.SCENARIOS)
    parser.add_argument("--out", type=Path, default=common.RAW)
    parser.add_argument("--jobs", type=int, default=6, help="eşzamanlı Geant4 süreci")
    parser.add_argument("--threads", type=int, default=2, help="süreç başına iş parçacığı")
    parser.add_argument("--ids", nargs="+", help="yalnızca bu senaryolar")
    parser.add_argument("--limit", type=int, help="en çok bu kadar yeni senaryo koş")
    parser.add_argument("--target-gamma", type=float, default=0.04, help="hedef gürültü/işaret")
    parser.add_argument("--target-neutron", type=float, default=0.05)
    parser.add_argument("--max-core-seconds", type=float, default=1800.0,
                        help="senaryo başına asıl koşunun çekirdek-saniye sınırı")  # fmt: skip
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    args.out = args.out.resolve()
    return args


def raise_interrupt(*_: object) -> None:
    raise KeyboardInterrupt


def main() -> int:
    args = parse_arguments()
    scenarios = execution_order(common.load_scenarios(args.scenarios))
    if args.ids:
        unknown = set(args.ids) - {s["id"] for s in scenarios}
        if unknown:
            raise SystemExit(f"Bilinmeyen senaryo: {', '.join(sorted(unknown))}")
        scenarios = [s for s in scenarios if s["id"] in args.ids]

    args.out.mkdir(parents=True, exist_ok=True)
    lock = open(args.out / ".lock", "w")  # noqa: SIM115 (süreç boyunca açık kalmalı)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(
            f"{args.out} kilitli: başka bir koşucu ya da ondan kalan shieldsim süreçleri "
            "çalışıyor (pgrep -fl shieldsim)."
        ) from None

    runner = Runner(args, lock.fileno())
    states = {s["id"]: runner.status(s) for s in scenarios}
    wanted = {"pending", "failed"} if args.retry_failed else {"pending"}
    todo = [s for s in scenarios if states[s["id"]] in wanted][: args.limit]
    n_done = sum(state == "done" for state in states.values())
    n_failed = sum(state == "failed" for state in states.values())
    print(
        f"{len(scenarios)} senaryo: {n_done} hazır, {n_failed} başarısız, {len(todo)} koşulacak "
        f"({args.jobs} süreç x {args.threads} iş parçacığı)",
        flush=True,
    )

    signal.signal(signal.SIGTERM, raise_interrupt)
    start = time.monotonic()
    failed = 0
    pool = ThreadPoolExecutor(max_workers=args.jobs)
    try:
        futures = [pool.submit(runner.process, s) for s in todo]
        for finished, future in enumerate(as_completed(futures), 1):
            record = future.result()
            elapsed = time.monotonic() - start
            remaining = elapsed / finished * (len(todo) - finished)
            if record["status"] == "done":
                detail = (
                    f"N={record['primaries']:<9,d} gürültü %{100 * record['noise']:.1f}"
                    f"{' (bütçe sınırı)' if record['budget_capped'] else ''}"
                    f"  bağıl hata %{100 * record['rel_error']:.1f}"
                )
            else:
                failed += 1
                detail = "BAŞARISIZ: " + " | ".join(record["errors"])
            print(
                f"[{finished}/{len(todo)}] {record['id']} {record['elapsed_s']:6.1f} s  {detail}"
                f"  | kalan ~{remaining / 3600:.1f} sa",
                flush=True,
            )
    except KeyboardInterrupt:
        print("\nDurduruluyor; aynı komutla kaldığı yerden devam eder.", flush=True)
        for future in futures:
            future.cancel()
        runner.interrupt()
        pool.shutdown(wait=True)
        return 130
    except BaseException:
        runner.interrupt()
        raise
    pool.shutdown()
    print(f"Bitti: {time.monotonic() - start:.0f} s, {failed} başarısız.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
