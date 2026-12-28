"""Recorded beds: the engine's own music, joined end to end, with no sample bundle anywhere."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from lexibeat.api import MusicRequest, resolve_music
from lexibeat.beds import (BARS, CROSSFADE_BARS, LAYERS, MARGIN_SECONDS, RecordedBeds, pack,
                           record_one, seamless, write_manifest)
from lexibeat.listen import MusicOnlyRequest, render_music_alone
from lexibeat.loop import render_loop
from lexibeat.music import SR, Grid, render_stems
from lexibeat.service import ServiceConfig, create_service, service_schema

from test_loop import RecordingBackend, request

# The palette that needs no samples, so these run anywhere.
MUSIC = MusicRequest(palette="electronic", seed=1)
FAMILIES = ("radiant", "gentle-movement")


class RecordedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name) / "beds"
        cls.root.mkdir()
        write_manifest(cls.root, MUSIC, {
            family: record_one(replace(MUSIC, family=family), cls.root) for family in FAMILIES})
        cls.beds = RecordedBeds(cls.root)

    def test_it_is_the_bed_the_engine_makes_for_as_many_bars_as_are_asked(self) -> None:
        for family in FAMILIES:
            asked = replace(MUSIC, family=family)
            spec = resolve_music(asked).bed_spec
            bed = self.beds.bed(asked)
            self.assertEqual(bed.spec, spec)
            composed, recorded = render_stems(spec, 40), bed.stems(40)
            self.assertEqual(set(composed), set(recorded))
            for name in ("bass", "drums", "lead"):
                self.assertEqual(composed[name].shape, recorded[name].shape)
                if not np.abs(composed[name]).max():
                    continue
                # Past the opening, whose reverb the engine starts from silence, and over two joins.
                middle = slice(10 * bed.grid.samples(bed.grid.bar), 36 * bed.grid.samples(bed.grid.bar))
                one, other = composed[name][middle].ravel(), recorded[name][middle].ravel()
                self.assertGreater(float(np.corrcoef(one, other)[0, 1]), 0.97, (family, name))

    def test_the_join_is_no_louder_than_the_music_and_does_not_click(self) -> None:
        grid = Grid(bpm=80)
        length = grid.samples(MARGIN_SECONDS) * 2 + grid.samples((BARS + CROSSFADE_BARS) * grid.bar)
        # A tone that does not come round in a whole number of cycles: the worst case for a join.
        tone = np.sin(2 * np.pi * 220.37 * np.arange(length) / SR).astype(np.float32)
        whole = seamless(np.stack([tone] * len(LAYERS), axis=1), grid)
        self.assertEqual(len(whole), grid.samples(BARS * grid.bar))
        twice = np.concatenate([whole, whole])[:, 0]
        self.assertLessEqual(float(np.abs(np.diff(twice)).max()), 2 * np.pi * 220.37 / SR * 1.01)
        self.assertLessEqual(float(np.abs(twice).max()), 1.0)

    def test_a_loop_over_a_recording_names_what_replays_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = render_loop(request(family="radiant", palette="electronic", seed=987),
                                 backend=RecordingBackend(), beds=self.beds,
                                 output=Path(tmp) / "loop.mp3")
        self.assertEqual((result.style_id, result.seed), ("radiant", 1))
        self.assertEqual(result.bed_fingerprint,
                         self.beds.bed(replace(MUSIC, family="radiant")).fingerprint)

    def test_no_family_is_a_choice_the_seed_makes(self) -> None:
        chosen = [self.beds.bed(replace(MUSIC, seed=seed)).family for seed in range(12)]
        self.assertEqual(set(chosen), set(FAMILIES))
        self.assertEqual(chosen, [self.beds.bed(replace(MUSIC, seed=seed)).family
                                  for seed in range(12)])

    def test_what_was_not_recorded_is_refused_by_name(self) -> None:
        with self.assertRaisesRegex(ValueError, "no recording of 'organic'.*radiant"):
            self.beds.check(replace(MUSIC, family="organic"))
        with self.assertRaisesRegex(ValueError, "energy 'balanced'; 'calm' cannot"):
            self.beds.check(replace(MUSIC, family="radiant", energy="calm"))

    def test_a_missing_recording_is_counted_and_an_unreadable_one_is_named(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "manifest.json").write_text((self.root / "manifest.json").read_text())
            (Path(tmp) / "radiant.ogg").write_bytes(b"not audio")
            beds = RecordedBeds(tmp)
            self.assertEqual((beds.identity()["missing"], beds.identity()["complete"]), (1, False))
            with self.assertRaisesRegex(ValueError, "radiant.ogg could not be read"):
                beds.bed(replace(MUSIC, family="radiant")).stems(4)

    def test_the_schema_offers_what_was_recorded_and_says_that_it_is(self) -> None:
        schema = service_schema(self.beds)
        self.assertEqual(schema["music"], "recorded")
        self.assertFalse(schema["production_bundle"])
        self.assertEqual([one["id"] for one in schema["family_details"]], list(FAMILIES))
        self.assertEqual(schema["bundle"]["version"], "recorded-1")
        self.assertEqual(service_schema()["music"], "composed")

    def test_the_service_refuses_an_unrecorded_style_before_queueing_it(self) -> None:
        from fastapi.testclient import TestClient

        from test_service import body
        with tempfile.TemporaryDirectory() as tmp, TestClient(create_service(
                config=ServiceConfig(output_root=Path(tmp), recorded_beds=self.root),
                backend_factory=lambda context: RecordingBackend())) as client:
            refused = client.post("/api/v1/loops", json=body(family="organic", palette="electronic"))
            self.assertEqual(refused.status_code, 422)
            self.assertIn("no recording", refused.json()["error"]["message"])
            self.assertFalse(client.get("/api/v1/health").json()["production_bundle"])

    def test_it_needs_no_sample_bundle(self) -> None:
        """In a process of its own, pointed at a bundle that is not there."""
        code = ("import sys; from pathlib import Path\n"
                "from lexibeat.beds import RecordedBeds\n"
                "from lexibeat.listen import MusicOnlyRequest, render_music_alone\n"
                "r = render_music_alone(MusicOnlyRequest('radiant', 1, 6, palette='electronic'),"
                " beds=RecordedBeds(sys.argv[1]), output=Path(sys.argv[2]))\n"
                "print(r.style_id)")
        with tempfile.TemporaryDirectory() as tmp:
            said = subprocess.run(
                [sys.executable, "-c", code, str(self.root), f"{tmp}/a.mp3"], capture_output=True,
                text=True, cwd=Path(__file__).resolve().parents[1],
                env={"LEXIBEAT_BUNDLE_ROOT": f"{tmp}/none", "LEXIBEAT_CACHE": f"{tmp}/none"})
        self.assertEqual(said.stdout.strip(), "radiant", said.stderr[-800:])

    def test_the_archive_names_nobody(self) -> None:
        import tarfile
        with tarfile.open(pack(self.root)) as packed:
            members = packed.getmembers()
        self.assertEqual({(m.uid, m.gid, m.uname, m.gname, m.mtime) for m in members},
                         {(0, 0, "", "", 0)})
        self.assertIn("beds/manifest.json", [m.name for m in members])
        json.loads((self.root / "manifest.json").read_text())


if __name__ == "__main__":
    unittest.main()
