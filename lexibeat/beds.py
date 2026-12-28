"""Where the music of a render comes from: composed for it, or recorded beforehand.

A render needs a bed with a known beat grid, as many bars of it as the speech turned out to take, and
its stems apart so that each is ducked by its own depth. Two sources give it that, and `render_loop`
and `render_music_alone` do not know which they were handed:

- **`ComposedBeds`** is the engine. Any family, any seed, and the full sample bundle on disk.
- **`RecordedBeds`** is a folder of recordings, one piece per family, for a host that cannot carry a
  bundle of three gigabytes. It has the families and not the seeds: a family always sounds the same.

**A recording is the engine's own bed**, not a likeness of one. The engine repeats a phrase of four or
eight bars, so `BARS` bars taken once every reverb tail is sounding, and joined end to end, are what it
would have gone on playing. All that does not repeat is the slow movement of the pad's filter, so one
bar is recorded past the end and crossfaded into the beginning. The crossfade is made when the file is
read, and the file has a little more on either side, so that a lossy codec's edges are never heard.
A render over a recording reports the recording's seed, engine version and fingerprint, and those
replay the same bed wherever the engine is.

    lexibeat-beds record --out DIR      # from the installed bundle; writes DIR and DIR.tar
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import tarfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import numpy as np
import soundfile as sf

from .api import MusicRequest, resolve_music
from .bedspec import ENGINE_VERSION, BedSpec
from .bundle import status as bundle_status
from .music import SR, Grid, finish_stems, render_layers, render_stems
from .profiles import get_profile

Progress = Callable[[float, str], None]
CancelCheck = Callable[[], bool]

MANIFEST = "manifest.json"
SCHEMA_VERSION = 1
BUNDLE_NAME = "lexibeat-recorded-beds"
# Moves whenever the recordings do: a host keys what it derives from them on it.
RECORDINGS_VERSION = "recorded-1"

# One channel each, in this order.
LAYERS = ("pad", "bass", "drums", "lead")
BARS = 16
# Whole phrases, and long enough for the longest reverb to have filled.
SETTLE_BARS = 8
CROSSFADE_BARS = 1
# On either side of what is used, for the codec.
MARGIN_SECONDS = 0.25
# libsndfile's 0-1 scale for Vorbis, where 0 is the best quality.
COMPRESSION_LEVEL = 0.2
# The one point of each family that is recorded. A host that plays a style's sample at the same seed
# lets a listener hear exactly what a loop will have.
SEED = 1


def bed_fingerprint(fingerprint: Any) -> str:
    """A short, stable digest of a resolved bed's identity.

    The host stores the style, the seed and the engine version, which replay the bed exactly; this
    is what *proves* a replay produced the same bed, and is why the whole BedSpec does not have to
    be stored as opaque JSON beside them.
    """
    payload = json.dumps(asdict(fingerprint), sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


@dataclass(frozen=True)
class Bed:
    """One bed, chosen: what it is, and how to have any number of bars of it."""

    family: str
    # What replays it. For a recording this is the recording's, whatever seed was asked for.
    seed: int
    spec: BedSpec
    fingerprint: str
    engine_version: str
    profile_version: str
    _stems: Callable[..., dict[str, np.ndarray]]

    @property
    def grid(self) -> Grid:
        return Grid.from_spec(self.spec)

    def stems(self, n_bars: int, *, progress_callback: Progress | None = None,
              cancel_check: CancelCheck | None = None) -> dict[str, np.ndarray]:
        return self._stems(n_bars, progress_callback=progress_callback, cancel_check=cancel_check)


class Beds(Protocol):
    """A source of beds. `kind` is what `/schema` calls it."""

    kind: str

    def families(self) -> tuple[str, ...]: ...

    def identity(self) -> dict[str, Any]:
        """Which music this is, in the shape of `bundle.status`."""
        ...

    def check(self, request: MusicRequest) -> None:
        """Raise `ValueError` for a request this source cannot give, before anything is spent."""
        ...

    def bed(self, request: MusicRequest, *, cancel_check: CancelCheck | None = None) -> Bed: ...


class ComposedBeds:
    kind = "composed"

    def families(self) -> tuple[str, ...]:
        return get_profile("production-v1").families

    def identity(self) -> dict[str, Any]:
        return bundle_status()

    def check(self, request: MusicRequest) -> None:
        request.validated()

    def bed(self, request: MusicRequest, *, cancel_check: CancelCheck | None = None) -> Bed:
        resolved = resolve_music(request, cancel_check=cancel_check)
        spec = resolved.bed_spec

        def stems(n_bars: int, **watching: Any) -> dict[str, np.ndarray]:
            return render_stems(spec, n_bars, **watching)

        return Bed(
            family=resolved.fingerprint.family,
            # The seed the request carried (or the one minted for it), never the winning candidate's:
            # that is what the same request replays from, and a candidate's seed is not a request's.
            seed=int(resolved.request.seed), spec=spec,
            fingerprint=bed_fingerprint(resolved.fingerprint),
            engine_version=resolved.engine_version, profile_version=resolved.profile_version,
            _stems=stems)


class RecordedBeds:
    kind = "recorded"

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        manifest = json.loads((self.root / MANIFEST).read_text(encoding="utf-8"))
        if manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"{self.root} holds recordings of another version of LexiBeat.")
        self._manifest = manifest

    def families(self) -> tuple[str, ...]:
        return tuple(self._manifest["beds"])

    def identity(self) -> dict[str, Any]:
        beds = self._manifest["beds"].values()
        missing = sum(1 for one in beds if not (self.root / one["file"]).is_file())
        return {"present": True, "complete": missing == 0, "bundle": BUNDLE_NAME,
                "version": self._manifest["version"], "assets": len(beds), "missing": missing,
                "expanded": False}

    def check(self, request: MusicRequest) -> None:
        if request.family != "auto" and request.family not in self.families():
            raise ValueError(f"There is no recording of '{request.family}'. "
                             f"Try: {', '.join(('auto', *self.families()))}")
        for name, recorded in self._manifest["request"].items():
            if getattr(request, name) != recorded:
                raise ValueError(f"The music here is recorded, with {name} '{recorded}'; "
                                 f"'{getattr(request, name)}' cannot be composed.")

    def bed(self, request: MusicRequest, *, cancel_check: CancelCheck | None = None) -> Bed:
        self.check(request)
        family = request.family
        if family == "auto":
            chooser = random.Random(request.seed) if request.seed is not None else random
            family = chooser.choice(self.families())
        entry = self._manifest["beds"][family]
        spec = BedSpec.from_dict(entry["spec"])

        def stems(n_bars: int, *, progress_callback: Progress | None = None,
                  cancel_check: CancelCheck | None = None) -> dict[str, np.ndarray]:
            if cancel_check and cancel_check():
                raise InterruptedError("Music render cancelled.")
            if progress_callback:
                progress_callback(0.2, "Reading the recording")
            grid = Grid.from_spec(spec)
            whole = seamless(self._read(entry), grid)
            # As long as the engine makes it: the bars, and a second for the last tail.
            length = grid.samples(n_bars * grid.bar) + grid.sr
            repeats = -(-length // len(whole))
            repeated = np.tile(whole, (repeats, 1))[:length]
            return finish_stems({name: repeated[:, index].copy()
                                 for index, name in enumerate(LAYERS)}, grid)

        return Bed(family=family, seed=int(self._manifest["seed"]), spec=spec,
                   fingerprint=entry["fingerprint"],
                   engine_version=self._manifest["engine_version"],
                   profile_version=self._manifest["request"]["profile"], _stems=stems)

    def _read(self, entry: dict[str, Any]) -> np.ndarray:
        path = self.root / entry["file"]
        try:
            audio, rate = sf.read(path, dtype="float32", always_2d=True)
        except sf.LibsndfileError as failure:
            raise ValueError(f"The recording {path.name} could not be read: {failure}") from None
        if rate != SR or audio.shape[1] != len(LAYERS):
            raise ValueError(f"The recording {path.name} is not {len(LAYERS)} layers at {SR} Hz.")
        return audio


def seamless(recording: np.ndarray, grid: Grid) -> np.ndarray:
    """`BARS` bars that can be joined end to end, from a recording with its margins and its extra bar."""
    margin = grid.samples(MARGIN_SECONDS)
    length, fade = grid.samples(BARS * grid.bar), grid.samples(CROSSFADE_BARS * grid.bar)
    if len(recording) < margin + length + fade:
        raise ValueError("The recording is shorter than its bars.")
    whole = recording[margin:margin + length].copy()
    after = recording[margin + length:margin + length + fade]
    # Straight lines, because the two are nearly the same signal: equal power would swell.
    rising = np.linspace(0.0, 1.0, fade, endpoint=False, dtype=np.float32)[:, None]
    whole[:fade] = after * (1.0 - rising) + whole[:fade] * rising
    return whole


# -- making them ---------------------------------------------------------


def record_one(request: MusicRequest, out: Path) -> dict[str, Any]:
    """Compose one family's bed, write its recording into `out`, and describe it for the manifest."""
    resolved = resolve_music(request)
    family, spec = request.family, resolved.bed_spec
    if SETTLE_BARS % spec.phrase.loop_bars or BARS % spec.phrase.loop_bars:
        raise ValueError(f"'{family}' repeats every {spec.phrase.loop_bars} bars, which "
                         f"{BARS} bars after {SETTLE_BARS} do not hold a whole number of times.")
    grid = Grid.from_spec(spec)
    layers = render_layers(spec, SETTLE_BARS + BARS + CROSSFADE_BARS + 1)
    margin = grid.samples(MARGIN_SECONDS)
    start = grid.samples(SETTLE_BARS * grid.bar) - margin
    end = start + 2 * margin + grid.samples(BARS * grid.bar) + grid.samples(CROSSFADE_BARS * grid.bar)
    audio = np.stack([layers[name][start:end] for name in LAYERS], axis=1).astype(np.float32)
    peak = float(np.abs(audio).max())
    if not np.isfinite(audio).all() or not 0 < peak < 1:
        raise ValueError(f"'{family}' peaks at {peak:.2f}, which a recording cannot hold.")
    path = out / f"{family}.ogg"
    sf.write(path, audio, SR, format="OGG", subtype="VORBIS", compression_level=COMPRESSION_LEVEL)
    return {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "fingerprint": bed_fingerprint(resolved.fingerprint), "spec": asdict(spec),
            "credits": sorted({f"{one.attribution} ({one.license})"
                               for one in resolved.sample_manifest})}


def write_manifest(out: Path, request: MusicRequest, beds: dict[str, dict[str, Any]]) -> None:
    (out / MANIFEST).write_text(json.dumps({
        "schema_version": SCHEMA_VERSION, "version": RECORDINGS_VERSION,
        "engine_version": ENGINE_VERSION, "seed": request.seed,
        # What they were composed with, and so all that can be asked for.
        "request": {name: getattr(request, name)
                    for name in ("energy", "rhythm", "palette", "profile")},
        "beds": beds,
    }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def pack(out: Path) -> Path:
    """The folder as one archive, with nothing in it of who made it or when."""
    archive = out.with_name(out.name + ".tar")

    def anonymous(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = info.gid = info.mtime = 0
        info.uname = info.gname = ""
        info.mode = 0o755 if info.isdir() else 0o644
        return info

    with tarfile.open(archive, "w") as packed:
        packed.add(out, arcname=out.name, filter=anonymous)
    return archive


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record one bed of every family.")
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("record", help="compose, record and pack every family")
    record.add_argument("--out", type=Path, required=True)
    given = parser.parse_args(argv)
    if not bundle_status()["complete"]:
        raise SystemExit("Recording needs the complete sample bundle; see lexibeat-bundle status.")
    request = MusicRequest(seed=SEED)
    given.out.mkdir(parents=True, exist_ok=True)
    beds: dict[str, dict[str, Any]] = {}
    for family in ComposedBeds().families():
        beds[family] = record_one(replace(request, family=family), given.out)
        print(f"{family}: {(given.out / beds[family]['file']).stat().st_size / 1e6:.1f} MB", flush=True)
    write_manifest(given.out, request, beds)
    archive = pack(given.out)
    print(f"{archive} · {archive.stat().st_size / 1e6:.0f} MB\n"
          f"sha256 {hashlib.sha256(archive.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
