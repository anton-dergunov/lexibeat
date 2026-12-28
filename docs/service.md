# The loop service — `/api/v1`

LexiBeat makes **loops**: a handful of words, each spoken over a bar grid with a silence in the
middle to recall the answer in, over a bed that replays byte-identically from a style and a seed.
This document is the contract a host integrates against. `docs/openapi-v1.json` is the machine
copy, committed so a wire change shows up in a diff; a test asserts the two agree.

`docs/design.md` and `docs/music-generation.md` are the research behind the engine and are not this.

## The shape of it, and why

**A render is an operation.** Twelve words is seventy-two speech calls plus a bed and a mix — minutes,
not seconds. `POST /api/v1/loops` answers an operation id and the caller follows it. Progress is
watchable, cancellation lands between utterances, and no connection is held open for four minutes.

**The speech backend is injected.** LexiBeat holds no provider credential, no model chain and no
voice map. The host holds all three, and copying them into this process would mean a second copy of
every key on the same machine. `create_service(backend_factory=…)` takes a callable that is handed
the validated request and whatever render-scoped credential travelled with it, and returns anything
satisfying the `Backend` protocol. **Dispatch reads capabilities, never names**, so a backend this
package has never heard of works exactly as well as one it ships.

**Liveness is not readiness.** `/health` answers 200 with no sample bundle present. The engine then
offers only the sample-free `electronic` palette and says so in `production_bundle`. A readiness gate
would fail the installation of a service that is working correctly.

**`production_bundle` means complete, not merely present.** The engine rejects a candidate whose
sample file is missing rather than failing the render, so a half-installed bundle would quietly make
thinner beds. `/schema` also carries `bundle` — `{present, complete, bundle, version, assets,
missing, expanded}` — so a host can require the version it pinned: a deployment that ran the earlier
1.96 GB library looked exactly as healthy as one running the current one, and sounded plainer.
`expanded` says the manifest carries the expansion policy that switches on the Wave 2/3 instruments.

**The catalogues are LexiBeat's.** `/schema` reports the formats, the families, the limits and the
audio format. Each format has an `id` to send, a `label` and a one-sentence `description` to choose
it by, the `switches` it offers, what it `requires`, and the `fallback` a render makes instead when
a requirement is missing; what a format is made of is `docs/programme-format.md`.
`family_details` gives each production family a `label` and a one-sentence `description` to
choose it by; `auto` is not among them, because it is the absence of a choice rather than a kind of
music. A host reads them rather than copying them, so a format or a family added in a later version
appears in its dialog with nothing changing there.

## Routes

| Route | Answers |
|---|---|
| `GET /api/v1/health` | `{status, api_version, engine_version, production_bundle}` |
| `GET /api/v1/schema` | bundle, formats, profiles, families, energy, rhythm, palette, limits, audio |
| `POST /api/v1/loops` | `202` with an operation |
| `GET /api/v1/operations/{id}` | the operation, with `result` once it has completed |
| `DELETE /api/v1/operations/{id}` | cancels between utterances |
| `GET /api/v1/loops/{id}/audio` | the finished track, `audio/mpeg` |
| `POST /api/v1/music` | `202` with an operation: a bed alone |
| `GET /api/v1/music/{id}/audio` | the finished bed, `audio/mpeg` |

### `POST /api/v1/loops`

```json
{
  "items": [
    {"source": "asco", "target": "disgust", "direction": "repulsed, recoiling slightly",
     "sense": "a strong feeling of dislike for something unpleasant"},
    {"source": "la rabia", "target": "rage", "direction": "angry, with heat behind it"}
  ],
  "source_language": {"code": "es", "name": "Spanish"},
  "target_language": {"code": "en", "name": "English"},
  "format": "classic",
  "switches": {},
  "family": "auto",
  "seed": 4711,
  "speech": {"token": "…", "delivery": "directed"}
}
```

`script` is optional: a previous render's `script`, sent back to render the same written lines
again — new music for a radio lesson, say — with no writer call. It is read exactly as a writer's
reply is, and refused if it does not fit the format.

`format` is a format's `id` from `/schema`, and defaults to `classic`. `switches` sets the switches
that format declares and nothing else; one left out takes its default. An unknown format, an unknown
switch, a value a switch does not offer, or a format this version cannot render is refused with a
422 that names it, before anything is queued. A whole format may be sent inline in place of the id,
which is for experiments; a host sends an id.

`direction` is **free text** and may be empty. It is appended to the per-take prosody words to make
the director note a model actually receives. There is no enum, no emoji column and no punctuation
heuristic: the caller has read the word and this service has not. An **empty** direction does not
mean a bare reading: the note then opens with this service's own default, because a word nobody has
written a delivery for is the common case rather than the exceptional one, and an instruction to be
merely clear is an instruction to be flat.

`sense` is optional free text: which meaning of the word is taught, in whatever words the host
defines words in (at most 500 characters). It is never said. A writer is shown it in brackets beside
the gloss, so a word with two meanings — Korean 다리, "leg" and "bridge" — is written about in the
one taught. Empty means the gloss is all there is.

`source_language` and `target_language` are a `code` and a `name`. The code picks the voice; the
name goes into the director note. A bare string is accepted and stands in for both.

`speech.token` is the host's render-scoped credential, passed to `backend_factory` and to nothing
else. It is registered with the provider-text redactor, and it appears in no operation, no result
and no log line.

`speech.delivery` is **opaque to this service** and reaches `backend_factory` as `RenderContext.delivery`,
exactly as it arrived. It exists because only the host knows what its own voice can do, and the
backend it builds declares capabilities accordingly: a voice that takes a director note asks for one
recording per repetition and lets the note vary them, while a voice that cannot asks for one
recording per line and lets this service vary it by pitch and speed. Neither side branches on the
other's vocabulary; the declaration is the whole interface.

### The operation

```json
{
  "operation_id": "1ab747c8bdfc4f93a5e898aa65042091",
  "status": "running",
  "successful": null,
  "error": null,
  "progress": {"fraction": 0.42, "message": "Synthesizing 7 of 12: Spanish — asco"},
  "created_at": 1758150000.0,
  "updated_at": 1758150042.0,
  "result": null
}
```

`status` is `queued`, `running`, `completed`, `failed` or `cancelled`. `successful` is `true` only
for `completed`. A backend that raises fails **the operation**, not the process.

The completed `result`:

```json
{
  "audio_url": "/api/v1/loops/1ab7…/audio",
  "audio_mime": "audio/mpeg",
  "bitrate_kbps": 128,
  "duration_seconds": 124.53,
  "format": "classic",
  "style_id": "acoustic-flow",
  "seed": 4711,
  "engine_version": "1.5.0",
  "profile_version": "production-v1",
  "bed_fingerprint": "90c6ad267d159b0e",
  "total_bars": 68,
  "bpm": 80.0,
  "fallback_from": null,
  "script": { … },
  "items": [ … ],
  "cues": [ … ]
}
```

`format` is the format that was rendered. When the format asked for requires something this render
lacks — a writer, or a voice that mixes languages — and names a `fallback`, the fallback is rendered
instead: `format` is then the fallback and `fallback_from` the format asked for. `script` is what
the writer wrote, as read, or `null` for a format with no writer; a host keeps it to send back.

`seed` is the one the request carried, or the one minted for it when it carried none — never the
seed of the candidate that won, which is not something a request can be given. The same request
with the same seed, engine version and bundle replays the bed.

The **resolved BedSpec is deliberately not in it**. Style, seed and engine version replay the bed
exactly, and `bed_fingerprint` is what proves a replay produced the same one — so sending kilobytes
of JSON on every poll would only tempt a host into storing an opaque blob it does not need.

The text is denormalised into `items` and `cues` on purpose: they record what was *said*, so
editing a word afterwards cannot make a player caption a recording that no longer matches.

**An item is one word**, from its block in the words section:

```json
{
  "index": 0, "source": "asco", "target": "disgust",
  "direction": "repulsed, recoiling slightly",
  "start": 8.82, "end": 44.12, "source_reveal": 8.82, "target_reveal": 17.65
}
```

`source_reveal` and `target_reveal` are when each side is first heard, and are what a retrieval
display turns on: the answer must not be on screen before the recall gap has passed. A side the
format never says in the words section has `null`. An item's `end` is the next item's `start`, or,
for the last, where whatever follows the words begins, so items never overlap.

**A cue is one line**, in the order the lines are heard:

```json
{
  "kind": "say", "section": "words", "group": 0, "item": 0, "side": "source",
  "role": "native", "language": "es", "text": "asco", "take": 0, "start": 8.82, "end": 10.1
}
```

`kind` is `say` for a word's own line, `cue` for a prompt to speak, `announce` for a quiz or
review's opening line, `intro` or `outro`, and the written kinds (`example`, `translation`,
`remark`, `story`, `header`, `callback`, `pronounce`). **Lines sharing a `group` are shown together**
— a word and its translation, an example and its translation — from the group's first line until the
next group starts. `section`
is the format's section the line belongs to, so a word said again in a `review` appears twice, once
per section. `item` and `side` are `null` for a line that belongs to no word. `role` is `native` for
a line in the language being learned and `guide` for one in the learner's own. A cue's `end` is
where its audio ends, and a long one may run a little past the next cue's `start`: a take that
overflows its bar fades under the next voice rather than being cut.


### `POST /api/v1/music`

```json
{"family": "organic", "seed": 4711, "seconds": 24}
```

The bed a loop with this family and seed is made over, with nothing spoken over it: what a host plays
to let a listener choose a style by ear, or hear again the music they kept from a loop. `energy`,
`rhythm`, `palette` and `profile` are optional and mean what they mean on a loop, so the same values
replay the same bed, and the result's `bed_fingerprint` is the loop's. `family` must be a family:
`auto` is refused, since a sample of "any style" would be a sample of one chosen at random.
`seconds` is bounded by `limits.max_music_seconds`, and the track comes out a little longer, on whole
bars. It is the same renderer on the same CPU as a loop, so it is an operation on the same queue and
followed the same way; no backend is built and no credential is involved.

Two things differ from a loop's bed, because the music is heard alone. It starts at full level
rather than fading in over two bars (the lead-in is rendered and dropped), and keeps its fade out.
And it is loudness-normalised on its own, to -18 LUFS, so styles are compared by ear rather than by
how loud each comes out, under the same 0.97 peak.

The completed `result` carries `audio_url`, `audio_mime`, `duration_seconds`, `style_id`, `seed`,
`engine_version`, `profile_version`, `bed_fingerprint`, `total_bars`, `bpm` and `bitrate_kbps`.

## Audio

**MP3 at 128 kbps, constant bitrate**, written by `soundfile` over libsndfile with no ffmpeg and no
extra dependency. libsndfile exposes quality as a 0–1 `compression_level` rather than a bitrate, so
the pair is measured rather than assumed: against libsndfile 1.2.2, `bitrate_mode="CONSTANT"` maps
the level onto LAME's own bitrate ladder and `0.65` is the rung that is 128 kbps. Measured on a
124.5-second loop: 1,993,664 bytes, **128.1 kbps**. The constants live together in `lexibeat/loop.py`
and a test re-measures them on every run.

MP3 rather than a better codec because the content is speech over a generated bed, where 128 kbps is
inaudible from the master, and because a phone decodes it in hardware and seeks in it trivially.

## The `Backend` protocol

```python
class Backend(Protocol):
    name: str
    sample_rate: int
    capabilities: BackendCapabilities
    load_seconds: float
    model_id: str

    def synth(self, request: SpeechRequest) -> SynthesisResult: ...
```

`SpeechRequest` carries `text`, a `Language`, a `Delivery` (`take`, `direction`, `prosody`,
`pace`), an optional `target_seconds`, an optional `seed`, and a `role`: `native` for a line in the
language being learned, `guide` for one in the learner's own. The role is a hint — a backend with a
second speaker uses it for the guide, one without says everything itself — and `pace`, when a format
asks for one, is already in the director note `delivery_instruction` writes. **`take` is on the request**, which matters to a
host that caches recordings: two takes of one word can produce identical director notes at low
prosody strength, and a cache keyed without the take index would hand back one recording for both
and make the repetition sound *more* mechanical.

`BackendCapabilities` is the whole of what dispatch reads:

| Field | Effect |
|---|---|
| `emotion` | `"exaggeration"` varies takes model-side; anything else is documentation |
| `rate` | `"unsupported"` enables the long-take retry |
| `voice` | documentation only |
| `languages` | a declaration; **empty means any**, and a language not named is refused by name |
| `mixes_languages` | the voice can say words of two languages in one line; a format that `requires` `multilingual_voice` falls back without it |
| `in_flight` | how many takes may be asked for at once (default 1). Above 1 the arranger asks for the next takes while it places this one, in programme order and with the same seeds, so time a host spends after its provider answers — checking a take, say — hides behind the next call. `synth` is then called from several threads and must be safe to |

## Running it

```python
from lexibeat.service import ServiceConfig, create_service

app = create_service(config=ServiceConfig(output_root=Path("/var/lib/lexibeat")),
                     backend_factory=lambda context: MyBackend(context.credentials),
                     writer_factory=lambda context: MyWriter(context.credentials))
```

`writer_factory` is optional. A **writer** is the model that writes a programme's lines — examples,
remarks, a story, an intro — for the formats that ask for them. It is injected like the voice and
for the same reason: the host holds the credential and the model chain. It satisfies one method,
`write(WriteRequest(prompt, purpose)) -> str`, and returns the model's text; LexiBeat owns the
prompt and reads the reply itself (`lexibeat/script.py`), with no JSON mode and no schema. It is
called once per render. A reply that cannot be used fails the render with a sentence saying what was
wrong with it, and retrying is the host's model chain's business. Without a writer, a format that
needs one renders its `fallback`, or is refused naming the writer.

Then `uvicorn` it. There is no `lexibeat-service serve`: a process with no backend has nothing to
run, and a default backend would be exactly the provider credential this package refuses to hold.
`lexibeat-service openapi` refreshes the committed snapshot.

`LEXIBEAT_SERVICE_OUT`, `LEXIBEAT_SERVICE_QUEUE` and `LEXIBEAT_SERVICE_RETAIN` configure the output
root, how many renders may be outstanding, and how many finished tracks are kept.
`LEXIBEAT_RECORDED_BEDS` names a folder of recorded beds, and then no bundle is needed; see
[Recorded music](#recorded-music).
`LEXIBEAT_BUNDLE_ROOT` points at the sample bundle, which is fetched once with
`lexibeat-bundle fetch --into DIR --from URL.001 --from URL.002 … --sha256 DIGEST` — one `--from`
per published part, in order; the digest is the whole archive's. `DIR` holds one bundle: once the fetched one verifies, a bundle it
supersedes there is removed, and `lexibeat-bundle status` says which one is mounted.

## Recorded music

The sample bundle is over three gigabytes, which a host that ships as an application cannot carry.
Such a host may be given **one recorded bed of every family** instead, about a megabyte each:

```bash
lexibeat-beds record --out dist/lexibeat-recorded-beds-1    # needs the bundle; writes the folder and a .tar
```

With `ServiceConfig(recorded_beds=DIR)`, or `LEXIBEAT_RECORDED_BEDS`, the same routes render over those
recordings. A recording is the engine's own bed in four layers, so ducking, the beat grid and the length
work as they do over composed music, for as many bars as the speech takes. What differs:

- `/schema` says `music: "recorded"` rather than `"composed"`, `production_bundle` is `false` and
  `bundle` describes the recordings. A gate asks for `production_bundle`, or for `music: "recorded"`
  with `bundle.complete`.
- Each family has one piece of music. `seed` chooses the family when `family` is `auto`, and otherwise
  changes only the voice. The answer carries the **recording's** seed, engine version and fingerprint,
  which replay the same bed on a service that composes.
- Only the energy, rhythm and palette that were recorded are offered; another is refused with a 422.
