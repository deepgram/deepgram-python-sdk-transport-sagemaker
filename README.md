# Deepgram SageMaker Transport

[![PyPI version](https://img.shields.io/pypi/v/deepgram-sagemaker)](https://pypi.python.org/pypi/deepgram-sagemaker)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![MIT License](https://img.shields.io/badge/license-MIT-green.svg)](./LICENSE)

SageMaker transport for the [Deepgram Python SDK](https://github.com/deepgram/deepgram-python-sdk). Uses AWS SageMaker's HTTP/2 bidirectional streaming API as an alternative to WebSocket, allowing transparent switching between Deepgram Cloud and Deepgram on SageMaker.

**Requires Python 3.12+** (due to AWS SDK dependencies).

## Installation

```bash
pip install "deepgram-sdk>=7.8.1,<8.0.0" deepgram-sagemaker
```

`deepgram-sagemaker` installs `aws-sdk-sagemaker-runtime-http2` 0.11.x with its
`awscrt` extra, plus `boto3`. `awscrt` uses a compiled extension; supported
platforms install a wheel, while source builds require a C toolchain.

## Usage

The SageMaker transport is **async-only** and must be used with `AsyncDeepgramClient`:

```python
import asyncio
from deepgram import AsyncDeepgramClient
from deepgram.core.events import EventType
from deepgram_sagemaker import SageMakerTransportFactory

factory = SageMakerTransportFactory(
    endpoint_name="my-deepgram-endpoint",
    region="us-west-2",
)

# SageMaker uses AWS credentials (not Deepgram API keys)
client = AsyncDeepgramClient(api_key="unused", transport_factory=factory)

async def main():
    async with client.listen.v1.connect(model="nova-3") as connection:
        connection.on(EventType.MESSAGE, lambda msg: print(msg))
        await connection.start_listening()

asyncio.run(main())
```

## Configuration

For burst-tuned timeouts and retry behavior, build a `SageMakerConfig` and pass
it via `config=`:

```python
from deepgram_sagemaker import SageMakerConfig, SageMakerTransportFactory

config = SageMakerConfig(
    endpoint_name="my-deepgram-endpoint",
    region="us-east-2",
    connection_timeout=5.0,
    connection_acquire_timeout=15.0,
)
factory = SageMakerTransportFactory(config=config)
```

All time-based fields are `float` seconds (matching `asyncio` convention).

| Parameter | Required | Default | Description |
|-----------|----------|---------|-------------|
| `endpoint_name` | Yes | — | SageMaker endpoint name |
| `region` | No | `us-west-2` | AWS region |
| `connection_timeout` | No | `30.0` | Max time for the underlying TCP/TLS connect (AWS default is ~2 s — bumped here so cold-start endpoints under burst load have time to accept TLS handshakes). |
| `connection_acquire_timeout` | No | `60.0` | Max time to acquire a connection from the underlying HTTP/2 pool (AWS default is ~10 s — bumped so a 200–500-stream burst doesn't drain the acquire pool). |
| `subscription_timeout` | No | `60.0` | Max time the transport waits for the SageMaker bidi stream to open before failing. A timeout here is treated as a transient connect failure and counts against `max_retries` / `retry_budget`. |
| `max_concurrency` | No | `500` | Cap on simultaneous in-flight HTTP/2 streams. Advisory in Python today (the underlying smithy HTTP/2 stack does not expose a hard cap), but kept for surface parity with the Java transport. |
| `max_retries` | No | `5` | Max retries on transient AWS errors (throttling, pool-exhausted, transient connect/timeout). Set to `0` to disable internal retry. Terminal errors (auth, validation) bypass this. |
| `initial_backoff` | No | `0.1` | First backoff delay applied after the initial failure. |
| `max_backoff` | No | `5.0` | Cap on the per-attempt backoff delay regardless of multiplier. |
| `backoff_multiplier` | No | `2.0` | Exponential growth factor between retry attempts. Must be `>= 1.0`. |
| `retry_budget` | No | `30.0` | Total wall-clock cap across all retry attempts before giving up and surfacing the error to the application. |
| `max_replay_buffer_bytes` | No | `8 * 1024 * 1024` | Cap on the in-memory replay buffer that holds sent-but-unacked stream events. Set to `0` to disable replay (sent events are dropped on internal reset). |
| `stream_handoff` | No | `True` | Hand long speech-to-text sessions over to a fresh SageMaker stream before the 30-minute stream limit. See [Long sessions: stream handoff](#long-sessions-stream-handoff). |
| `max_stream_duration` | No | `1500.0` | Stream age (wall clock) by which the handoff is done, at the latest. Must be below `1800` (the SageMaker limit). |
| `handoff_agreement` | No | `30.0` | Seconds of audio the old and new streams must agree on, without a break, before the cut. Any mismatch restarts the count. Must be `<= handoff_max_overlap`. |
| `handoff_max_overlap` | No | `120.0` | Seconds both streams may run before the cut is forced, if they have not agreed by then. The next stream opens at stream age `max_stream_duration - handoff_max_overlap - 15`. |
| `handoff_preroll` | No | `5.0` | Seconds of recent audio replayed to the next stream when it opens, so it has context. Keep it short: the new stream works through it at about real time. |
| `handoff_drain_timeout` | No | `10.0` | Max time to wait for the old stream to return its last messages and close. |

### High-concurrency notes

The transport's defaults are tuned for high-burst workloads (large numbers of
streams opened in a tight loop against an endpoint that may need to scale up).
If you're opening 200–500 streams simultaneously against a cold endpoint, the
AWS SDK's general-purpose defaults (~2 s connect, ~10 s acquire) will fire
before the load balancer has accepted all of the inbound TLS handshakes — you
will see a wave of acquire / connect timeouts that look like server-side
problems but are really client-side fail-fast tripping early.

This transport ships with more lenient defaults (30 s / 60 s) so the common
high-concurrency path works out of the box. Tighten them if you need fail-fast
behavior in low-latency pipelines:

```python
config = SageMakerConfig(
    endpoint_name="my-deepgram-endpoint",
    region="us-east-2",
    connection_timeout=5.0,
    connection_acquire_timeout=15.0,
)
```

### Retry & storm absorption

Transient AWS-side failures (`ThrottlingException`, connection-pool exhaustion,
transient connect/timeout failures) are absorbed by the transport itself:
classified as retryable, retried with jittered exponential backoff up to
`max_retries` and `retry_budget`, with messages buffered during the reset
window replayed onto the new stream so audio isn't dropped. Only **terminal**
errors (auth, validation, resource-not-found) and budget-exhausted retryable
errors propagate to the application.

```python
config = SageMakerConfig(
    endpoint_name="my-deepgram-endpoint",
    max_retries=10,
    initial_backoff=0.2,
    max_backoff=10.0,
    retry_budget=60.0,
)
```

Set `max_retries=0` to disable internal retry entirely (every transient AWS
error then surfaces immediately to the application).

## Long sessions: stream handoff

SageMaker closes a bidirectional stream after 30 minutes. For live
speech-to-text (`client.listen.v1.connect(...)`, for example Nova-3) and Flux
STT (`client.listen.v2.connect(...)`), the transport hands the session over to
a fresh stream before that, by default when the stream is 25 minutes old. The
application keeps one connection and gets one continuous transcript: no gap,
no repeated words, and timestamps on one timeline that starts at the first
audio byte. No code change is needed; set `stream_handoff=False` to turn it
off.

```python
config = SageMakerConfig(
    endpoint_name="my-deepgram-endpoint",
    region="us-east-2",
    max_stream_duration=1500.0,  # hand off by 25 minutes (the default)
)
```

How a handoff works:

1. When the stream is `max_stream_duration - handoff_max_overlap - 15`
   seconds old (1365 s by default; the 15 s cover connecting), the transport
   opens the next stream. It sends it the last `handoff_preroll` seconds of
   audio (kept in memory) and any `Configure` messages the application sent,
   then the live audio, in parallel with the old stream.
2. The old stream stays the only source of results. The transport compares
   the two streams' final words by text and time (and, with `diarize=true`,
   by speaker label under the best label mapping). It counts how many seconds
   of audio they have agreed on without a break; any mismatch restarts the
   count.
3. Once they have agreed for `handoff_agreement` seconds, the transport cuts
   at the next clean boundary inside the agreed region: for `v1/listen`, the
   end of a final result whose last words the new stream has too; for
   `v2/listen`, an `EndOfTurn` while the new stream is not inside a turn that
   started earlier, or, inside a long turn, the end of a word both streams
   have (see **Flux turns** below).
4. At the cut, the application gets the old stream's results up to the anchor
   and the new stream's results after it. The new stream's word times,
   `start`, `audio_window_*`, `UtteranceEnd` and `SpeechStarted` times move
   onto the session timeline, speaker labels are mapped, `request_id` is the
   first stream's, Flux turn indexes and sequence ids keep counting, and the
   new stream's `Connected` message is hidden.
5. The old stream stops getting audio, gets `CloseStream`, and is drained and
   closed.

If the streams have not agreed `handoff_max_overlap` seconds after the new
stream opened, the cut is forced at the next boundary, with repeats removed by
time and text; a forced cut is done by `max_stream_duration` at the latest. If
the old stream fails while the next one is open, the next one takes over at
once. If the next stream returns an `Error` message (for example, because
the endpoint does not accept the audio format), the transport abandons it and
tries again 5 seconds later; after 5 failures in a row it turns the handoff off
for the session. Turning the handoff off only stops new streams: a session
that has already handed off keeps one timeline. A stream that fails after the
API has consumed some of its audio is not reconnected inside the session
(the new connection would start its own timeline at zero). Instead, if the
next stream is open it takes over at once. Otherwise the transport opens a
replacement stream from the buffered audio, starting about a second before
the end of the results the application already has as final (for Flux STT,
before the start of the turn in progress), and cuts over to it as soon as
it is open, with repeats removed by time. While it opens, `send()` keeps
returning: audio waits in the buffer, a `Configure` is replayed to the
replacement, a `Finalize` or end of audio is sent to it after its pre-roll
(so a `Finalize` takes effect after all audio sent while it opened),
and `KeepAlive` is dropped. The buffer keeps audio back to the end of what is
final, up to 60 seconds; if that point is older, a warning names the span
that may be missing. Opening a replacement is retried with the usual backoff
within `max_retries` and `retry_budget` (a time limit on all attempts
together), shared by replacements that fail again within 10 seconds; after
that, the error reaches the application. It also reaches the application at
once when the error is a rejection (a 4xx other than 424 and 429), or when the
failed stream had returned nothing yet (it has already used its own
reconnects). A `CloseStream` sent before the replacement is open ends the
session without the results after the failure. With the handoff turned off
before any handoff, the first stream reconnects on its own as without the
handoff. Each handoff is logged at `INFO` on the `deepgram_sagemaker` logger:
whether it was agreed or forced, the overlap and agreement seconds, the stream
ages, the anchor, the matched words and the speaker map.

**Diarization.** With `diarize=true`, the new stream numbers speakers on its
own. Speaker labels are part of the agreement: the streams agree only while
the new stream's labels map consistently onto the old stream's. At the cut,
each word pair the two streams agree on is one vote for "new speaker X is
known speaker Y". Speakers are mapped in order of votes, one to one; a further
new label is merged into a known speaker only on strong evidence (at least 3
votes, 80 % agreement). A new label the mapping does not cover gets the next
unused id. The mapping applies to every result of the new stream and carries
over to later handoffs. A known speaker who does not talk during the overlap
cannot be recognized by voice: when the new stream shows a label the mapping
does not cover, it gets the most recently heard known id the stream has not
used yet, and a new id only when every known speaker is taken. In a live test
with two LibriSpeech speakers alternating in 20-40 s turns (6 minutes, 9
handoffs), every word's speaker matched the ground truth, as in a single
stream.

**Flux turns.** Flux turns can run for tens of seconds, so the streams also
compare the words of turns still in progress. A word counts only once it is 5
seconds behind both streams' audio window and before the last word of a turn
in progress: in live tests Flux reported a turn's words, and its
`StartOfTurn`, up to about 4 seconds after its audio window had passed them.
If the streams have agreed while the old stream stays inside one turn for 4
more seconds, the cut is made inside that turn, at the end of a word both
streams have. The turn continues for the application under the same
`turn_index`: each later message of the new stream's turn carries the old
stream's words up to the cut and the new stream's words after it, its
`audio_window_start` is where the turn began, and its `StartOfTurn` becomes an
`Update`. `audio_window_end` never goes backwards across a cut.

**Session `Metadata`.** The `Metadata` message at the end of a session that
had handoffs carries the first stream's `request_id` and `created`, the total
audio `duration`, and an extra `handoff` field with the count and every
stream's request id. Interim `Metadata` from old streams is not passed on.

**Limits.**

- The transport must know where the audio can be split, so it parses the
  audio as it is sent. Supported:

  | Audio | How the next stream starts |
  |---|---|
  | raw `linear16`, `linear32`, `mulaw`, `alaw`, `g729` (`encoding` + `sample_rate`) | at any frame |
  | WAV (PCM, mu-law, A-law) | raw-audio parameters instead of a second header |
  | MP3, AAC in ADTS | at a frame (no header needed) |
  | AMR-NB/WB (`#!AMR` file or `encoding=amr-nb\|amr-wb`) | `#!AMR` magic (if any), then a frame |
  | Ogg Opus, Vorbis, FLAC, Speex (also `encoding=ogg-opus`) | header pages, then pages renumbered with granule positions relative to the cut |
  | FLAC (also `encoding=flac`) | `fLaC` + metadata (total length and MD5 cleared), then frames renumbered from zero |
  | WebM/Matroska, one audio track | EBML header, Info (without Duration) and Tracks, then Clusters with timecodes relative to the cut |
  | raw Opus (`encoding=opus`, not Ogg) | at a packet; each message must carry exactly one packet |

  The next stream starts on a 10 ms boundary of the session's audio where
  the format allows it, because the engine analyses audio in 10 ms frames
  counted from the start of each stream; off that grid, a stream started
  mid-session transcribed about twice as many words differently in live
  tests. Raw audio and WAV can always be cut on the grid; MP3, AAC, FLAC and
  Ogg have a grid point every 0.02-1.3 s at 16 and 48 kHz (Ogg Vorbis can start at any packet, so it always has one). Speex in Ogg and
  WebM/Matroska (cut at Clusters, about every 5 s) usually have none near
  the pre-roll start, and are then cut at the nearest boundary.

  Containers are detected from the first bytes and keep the application's
  query string. Raw `speex` (its packets carry no length), MP4/M4A, AIFF,
  chained or multiplexed Ogg, and `multichannel=true` turn the handoff off
  with a warning; the stream then ends at the SageMaker limit as before. So
  does audio the parser loses its place in (for example, stray bytes inside
  WebM, Matroska, FLAC or Ogg), audio whose time stops moving while more
  than 30 seconds' worth of bytes (at the rate seen so far, and at least
  1 MiB) keeps arriving, and more than 256 MiB of buffered audio. A pause in
  sending is not a stall. A next stream does not open while more than 5
  seconds' worth of bytes (at least 128 KiB) has arrived without the audio
  time moving; with no new audio at all (only `KeepAlive`), it opens as
  usual. MP3 and
  AAC skip stray bytes and carry on. Up to 256 `Configure` messages are kept
  and replayed to each next stream.
- For compressed audio, the new stream's timeline depends on how the
  decoder treats a stream that starts mid-file. Decoded with ffmpeg, the new
  stream lines up with the session to the sample for MP3, Ogg Opus, Ogg
  Vorbis, FLAC and Ogg FLAC, within 1 ms for WebM Opus (millisecond
  timecodes), and 143 samples (9 ms) late for Ogg Speex. The transport counts
  the Vorbis packet that a decoder returns no audio for. In live tests word
  times after a cut matched a single stream to within one 10 ms frame (median
  0) for raw audio, MP3, AAC, FLAC and Ogg Opus. WebM is cut at Cluster
  starts, so its pre-roll can be longer than `handoff_preroll`. A FLAC stream reaches the new stream one
  frame late, because a FLAC frame is complete only when the next one starts.
- Keep `handoff_preroll` short. In live tests the API worked through a 30 s
  pre-roll at about real time, so the new stream lagged by that much and
  could not reach agreement before `handoff_max_overlap`.
- Text-to-speech (`speak`) does not hand off yet. Strategies are selected by
  request path (`deepgram_sagemaker.handoff.register_strategy`), so one can be
  added later.
- During a handoff two streams run for up to `handoff_max_overlap` seconds
  (plus connect time), so the endpoint serves one extra stream per session
  for that time, and audio in the overlap is processed twice.
- A Flux turn that is still open when the cut is forced delays it by up to 10
  seconds; after that the cut is made inside the turn, at the old stream's
  last word, and the new stream's turn continues it.
- The transport does not change which formats an endpoint accepts. In live
  tests a Flux endpoint (`encoding=linear16` and `sample_rate` per its
  listing) accepted raw linear16, WAV, Ogg Opus, WebM Opus and raw Opus, and
  returned an `Error` for MP3, AAC, Ogg Vorbis and FLAC, on the first stream
  as on later ones.

**What an application can still notice.** The transport makes a handoff look
like one stream, but these differences remain:

- While a cut point is checked, the old stream's results are held back for up
  to 4 seconds (until the new stream's results reach the same point), so
  results can arrive a little later than usual around a cut. Interim results
  in that time are dropped. Other messages, such as `ConfigureSuccess` and
  `Error`, are not held.
- After a handoff, the words come from a stream that started with only the
  pre-roll as context. On the same audio, two single streams return the
  same words, but a stream that starts mid-session can transcribe some
  passages differently from one that has run since the start. In live tests
  on hard, old radio audio (6 minutes, 9 handoffs at test settings) that was
  16 to 46 of about 1390 words (1-3 %, depending on the audio format), mostly
  away from the cuts, where two single streams differed by 0 to 4 words. On
  clear speech (15 minutes, 19 handoffs, about every 45 s) it was 0 of 1504 words
  for raw audio, MP3, AAC, Ogg Opus, FLAC and Ogg/Matroska Vorbis. At the cut itself the two streams agree, and no word is lost or
  repeated. With the default settings a handoff happens about every 23
  minutes, so far fewer passages are affected.
- Flux STT, same kind of live tests: on clear speech (15 minutes, 18
  handoffs, all agreed) 0 of 1504 words differed and all 300 `EndOfTurn`
  messages matched a single stream, with end times within 0.12 s. On two
  LibriSpeech speakers (6 minutes, 8 handoffs) 11 of 997 words differed. On
  the old radio audio the streams rarely agree, so most cuts are forced and
  67 to 148 of about 1330 words differed between runs, besides a passage
  where the single stream itself repeated "No." for 126 words. A stream that
  starts mid-session can also end a turn where one long stream did not: one
  extra `EndOfTurn` per 6-minute test. At every cut, no word was lost or
  repeated, and `turn_index`, `sequence_id` and `audio_window_end` kept counting
  up.
- The session `Metadata` has an extra `handoff` field.
- A speaker who is silent for the whole overlap cannot be matched by voice.
  When they speak again, they get the id of the most recently heard known
  speaker that the new stream has not used yet; a new id only when every
  known speaker is taken. A genuinely new speaker who joins while a known one
  is unmatched gets that known speaker's id. Each stream also diarizes on its
  own, so its labels can split or merge speakers differently from one long
  stream.

To check a handoff end to end against an endpoint, run
[`loadtest/handoff.py`](loadtest/handoff.py) (`python -m loadtest.handoff --help`).

## AWS Credentials

The transport resolves AWS credentials using boto3's credential chain:

- Environment variables (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`)
- Shared credentials file (`~/.aws/credentials`)
- IAM role (EC2, ECS, Lambda)

## Links

- [Deepgram Python SDK](https://github.com/deepgram/deepgram-python-sdk)
- [SageMaker example](https://github.com/deepgram/deepgram-python-sdk/blob/main/examples/27-transcription-live-sagemaker.py)
- [Deepgram documentation](https://developers.deepgram.com)
