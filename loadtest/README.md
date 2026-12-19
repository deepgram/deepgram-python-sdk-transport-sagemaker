# SageMaker load test (Python)

End-to-end load harness that streams a known WAV across N concurrent
connections through the Deepgram Python SDK + the SageMaker transport, and
reports per-connection WER against a reference transcript. Validates that
burst-load fixes to the transport stay within 1 percentage point of the
single-concurrency baseline WER.

Mirrors the Java reference harness flag-for-flag so numbers compare
directly across languages.

## Install

This package's normal `pip install` covers the runtime deps. The load test
needs both the SDK and the transport on the same venv:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e /path/to/deepgram-python-sdk
pip install -e /path/to/deepgram-python-sdk-transport-sagemaker
```

Both repos need to be on the branches that include the reconnect /
storm-absorption work for the burst path to be exercised.

## AWS credentials

The transport resolves credentials via boto3's chain (env vars, shared
credentials file, IAM role). Use whatever you'd normally use for the AWS
dev account, e.g.:

```bash
export AWS_SHARED_CREDENTIALS_FILE=$HOME/.aws/creds.dev
```

## Generate a reference transcript

The WER pass needs a ground-truth transcript to compare each connection
against. If you don't already have one, run the harness at
`--connections 1` and capture what the model emits:

```bash
python -m loadtest <endpoint-name> \
    --file ./english.wav \
    --connections 1 \
    --region us-east-2 \
    --write-reference ./english.txt
```

This dumps the model's transcript to `./english.txt`. Subsequent
high-concurrency runs will measure WER against that file.

## Run the burst test

Matches the Java reference harness's single-process burst configuration:

```bash
python -m loadtest <endpoint-name> \
    --file ./english.wav \
    --reference ./english.txt \
    --connections 400 \
    --no-loop \
    --region us-east-2 \
    --transcripts-dir /tmp/proc-01-transcripts
```

Output: dashboard line every 2 s, then a summary table, per-connection
`conn-NNNN.txt` files in `--transcripts-dir`, a WER report per connection,
and `summary.csv` with `conn_id, errored, transcripts, chunks, duration_s,
wer_pct, note` columns.

## Sharded variant

For the 1000-connection / 10-instance sharded configuration, spawn N parallel
processes, each with its own slice of connections and output directory:

```bash
for i in $(seq 1 20); do
    python -m loadtest <endpoint-name> \
        --file ./english.wav \
        --reference ./english.txt \
        --connections 50 \
        --no-loop \
        --region us-east-2 \
        --transcripts-dir /tmp/proc-$(printf '%02d' "$i")-transcripts &
done
wait
```

## Success criterion

Every connection's WER should land within 1 percentage point of the
single-concurrency baseline (the run that produced `english.txt`). If WER
spikes for any connection, the burst path is dropping audio mid-stream and
the storm-absorption logic needs another look.

**Wall-clock is not a stable metric.** The SDK does retry + buffering, so
some connections finish earlier than others. Don't chase wall-clock parity
across runs.

## CLI reference

```
python -m loadtest --help
```

Flag-for-flag with the Java reference. Notable flags:

- `--connections N` (default 1) -- simultaneous streams
- `--batch-size N` (default 0 = all at once) / `--batch-delay S` --
  stagger connection opens
- `--loop` / `--no-loop` (default no-loop, matches the typical high-burst
  production pattern of one play per stream)
- `--duration S` (default 0 = run until audio ends)
- `--max-retries N` (default 10) -- caller-side retry on top of the
  transport's own
- `--await-final-results S` (default 15) -- post-CloseStream flush window
- `--transcripts-dir DIR` -- per-connection transcript dump + summary.csv
- `--write-reference PATH` -- capture model transcripts at concurrency 1
- `--reference ''` -- explicitly disable WER (smoke runs)

## Stream handoff test

`loadtest/handoff.py` checks the stream handoff end to end. It streams one
WAV at real-time pace through `AsyncDeepgramClient` twice at once: through the
handoff transport with test-sized settings (`--max-stream-duration 90
--agreement 15 --max-overlap 40` by default, so the next stream opens every
35 s), through a single stream as the baseline, and through a second single
stream (`baseline2`, skip with `--no-control`) that measures how much two
identical single streams differ. It reports:

- each handoff: agreed or forced, overlap and agreement seconds, anchor,
  speaker map, and how far each stream's final results were behind the live
  audio at the cut (old and new);
- WER against the baseline (and a `--reference`, if given), overall, within
  5 s of the anchors, and elsewhere, next to the same numbers for
  `baseline2`;
- near each cut, the words where the old and new stream disagree;
- at each anchor, the words on both sides, repeated words, the gap and
  baseline words inside it;
- whether the application saw one stream: one request id, one
  `Connected`/`Metadata`, monotonic results and event times, interim results
  never before the last final, contiguous Flux sequence ids and turn indexes;
- with `--diarize`: speakers found in each run, speaker consistency with the
  baseline under the best global label mapping (overall and per stream
  segment, and for `baseline2` as a control), and label flips at cutovers.

`--audio-format` sends the audio as `wav`, or encodes it with ffmpeg
(`--ffmpeg` names the binary) as `mp3`, `aac`, `ogg-opus`, `ogg-vorbis`,
`ogg-flac`, `flac`, `webm-opus`, `mka-vorbis` or `raw-opus`. Every run gets
the same bytes, paced by audio time. `--out` writes every run's words, each
inner stream's own words, and the log lines as JSON.

`--inject-failure 45:none,130:open` makes the then-primary stream fail like a
dropped connection at those session seconds, once the condition holds:
`none` waits until no next stream is open (the transport opens a replacement),
`open` until one is (it takes over at once), `any` does not wait. For each
failure the report shows how the session recovered, when the cutover and the
first final result after the failure came, how late results were next to the
baseline, and the words lost, extra or substituted against the baseline
within 15 s (with `baseline2` as the floor).

The last lines are `PASS`/`FAIL` per check and a `RESULT` line; the exit code
is 0 on PASS.

```bash
# Nova-3 with diarization. Without --file, a public sample is downloaded and
# looped to --min-seconds (240 s).
python -m loadtest.handoff <endpoint> --region us-east-2 --diarize \
    --max-stream-duration 90 --agreement 15 --max-overlap 40

# MP3 through the same test.
python -m loadtest.handoff <endpoint> --region us-east-2 --file ./call.wav --audio-format mp3

# A failure with no next stream open, then one while a next stream is open.
python -m loadtest.handoff <endpoint> --region us-east-2 --inject-failure 45:none,130:open

# Flux STT: v2/listen is selected from the model name.
python -m loadtest.handoff <flux-endpoint> --region us-east-2 --model flux-general-en

# Same handoff logic against the hosted Deepgram API (needs DEEPGRAM_API_KEY).
python -m loadtest.handoff --cloud --file ./conversation.wav --diarize
```
