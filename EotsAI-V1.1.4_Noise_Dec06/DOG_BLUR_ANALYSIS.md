# DoG runtime analysis — 31 October 2026

Inspected the saved terminal output in `Res/31Oct26/Test1/RunLog.txt`,
`Test2/RunLog.txt`, and the latest run, `Test3/RunLog.txt`.

## Observations and changes

- Test3 reported five detections per frame but emitted up to 15 target boxes.
  Of 653 detection groups, 586 emitted more than five boxes. Selection happened
  before association, so changes in centre ranking created artificial misses;
  predictions were then appended beyond the limit. Association now sees every
  accepted detection, followed by output selection. Only selected tracks persist.
- The stationary/repeated-coordinate filters could reject an image observation
  while continuity continued publishing its old box. Predictions overlapping
  explicitly rejected observations now expire immediately.
- Every match was logged as `REACQUIRED`, even without any missed frames. The new
  `DOG-STATUS` line separates matches, reacquisitions, predictions, and output.
  It is emitted every 25 frames or on reacquisition. Counts before `output` describe
  candidates before output selection; `output` is the emitted target count.
- Median full application processing times were 10.55 ms in Test1 and 31.44 ms
  in Test3; Test3 logged 22 frame-drop messages. These are different runs and do
  not isolate detector cost. The added broad DoG previously covered the whole
  image. It now runs in padded local regions only for tracks confirmed by at
  least two observations and lacking a normal DoG response nearby. The mask
  display now respects the existing `-DF` display option.
- Continuity preserves fractional centre motion, estimates velocity from actual
  observation displacement divided by elapsed detector frames, limits size
  changes during association, rejects overlapping duplicate predictions, and
  expires after eight misses. Single-frame detections cannot coast.
- Test3 ended with 1,999 read-failure messages, 1,998 decode-error messages,
  3,997 stop messages, and an OpenCV TLS exception. Readers continued after a
  failed read, submitting stale packets. They now stop on read/decode failure
  and identify EOF separately. Shutdown joins started workers before destroying
  objects. Stream pointers start null and cleanup releases initialized resources.
  The SIGINT handler now only sets a signal-safe stop flag.

## Validation

`make -j2` passed. Standalone checks avoid GUI and C4I networking.

On the first 650 frames of the configured `EO_13-32-59.065.avi`, both detector
versions used `-O2`, one OpenCV thread, disabled mask display, and redirected
terminal output. This measures detector replay, not complete application latency.

| Measurement | Before this analysis | Updated |
| --- | ---: | ---: |
| Median detector time | 17.96 ms | 12.67 ms |
| Maximum emitted targets with limit 5 | 15 | 5 |

The timing improvement is about 29%; it is a local measurement, not a live-camera
performance guarantee. Frames are replayed sequentially without capture drops.

`Tests/dog_regression.cpp` checks synthetic defocus recovery from image evidence,
constant fractional prediction motion, eight-frame expiry, reacquisition,
stationary suppression, output limits, resolution reset, and state cleanup.
`Tests/seeker_eof.cpp` checks that both readers return after one EOF notification
and that single-stream destruction succeeds. The video fixture also produces
FFmpeg MPEG-4 corruption/concealment messages; these are separate from the old
repeated stale-packet loop.

Run from the repository root:

```bash
g++ -std=c++17 -O2 -DCPU_ONLY -IInc $(pkg-config --cflags opencv4) Tests/dog_regression.cpp -o /tmp/dog_regression $(pkg-config --libs opencv4)
/tmp/dog_regression
/tmp/dog_regression /path/to/local/EO_video.avi

g++ -std=c++17 -O2 -DCPU_ONLY -IInc $(pkg-config --cflags opencv4 libavformat libavcodec libswscale libavutil) Tests/seeker_eof.cpp Src/Seeker.cpp -o /tmp/seeker_eof $(pkg-config --libs opencv4 libavformat libavcodec libswscale libavutil) -pthread
/tmp/seeker_eof /path/to/local/EO_video.avi
```

The logs do not provide ground-truth object labels or focus measurements, so this
validation establishes output bounds, lifecycle behavior, and synthetic recovery;
it does not establish real-world detection precision or recall. The existing
stationary-object rejection policy remains and can suppress a real target held
at exactly the same image coordinates. Severe blur can still remove the image
information required for detection.

## Follow-up: Test4–Test6 terminal review

The latest saved run is `Res/31Oct26/Test6/RunLog.txt` (23:10:06 local time).
This run explicitly used `limit=10`; output varying below ten is permitted.

| Saved run | Timed frames | Median application time | 95th percentile | Frame-drop messages |
| --- | ---: | ---: | ---: | ---: |
| Test4 | 38 | 16.22 ms | 28.74 ms | 1 |
| Test5 | 274 | 15.82 ms | 27.16 ms | 1 |
| Test6 | 671 | 17.15 ms | 30.49 ms | 2 |

Test6's status lines reported output between 4 and 10, raw candidates between
3 and 40, and up to six prediction candidates. Its threshold remained at the
configured minimum of 8.00. It ended once at EOF and shut down successfully.
The earlier limit overflow and repeated shutdown-error loop did not recur.
These observations do not justify lowering the full-frame threshold.

A remaining recovery gate skipped broad-scale DoG when any five sharp-mask
pixels existed anywhere in the search region. `blur_regions` also counted
attempted regions, without telling the operator whether recovery succeeded.
A synthetic moving target defocused beside a sharp object reproduced a failure:
recovery was skipped, and the sharp object received the existing target's ID.
After fixing the gate, confidence-ordered matching still assigned that ID to the
sharp object before processing the recovered observation.

Changes made after Test6:

- Test for a surviving, cleaned normal-scale contour close to the predicted
  target centre. Sharp pixels elsewhere no longer block recovery.
- Sort all valid observation/track pairs by predicted-centre distance before
  assigning each observation and track once. This removes the confidence-order
  dependency reproduced by the nearby-object test. It is a nearest-pair greedy
  assignment, not a guarantee against all identity switches.
- Add stable `Track`, `Source:dog|blur|predicted`, and `Miss:n/8` fields to target
  terminal lines. Image detections use red boxes; predictions use orange boxes
  labelled `Pred` with the stable ID.
- Add `observed_output`, `predicted_output`, and `recovered_output` to status
  lines. The first two sum to `output`; recovered output is a subset of observed
  output. `blur_regions` remains the number of attempted regions. Confidence
  remains the existing heuristic score, not a calibrated probability.

The expanded `Tests/dog_regression.cpp` failed on the previous implementation
and passes after both fixes, including a check that the blurred target retains
its ID and is recovered from image evidence rather than coasting.
`make -j2` passed and rebuilt `Exe-EotsAI`.

A sequential, headless 650-frame replay at limit ten used the same `-O2` build,
one OpenCV thread, and local video for each version. Median detector time was
11.93 ms before these follow-up changes and 12.32 ms afterward. Both versions
stayed within ten outputs. This modest extra cost accompanies the additional
support checks, association, and diagnostics; it is not a measurement of complete
application latency. The updated replay included nine coarse-scale image
observations labelled `Source:blur`. That count does not establish target recall
without ground-truth labels.

Validation output is saved in `Res/31Oct26/DoGReviewTest6/`. The replay test now
accepts an optional target limit after the video path, for example:

```bash
/tmp/dog_regression /path/to/local/EO_video.avi 10
```

## Follow-up: supplied frames 609–616 and Test7

The supplied terminal excerpt matches `Res/31Oct26/Test7/RunLog.txt`.
Frame 609 contains four image observations and two predictions; frame 610 has
six observations and one prediction. The configured limit of ten is a maximum.
`blur_regions=2` with `recovered_output=0` means two regions were processed,
without producing an accepted coarse-only image observation. It is not evidence
that blur was successfully removed. Confidence multiplying by 0.85 on misses
explains the decreasing percentages; eight misses still expire a track.

The excerpt contains a more specific failure pattern: track 2057 grows to
75x42 while nearby track 2052 is predicted, then track 2052 disappears before
its eight-miss limit and a nearby detection receives ID 2062. Source inspection
found that an overlapping detection could expire a confirmed predicted track
as a duplicate. A merged detection could also be too large for the association
size gate and receive a new ID, displacing one of the old predictions.

A new synthetic regression confirmed the mechanism: two confirmed moving
objects became one broad blob. The previous implementation emitted a new ID
and lost an original identity. The updated implementation treats a sufficiently
large blob containing at least two confirmed predicted centres as ambiguous.
It omits that shared box from individual measurements, preserves the previous
individual boxes and motion as predictions, and reacquires the original IDs
when separate observations return. The eight-frame limit and confidence decay
are unchanged. It does not claim separate image detections inside a merged blob.

New diagnostics:

- `merged_regions`: shared blobs excluded from individual measurements.
- `merged_output`: selected predictions supported by an ambiguous shared blob;
  this is a subset of `predicted_output`.
- Per-target `Reason:merged`, `Reason:miss`, or `Reason:observed`.

The full Test7 run had 671 timed frames, median application processing time
14.59 ms, 95th percentile 23.74 ms, and two frame-drop messages. The supplied
excerpt alone does not indicate a throughput failure. C4I sender lines run on
a separate thread and cannot be paired with a specific detector status merely
by their position in the terminal output.

Validation: `make -j2` passed. The expanded regression failed before the change
and passes afterward, preserving both original IDs through two merged frames
and reacquiring both after separation. The existing blur, nearby-object,
prediction-expiry, suppression, and target-limit checks also pass. A 650-frame
headless replay at limit ten stayed within ten outputs, with median detector
time 12.89 ms. This replay does not establish tracking accuracy without labels.
Validation logs are in `Res/31Oct26/DoGReviewTest7/`.

## Follow-up: supplied frames 293–298 and Test12

The pasted excerpt shows seven matched image observations, zero predictions,
zero new IDs, and zero expirations. Track 16 is labelled `Source:blur` in frames
293–295, then returns to `Source:dog` with the same ID and no missed frames.
This is evidence that the coarse-scale recovery path is producing accepted
image observations and preserving identity in this sample. It does not establish
that every detected blob is a true aerial target.

The six supplied processing times range from 9.22 to 19.36 ms, with median
14.93 ms. `L:95` matches the current packed target protocol for seven targets:
11 bytes of overhead plus seven 12-byte records. The C4I debug size of 640x512
is the intentionally resized streaming frame; detection coordinates come from
the original frame.

The latest saved Test12 contains 337 timed frames, median application processing
time 15.47 ms, two frame-drop messages, no reported target-limit violations, and
a clean shutdown. Its status lines report 87 coarse-only recovered output
observations across frames; these are not 87 distinct objects. No further
threshold or tracking changes were made for this sample because it demonstrates
stable matching and accepted recovery rather than a new reproducible failure.

## 1 November: acquiring previously unseen faint targets

The new excerpt shows `raw=2–3`, `suppressed=0`, and `limit=10`. The target limit
and later stationary rejection therefore do not explain the missing objects in
this section. The configured EO input has changed to `EO_15-24-23.984.avi`.
Sequentially decoded frames from that video show nine diffuse spots against the
sky. Several have responses below the main threshold of 8.00. The earlier
low-threshold recovery pass searched only near existing confirmed tracks, so it
could retain three tracks without acquiring the other faint objects.

Added an EO-only full-frame weak acquisition pass in `ClassicalDetector.cpp`:

- Compute floating-point DoG at sigma 1.5 and 3.5, preserving weak responses.
- Estimate background response noise after clipping strong edges. Clamp the
  acquisition threshold between 2.5 and 6.0; keep the original strong threshold.
- Propose compact blobs with area at least two working pixels, reject thin,
  broad, and frame-boundary structures, and avoid duplicating normal detections.
- Require three consecutive matched image observations before admitting a weak
  proposal to detection/tracking. Cap pending candidates at 256, reset them
  after an absent observation or resolution change, and preserve the output cap.
- Label accepted weak observations `Source:acquire`. Status lines now include
  `acquisition_candidates`, `acquisition_confirmed`, `acquisition_output`, and
  `acquisition_threshold`. Confirmed/output counts describe this pass on the
  current frame, not distinct objects accumulated over the run.

The acquisition settings are in the private detector config in
`Inc/ClassicalDetector.h`; the user's Config.json and video path were retained.
This pass supplements the established ROI recovery and merged-blob handling.

Validation used the first 650 sequential frames of the newly configured video,
limit ten, one OpenCV thread, `-O2`, no GUI or networking. In replay frames
135–167, output increased from three tracks to nine; observations varied between
2–3 before and 8–9 afterward, with predictions covering individual intermittent
misses. At replay frame 135, all nine outputs were current image observations.
Visual comparison confirms that the boxes correspond to the nine diffuse spots
in that frame. This is a local visual check, not a labelled precision/recall study.

| 650-frame replay | Previous detector | Updated detector |
| --- | ---: | ---: |
| Output at affected frame 135 | 3 | 9 |
| Median detector processing | 11.15 ms | 16.63 ms |
| Maximum output at limit 10 | 10 | 10 |

The extra acquisition pass and additional active tracks cost roughly 5.5 ms per
frame in this measurement. Full application latency depends on capture,
streaming and display. The more sensitive pass can admit persistent background
blobs; three-frame confirmation rejects single-frame weak flashes but does not
provide semantic drone/aircraft classification.

`make -j2` passed and rebuilt `Exe-EotsAI`. The new cold-start blurred-target
regression failed on the previous implementation and passes afterward. Checks
also pass for low-contrast acquisition, weak-flash rejection, seeded background
noise, ROI recovery, nearby-object identity, merge/separation, prediction expiry,
suppression, output limits, resolution reset and state cleanup.

Logs and frame comparisons are in `Res/01Nov26/DoGAcquisition/`. To produce a
short replay that saves the processed 135th frame, pass an optional image path:

```bash
/tmp/dog_regression /path/to/local/EO_video.avi 10 /tmp/dog_frame135.png
```

## 1 November: late-run predictions occupying detection output slots

In the newly supplied frame 2876, `raw=15` becomes `observed_output=2` and
`predicted_output=8` at `limit=10`. One blob is marked merged; there are still
more current image observations available than output slots. Selection ranked
observations and predictions solely by distance from frame centre. Central
predictions could therefore displace current detections farther from the centre.
`L:131` is the expected packet length for ten records; it does not mean that all
ten records are current image detections. Likewise `new=12` counts newly formed
candidate tracks before selection, not twelve newly emitted or verified objects.

Changed output selection to rank current image observations first, nearest to
centre within that group, and use predictions only for remaining slots. The
requested output limit is preserved. To emit more than ten records, configure a
larger `-T` value; an output limit of ten cannot emit all fifteen candidate blobs.

Confirmed tracks excluded from output can now remain in a bounded hidden pool
and reacquire their original IDs. With limit ten, the selected plus hidden pool
holds at most twenty tracks. Tracks still missing expire after eight misses;
history can also be evicted when the pool is full. Unselected one-frame proposals
are discarded. Hidden tracks do not consume output slots or run additional ROI
recovery passes; normal observations and the full-frame acquisition pass can
reacquire them. Output counters count selected tracks only.

New status fields make these decisions explicit:

- `observed_candidates`: accepted, separate image observations before output selection.
- `observed_limited`: image observations omitted because of the output cap.
- `prediction_deferred`: valid predictions not selected for output.
- `hidden_tracks`: confirmed tracks retained internally outside the output list.
- `new_output`: newly formed tracks actually emitted on this frame.

The new regression reproduced the old failure: two central predictions displaced
two fresh side detections. It now verifies that both current detections are
emitted, original central IDs reacquire after returning, the internal pool stays
bounded, and hidden tracks expire after nine consecutive misses. The existing
acquisition, blur recovery, merge, stationary rejection, and limit checks pass.
`make -j2` passed and rebuilt `Exe-EotsAI`.

A separate late-video replay decoded from the start, skipped 2,700 source frames,
and then processed 350 frames at limit ten. This exercises the affected late
scene, but does not reproduce the original live capture's complete history or
frame drops. Among logged frames with enough accepted image observations to
fill the limit, the previous version still emitted predictions in 220 cases;
the updated version did so in zero cases. Updated status counters were checked
for output sums, observation priority, deferral arithmetic, and a pool of at
most twenty selected/hidden tracks. Median headless detector time was 16.40 ms
before and 16.10 ms afterward; this small difference is not a live performance
guarantee. Logs are in `Res/01Nov26/DoGOutputPriority/`.

The source video includes coloured circles and text overlays. Candidate counts
are blob counts and cannot establish how many are real aerial objects without
labels; this change fixes output selection, not semantic classification.

The standalone replay test now supports a later source range:

```bash
/tmp/dog_regression /path/to/local/EO_video.avi 10 --skip 2700 --frames 350
```
