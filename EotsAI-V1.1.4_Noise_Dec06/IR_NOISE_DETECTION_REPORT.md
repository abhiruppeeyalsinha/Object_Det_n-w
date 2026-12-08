# IR Noise Suppression and Detection Stability Report

**Date:** 6 December 2026  
**Project:** EotsAI V1.1.4  
**Primary mode:** `AI_Type == 3`  
**Audience:** Developers and maintainers who need to understand, validate, or extend the classical IR detector.  
**Status:** Implemented and tested on the code snapshot identified in the source fingerprint section.

The classical IR detector was producing false detections from image noise. Initial noise filtering reduced clutter but exposed intermittent detection and tracking problems. Subsequent changes addressed both image processing and track management. The final implementation also verifies local thermal contrast to reject the identified background texture.

In the reported 200-frame section of the two-drone recording, outputs in the user-identified false-detection region decreased from 17 frames to zero. Frames showing both known drone regions increased from 110 to 127, with all 110 previously present pairs preserved. A 2,400-frame replay retained at least one output on every frame after the initial four frames required to reach five-observation confirmation. These results describe the tested recording and regions; they are not a general precision or recall measurement.

## Contents

- [Problem statement](#problem-statement)
- [Code paths and scope](#code-paths-and-scope)
- [Image processing concepts](#image-processing-concepts)
- [Development history](#development-history)
- [Final processing flow](#final-processing-flow)
- [Final image processing logic](#final-image-processing-logic)
- [Final temporal logic](#final-temporal-logic)
- [Active parameter reference](#active-parameter-reference)
- [Validation methods and results](#validation-methods-and-results)
- [Tests and reproduction](#tests-and-reproduction)
- [Reading the application logs](#reading-the-application-logs)
- [Maintenance guidance and remaining limits](#maintenance-guidance-and-remaining-limits)
- [Files and implementation map](#files-and-implementation-map)
- [Source and fixture fingerprints](#source-and-fixture-fingerprints)
- [Recorded final comparison excerpts](#recorded-final-comparison-excerpts)

## Problem statement

When `AI_Type == 3` selected classical IR processing, salt-and-pepper noise and background texture could produce detection boxes. The original suggestion was to use a top-hat transform.

The problem developed into three related requirements:

1. Suppress isolated impulses and groups of noise pixels without removing small real image features.
2. Maintain detection continuity when a visible object becomes smaller, dimmer, or changes its thresholded shape.
3. Reject larger false blobs without causing the two genuine drone detections to disappear.

A reliable solution needed to distinguish four different events: a strong new image observation, a weaker observation supporting an established track, a short prediction during missing evidence, and a false background proposal.

## Code paths and scope

[Src/EotsAI.cpp](Src/EotsAI.cpp) selects the implementation used for each mode.

| Mode | Implementation | Role in this work |
| --- | --- | --- |
| `AI_Type == 3` | `IRDetectorObj->Detector(...)` in [Src/ClassicalDetector.cpp](Src/ClassicalDetector.cpp) | Primary implementation changed |
| `AI_Type == 4` | `EODetectorObj->Detector(...)` in `ClassicalDetector.cpp` | Existing EO DoG path checked for regressions |
| `AI_Type == 5` | `IRDetector2Obj->Detector(...)` in [Src/ClassicalDetector2.cpp](Src/ClassicalDetector2.cpp) | Reference implementation for IR preprocessing and confirmation |
| `AI_Type == 6` | `ClassicalDetector2` for EO | Outside the IR changes |

The label `IR C_Dog1` is historical. The current mode 3 branch generates a thermal saliency mask using top-hat processing. The mode 4 branch uses Difference of Gaussians, or DoG.

Relevant supporting files are:

- [Inc/Struct.h](Inc/Struct.h): shared `Config_S` defaults.
- [Inc/ClassicalDetector.h](Inc/ClassicalDetector.h): detector configuration and declarations.
- [Tests/ir_noise_regression.cpp](Tests/ir_noise_regression.cpp): synthetic IR checks and offline recording replay.
- [Tests/dog_regression.cpp](Tests/dog_regression.cpp): existing EO and continuity regression checks.
- [DOG_BLUR_ANALYSIS.md](DOG_BLUR_ANALYSIS.md): earlier DoG development history. Its stationary-suppression discussion should be read in the context of the later IR-specific changes described here.

The application packet structures and field names remain compatible with the existing output interface. The detector changes operate on the working grayscale image, masks, proposals, and track history.

## Image processing concepts

| Term | Meaning in this implementation |
| --- | --- |
| Salt-and-pepper noise | Bright or dark impulse pixels that differ sharply from neighbouring pixels |
| Median filtering | Replaces a pixel with the median of its neighbourhood, suppressing both impulse polarities |
| Opening | Erosion followed by dilation; removes small bright structures |
| Closing | Dilation followed by erosion; fills gaps and can connect nearby bright structures |
| Top-hat | Input minus its opening; extracts relatively small bright features |
| Black-hat | Closing minus input; extracts relatively small dark features |
| Thermal response | Grayscale saliency image before binary thresholding |
| Thermal support | Pixels exceeding the global threshold before binary-mask cleanup |
| Acquisition | Collecting enough evidence to create a publishable track |
| Association | Matching a current observation to an existing track |
| Local recovery | Looking for weaker image evidence near an established track |
| Prediction | Advancing an established track when no accepted image observation exists |
| Confirmation | Requiring repeated observations before a new track can appear in output |
| Hysteresis | Using a stronger requirement to acquire a new object than to maintain an established one |

Top-hat is a feature extraction operation, not a complete impulse-noise filter. A bright noise pixel can also produce a strong top-hat response. Filtering, candidate verification, and temporal confirmation therefore remain necessary.

## Development history

### Original implementation

The inspected code already contained a top-hat branch for mode 3. The initial IR-specific settings included:

| Setting | Initial mode 3 implementation | Reference defaults later adopted |
| --- | ---: | ---: |
| Grayscale noise kernel | 3 | 3 |
| Thermal structuring element | 15 | 35 |
| Adaptive standard-deviation multiplier | 2.0 | 4.0 |
| Minimum saliency threshold | 10.0 | 5.0 |
| Processing resolution | Width reduced to 640 when larger | Native IR resolution |
| Binary cleanup | General detector cleanup | Median, opening, and closing, applied twice |
| New-track output | Could appear immediately | Five-observation confirmation |

The lower minimum threshold in the reference defaults does not mean its overall threshold is always lower. The final threshold is the maximum of the minimum value and an adaptive mean-plus-standard-deviation expression.

Grayscale opening followed by closing could suppress some noise, but it could also erode a small bright feature containing a dark impulse. General cleanup alone did not reproduce the reference detector's behaviour.

### First approach using median filtering

The first modification replaced grayscale opening and closing with a 3 by 3 median filter before thermal saliency extraction.

For large frames, median filtering was temporarily applied before resizing. This addressed the possibility that area resizing would spread a native-resolution impulse into several intermediate-intensity pixels. Duplicate median filtering was avoided.

Synthetic tests checked flat and smoothly varying backgrounds with 1%, 3%, and 5% impulse noise, input preservation, and small bright and dark features.

**Outcome:** The synthetic checks passed, but the user still observed noise in actual processing. A median filter alone was insufficient for clustered noise and textured backgrounds.

**Final status:** Median filtering remains. The temporary IR resizing arrangement was superseded by native-resolution IR processing, and grayscale opening and closing were restored after the median stage.

### Reference comparison with ClassicalDetector2

The user identified `ClassicalDetector2.cpp` as a useful reference because its output contained less noise.

Inspection found that its behaviour depended on several stages, not just its top-hat call:

- Native-resolution image processing.
- A 35 by 35 thermal structuring element.
- A global threshold using four standard deviations.
- Median filtering of the binary mask.
- Opening and five iterations of closing during cleanup.
- Cleanup of the thermal mask and the final mask.
- Area, dimension, aspect, circularity, and solidity checks.
- Confirmation before output.

The reference code also contains MOG2 motion processing. Its default `useMotionUnion` value is false, so motion masking is inactive in that default path. When enabled, the code combines thermal and motion masks with a binary AND despite the parameter's name. Motion masking was not added to mode 3 during this work.

The reference uses Kalman-based tracks. Mode 3 retained its existing velocity-based continuity mechanism; the reference tracker was not copied wholesale.

**Implementation:** Mode 3 adopted the reference thermal defaults, native-resolution operation, two binary cleanup passes, shape checks, and five-observation confirmation. It kept the median grayscale stage added earlier.

**Outcome:** An exploratory comparison on 30 sampled frames reduced average mask blobs from approximately 143 to 6 before later contour and temporal rejection. This was a count of mask components in the then-configured IR source, not a measurement of false-positive classification accuracy.

### Detection instability after stronger noise filtering

The user then reported that a visible object was detected intermittently.

Investigation found several causes:

| Cause | Effect | Correction |
| --- | --- | --- |
| Repeated-coordinate suppression | A genuine feature held at the same image coordinates could be rejected after ten repeated observations | Excluded this policy from mode 3 |
| Stationary-track suppression | A stationary visible feature could be rejected after the six-frame stability history | Excluded this policy from mode 3 |
| Output selection before confirmation | A nearer tentative blob could take a slot, then be removed by the confirmation check | Applied confirmation before output ranking |
| Insufficient tentative history | A new feature could lose its history before reaching confirmation | Retained a bounded IR history independently of output slots |
| Strict box-size association | A small hot core could receive a fresh ID when its thresholded footprint changed | Allowed a wider IR area-ratio range while keeping spatial association |
| Duplicate-prediction rejection | An overlapping unconfirmed replacement could delete an established track | Only confirmed IR observations can suppress an overlapping confirmed prediction |
| Cleanup removing a weak feature | A visible feature could disappear from the strong binary mask | Added local recovery from the grayscale thermal response |

A synthetic stationary-feature test reproduced suppression of a still-visible feature. The baseline 1,800-frame replay contained 471 empty output frames after initial acquisition, including a 63-frame gap.

Removing the coordinate-based suppression and correcting confirmation/output selection reduced empty frames to 24. Local recovery and the association corrections then reduced this to zero in the checked replay.

**Final status:** Mode 3 accepts stationary image features when they satisfy the thermal and temporal requirements. EO retains its existing coordinate-based suppression policy.

### Larger noise blobs after continuity improvements

The user subsequently reported that some larger noise regions were also detected.

Two distinct effects were investigated:

1. Morphological closing can connect many small specks and fill their gaps. The resulting contour can look compact enough to pass shape checks.
2. Textured background can exceed a global saliency threshold while remaining only weakly different from its immediate surroundings.

The output confidence did not resolve this distinction. In the current implementation, the displayed percentage is a heuristic influenced by grayscale brightness and centre weighting.

A synthetic pattern of sixteen separated bright patches was joined into a 32 by 32 proposal and passed the old path after confirmation. The resulting false detection was logged at 97% confidence. This reproduced the first effect.

### User identification of the actual false region

The user supplied logs around transmitted frame numbers 2302 through 2372 and identified the unwanted detection as:

```text
Ny approximately -206
Nz approximately 12
```

For a 640 by 512 image, the output offsets correspond approximately to:

```text
image_x = 320 + Ny
image_y = 256 + Nz

false region centre approximately (114, 268)
```

The upper drone was near `Ny = -30, Nz = -210`. The lower-right drone was near `Ny = 208, Nz = 102`. The lower-right detection was a genuine drone and had to remain detectable.

The transmitted frame counter and source-file frame index need not match exactly because capture and processing can drop frames. Offline verification therefore used a source-frame window covering the reported image regions.

### Final approach using coherent support and local contrast

Two verification checks were added:

- A cleaned proposal must have enough connected support in the threshold mask saved before cleanup.
- Its thermal peak must stand out from the surrounding thermal texture.

An initial new-object contrast factor of 2.25 rejected the left-side false region but delayed acquisition of the lower drone by three frames in the comparison window. Confirmed observations were then given the lower recovery factor consistently in both the strong-mask and local-recovery paths. The remaining new-acquisition interruption required adjusting the acquisition factor to 2.2.

The final factors are:

```text
new acquisition contrast factor = 2.2
confirmed observation and local recovery factor = 2.0
```

The stronger factor applies to new proposals. An established nearby track can use the lower factor, subject to spatial and size checks. Five-observation confirmation still applies to new tracks.

**Final outcome:** The reported false region produced zero output frames in the checked 200-frame window. All previously present two-drone frames in that window were preserved, and 17 additional frames showed both drone regions.

## Final processing flow

```text
Input frame
    |
Validate and convert to grayscale at native IR resolution
    |
3 by 3 median filter
    |
3 by 3 grayscale opening and closing
    |
35 by 35 top-hat response
    |
Global adaptive threshold
    |-------------------- save original threshold support mask
    |
Two binary-mask cleanup passes
    |
Contour extraction
    |
Support coherence, local contrast, size and shape verification
    |
Strong candidate list
    |
Add eligible local image recoveries for confirmed tracks
    |
Non-maximum suppression
    |
Associate observations with previous tracks
    |
Add bounded predictions for eligible unmatched tracks
    |
Remove unconfirmed observations from publishable output
    |
Select current observations before predictions and apply output limit
    |
Retain selected and eligible hidden history
    |
Draw boxes and populate output data
```

Local recovery reads the thermal response before binary-mask cleanup. It can therefore supply an accepted image observation even when the displayed cleaned `CombinedMask` has no corresponding blob. Predictions also need not have a corresponding mask blob.

## Final image processing logic

### Frame preparation

Mode 3 processes the native IR frame size. The width reduction to 640 remains in mode 4, not mode 3.

The implementation accepts working video frames with one, three, or four channels and converts them to grayscale. The median helper expects 8-bit grayscale data. The thresholds described here are therefore in 8-bit image units.

Empty or invalid frames clear continuity state. Resolution changes clear histories so old coordinates are not reused at a new size.

Filtering operates on the detector's grayscale working image. The displayed source frame can still contain sensor noise; the detector subsequently annotates the original frame.

### Median and grayscale morphology

The 3 by 3 median filter rejects bright and dark impulses. A 3 by 3 elliptical opening and closing then suppress small structures before saliency extraction.

These operations balance noise suppression against feature preservation. A true feature that occupies only one or two pixels can be removed along with impulses; a later stage cannot recover image information already erased here.

### Thermal response and global threshold

For the current white-hot configuration:

```text
R = denoised_image - opening(denoised_image, ellipse_35)

T = max(mean(R) + 4.0 * stddev(R), 5.0)

support(x, y) = 255 when R(x, y) > T
                0 otherwise
```

The helper also implements black-hat processing when `detectHotTarget` is false. The current `const Config_S IRConfig` uses the default white-hot setting; polarity is not selected automatically from the image.

The code preserves both:

- `ThermalResponse`: the grayscale response `R`.
- `ThermalSupport`: the thresholded mask before cleanup changes its geometry.

### Binary cleanup

Each cleanup pass performs:

1. A 3 by 3 median filter on the binary mask.
2. One opening iteration with a 3 by 3 elliptical kernel.
3. Five closing iterations with the same kernel.

Mode 3 applies this cleanup twice, following the reference detector's thermal-mask and final-mask sequence.

Closing helps join fragmented object support, but the filled pixels are a morphological construction. They are not additional measurements of thermal signal. This is why the original support mask must also be checked.

### Coherent support verification

For a proposal box, `_hasCoherentThermalSupport` measures thresholded pixels in `ThermalSupport` inside that box.

A proposal needs:

- At least five support pixels.
- Support occupying at least 20% of the box.
- A largest 8-connected component containing at least half of all support pixels in the box.

The last condition can be written as:

```text
2 * largest_component_pixels >= total_support_pixels
```

The sixteen-patch synthetic noise pattern had only about 6.25% of its support in any one component. Closing joined it into a larger filled shape, but this check rejected the proposal.

The rule does not require exactly one component. Two similarly sized hot lobes can satisfy it, which is covered by a regression test.

This check applies to full-frame strong proposals. Local recovery extracts connected contours directly from a weaker response mask and applies its own support, geometry, and contrast checks.

### Local thermal contrast verification

`_hasLocalThermalContrast` creates an outer rectangle around a proposal and excludes the proposal box itself from the background sample.

```text
padding = max(10, floor(max(box_width, box_height) / 2))

background = thermal response in the outer rectangle
             excluding the proposal rectangle

required_peak = mean(background)
                + contrast_factor * max(1.0, stddev(background))

accept when peak(response inside proposal) > required_peak
```

The outer rectangle is clipped to the image boundaries, and the background ring needs at least sixteen pixels. The standard-deviation floor prevents a nearly constant background from producing a zero threshold margin.

New proposals use a factor of 2.2. A nearby confirmed track can use 2.0 when the candidate is within its local spatial gate and has a compatible box-area ratio. Local recovery also uses 2.0.

This is contrast hysteresis. It makes acquisition selective while allowing an established object to remain observed as its signal weakens.

These factors are engineering thresholds applied to a local image distribution. They are not calibrated probabilities or formal statistical false-alarm guarantees.

### Contour and geometry verification

The strong proposal path also checks area, dimensions, aspect ratio, circularity, and solidity.

```text
circularity = 4 * pi * contour_area / perimeter^2
solidity = contour_area / convex_hull_area
```

The general detector extent, maximum relative area, frame bounds, and vertical-position checks also remain active. Local recovery uses a separate set of smaller, track-relative geometry checks rather than requiring every strong-contour condition.

## Final temporal logic

### Confirmation before output

A new IR track starts with one observation. It needs five consecutive accepted observations before it can appear in output. An unconfirmed track expires on its first missing observation.

Once confirmed, the track can survive short misses without repeating the initial confirmation process.

In a clean replay beginning with a visible feature, the first output appears on the fifth observation. This explains four initial empty frames. At 25 processed frames per second, the first-to-fifth observation interval is approximately 160 ms.

### Observation association

Candidate and track pairs are formed using distance from the predicted track centre and a box-area ratio.

```text
predicted_centre = previous_centre + previous_velocity

association_distance_gate =
    max(24 pixels, 1.5 * max(previous_width, previous_height))

IR area ratio =
    candidate_box_area / previous_box_area

allowed IR area ratio = 0.10 through 10.0
```

Eligible pairs are sorted by distance. The algorithm then greedily assigns the nearest available pairs, giving each observation and track at most one match. This is not a Hungarian assignment or a Kalman tracker.

The wider IR size ratio allows the thresholded hot core and the broader visible footprint to share an identity across frames.

On a match:

```text
velocity =
    0.60 * previous_velocity
    + 0.40 * (new_observed_centre - last_observed_centre)
             / (previous_missed_frames + 1)
```

Fractional centres are retained internally. The current observation resets `MissedFrames` to zero.

### Local image recovery

`_recoverThermalObservations` is eligible only for tracks with at least five hits that were selected for output in the previous state.

If no accepted strong candidate supports the predicted neighbourhood, recovery:

1. Searches a bounded rectangle around the predicted centre.
2. Thresholds the thermal response at `max(2.5, 0.5 * T)`.
3. Looks for connected contours with enough area, dimensions, and extent.
4. Applies the confirmed-track local contrast requirement.
5. Chooses the closest eligible contour inside the local gate.

The recovery gate is `max(6 pixels, 0.75 * max(previous width, previous height))`. Accepted contours need area at least 2, width and height at least 3, and extent at least 0.20. They must fit the bounded search and the track-relative size limits.

A recovered box can change each dimension between approximately half and twice the previous dimension before frame clipping. This reduces failures caused solely by a thresholded core suddenly shrinking or expanding.

Recovery adds an image-backed observation. It does not seed weak new objects across the full frame. Its confidence is capped at the smaller of the previous score and 0.65.

### Prediction and expiry

A confirmed unmatched track may predict its position for up to eight missing processed frames.

- The centre advances by its stored velocity.
- The box is clipped to the frame.
- Confidence is multiplied by 0.85 per missing frame.
- Invalid or duplicate predictions are removed.
- The ninth missing frame expires the track.

For IR, an overlapping unconfirmed proposal cannot delete an established prediction merely by looking like a replacement. A confirmed overlapping observation can suppress a duplicate prediction.

Eight processed frames correspond to about 320 ms at 25 processed frames per second. The implementation counts detector calls, not elapsed wall-clock time; capture drops can change the real elapsed interval.

Prediction is different from recovery. A predicted box is labelled `Pred` by the existing drawing logic. A recovered measurement resets the miss count and is an observation.

### Output selection and retained history

The sequence is important:

1. Associate image observations.
2. Add eligible predictions.
3. Exclude unconfirmed tracks from publishable IR output.
4. Rank current observations before predictions.
5. Within each group, select those nearest the image centre.
6. Apply `TargetLimit`.

A tentative blob can therefore retain internal history without occupying a confirmed object's output slot.

IR history uses a pool budget of `min(5000, max(64, 2 * TargetLimit))` when a positive limit is configured. Hidden history is trimmed to the space remaining after selected tracks. With `TargetLimit == 0`, the configured budget is 5000 and the nearest-target output selection is bypassed.

Confirmed hidden tracks receive priority over tentative history, followed by miss count, confidence, and ID ordering.

Existing merged-region handling treats a blob covering multiple established centres as ambiguous and can use bounded predictions until separate observations return. Continuity does not establish perfect identities when objects overlap.

## Active parameter reference

| Parameter | Current value or rule | Source |
| --- | --- | --- |
| Grayscale median kernel | 3 by 3 | `Config_S.noisefloorkernal` and `_irDenoise` |
| Grayscale morphology | 3 by 3 elliptical opening and closing | `_thermalSaliency` |
| Thermal element | 35 by 35 ellipse | `Config_S.targetscale` |
| Polarity | White-hot by default | `Config_S.detectHotTarget` |
| Global multiplier | 4.0 | `Config_S.saliencystdmultiplier` |
| Global minimum threshold | 5.0 | `Config_S.saliencyminthreshold` |
| Binary cleanup | Median 3, opening 1, closing 5; two passes | `_cleanThermalMask` |
| Strong contour area | Greater than 5 and at most 5000 | `Config_S` and mode 3 contour checks |
| Strong width and height | 1 through 500, subject to other shape checks | `Config_S` |
| Strong aspect ratio | 0.25 through 10, also subject to general strict bounds | `Config_S` and `ClassicalDetector` configuration |
| Minimum circularity | 0.35 | `Config_S.mincir` |
| Minimum solidity | 0.50 | `Config_S.minSolidity` |
| General minimum extent | Greater than 0.05 | `ClassicalDetector` configuration |
| General maximum relative contour area | Less than 35% of frame area | `ClassicalDetector` configuration |
| Maximum box top position | At most 92% of image height | `ClassicalDetector` configuration |
| Original support requirement | At least 5 pixels and at least 20% occupancy | `_hasCoherentThermalSupport` |
| Largest original component | At least 50% of original support pixels | `_hasCoherentThermalSupport` |
| New-object local contrast factor | 2.2 | `IR_ACQUISITION_CONTRAST` |
| Confirmed local contrast factor | 2.0 | `IR_RECOVERY_CONTRAST` |
| Local contrast padding | At least 10 pixels | `_hasLocalThermalContrast` |
| New-track confirmation | 5 consecutive observations | `Config_S.confirmationFrames` and continuity logic |
| IR association area ratio | 0.10 through 10.0 | `Detector` association logic |
| Non-maximum suppression IoU | 0.18 | `applyNMS` call |
| Local recovery threshold | `max(2.5, 0.5 * global threshold)` | `_recoverThermalObservations` |
| Prediction expiry | After 8 missing processed frames | `Detector` continuity logic |
| Prediction confidence decay | Multiply by 0.85 per missing frame | `Detector` continuity logic |

These settings are not all controlled by `Config.json`. Mode 3 constructs a local `const Config_S IRConfig` from defaults. The local contrast factors and several continuity rules are in `ClassicalDetector.cpp`.

`Config_S` is shared with the reference detector. Changing its defaults can affect other users of that structure. Values such as `Config_S.maxMissedFrames = 13` and `maxAssociationDistance = 50` describe the reference tracker; they do not override mode 3's eight-miss limit or its distance gate. The `gaussianKernel` field also does not introduce a Gaussian preprocessing stage into this IR path.

## Validation methods and results

### Test recording and execution conditions

The final replay used:

| Item | Value |
| --- | --- |
| Recording | `IR_dual_drone_vid.mp4` from the current configured IR source |
| Resolution | 640 by 512 |
| Frame rate | 25 fps |
| Total recording length | 6030 frames |
| Final replay length | First 2400 source frames |
| Reported-region evaluation | Zero-based source frames 2200 through 2399 |
| Output limit in final comparison | 2 |
| Build | CPU-only C++ development build |
| OpenCV threading in standalone checks | One thread |
| Display, saving, and network activity in replay | Disabled |

The final false-noise baseline was the stable-tracking implementation before the new support-coherence and local-contrast gates. An isolated temporary source copy with those gates disabled supplied the baseline comparison. It was not the original detector at the beginning of the investigation.

The final source and recording fingerprints below identify the implemented snapshot and fixture. Temporary replay logs were copied into the result excerpts in this report so the numerical evidence does not depend on keeping `/tmp` files.

### Historical continuity results

These are separate development stages of the 1,800-frame continuity investigation.

| Stage | Frames with output | Empty frames after acquisition | Longest empty run |
| --- | ---: | ---: | ---: |
| Before continuity corrections | 1325 | 471 | 63 |
| After suppression and output-order corrections | 1772 | 24 | 24 |
| After local recovery and association corrections | 1796 | 0 | 0 |

The four initial frames without output are the confirmation startup period.

A separate 400-frame check with output limit 2 produced 396 frames with output and no empty frames after acquisition.

### Final false-detection comparison

| Measurement | Before final noise gates | Final implementation |
| --- | ---: | ---: |
| Total replayed source frames | 2400 | 2400 |
| Frames with at least one output | 2396 | 2396 |
| Empty frames after initial acquisition | 0 | 0 |
| Longest empty run after acquisition | 0 | 0 |
| Evaluated frames in reported window | 200 | 200 |
| Frames with an output in the false left-side region | 17 | 0 |
| Frames showing both known drone regions | 110 | 127 |
| Previously present drone-pair frames preserved | — | 110 |
| Additional drone-pair frames | — | 17 |
| Previously present drone-pair frames lost | — | 0 |

The regional checks in the replay harness use these offset ranges:

| Region | Ny range | Nz range |
| --- | --- | --- |
| Reported left-side noise | `-250 < Ny < -170` | `-10 < Nz < 40` |
| Upper drone | `-80 < Ny < 30` | `Nz < -170` |
| Lower-right drone | `150 < Ny < 300` | `50 < Nz < 150` |

These coordinates are evaluation labels in the test harness for this recording. Production rejection uses image support and local contrast, not a coordinate blacklist.

The 127 pair frames do not mean both drones were detected in all 200 frames. The result establishes that the final change preserved the 110 baseline pair frames and recovered the 17 frames where the reported false region had displaced a genuine output.

### Interpretation of replay counters

- `current_output_frames` counts frames containing at least one output box.
- `post_acquisition_empty_frames` counts completely empty outputs after the first output.
- `reported_noise_frames` counts frames containing an output in the labelled noise region.
- `drone_pair_frames` counts frames containing outputs in both labelled drone regions.
- `predicted_output_frames` checks whether the first emitted target was a prediction. It does not count every predicted box in a multi-target frame.
- `id_changes` counts changes in the first emitted target's ID. Output reordering between two genuine objects can change this value. It is not a pure identity-switch score.

The final replay recorded 53 changes of the first output's ID, versus 67 in the final-noise baseline. This does not establish perfect identity continuity.

### Timing interpretation

The recorded detector means were approximately 10.34 ms before the final noise gates and 9.71 ms in the final run. Runs also varied with concurrent compilation, replay load, and logging. These figures show the observed local cost; they do not establish a statistically controlled speed improvement.

The live log contained a startup processing spike around 97 to 104 ms, followed by values commonly around 10 to 22 ms. At 25 fps, the source frame interval is 40 ms. The startup spike can explain an initial drop message but does not explain persistent dropout by itself.

Offline replay excludes the complete capture, encoding, display, packet transmission, and scheduling path. A replay with no empty outputs is therefore different from proving that a live application never drops an input frame.

## Tests and reproduction

### Synthetic regression coverage

`Tests/ir_noise_regression.cpp` covers:

- Persistent separated specks that closing would otherwise merge into a false object.
- A real feature present alongside that noise.
- A genuine two-lobe feature.
- Stationary visible IR features with limited and unlimited output selection.
- Smaller and dimmer local measurements after strong acquisition.
- Weak features that must not seed a new track on their own.
- An unconfirmed nearer flash that must not displace an established output.
- Brief missing measurements and bounded prediction expiry.
- Reference thermal-mask parity after accounting for the additional grayscale median stage.
- Five-frame confirmation and reset after an unconfirmed miss.
- Flat and smoothly varying backgrounds with salt-and-pepper noise.
- Bright and dark feature extraction, input preservation, and empty or tiny images.

The median-before-downsampling image check remains as a regression for the earlier preprocessing experiment. Current mode 3 itself operates at native resolution.

`Tests/dog_regression.cpp` verifies the existing EO and shared continuity behaviours, including weak acquisition, blur recovery, nearby distractors, hidden-track reacquisition, output bounds, expiry, resolution changes, and state cleanup.

Both suites passed during implementation. `make -j2` also passed. The build retained existing unused-variable warnings; no build failure remained.

### Build and run the standalone tests

Run from the repository root:

```bash
make -j2

g++ -std=c++17 -O2 -DCPU_ONLY -IInc \
  $(pkg-config --cflags opencv4) \
  Tests/ir_noise_regression.cpp \
  -o /tmp/ir_noise_regression \
  $(pkg-config --libs opencv4)

/tmp/ir_noise_regression

g++ -std=c++17 -O2 -DCPU_ONLY -IInc \
  $(pkg-config --cflags opencv4) \
  Tests/dog_regression.cpp \
  -o /tmp/dog_regression \
  $(pkg-config --libs opencv4)

/tmp/dog_regression
```

### Replay the reported recording

For the reviewed local environment:

```bash
/tmp/ir_noise_regression \
  /home/abhirup/Desktop/Development/NEW_1/IR_dual_drone_vid.mp4 \
  2400 2 --check-reported-noise
```

The positional arguments are the video path, maximum number of source frames, and output limit. The optional flag calculates the recording-specific regional counters and a `PAIR_FLAGS` sequence for source frames 2200 through 2399.

The region flag calculates metrics; it does not assert that an arbitrary recording must satisfy these labels. Use it only with the corresponding recording and coordinate definitions. Generic replays can omit the flag.

The standalone harness disables display, saving, and network sends. It runs the revised detector and the reference detector on separate copies of each input frame.

After rebuilding the application, restart `Exe-EotsAI` to load the new executable and start fresh detector state.

## Reading the application logs

For a 640 by 512 image:

```text
Ny = output_centre_x - 320
Nz = output_centre_y - 256
```

Positive `Ny` is to the right. Positive `Nz` is downward. `W` and `H` describe the emitted box, which may come from a full-frame observation, local recovery, or bounded prediction.

A detection log percentage is not a neural-network probability or a measured probability of correctness. In mode 3, `DogConf` is still populated from the grayscale frame and contributes to the existing brightness and centre-prior score:

```text
DogNorm = min(mean(gray inside box) / 50.0, 1.0)
Score = DogNorm * centre_prior_weight
Confidence = clamp(0.40 + 0.55 * Score, 0.0, 0.99)
```

Local recovery caps its score at 0.65, and predictions decay their previous score. A value near 90% therefore cannot, by itself, validate a textured patch as a drone.

The new thermal contrast and support gates make acceptance decisions separately from this displayed heuristic score.

The displayed `CombinedMask` is the cleaned strong mask. Local recoveries and predictions can produce boxes without appearing in that mask. To understand a disputed detection, inspect its image region, thermal response, original support, and track miss count together.

## Maintenance guidance and remaining limits

For a future false detection, preserve the recording identity, source-frame range, image dimensions, output limit, offsets, and which detection is incorrect. A log containing several detections is insufficient to identify the false one without that label.

For a future dropout, distinguish:

1. No strong thermal response.
2. Rejection by a support, local contrast, or shape check.
3. Failure to associate a changed footprint.
4. Lack of five observations for a new track.
5. Output selection choosing another confirmed object.
6. Expiry after missing image evidence.

Change one requirement at a time and rerun both noise-rejection and continuity checks. Lowering the full-frame threshold to recover a known object also makes new noise proposals easier to acquire. Local recovery and contrast hysteresis provide a more controlled place to test that tradeoff.

The present implementation has these practical limits:

- Validation covers synthetic cases and one reviewed recording, with a labelled regional comparison in a 200-frame section. It is not a full-frame annotation dataset.
- Top-hat processing and intensity thresholds assume the configured polarity and 8-bit video representation.
- Median filtering and morphology can remove features too small to survive their neighbourhood operations.
- A persistent artifact with sufficient coherent support and local contrast can still resemble a real object to a classical detector.
- Stationary IR observations are allowed. Stationarity alone no longer identifies an artifact.
- Local recovery can support weaker measurements, but it cannot reconstruct signal erased during grayscale preprocessing.
- Prediction is bounded and is not fresh image evidence.
- Close, crossing, or merged objects can still create association ambiguity.
- Continuous output does not prove that every emitted box is correct or that both drones are present every frame.
- The output confidence remains a heuristic, not a calibrated confidence estimate.

No production rule excludes the reported left-side coordinates. The correction is based on measurable thermal support and local contrast.

## Files and implementation map

| File or function | Purpose |
| --- | --- |
| `Src/EotsAI.cpp` | Dispatches mode 3 to the primary IR detector and mode 5 to the reference |
| `_irDenoise` | Grayscale median filtering |
| `_thermalSaliency` | Grayscale morphology, top-hat or black-hat response, adaptive threshold, and response export |
| `_cleanThermalMask` | Binary median, opening, and closing |
| `_hasCoherentThermalSupport` | Rejects cleaned proposals supported mainly by disconnected specks |
| `_hasLocalThermalContrast` | Verifies the thermal peak against a surrounding ring |
| `_recoverThermalObservations` | Adds eligible weak local image observations for confirmed selected tracks |
| `ClassicalDetector::Detector` | Coordinates candidates, association, confirmation, prediction, selection, and history |
| `selectNearestCentreTargets` | Orders observations ahead of predictions, then by centre distance |
| `drawBoxes` | Draws output and populates the existing target data structure |
| `Inc/Struct.h` | Defines shared thermal and reference-tracker defaults |
| `Tests/ir_noise_regression.cpp` | Contains the IR cases and recording-specific replay metrics |
| `Tests/dog_regression.cpp` | Provides regression checks for existing EO and continuity behaviour |

The implementation work changed `Src/ClassicalDetector.cpp` and `Tests/ir_noise_regression.cpp` and rebuilt the executable. `ClassicalDetector2.cpp` and the existing configuration declarations were reference sources for the IR changes.

## Source and fixture fingerprints

SHA-256 fingerprints identify the snapshot reviewed for this report. Later source edits require revalidation and an updated report.

```text
Src/ClassicalDetector.cpp
ee0e2a539ef866811715a436d2e53d714371d5e31db363697598a9177a8e3fe9

Src/ClassicalDetector2.cpp
ab1991f5c4d8dca2c4a56636ef6999ce16feaada8f51f9aafe980bfa435c1b63

Inc/ClassicalDetector.h
5af5020ffce4b30d801ba73428effb02425814345e558cd529e9c03474b82543

Inc/Struct.h
e64cee3fdccc126f93963ada1e97a301817f800e1c358b4a709aba8266a9e8a4

Tests/ir_noise_regression.cpp
a2b92129bc267ba6b63369ff0f7fa8e3c74d435eb4d727c9bef2516d2e733c45

Tests/dog_regression.cpp
758bb1e5144f7a862bf922ebf63cb78cdbb30f731b16d051acd35ebe4c95585b

IR_dual_drone_vid.mp4
67c6099479b0fa1e762a9b8bd3c3087418f59451809caf29fe2aea9ca2cff658
```

The reviewed fixture size was 137,104,706 bytes. Its configured local path was `/home/abhirup/Desktop/Development/NEW_1/IR_dual_drone_vid.mp4`. Source paths can change without changing the fixture hash.

## Recorded final comparison excerpts

Before the final noise gates:

```text
REPLAY frames=2400 size=640x512
current_output_frames=2396
reference_output_frames=2396
post_acquisition_empty_frames=0
longest_empty_run=0
id_changes=67
predicted_output_frames=1
reported_window_frames=200
reported_noise_frames=17
drone_pair_frames=110
current_mean_ms=10.335
```

Final implementation:

```text
REPLAY frames=2400 size=640x512
current_output_frames=2396
reference_output_frames=2396
post_acquisition_empty_frames=0
longest_empty_run=0
id_changes=53
predicted_output_frames=1
reported_window_frames=200
reported_noise_frames=0
drone_pair_frames=127
current_mean_ms=9.71457

Pair continuity: preserved=110 gained=17 lost=0
Lost frame indices: []
```

The frame-wise pair comparison used the 200-character `PAIR_FLAGS` sequences emitted by the replay harness. It compared the same source-frame indices, rather than relying only on aggregate pair counts.
