# CamBot Neural Navigator

**Experimental camera-only navigation for OpenMV H7 Plus, powered by SeedNet.**
No time-of-flight sensor, lidar, second processor or cloud service is used.
The model, inference code, optical flow and motion controller are included in
one `.py` file. Existing CamBot programs remain unchanged.

## Architecture

```text
camera frame ──→ 20×16 grayscale ──→ trained INT8 SeedNet ──→ visual clearance scores
        └────→ 32×24 previous/current patches ──→ sparse optical expansion veto
                                                         ↓
           confirm forward / short left / short right / exploratory turn
                                                         ↓
                                optional calibrated motor pulse → stop → new image
```

The network predicts a distribution over eight three-bit states (whether the
left, front and right candidate headings are clear in **simulated** geometry).
Summing those probabilities provides a separate clearance score for each heading.
The first fully connected layer uses a learned dictionary and signed procedural
routing, so full dense weight matrices are never instantiated during inference.
The 20×16 input contains only image intensity. Distances exist only in the
training simulator to generate labels; no range is measured at runtime.

A short forward pulse requires two successive confidently clear frames. If the
model is uncertain or the optical flow indicates expansion during the last
forward pulse, the robot turns in short steps instead of advancing blind. If no
side is clearly preferable, it keeps exploring one direction, switching after
12 uncertain turns; there is no promise of a full 360-degree rotation. A missing,
blocked or frozen camera frame is a fault, not uncertainty, and inhibits pulses.
Optical expansion is a sparse block-matching warning, not a metric depth sensor
or a guaranteed collision detector. No useful flow match is **not** a clearance
measurement. The model's probabilities are not calibrated safety guarantees.

## Run (start without motor power)

1. Download/open [`src/CamBot_Neural_Navigator.py`](../src/CamBot_Neural_Navigator.py)
   in OpenMV IDE. It is standalone: no desktop ML dependencies or model download
   on the device. Connect the H7 Plus via USB, remove any lens cap, and leave the
   drive motor power disconnected. The ToF is not used.
2. With the default `MODE = 'observe'`, press Run. On the framebuffer you can see
   three clearance scores, proposed action, and a warning when applicable. The
   serial console reports inferred action and FPS. Move the stationary camera
   manually and present obstacles in a clear test area. Check that the middle
   score drops and turns are suggested instead of forward.
3. Match camera orientation using `VFLIP` and `HMIRROR`. The synthetic camera
   height varied from 2.5–5.5 cm, pitch from -2 to 10 degrees, and optical field
   of view varied. A markedly different lens/mount requires new training.
4. **Before powering the robot**, verify the wiring and driver truth table.
   The executable existing Explorer script maps P5/P4 to left/right forward
   PWM, P6/P9 to reverse inputs; some of its comments show different left/right
   assignments. This implementation assumes an active-high L9110S input and
   zero PWM stops the motor. Do not copy the old inverted logical PWM settings.
   Test with the wheels lifted, power cutoff immediately accessible, and a
   motor supply that can be disconnected independently. If the mapping,
   direction, stop behavior or duty is not confirmed, leave observe mode on.
5. Only after these checks, set `PINOUT_CONFIRMED = True` and `MODE = 'drive'`.
   Start with wheels lifted and verify short pulses and **zero output** on Stop.
   Use a low duty that is known to move the actual robot slowly. The code clamps
   electrical PWM duty to 35% and each motion pulse to 120 ms; neither is a
   measured physical speed or distance. Inference and image capture run with
   the motors stopped. OpenMV IDE Stop, hardware power switch, or interrupt
   should halt the program. A physical power cutoff remains essential because
   software cleanup cannot guarantee stop on a hardware lockup.
6. Trial only on a level bounded, empty ground-level arena using soft inanimate
   obstacles and close supervision; no pets, people, glass, stair edges or
   unattended operation. Do not enable free movement in the home before real
   camera tests establish detection and stopping behavior. In uncertainty the
   robot rotates by one-wheel pulses, which still move the chassis and can
   collide with an unseen obstacle; a camera alone cannot ensure safety.

## Performance update: fast inference

The default OpenMV path uses MicroPython's [Viper native emitter](https://docs.micropython.org/en/v1.28.0/reference/speed_python.html)
for the first layer's signed multiply-accumulate loop. Procedural routes are
computed once at startup and cached as 16-bit offsets/signs (10,240 bytes of
additional runtime RAM, plus 576 bytes of input/accumulator buffers), not as a
stored dense weight matrix. The 4,904-byte learned model is unchanged, as are the
classification thresholds, optical expansion veto and motor pulse limits. The
potentially wide quantization intermediate remains in regular Python to avoid
32-bit overflow. The native backend checks exact logits on three input vectors
at startup and falls back to the reference backend if the check fails. Set
`FAST_INFERENCE = False` to compare against the original implementation.

The observation loop no longer waits an artificial 100 ms per frame. Serial
logging occurs at most twice per second by default. In OpenMV IDE look for
`backend=viper`, `ai_ms` (inference including softmax) and `fps` (whole loop).
Measure in observe mode with motors disconnected; drive-mode FPS also includes
intentional motor pulse/settling time. 259 desktop vectors match the original
integer logits exactly using the kernel's portable execution; ARMv7E-M Viper
cross-compilation passes. Actual device FPS and native execution parity beyond
the startup check remain to be measured on the board.

## Reproducible research results (desktop, synthetic scenes only)

The simulator renders randomized box/wall/floor geometry with changing camera
height, pitch, field of view, surface contrast, texture, clutter and illumination.
It labels clear candidate headings using simulated inflated obstacle rectangles
and 0.30 m clearance along three rays. This is a simplified geometrical teacher,
not reinforcement learning or real camera training. The training, validation and
test seeds are distinct. Test scenes include stronger noise. A dense INT8 control
uses the same 320→64→8 layer widths, training budget and seed. Pool size was
selected on validation sector accuracy from 4,096 and 8,192 coefficients.

| Metric | SeedNet | Dense INT8 |
|---|---:|---:|
| Model-data bytes (weights, bias, seed, multiplier only) | 4,904 | 21,284 |
| Held-out sector classification accuracy | 82.15% | 81.43% |
| All-three-sector mask accuracy | 69.75% | 68.65% |
| Front classified clear at 0.97 score | 250 / 4,000 | 167 / 4,000 |
| Front false clear among those predictions | 9 / 250 | 5 / 167 |

**76.96% lower model-data storage** for the SeedNet control. This is not device
RAM use or complete firmware size. The embedded pure Python integer runtime
matched the SeedNet reference on **4,000/4,000 held-out scene logits**. Nine
desktop tests cover confirmation, uncertainty scanning, flow warnings, invalid
frames, prediction and motor cleanup under a mocked interrupt. Python compilation
and MicroPython 1.28 cross-compilation passed. The score threshold (0.97) was
chosen on validation data using a small empirical false-clear budget, not a
safety guarantee. The false-clear and low coverage results are important:
**the model can miss obstacles and often chooses to turn**. No actual H7 Plus
FPS, physical collision rate, multi-room generalization, obstacle guarantee or
energy consumption has been measured. A turn is not proof of obstacle avoidance.
See [raw metrics](neural_navigator_results.json).

### Reproduce training on a computer

From the repository root, using Python 3.10+:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy
pip install 'git+https://github.com/BergEngineer/SeedNet.git@0e8c1b279a4e5aeaf15cd58473bf4dc9f4673863'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/train_neural_navigator.py
python -m unittest discover -s tests -p 'test_neural_navigator.py' -v
```

The trainer regenerates 16,000 training, 2,000 validation and 4,000 test scenes,
fits both architectures, selects the shared dictionary size and forward score
on validation, updates only the generated model block, and verifies all integer
logits against SeedNet. The existing camera program is otherwise unchanged.

Next research step: obtain real, independent OpenMV-labelled sequences and
compare collision/near-miss rates in supervised trials. A camera-only robot
cannot reliably infer distance in all environments; the safest default remains
stationary observation. The architecture is deliberately simple enough to refine
with real data later.

SeedNet: [source and MIT licence](https://github.com/BergEngineer/SeedNet),
copyright 2026 SeedNet contributors. Simulator and CamBot integration are
released under the repository MIT licence. See OpenMV's official
[sensor API](https://docs.openmv.io/v5.0.1/library/omv.sensor.html).
