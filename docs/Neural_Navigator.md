# CamBot Neural Navigator v2

**Experimental camera-only navigation for OpenMV H7 Plus, powered by SeedNet.**
No ToF, lidar, second processor or cloud service is used. One standalone Python
file contains the trained model, perception, motion controller and motor adapter.
Other CamBot programs remain unchanged.

## What's new in v2?

The first version used one clearance horizon (30 cm in the training simulator)
and rarely accepted forward motion. A robot may be able to take a tiny step even
when it cannot establish that the longer path is clear. V2 trains one neural
network to distinguish **three states for each heading**: blocked nearby, near
clear only, or far clear. This yields 27 joint states and two sets of three
marginal clearance probabilities. Near and far horizons are 15 cm and 30 cm in
synthetic geometry labels; they are **not measured distances** from the camera.

```text
camera ──→ 20×16 grayscale ──→ SeedNet 320→64→27 ──→ near / far scores (L, C, R)
  └────→ 32×24 previous/current patches ──→ optical expansion warning
                                                     ↓
      near + far clear twice → normal pulse (90 ms)
      near clear three times  → short pulse (45 ms)
      neither / flow warning  → committed left or right exploration
      camera fault            → stop
```

The display shows **N** (near) and **F** (far) percentages for each of the three
headings. A score of 95% or higher at both horizons for two consecutive frames
permits a normal forward pulse. A near score of 95% or higher for three consecutive
frames permits a shorter forward pulse. A flow warning vetoes both. If the front
is uncertain, the robot chooses a promising side and commits to exploring that
way until a forward path is found. It does not keep reversing the direction due
to noisy side scores. If no path is recognized, it can still keep turning; it
never lowers the threshold indefinitely or makes a blind forward move. There
is no heading encoder or guarantee of a complete rotation.

The neural scores are not guarantees of clearance. Sparse optical expansion is
an additional warning after an actual movement, not a sensor for metric distance.
If it fails to obtain useful matches, that is not evidence that the path is clear.

## Run (start without motor power)

1. Download/open [`src/CamBot_Neural_Navigator.py`](../src/CamBot_Neural_Navigator.py)
   in OpenMV IDE. It is standalone: no desktop ML dependencies or model download
   on the device. Connect the H7 Plus via USB, remove any lens cap, and leave the
   drive motor power disconnected. The ToF is not used.
2. With the default `MODE = 'observe'`, press Run. Check the N/F scores, proposed
   action (`forward`, `creep`, `left`, `right`, `confirm` or `stop`) and serial
   `reason`. Manually move the stationary camera in a clear test area. Check
   that both forward modes disappear when a nearby obstacle blocks the centre.
   If a visibly clear corridor still has low N scores, record examples for real
   camera training instead of continually lowering the score threshold.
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
   Use a low duty known to move the actual robot slowly. The code clamps
   electrical PWM duty to 35% and motion pulses to 120 ms; the near-only pulse
   is no longer than the normal pulse. Neither duty nor duration is a measured
   physical speed or distance. Inference and image capture run with the motors
   stopped. A physical power cutoff remains essential because software cleanup
   cannot guarantee stop on a hardware lockup.
6. Trial only on a level bounded, empty ground-level arena using soft inanimate
   obstacles and close supervision; no pets, people, glass, stair edges or
   unattended operation. Do not enable free movement in the home before real
   camera tests establish detection and stopping behavior. One-wheel turning
   also moves the chassis and may collide with unseen obstacles. A camera alone
   cannot ensure safety.

## Performance

The default OpenMV path uses MicroPython's [Viper native emitter](https://docs.micropython.org/en/v1.28.0/reference/speed_python.html)
for the first layer's signed multiply-accumulate loop. Procedural routes are
computed once at startup and cached as 16-bit offsets/signs (10,240 bytes of
additional runtime RAM plus 576 bytes of input/accumulator buffers), not as a
stored dense weight matrix. Wide quantization remains in regular Python to avoid
32-bit overflow. The native backend checks exact logits on three input vectors
at startup and falls back to the reference backend if the check fails. Set
`FAST_INFERENCE = False` to compare the original interpreted kernel.
The observe loop has no artificial delay. Serial logging is limited to twice
per second. Look for `backend=viper`, `ai_ms` and `fps`; drive-mode FPS also
includes intentional motor pulse/settling time. Actual board FPS is unmeasured.

## Reproducible research results (synthetic only)

The simulator renders randomized box/wall/floor geometry under varying camera
height, pitch, field of view, surface contrast, texture, clutter and illumination.
It labels clear candidate headings using simulated inflated obstacle rectangles.
The training, validation and test seeds are distinct; test scenes include stronger
noise. The v2 network was trained on 16,000 frames, calibrated on 2,000 and evaluated
on 4,000 held-out frames. The near threshold was selected on validation using a
5% empirical false-clear budget; the joint normal-step threshold used 8% far-label
and 2% near-label error budgets among accepted validation frames. These are
operating-point choices, not collision rates or safety guarantees.

| Metric | V1 (30 cm only) | V2 near (15 cm) | V2 normal (30 cm + near) |
|---|---:|---:|---:|
| Score threshold | 0.97 | 0.95 | 0.95 each |
| Accepted static front-clear frames (of 4,000) | 250 (6.25%) | 1,858 (46.45%) | 358 (8.95%) |
| False clear among accepted, respective horizon | 9 (3.60%) | 49 (2.64%) | 18 (5.03%) |
| False near clear among normal-step accepts | — | — | 1 (0.28%) |
| Sector accuracy | 82.15% | 89.91% | 82.11% at far horizon |

V2's 1,858 accepted static frames are **not** 1,858 safe movements, and the 15 cm
and 30 cm columns use different ground-truth labels. The controller adds
consecutive-frame confirmation and a motion veto, not represented by this static
table. The model stores 6,196 bytes, versus 22,576 bytes for the same-shaped dense
INT8 representation (estimated parameter bytes, not a trained dense comparison
or total RAM). V1 and v2 raw metrics are retained separately:
[v1](neural_navigator_results.json), [v2](neural_navigator_v2_results.json).
No actual H7 Plus collision rate, trajectory, FPS, real-camera generalization,
or energy use has been measured. Real-room feedback is needed for improvement.

### Reproduce training on a computer

From the repository root, using Python 3.10+:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy
pip install 'git+https://github.com/BergEngineer/SeedNet.git@0e8c1b279a4e5aeaf15cd58473bf4dc9f4673863'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/train_neural_navigator_v2.py
python -m unittest discover -s tests -p 'test_neural_navigator.py' -v
```

The trainer regenerates the data using the archived v1 simulator (now with an
optional ground-truth-clearance return), trains the 27-state model, selects
thresholds on validation, updates only the generated model block, and compares
128 independent test vectors with the SeedNet integer reference and portable
fast kernel. The source remains standalone. The v1 trainer is retained for
historical reproduction with a v1 source file only.

SeedNet: [source and MIT licence](https://github.com/BergEngineer/SeedNet),
copyright 2026 SeedNet contributors. Simulator and CamBot integration are
released under the repository MIT licence. See OpenMV's official
[sensor API](https://docs.openmv.io/v5.0.1/library/omv.sensor.html).
