# VisionGuard

[![CI](https://github.com/DhruvR-16/VisionGuard/actions/workflows/ci.yml/badge.svg)](https://github.com/DhruvR-16/VisionGuard/actions/workflows/ci.yml)

Vision-language models describe things that are not in the picture. VisionGuard takes an image and a model's response, splits the response into atomic claims, checks each one with computer vision models, and rewrites the response without the claims the image contradicts.

```
$ python run.py analyze --image data/samples/bus.jpg \
    --text "A red bus is next to a black car. The bus is left of a fire hydrant. The photo was taken in 2009."

✓ 0.97  There is a bus.
✓ 0.98  There is a car.
✓ 0.96  The bus is red.
✓ 0.96  The car is black.
✓ 0.93  The bus is next to the car.
✗ 0.06  There is a fire hydrant.
✗ 0.06  The bus is left of the fire hydrant.
–       The photo was taken in 2009.

Response: CONTRADICTED
Repaired: A red bus is next to a black car. The photo was taken in 2009.
```

(The command also prints the evidence behind each verdict. A dash marks a claim no image can settle.)

![The dashboard shows the evidence for each claim on the photo](docs/dashboard.jpg)

## Results

On 754 claims about 150 COCO photos that were held out from calibration, VisionGuard judges **87.9%** correctly (95% interval 85.4% to 90.4%). Half of the claims are true, so guessing gives 50%. When it may abstain, it answers 91.2% of the claims and gets 91.4% of those right.

| Method | Accuracy | 95% interval | AUROC | F1, false claims | Calibration error |
|---|---:|---:|---:|---:|---:|
| Text only, never sees the photo | 54.5% | 50.7% to 58.6% | 0.561 | 0.543 | 0.046 |
| CLIP similarity of sentence and photo | 54.1% | 51.0% to 57.4% | 0.560 | 0.543 | 0.029 |
| ViLT, asked if the sentence is true | 67.1% | 63.8% to 70.2% | 0.752 | 0.661 | 0.069 |
| Specialist verifiers only | 82.9% | 79.7% to 85.8% | 0.912 | 0.828 | 0.046 |
| ViLT only, with a question built from the parsed claim | 83.0% | 80.0% to 85.9% | 0.912 | 0.828 | 0.038 |
| **VisionGuard** | **87.9%** | 85.4% to 90.4% | **0.947** | **0.882** | **0.032** |
| *ablation:* equal weights | 88.6% | 86.0% to 91.0% | 0.946 | 0.887 | 0.066 |
| *ablation:* no dependency propagation | 88.9% | 86.6% to 91.2% | 0.957 | 0.889 | 0.038 |

![Accuracy by method and accuracy against coverage](docs/results.png)

- **Combining evidence helps.** Fusion beats the specialists alone by 5.0 points (2.3 to 8.1) and ViLT alone by 4.9 points (2.9 to 7.0).
- **So does parsing the claim.** The same ViLT model scores 67.1% when asked whether the sentence is true and 83.0% when asked a question built from the parsed claim, mostly because negation and counting are then handled outside the model.
- **Fitted weights do not improve accuracy over equal weights.** They improve calibration: the error falls from 0.066 to 0.032.
- **Dependency propagation costs about a point of accuracy** (88.9% without it). An object the models miss takes the true claims about it down too. It stays because without it the system can call "there is a horse" false and "a man is riding the horse" true, and repair would then keep the second one.
- **The claims cannot be guessed from their wording.** A classifier that never sees the photo gets 54.5%. In the first version of this benchmark it reached about 70% in cross-validation, because some objects were mostly mentioned in false claims; words are now balanced between true and false claims.

### By claim type

| Claim type | Claims | Specialist only | ViLT only | VisionGuard |
|---|---:|---:|---:|---:|
| colour | 53 | 79.2% | 96.2% | 92.5% |
| interaction (riding) | 42 | 47.6% | 95.2% | 95.2% |
| count | 147 | 77.5% | 72.8% | 75.5% |
| existence | 300 | 88.0% | 88.0% | 93.0% |
| existence, negated | 150 | 87.3% | 84.7% | 89.3% |
| spatial (left, right, above, below) | 62 | 87.1% | 59.7% | 80.7% |

No verifier wins everywhere. ViLT is near chance on directions, where box geometry works. Geometry is at chance on riding, where it can only rule claims out. Counting is the weakest type for the full system (75.5%).

### Whole responses

- **Planted hallucinations.** For 41 photos, one false claim was inserted among three true ones. Repair removed 87.8% of the false claims and kept 93.5% of the true ones. 17.1% of the responses without a false claim were flagged anyway.
- **Human captions.** Captions written by people should pass. Of the 832 claims extracted from 150 of them, 11.8% were called contradicted. These false alarms are model errors, parser errors, or both.
- **Speed.** A caption takes 0.7 s (median) on an Apple M3 with 8 GB of memory, once the models are loaded.

## How it works

```
response ──► claim extractor ──► claims with dependencies
                                      │
image ──► YOLO-World  (boxes) ────────┤  specialist per claim type
          CLIP        (regions) ──────┤
          Tesseract   (text) ─────────┤
          ViLT        (questions) ────┤  generalist
                                      ▼
                        logistic fusion, fitted per claim type
                                      ▼
                        a claim is at most as likely as its premises
                                      ▼
            supported / contradicted / not enough evidence ──► repair, then check again
```

1. **Extract.** A rule-based parser turns "Two dogs are next to a red car" into *there is a dog*, *there are two dogs*, *there is a car*, *the car is red* and *the dog is next to the car*, and records that the last ones depend on the first ones. Nouns are open vocabulary.
2. **Gather evidence.** Each claim goes to a specialist and to a visual question answering model. Each returns belief for and against the claim; what is left over is uncertainty, so a verifier can abstain.

   | Claim | Specialist | How it decides |
   |---|---|---|
   | existence | YOLO-World | detector confidence; a miss counts less than a hit |
   | count | YOLO-World | Poisson-binomial distribution over detection confidences, instead of a hard cut-off |
   | colour, attribute | CLIP on the object's crop | the claimed colour against all other colours |
   | spatial, size | box geometry | soft position and overlap rules; abstains on *behind* and *in front of* |
   | interaction | box geometry | distance can rule out *riding*; touching never proves it |
   | visible text | Tesseract | order-aware edit similarity |
   | scene | CLIP on the image | mutually exclusive descriptions |

3. **Fuse.** A logistic regression per claim type, fitted on the dev split, turns the evidence into P(true). Negated claims are scored as 1 − P. The API returns the formula with its numbers, so each verdict can be checked by hand.
4. **Propagate.** "A man is riding a horse" cannot be more likely than "there is a horse".
5. **Repair.** Sentences without a contradicted claim stay word for word. Others are rebuilt from the claims that survived. Nothing is generated, so repair cannot introduce a new hallucination.

If a model cannot be loaded, the pipeline raises an error. It never falls back to a default score.

## Run it

Tested with Python 3.12 and 3.13. Claims about visible text also need Tesseract (`brew install tesseract` or `apt install tesseract-ocr`). The first run downloads about 1.1 GB of weights.

```bash
git clone https://github.com/DhruvR-16/VisionGuard.git
cd VisionGuard
pip install -r requirements.txt
python run.py serve        # dashboard on http://127.0.0.1:8000
```

From the command line:

```bash
python run.py analyze --image data/samples/couch.jpg --text "Three dogs are sleeping on a couch. There is a cat."
```

Over HTTP (interactive docs at `/docs`):

```bash
curl -F image=@data/samples/bus.jpg -F text="A red bus is next to a black car." http://127.0.0.1:8000/api/analyze
```

Set `VISIONGUARD_DEVICE` to `cuda`, `mps` or `cpu` to override the automatic choice.

## Benchmark

`scripts/build_coco_benchmark.py` derives the claims from COCO val2017, so labels come from COCO's human annotators and not from a model:

- **Existence:** object boxes. False claims name one of the ten absent objects that most often appear with the ones present, as in [POPE](https://arxiv.org/abs/2305.10355), so they are plausible.
- **Count:** boxes, for one to five objects that are large enough to count.
- **Spatial:** boxes of unique objects that are clearly apart.
- **Colour:** at least two of the five captions name the colour and none disagrees. False claims use a clearly different colour, never red for pink.
- **Interaction:** at least three captions say someone is riding, or none hints at it. In the false cases the person and the horse, bicycle or other mount are both in the photo.

Each object, number and colour is used about equally often in true and false claims, so that wording gives little away.

There are 100 photos (513 claims) for fitting the fusion weights and 150 other photos (754 claims) for testing. Intervals come from a bootstrap over photos, since claims about one photo are not independent. The care for reliability and validity of the benchmark follows [HQM (Yan et al., 2024)](https://arxiv.org/abs/2406.17115).

The raw model outputs are stored in `data/benchmark/`, so the table above can be reproduced in seconds without weights, a GPU or the photos. CI repeats that on every push.

```bash
python run.py evaluate       # rebuilds results/test.json from the recorded outputs
```

To start from the models instead:

```bash
python run.py download-data  # 250 COCO photos and 100 from Open Images, 68 MB
python run.py record         # run every model on every photo
python run.py calibrate      # fit the fusion weights on dev
python run.py evaluate
```

## Limitations

- **ViLT has probably seen the test photos.** It was fine-tuned on VQAv2, whose photos come from COCO. It has not seen these claims, but its accuracy, and so the fused accuracy, may be lower on photos from elsewhere. That is not measured.
- **The benchmark covers five claim types** and interaction means *riding*. Visible text, scene, action, attribute other than colour and size comparisons are implemented and unit-tested, but their accuracy is not measured. They use weights pooled over the measured types.
- **Some groups are small.** There are only 42 riding claims and 53 colour claims in the test split, so differences within a type are rough.
- **The parser knows caption-style English.** It attaches phrases to the nearest noun, so "a man blowing out candles on a birthday cake" yields "the man is on the birthday cake".
- **It makes confident mistakes.** On the couch sample it accepts "there is a cat": the detector takes a black dog for one, and ViLT's doubt does not outweigh it.
- **Labels follow rules** applied to human annotations. They were not all checked one by one against the photos.

## Code

```
visionguard/
  pipeline/    claim extraction, routing, fusion, dependencies, orchestration
  verifiers/   one file per kind of evidence
  models/      loading and inference for YOLO-World, CLIP, ViLT and Tesseract
  repair/      response repair
  eval/        benchmark recording, calibration, evaluation; adversarial variants
  api/         FastAPI service
  static/      dashboard, plain JavaScript
scripts/       benchmark construction
tests/         offline tests with fake models
```

```bash
pip install -r requirements-dev.txt
pytest
```

## Credits

Models: [YOLO-World](https://arxiv.org/abs/2401.17270), [CLIP](https://arxiv.org/abs/2103.00020), [ViLT](https://arxiv.org/abs/2102.03334), [Tesseract](https://github.com/tesseract-ocr/tesseract). Data: [COCO](https://cocodataset.org). The sample photos are CC BY 2.0; their sources are in `data/samples/samples.json`.
