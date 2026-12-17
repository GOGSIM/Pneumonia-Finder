<a id="deep-learning-study"></a>
<div align="center">

<img src="docs/images/brand/pneumonia-mark.svg" alt="Pneumonia Finder project mark" width="72" height="72">
<h1>Pneumonia Finder · Deep Learning Study</h1>
<p><strong>A frozen VGG16 backbone, a learned classification head and a Telegram inference path</strong></p>
<p>Architecture · Data · Training · Evaluation · Reproducibility</p>
<p><a href="README.md">Project overview</a> · <strong>English</strong> · <a href="README-ML-ru.md">Русский</a></p>
</div>

---

This document explains the implementation in [`qwerty.py`](qwerty.py), the inference path in [`qwertyBot.py`](qwertyBot.py), the included [`model_ASV.h5`](model_ASV.h5) and the original report in [`Документы.zip`](%D0%94%D0%BE%D0%BA%D1%83%D0%BC%D0%B5%D0%BD%D1%82%D1%8B.zip). It separates implemented behavior, historical results and proposed improvements.

The source/artifact review uses commit [`654da93`](https://github.com/GOGSIM/Pneumonia-Finder/tree/654da93e5f447683d9cb7fae8a5a86886d25806c) as its baseline. No training, live bot session or new model-performance evaluation was performed for this documentation update.

[Task](#task) · [Data](#data) · [Architecture](#architecture) · [Training](#training) · [Preprocessing and inference](#preprocessing-and-inference) · [Results](#results-and-evidence) · [Artifact](#artifact) · [Reproducibility](#reproducibility) · [Evaluation plan](#evaluation-plan) · [References](#references)

<a id="task"></a>
## 1. Task and prediction contract

The model classifies one chest X-ray image into two dataset categories:

| Intended index | Dataset class | Bot interpretation |
|---|---|---|
| 0 | `NORMAL` | First output score is greater than the second |
| 1 | `PNEUMONIA` | Second score is greater than or equal to the first |

The bot directly compares `prediction[0][0]` and `prediction[0][1]`. It assumes this class order; no saved `class_indices` mapping is loaded or checked. The mapping must be verified for any trained artifact.

The target describes an **image label**, not a confirmed patient diagnosis. This is classification, not lesion detection, lung segmentation, disease severity scoring, CT analysis or bacterial/viral subtyping. A two-class softmax output is a model score, not a calibrated clinical probability.

<a id="data"></a>
## 2. Data and split design

The training script reads:

```text
chest_xray/train/{NORMAL,PNEUMONIA}/
chest_xray/test/{NORMAL,PNEUMONIA}/
```

The report mentions **Kaggle**, but the repository does not establish an exact dataset page, release or source-image manifest. It would be misleading to attach a particular public dataset's population, size or license to this experiment without that identity.

| Data property | Recorded status |
|---|---|
| Target labels | Two classes configured in code; intended names are NORMAL and PNEUMONIA |
| Image size | Loader resizes inputs to `224 × 224` |
| Model channels | Three input channels |
| Dataset files | Not included in the repository |
| Sample counts / class balance | No versioned count report |
| Exact dataset release / checksums | Not recorded |
| Patient identities / separation | No patient-level split manifest |
| Independent final holdout | Not demonstrated by the published training workflow |

**The `test` directory is passed as `validation_data` to `fit`.** It is evaluated after every epoch. Once these results guide model or epoch choices, they cannot serve as an untouched final test. No separate `val` path is read by this script.

The script does not use class weights, duplicate detection, patient grouping or a dataset integrity check. Their absence does not prove a specific data defect, but it limits what can be concluded about performance and generalization.

<a id="architecture"></a>
## 3. Architecture: deep features, small trainable head

```mermaid
flowchart TB
    Input["Input · 224 × 224 × 3"] --> B1["Block 1 · 2 × Conv 3×3, 64 filters<br/>MaxPool → 112 × 112 × 64"]
    B1 --> B2["Block 2 · 2 × Conv 3×3, 128 filters<br/>MaxPool → 56 × 56 × 128"]
    B2 --> B3["Block 3 · 3 × Conv 3×3, 256 filters<br/>MaxPool → 28 × 28 × 256"]
    B3 --> B4["Block 4 · 3 × Conv 3×3, 512 filters<br/>MaxPool → 14 × 14 × 512"]
    B4 --> B5["Block 5 · 3 × Conv 3×3, 512 filters<br/>MaxPool → 7 × 7 × 512"]
    B5 --> Flat["Flatten · 25,088 features"]
    Flat --> Dense["Dense · 2 units + softmax"]
    Dense --> Output["Two image-class scores"]
```

The backbone uses ReLU convolutions and five spatial pooling stages. `include_top=False` removes VGG16's original ImageNet classifier. The project attaches `Flatten` and one two-unit dense layer, then freezes every backbone layer.

### Parameter accounting

These counts are derived from the layer configuration, including biases:

| Component | Calculation / role | Parameters |
|---|---|---:|
| VGG16 convolutional backbone | 13 convolutional layers; frozen | 14,714,688 |
| Flatten | `7 × 7 × 512 = 25,088` features; no weights | 0 |
| Dense classification head | `25,088 × 2 + 2` | 50,178 |
| **Total** | Backbone + new head | **14,764,866** |

Only **50,178** parameters are trainable. The network remains deep during inference, but task-specific learning adjusts a linear classifier over fixed, nonlinear visual features. **Feature extraction** is the appropriate description; there is no backbone fine-tuning in this implementation.

Flatten preserves spatial positions and produces a relatively large head input. Global average pooling, dropout or alternative backbones are possible experiments, but none is used here. Pretraining on general images is an initialization strategy; it does not establish medical validity.

<a id="training"></a>
## 4. Training procedure and objective

The script constructs the following model using the existing Keras API:

```python
vgg_model = VGG16(input_shape=[224, 224, 3], weights='imagenet', include_top=False)
for layer in vgg_model.layers:
    layer.trainable = False

flatten_layer = Flatten()(vgg_model.output)
prediction = Dense(2, activation='softmax')(flatten_layer)
final_model = Model(inputs=vgg_model.input, outputs=prediction)
```

For two logits, softmax produces normalized scores:

$$
p_k = \frac{\exp(z_k)}{\exp(z_0) + \exp(z_1)}, \qquad k \in \{0,1\}.
$$

Categorical cross-entropy penalizes low scores for the labeled class:

$$
\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N}\sum_{k=0}^{1} y_{ik}\log p_{ik}.
$$

`class_mode='categorical'` supplies categorical targets. The model is compiled with `loss='categorical_crossentropy'`, `optimizer='adam'` and `metrics=['accuracy']`.

| Setting | Published implementation |
|---|---|
| Training transformation | `rescale=1./255`, `shear_range=0.2`, `zoom_range=0.2`, `horizontal_flip=True` |
| Validation transformation | `rescale=1./255` |
| Target size | `(224, 224)` |
| Batch size | 4 for both loaders |
| Epochs | 5 |
| Steps per epoch | `len(training_set)` |
| Validation steps | `len(test_set)` |
| Callbacks / early stopping | None configured |
| Learning-rate schedule | None configured; optimizer is selected by name |
| Random seed | Not explicitly fixed |
| Saved outputs | `models/model_AV.h5` and two PNG plots in `plots/` |

The original top-level `model_ASV.h5` is not overwritten by this training command. No class-mapping file, dataset manifest, serialized training history or experiment registry is written.

<a id="preprocessing-and-inference"></a>
## 5. Preprocessing and the inference path

### Training and bot transformations differ

| Stage | Published training script | Telegram bot |
|---|---|---|
| Image source | Directory loader | Highest-resolution photo entry available in the Telegram message |
| Spatial size | `224 × 224` | `224 × 224` |
| Transformation | Pixel scaling by `1/255` | VGG16 `preprocess_input` |
| Batch | Four images | One image with an added batch dimension |
| Model source | Construct VGG16 + new head | Load `model_ASV.h5` |

VGG16 preprocessing changes RGB to BGR and subtracts ImageNet channel means; it does not perform the training script's `1/255` scaling. The two paths therefore feed different numerical representations into the network. [Keras VGG16 documentation](https://keras.io/2/api/applications/vgg/).

**Matching architecture does not resolve this mismatch.** The artifact does not record an external preprocessing contract, and the repository does not prove which transformation produced its original weights. Do not silently choose one preprocessing method and assume the historical result still applies. Establish the original contract or retrain and evaluate a consistent pipeline.

### Bot execution

```mermaid
sequenceDiagram
    participant User as Telegram user
    participant Bot as qwertyBot.py
    participant API as Telegram API
    participant Model as model_ASV.h5
    User->>Bot: Photo message
    Bot->>API: Resolve file and download bytes
    API-->>Bot: Image byte stream
    Bot->>Bot: Resize, convert to array, add batch, preprocess
    Bot->>Model: Predict two scores
    Model-->>Bot: [score 0, score 1]
    Bot-->>User: Class-dependent Russian text and optional links
```

The model is loaded once when the script starts. The photo handler uses an in-memory stream and closes it after replying. It does not implement a general medical-image reader, a non-X-ray rejection model, a confidence threshold, an abstention class or a heatmap. The `else` branch includes exact score ties. The bot does not show the raw scores to the user.

The current response wording is definitive about health; the classifier and available evaluation do not justify that interpretation. The intended scope remains an educational image-classification demonstration.

<a id="results-and-evidence"></a>
## 6. Results and evidence

The original report states that the model gives a correct result in **92.7% of cases**. It does not provide the exact evaluation cohort, prediction file, split manifest or confusion matrix needed to reproduce that figure. It should be cited as a **historical author-reported result**.

![Original report plot: training loss, validation loss, training accuracy and validation accuracy across five epochs](docs/images/research/training-history-original.png)

The archive's original plot shows a training/validation gap and unstable validation loss. These are reasons to investigate generalization, split design and preprocessing; they do not prove one particular cause. There is no basis for treating the plotted final validation accuracy as the source of the reported 92.7%.

**Figure provenance:** [`Документы.zip`](%D0%94%D0%BE%D0%BA%D1%83%D0%BC%D0%B5%D0%BD%D1%82%D1%8B.zip) → `7_2_Полное_описание_проекта_Авилов.docx` → `word/media/image5.png`. The PNG is copied byte-for-byte. The archive's Git blob identity is `1ac9bd6df32a6c8f3cdacfb43836f5be057387c5`. The original combines loss and accuracy on one axis. The current training script produces separate loss and accuracy plots, so this figure must not be presented as a fresh run of that script.

| Claim | Evidence boundary |
|---|---|
| Architecture and configured training procedure | Directly inspectable in source |
| Included model architecture | Serialized model configuration inspected; consistent with the documented structure |
| Historical 92.7% | Stated in the original report; not independently reproduced |
| Sensitivity / specificity / F1 / AUC | No reproducible results supplied |
| Probability calibration | Not evaluated in supplied reports |
| Cross-hospital or external generalization | Not demonstrated |
| Clinical benefit or deployment readiness | Not established |

<a id="artifact"></a>
## 7. Saved model identity

| Property | Included artifact |
|---|---|
| Path | `model_ASV.h5` |
| Format | Keras HDF5 model |
| File size | 59,545,056 bytes |
| Git blob SHA-1 | `c406b768472259b06b120359febc22267fb105d1` |
| SHA-256 | `5c49edc1674434f2037425fbe1b2a10988ffc6ad577daf58cc626b68607d539e` |
| Serialized input / head | `[None, 224, 224, 3]` / `Dense(2, softmax)` |
| Serialized backbone | VGG-style convolutional blocks with non-trainable layers |
| Serialized compile settings | Categorical cross-entropy, accuracy, Adam; stored learning rate approximately `0.001` |

The local model copy used for static inspection was verified to have the same Git blob identity as the repository artifact. The serialized JSON configuration was inspected without executing model inference. This supports structural identity, not weight provenance, predictive quality or a successful runtime load.

The artifact does not supply a verified dataset version, saved class mapping, preprocessing identity or link to a particular training run. `models/model_AV.h5`, produced by the current script, is a different output path and is not automatically equivalent to the included file.

<a id="reproducibility"></a>
## 8. Reproduce the workflow carefully

The [main README](README.md#quick-start) provides environment and bot setup. To investigate training:

1. **Identify the data.** Record source terms, dataset release, file checksums, class counts and patient grouping before preparing the expected directories.
2. **Preserve the original artifact.** Keep `model_ASV.h5` as the baseline. The current training script saves a separate `models/model_AV.h5`.
3. **Run the published experiment.** From the repository root, execute `python qwerty.py`. ImageNet weights may be downloaded on first use.
4. **Record the actual run.** Capture environment versions, class mapping, preprocessing, configuration, logs and outputs. No numerical equivalence to the historical model is promised.
5. **Evaluate a new model separately.** Correcting preprocessing or split design changes the experiment and requires a new evaluation result.
6. **Connect an artifact deliberately.** Verify its class order and input contract before changing the bot's model path in a local working copy.

| Reproduction level | Present status |
|---|---|
| Read architecture / hyperparameters | Supported by source inspection |
| Identify bundled model bytes | Supported by artifact checksums |
| Recreate a historical training run exactly | Not established; data identity, environment and randomness are incomplete |
| Reproduce 92.7% on an independent test | Not established by supplied materials |
| Run a fresh end-to-end bot session | Not verified during this documentation update |

<a id="evaluation-plan"></a>
## 9. A stronger evaluation plan

The following is a proposed research plan, not an already completed experiment:

| Area | Next experiment or check |
|---|---|
| Input contract | One preprocessing function shared by training and inference; explicit class mapping |
| Split integrity | Patient-separated train/validation/test data; duplicate and near-duplicate checks |
| Basic baseline | Compare against the majority class and a clearly specified baseline under the same split |
| Model selection | Use validation data for architecture, regularization and thresholds; reserve test data for the final estimate |
| Classification | Confusion matrix, accuracy, precision, sensitivity/recall, specificity and F1 |
| Ranking | ROC-AUC and precision-recall analysis with class prevalence recorded |
| Uncertainty | Confidence intervals, calibration curves and score reliability analysis |
| Transfer learning | Compare the frozen backbone with controlled unfreezing and smaller/pooling-based heads |
| Interpretation | Add Grad-CAM with failure analysis; a heatmap alone does not validate the prediction |
| Robustness | Investigate acquisition differences, invalid inputs and performance across documented subgroups |
| External validation | Use a separately sourced cohort before making claims beyond the training domain |

For the PNEUMONIA label as the positive class, sensitivity is `TP / (TP + FN)` and specificity is `TN / (TN + FP)`. Reporting both makes errors visible that a single accuracy value can hide. Thresholds should be chosen on validation data for a stated research objective, not retrospectively selected on the test set.

<a id="references"></a>
## 10. References and source map

| Topic | Primary source |
|---|---|
| Implemented network and training | [`qwerty.py`](qwerty.py) |
| Telegram preprocessing and decisions | [`qwertyBot.py`](qwertyBot.py) |
| Preserved model bytes | [`model_ASV.h5`](model_ASV.h5) |
| Historical report and learning curve | [`Документы.zip`](%D0%94%D0%BE%D0%BA%D1%83%D0%BC%D0%B5%D0%BD%D1%82%D1%8B.zip) |
| VGG16 API and preprocessing | [Keras 2 VGG16/VGG19](https://keras.io/2/api/applications/vgg/) |
| Transfer learning concepts | [Keras transfer learning guide](https://keras.io/guides/transfer_learning/) |
| Original VGG research | [Simonyan & Zisserman, Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556) |

**Educational and research use only.** Neither the model scores nor the historical accuracy establish diagnostic validity. Patient privacy, dataset permissions and appropriate independent validation remain essential for any future study.

---

[↑ Back to top](#deep-learning-study) · [Project overview](README.md) · **[Русская версия →](README-ML-ru.md)**
