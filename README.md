# Image Classification Lab

**Current release:** 0.1.2

An interactive image-classification lab for students. Build a labelled image
dataset, train a small classifier on top of a pretrained vision model, and
inspect where it succeeds or gets confused.

The project is a React, Vite, and TypeScript web application. It can run in a
browser during development or be packaged as a Windows desktop app with
Electron. The installed desktop app bundles its interface, model weights, and
starter datasets so it can run without an internet connection.

## Contents

- [What the lab teaches](#what-the-lab-teaches)
- [Workflow and features](#workflow-and-features)
- [How image classification works here](#how-image-classification-works-here)
- [Data, storage, and privacy](#data-storage-and-privacy)
- [Project structure](#project-structure)
- [Technology and bundled assets](#technology-and-bundled-assets)
- [Run in a browser](#run-in-a-browser)
- [Build the Windows desktop app](#build-the-windows-desktop-app)
- [Update and share a new installer](#update-and-share-a-new-installer)
- [Export a project or trained model](#export-a-project-or-trained-model)
- [Image and dataset attribution](#image-and-dataset-attribution)
- [Troubleshooting](#troubleshooting)

## What the lab teaches

Students work through four separate lab steps: Collect, Train, Check, and Try.
A separate Learning library introduces general machine-learning and deep-
learning ideas, including:

1. Learning from examples
2. Supervised, unsupervised, self-supervised, and reinforcement learning
3. Classification, regression, and generation
4. Neural networks, CNNs, and transformers
5. Loss, optimization, and backpropagation
6. Data, features, labels, and data leakage
7. Hyperparameters
8. Generalization, underfitting, and overfitting
9. Classification evaluation
10. Bias, privacy, and responsible use

The interface uses a light, high-contrast paper-and-ink style. Class labels use
both colour and a distinct shape. The Sorting map is a visual explanation of
the classifier's confidence; it is **not** a plot of MobileNet's internal
embedding space.

Controls are keyboard-operable, focus states are visible, and drag sorting has
click-based alternatives. The layout adapts to smaller screens and reduced
motion is respected for map transitions.

## Workflow and features

### 1. Collect

- Start with one of three bundled starter datasets: Fruits, Vehicles, or Animals.
- Start an empty custom dataset, upload a parent folder, or add images to an
  existing class.
- A folder upload should contain 2–5 class subfolders. The subfolder names
  become the class names.
- Add up to 100 images per class. Projects support up to 500 images in total.
- Add, rename, and remove classes; remove individual images; drag images
  between classes and between training and test; or select an image and use
  the on-screen move controls.
- Choose a seeded train/test split from 60/40 to 90/10 in 5-point steps.
  Validation images are then selected from the training portion. Test images
  are held out from fitting the classifier.
- Images are center-cropped to a square, resized to 224 × 224, and stored as
  JPEG data URLs. A 64-bit perceptual average hash flags possible near-
  duplicates.
- The screen warns about empty classes, class imbalance, and possible
  duplicates.
- Optional tools show embedding-cache status, filter images by split, and
  import or export a project JSON file.

### 2. Train

- Before fitting, the app calculates missing embeddings for the selected
  feature extractor and caches them locally. This is Stage 1; progress is
  shown.
- Stage 2 trains a small classifier and updates training/validation loss,
  accuracy, and the Sorting map after each epoch.
- Adjust learning rate, epochs, batch size, and animation speed. Settings are
  locked during a run. Training can be stopped or reset.
- Compare saved training-run summaries and validation curves. A nudge appears
  when several settings changed since the previous run.
- Choose among four bundled feature extractors in the Model Hub: MobileNet V1
  α=0.5, EfficientNet-B0, NASNetMobile, and ResNet50. The selected extractor
  is saved with the project and run history.
- Download/cache each model's bundled weights in the browser or remove cached
  model assets from the Model Hub. The desktop installer already includes all
  four models for offline use.
- Three guided challenges explore background bias, class imbalance, and
  overtraining with too many epochs.
- Export a successful run as a PyTorch-compatible `.pt` checkpoint for any of
  the four supported feature extractors.

**Training settings**

| Setting | Available values | Default |
| --- | --- | --- |
| Learning rate | 0.0001, 0.001, 0.01, 0.1 | 0.001 |
| Epochs | 5–100, in steps of 5 | 20 |
| Batch size | 4, 8, 16, 32 | 16 |
| Animation speed | Slow, Normal, Fast | Normal |

Animation speed only changes the pause between displayed epoch updates; it
does not change the learning algorithm.

### 3. Check

- Evaluate the trained classifier against the held-out test images.
- Make a personal accuracy estimate before revealing the score.
- Inspect test accuracy and a confusion matrix (rows are actual classes;
  columns are predicted classes).
- Select a non-empty matrix cell to see the images it represents.
- Review wrong predictions and the confidence assigned to every class.

Test images are never supplied to `model.fit`. Their embeddings can be
calculated and cached during preparation, but the test split is only evaluated
after the student requests it.

### 4. Try

- Upload a new image or request webcam access, freeze one frame, and see the
  model's scores.
- Webcam frames are used for that one prediction only; they are not added to
  the dataset or saved.
- The classifier always selects one of its configured classes. It has no
  “none of these” output, and a high confidence score does not guarantee a
  correct prediction.

## How image classification works here

The app uses transfer learning:

1. **Preprocess the image.** A square center crop is resized to 224 × 224 RGB
   pixels. Each extractor uses its own published preprocessing convention.
2. **Extract features.** A frozen, locally bundled ImageNet-pretrained model
   processes each image. Choose MobileNet V1 α=0.5 (512 values),
   EfficientNet-B0 (1,280 values), NASNetMobile (1,056 values), or ResNet50
   (2,048 values) in the Model Hub.
3. **Fit the classifier head.** TensorFlow.js trains two dense layers on the
   cached embeddings: `Dense(32, ReLU)` followed by a class-sized `Dense`
   layer with softmax.
4. **Optimize.** The head uses Adam, categorical cross-entropy, and shuffled
   mini-batches. Learning rate, batch size, and epoch count are student-
   adjustable.
5. **Evaluate.** Training and validation metrics are calculated during
   training. The held-out test set is evaluated separately after training.

TensorFlow.js tries the WebGL backend first and falls back to CPU when WebGL is
unavailable. The model graphs and weights are served from `public/`; no model
is downloaded from a CDN at runtime. The Model Hub cache stores copies of the
bundled assets in IndexedDB. ResNet50 is substantially larger and may take
longer to prepare, particularly when the CPU backend is active.

### Sorting map interpretation

Each class has a zone. For each training/validation image, the map takes a
weighted average of the class-zone coordinates using the head's predicted
probabilities, then applies a small stable offset so thumbnails do not all
overlap. Before training, examples are shown near the middle. As confidence
changes, thumbnails move toward or between class zones. Test examples are
excluded from this map until evaluation.

The map is an educational display of class probabilities. It should not be
interpreted as a feature-space visualization or as evidence that the model
understands an image.

## Data, storage, and privacy

- No application server, account, or remote database is required. Model
  inference and classifier training run on the user's device.
- Browser builds store the current project and cached embeddings in
  IndexedDB, scoped to that browser origin and profile.
- Electron builds use the app's local Chromium storage on that computer.
  Browser data and desktop-app data are separate.
- The current project state includes the dataset, split, settings, run
  summaries, selected feature extractor, and challenge progress. The trained
  TensorFlow.js classifier itself is held in memory and is not persisted; after
  restarting or importing a project, train again before evaluating or
  predicting.
- Embeddings are stored separately in IndexedDB and are not included in the
  project JSON export. They can be recomputed from the image data.
- The project JSON includes the resized image data, class definitions, split,
  selected feature extractor, training settings, up to 10 run summaries, and
  completed challenges. Older project files without a model selection default
  to MobileNet V1 α=0.5. Project files do not include trained model weights.
- Webcam frames are never saved. Uploaded sample images and imported/exported
  project files remain on the device unless the user chooses to share them.
- Import validates the file format and limits, including a 100 MB file-size
  ceiling, 2–5 classes, 100 images per class, and 500 images per project.

## Project structure

```text
.
├── electron/
│   └── main.cjs                    Electron main process and secure app window
├── public/
│   ├── datasets/
│   │   ├── animals/                Bundled sample animal images
│   │   ├── fruits/                 Bundled sample fruit images
│   │   ├── vehicles/               Bundled sample vehicle images
│   │   └── manifest.json           Dataset names, images, licences, and sources
│   ├── mobilenet_v1_050_224/
│   │   ├── model.json              TensorFlow.js model graph
│   │   ├── group*-shard1of1        Locally bundled model weight shards
│   │   ├── LICENSE                 MobileNet model licence
│   │   └── README.txt              Model source and feature-layer notes
│   └── efficientnet_b0_224/
│       ├── model.json              Converted TensorFlow.js model graph
│       ├── group1-shard1of4.bin    Locally bundled EfficientNet weights
│       └── README.txt              Source, conversion, and attribution
│   ├── nasnet_mobile_224/
│   │   ├── model.json              Converted TensorFlow.js model graph
│   │   ├── group1-shard1of5.bin    Locally bundled NASNetMobile weights
│   │   └── ATTRIBUTION.txt         Source and attribution
│   └── resnet50_224/
│       ├── model.json              Converted TensorFlow.js model graph
│       ├── group1-shard1of23.bin   Locally bundled ResNet50 weights
│       └── ATTRIBUTION.txt         Source and attribution
├── src/
│   ├── components/
│   │   ├── CheckScreen.tsx         Test evaluation and error inspection
│   │   ├── ClassBadge.tsx          Accessible class shape/name markers
│   │   ├── CollectScreen.tsx       Dataset, upload, sort, and split UI
│   │   ├── LearningNotes.tsx       General ML/DL learning library
│   │   ├── ModelHub.tsx            Pretrained feature-extractor choices
│   │   ├── SortingMap.tsx           Confidence-based thumbnail map
│   │   ├── TrainScreen.tsx         Training controls, charts, and challenges
│   │   └── TryScreen.tsx            Image upload and webcam inference UI
│   ├── App.tsx                     App state, workflow, and event handlers
│   ├── benchmark.ts                100-image, 20-epoch feasibility benchmark
│   ├── embeddings.ts               Model loading and model-aware embedding cache
│   ├── imageUtils.ts               Image crop/resize and duplicate hash helpers
│   ├── index.css                   App theme, layout, and responsive styles
│   ├── main.tsx                    React entry point and local font imports
│   ├── mlTraining.ts               TensorFlow.js train/evaluate/predict logic
│   ├── modelAssets.ts              Model asset download, cache, and removal
│   ├── modelHub.ts                 Model metadata and extractor definitions
│   ├── projectTransfer.ts          Project JSON parsing and validation
│   ├── publicAssets.ts             Base-aware URLs for bundled assets
│   ├── sampleData.ts               Starter dataset loading and seeded splitting
│   ├── storage.ts                  IndexedDB project and embedding stores
│   ├── torchExport.ts              PyTorch checkpoint serialization
│   ├── types.ts                    Shared types, limits, and class palette
│   └── vite-env.d.ts               Vite client type definitions
├── tools/
│   └── pytorch_image_classifier.py Python model definition and checkpoint loader
├── app_icon.png                    Source artwork for the Windows app icon
├── app_icon.ico                    Multi-size Windows application/icon file
├── design_info.md                  Design brief and implementation notes
├── index.html                      Vite HTML entry
├── package.json                    Scripts, dependencies, and Electron Builder config
├── package-lock.json               Locked npm dependency graph
├── tsconfig.json                   Strict TypeScript compiler settings
└── vite.config.ts                  Vite build and TensorFlow chunk configuration
```

### Key implementation modules

- **`App.tsx`** coordinates app initialization, IndexedDB restore, dataset
  changes, training lifecycle, evaluation, predictions, project transfer, and
  model export. It switches between the four lab steps and the separate
  Learning library.
- **`imageUtils.ts`** converts uploaded files and bundled image URLs into
  center-cropped 224 × 224 JPEG data URLs, computes a 64-bit average hash,
  compares hashes, and flags near-duplicates.
- **`sampleData.ts`** reads the local dataset manifest, loads starter images,
  and assigns each class a deterministic train/validation/test split.
- **`modelHub.ts` and `components/ModelHub.tsx`** define and display the
  available frozen feature extractors, architecture notes, preprocessing, and
  model attribution links. **`modelAssets.ts`** caches the selected bundled
  model assets in IndexedDB and reports download/removal status.
- **`embeddings.ts`** selects the WebGL/CPU TensorFlow.js backend, applies the
  selected model's preprocessing, extracts features, and caches them under a
  model-specific key so embeddings from different architectures are never
  mixed.
- **`mlTraining.ts`** validates the training rows, builds and fits the dense
  head, reports epoch probabilities and metrics, evaluates test embeddings,
  and predicts a new embedding.
- **`storage.ts`** creates the IndexedDB database `image-lab-db`, with one
  object store for the current project and another for embeddings.
- **`projectTransfer.ts`** parses and validates versioned project JSON before
  import. Invalid files are rejected with an explicit error.
- **`torchExport.ts`** exports the pretrained backbone and trained dense head
  as a PyTorch-compatible `.pt` checkpoint. Python loading is implemented in
  `tools/pytorch_image_classifier.py`.
- **`publicAssets.ts`** resolves model, dataset, and optional logo paths
  correctly in both a hosted Vite app and the Electron `app://bundle` origin.
- **`benchmark.ts`** contains a separate feasibility benchmark that creates
  100 synthetic images, times model loading, embedding, and 20 training
  epochs, and reports the active backend. It is a development utility, not
  the starter-data training workflow.

## Technology and bundled assets

- React and React DOM for the interface
- TypeScript with strict compiler checks
- Vite for development and static production builds
- TensorFlow.js for feature extraction, classifier training, evaluation, and
  prediction
- Recharts for training and run-comparison curves
- Electron and Electron Builder for the Windows desktop package
- Bricolage Grotesque and Atkinson Hyperlegible fonts, loaded locally through
  Fontsource packages
- MobileNet V1 alpha 0.5, EfficientNet-B0, NASNetMobile, and ResNet50 model
  graphs and weights, bundled under `public/`
- Three starter image datasets, bundled under `public/datasets/`

The Electron renderer uses context isolation, sandboxing, and disabled Node
integration. Its local content is served through a secure custom `app://`
protocol. External HTTP(S) links open in the system browser. Electron explicitly
allows camera access only for the app's `app://bundle` origin and denies audio
capture.

## Run in a browser

### Requirements

- Windows, macOS, or Linux for browser development
- Node.js 22.12 or newer and npm
- Git, if cloning the repository

### Install and start

```powershell
git clone https://github.com/officekandy/image-classification-lab.git
cd image-classification-lab
npm ci
npm run dev
```

Vite prints a local URL, normally `http://localhost:5173`. Open it in a
WebGL-capable browser. The browser development app loads the model and starter
datasets from this local server; it does not require a CDN.

To allow other devices on the same trusted local network to open the
development server:

```powershell
npm run dev -- --host 0.0.0.0
```

Find the development computer's LAN IPv4 address with `ipconfig`, then visit
`http://<LAN-IP>:5173` from the other device. Keep the server running and only
allow firewall access on a trusted private network.

### Other npm commands

| Command | Purpose |
| --- | --- |
| `npm run dev` | Start Vite's development server with hot reload |
| `npm run build` | Run the TypeScript project build, then create `dist/` |
| `npm run preview` | Preview the production web build locally |
| `npm run desktop:dev` | Build the web assets, then launch the Electron app |
| `npm run desktop:package` | Build the web assets and create a Windows NSIS installer |

There is no dedicated test or lint script configured in `package.json`.
`npm run build` is the current compile and production-bundle check.

## Build the Windows desktop app

The desktop wrapper is optional; the same React application can still be run
as a web app. Electron packages its own Chromium window around the static Vite
build. The Windows package includes the application, TensorFlow.js, all four model
weight sets, bundled datasets, locally bundled fonts, and the custom app icon.

### Build on Windows

From the project directory in PowerShell:

```powershell
npm ci
npm run desktop:package
```

The command runs the TypeScript/Vite production build and then Electron
Builder. The installer is written to:

```text
release/Image Classification Lab Setup 0.1.2.exe
```

Share that `.exe` with Windows users. They do not need Node.js, npm, Git,
Docker, or the project source to install and run it. The installer is not
code-signed, so Windows SmartScreen may show a warning. A code-signing
certificate is needed to remove that warning.

The packaged app runs offline after installation: the model and starter data
are local, and image processing, training, and inference run on-device. Webcam
prediction still needs a working camera and the user's permission. External
source links need internet when opened.

### Optional local IEMA logo

The company logo is intentionally not tracked in this repository. A local
development copy may be placed at:

```text
public/IEMA Logo trademarked.jpg
```

The file is ignored by Git. When present, it is included in local Vite and
Electron builds. If it is absent (for example, in a fresh clone), the header
falls back to the text wordmark. Only distribute the logo if you have the
right to do so.

## Update and share a new installer

For each application update:

1. Make and verify the code or dataset changes.
2. On Windows, run `npm ci` if dependencies changed, then run
   `npm run desktop:package`.
3. Test the newly generated installer on a Windows computer. Check image
   uploads, starter datasets, model loading, training, and webcam permission
   if those areas changed.
4. Share the newly built `.exe`. An existing installer does not update itself;
   recipients need the new installer to get the changes.

The installer output directory is `release/`, which is ignored by Git. Do not
commit the generated installer or unpacked Electron runtime. The current
package script targets Windows x64 with an NSIS installer; macOS and Linux
packages require platform-specific build configuration and builds.

For web-only changes, `npm run dev` gives a fast local feedback loop. A hosted
web build is produced by `npm run build`; hosting it makes updates available
through the site without redistributing a desktop installer. The hosted web
version requires a web server/network connection to load; offline desktop use
is provided by the Electron package.

## Export a project or trained model

### Project JSON

Use **Collect → More dataset tools → Export project** to download a
`*.image-lab.json` file. It contains the dataset images, classes, split,
selected feature extractor, hyperparameters, run summaries, and challenge
progress. On the other device, open **Import project** and choose the JSON file.

Project import intentionally does not restore a trained classifier model or
the embedding cache. Train the imported project again before using Check or
Try. The import file must not exceed 100 MB and must pass the project-format
and sample-count validation.

### PyTorch `.pt` checkpoint

After training, choose **Export PyTorch (.pt)** on the Train screen. The
checkpoint includes the selected pretrained backbone, trained classifier
weights, class names, feature-extractor graph metadata, and preprocessing
metadata. TensorFlow.js trains the classifier in the browser; the exporter
converts the resulting tensors and architecture into a PyTorch-compatible
checkpoint. It does not export a TensorFlow SavedModel or a native TensorFlow
file.

The Python loader requires PyTorch. From the repository, a minimal usage
example is:

```python
import torch
from tools.pytorch_image_classifier import load_model

model = load_model("Fruits.pt")
image = torch.zeros((1, 3, 224, 224), dtype=torch.float32)  # RGB values 0–255

with torch.inference_mode():
    probabilities = model(image)

best_index = int(probabilities[0].argmax())
print(model.class_names[best_index], probabilities[0, best_index].item())
```

The model accepts RGB image tensors in NCHW layout with pixel values in
`[0, 255]`. It center-crops and resizes to 224 × 224 and normalizes internally.
`forward()` returns softmax probabilities in the same order as
`model.class_names`. Installing PyTorch is only necessary for loading/running
the exported checkpoint; it is not needed to use the app or create the
checkpoint.

The Python helper supports MobileNet V1 α=0.5, EfficientNet-B0, NASNetMobile,
and ResNet50. It reconstructs each backbone from the checkpoint graph and
loads the trained classifier weights.

## Image and dataset attribution

Starter image files are openly licensed sources from Wikimedia Commons. The
exact license and source URL for every image are recorded in
[`public/datasets/manifest.json`](public/datasets/manifest.json). Preserve
those details when changing or redistributing the starter datasets and follow
the terms of each image's stated license.

The Animals starter dataset's Dogs class contains 20 dog photos, each with a
separate source and license record. Starter dataset totals are:

| Dataset | Classes | Images |
| --- | --- | ---: |
| Fruits | Apples, Bananas, Oranges | 60 |
| Vehicles | Bicycles, Cars, Buses | 60 |
| Animals | Cats, Dogs, Birds | 58 |

The bundled MobileNet V1 alpha 0.5 model is distributed under Apache License
2.0; see [`public/mobilenet_v1_050_224/LICENSE`](public/mobilenet_v1_050_224/LICENSE)
and [`public/mobilenet_v1_050_224/README.txt`](public/mobilenet_v1_050_224/README.txt).
EfficientNet-B0 model source, preprocessing, conversion notes, and upstream
license reference are documented in
[`public/efficientnet_b0_224/README.txt`](public/efficientnet_b0_224/README.txt).
NASNetMobile and ResNet50 source/checkpoint attribution is documented in
[`public/nasnet_mobile_224/ATTRIBUTION.txt`](public/nasnet_mobile_224/ATTRIBUTION.txt)
and
[`public/resnet50_224/ATTRIBUTION.txt`](public/resnet50_224/ATTRIBUTION.txt).
The application dependencies retain their respective package licenses.

## Troubleshooting

### The app says it cannot load the model or Data Hub

- In browser development, make sure `npm run dev` is still running and use the
  URL printed by Vite.
- In the desktop app, rebuild with `npm run desktop:package` after changing
  public assets. Model files must remain under their matching
  `public/<model-id>/` directories; starter image paths must match the
  manifest.
- Confirm that `public/datasets/manifest.json` parses as JSON and that each
  referenced image file exists.

### Training is slow or WebGL is unavailable

The app falls back to TensorFlow.js CPU. CPU works without a supported graphics
backend but may take longer. Close other GPU-heavy applications and try a
smaller dataset or lower epoch count.

### Webcam access does not start

Use a device with a camera, allow camera access in the operating system, and
grant the app permission. Image upload remains available as an alternative.
The webcam is only used after training and does not add samples to the dataset.

### Project import or browser data does not appear on another device

IndexedDB is local to the browser profile or installed desktop app. It is not
synchronized. Export a project JSON file on the original device and import it
on the other one.

### Windows warns about the installer

The installer is currently unsigned. Only install it if you trust the person
who shared it and the source of the file. A trusted code-signing certificate
is required to publish an installer that Windows can verify as signed.
