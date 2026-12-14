# Build brief: an image recognition lab for class 11 and 12

You are building an interactive web app where high school students learn image
classification by making a dataset, training a model and studying its mistakes.

**Presentation and interaction are the priority.** The architecture is deliberately
simple. A working but generic-looking app counts as a failure.

## How to work with me

- Build in the parts listed at the end, one at a time.
- Before each part, show a short plan. After it, run the app in the browser, take
  screenshots, critique them against the design section, fix problems, then stop.
- Do not start the next part until I approve.
- Do not add features, pages or libraries I have not asked for without asking.
- Check current package versions and compatibility before installing.

## Fixed technical choices

- React, Vite, TypeScript. Static site, no server, no accounts.
- TensorFlow.js. Frozen MobileNet v1 alpha 0.5 creates embeddings.
- Train only one small dense layer plus the output layer. Optimiser: Adam.
- WebGL with CPU fallback. Target: basic lab PCs with integrated graphics.
- IndexedDB for storage, with project export and import.
- Recharts for standard charts.
- Bundle model weights and fonts locally. The app must work without a CDN.
- Webcam is for testing only. Never use it to collect samples, never save frames.

## Features

**Data:** starter datasets and file upload, 2 to 5 classes, up to 100 images per
class at most, drag to sort, warnings for imbalance and duplicates.

**Split:** train/test slider from 60/40 to 90/10 (default 80/20). Validation images
come from the training portion. Use a fixed random seed. Test images never enter
training.

**Hyperparameter sliders:**

| Setting | Values | Default |
| --- | --- | --- |
| Learning rate | 0.0001, 0.001, 0.01, 0.1 | 0.001 |
| Epochs | 5 to 100 | 20 |
| Batch size | 4, 8, 16, 32 | 16 |

**Training:** progress bar in two stages (preparing images, then epochs), live loss
and accuracy curves, Stop and Reset, controls locked during a run. An optional,
labelled animation speed so fast runs can be watched.

**Results:** test accuracy, confusion matrix, gallery of wrong predictions with
confidence for every class.

**Try it:** freeze one webcam frame or upload an image. Say clearly that the model
always picks one of its classes, and that high confidence does not mean correct.

**Learning:** plain-language tooltips, predict before you test, compare past runs,
a nudge when several settings change at once, and three challenges:
background bias, class imbalance, and too many epochs.
The sidebar keeps the four lab steps separate from a dedicated learning library.
The library teaches general machine-learning and deep-learning concepts, not just
how to use this app.

## Design direction

The feel is a **sorting table in a science lab**: the students' images are the
main visual material, large and touchable. It is not a dashboard or a SaaS landing
page.

**Signature interaction: the sorting map.** Each class has its own zone. Every
training and validation image is a thumbnail placed according to the model's current
class probabilities (weighted average of the zone positions). Before training they
sit mixed in the middle. After each epoch they move. Confused images stay between
zones. Clicking one shows its probabilities. Test images appear only at evaluation.
Label the map as showing model confidence, not the internal embedding space.
Spend the effort here and keep everything else quiet.

**Colour** (light theme, readable on a projector):
- Paper surface #F8F7F4, white panels, ink text #1A1A1A, borders #D4D2CC
- Functional colours: cobalt #2459A6, terracotta #B8543F, forest #34734A
- Always pair a class colour with its name or a shape.

**Type:** Bricolage Grotesque for headings and Atkinson Hyperlegible for body text.
Use a system monospace only for probability percentages and epoch counters. Sentence
case.

**Layout:** keep the four lab steps in a workbench sidebar, outside the global
header. Learning is a separate library view. Each workbench view has one main task
and one obvious primary action. On Train, the sorting map takes most of the width,
settings sit beside it, and curves follow below. Keep secondary dataset tools
collapsed until requested.
The global header uses a larger lab title on the left and the supplied IEMA logo on
the right.

**Interaction:**
- Drag images between classes and between train and test.
- Custom folder upload uses one parent folder with 2–5 class subfolders and up to
  100 images in each; the Collect screen explains this beside the upload control.
- Each slider shows a one-line effect of its current value.
- Confusion matrix cells open the images inside them.
- Motion only shows a change in data or answers a student's action.

**Do not use:** purple-blue gradients, glassmorphism, glowing blobs, grids of
identical rounded cards, emoji as icons, all-caps eyebrow labels, a marketing hero,
fade-in on every element, filler copy such as "Unlock the power of AI".

**Quality floor:** keyboard access, visible focus, a click alternative to every
drag, reduced-motion support, useful empty and error states, works at 1366x768.
The map must stay smooth with 200 thumbnails on a weak PC.

## Build parts

1. **Feasibility:** bare page that embeds 100 images and trains 20 epochs. Show
   backend, load time, embedding time and training time. I will test on a lab PC.
2. **Design prototype:** all four screens with sample data and a working sorting map
   animation. No real ML. We settle the look and feel here.
3. **Collect:** datasets, upload, sorting, split, embedding cache.
4. **Train:** real training, sliders, progress bar, curves, live sorting map.
5. **Check:** accuracy, confusion matrix, wrong predictions.
6. **Try:** webcam freeze-and-predict and upload.
7. **Learning layer:** challenges, run comparison, tooltips, export and import.
8. **Polish:** test every screen as a first-time student and fix what confuses.

For starter datasets, propose openly licensed sources and ask me before using them.
Use fruits, animals or vehicles, not faces.

Start with part 1. Show me your plan first.

## Implementation notes

Parts 1–8 are implemented in the app. Project JSON exports include the dataset,
training settings, run summaries and challenge progress. Embeddings stay in the
browser's IndexedDB cache, and the trained classifier head stays in memory; imported
projects must be trained again. After training, the Train screen can export the
MobileNet v1 alpha 0.5 backbone and classifier head as a PyTorch `.pt` checkpoint.
`tools/pytorch_image_classifier.py` loads the checkpoint and runs inference with
PyTorch; the checkpoint includes class names and image preprocessing metadata.