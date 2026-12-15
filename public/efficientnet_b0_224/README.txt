EfficientNet-B0 feature extractor

This directory contains an offline TensorFlow.js LayersModel conversion of
the Keras Applications EfficientNet-B0 ImageNet checkpoint, with the
classification top removed.

Source:
https://keras.io/api/applications/efficientnet/
https://storage.googleapis.com/keras-applications/efficientnetb0_notop.h5

The converted model accepts 224 x 224 RGB inputs and returns a 1,280-value
feature vector. The conversion omits Keras preprocessing layers; the app
applies the EfficientNet ImageNet normalization before inference:
(pixel / 255 - mean) / sqrt(variance), using means [0.485, 0.456, 0.406] and
variances [0.229, 0.224, 0.225].

The upstream Keras Applications software license is MIT:
https://github.com/keras-team/keras-applications/blob/master/LICENSE
This attribution does not replace any separate terms that apply to the
pretrained ImageNet weights. Refer to the upstream source for the original
model and checkpoint information before redistributing this model outside the
project.
