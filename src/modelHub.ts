import type { FeatureExtractorId } from './types'

export type FeaturePreprocessing =
  | 'mobilenet-v1'
  | 'efficientnet-b0'
  | 'nasnet-mobile'
  | 'resnet50-caffe'

export interface ModelHubEntry {
  id: FeatureExtractorId
  name: string
  family: string
  summary: string
  architecture: string
  strengths: string
  tradeoff: string
  inputSize: number
  embeddingSize: number
  assetSize: string
  assetSizeBytes: number
  assetPath: string
  assetVersion: string
  embeddingLayerName?: string
  preprocessing: FeaturePreprocessing
  supportsPyTorchExport: boolean
  sourceUrl: string
  licenseUrl: string
}

export const DEFAULT_FEATURE_EXTRACTOR_ID: FeatureExtractorId = 'mobilenet_v1_050_224'

export const MODEL_HUB_ENTRIES: readonly ModelHubEntry[] = [
  {
    id: 'mobilenet_v1_050_224',
    name: 'MobileNet V1 · α=0.5',
    family: 'MobileNet V1',
    summary: 'A compact convolutional neural network designed for mobile devices.',
    architecture: 'Depthwise-separable convolutions reduce computation by splitting spatial and channel filtering.',
    strengths: 'Small weights and relatively quick inference make it practical for modest devices.',
    tradeoff: 'The narrower network has less capacity than larger image models.',
    inputSize: 224,
    embeddingSize: 512,
    assetSize: '5.4 MB',
    assetSizeBytes: 5436150,
    assetPath: 'mobilenet_v1_050_224',
    assetVersion: '1',
    embeddingLayerName: 'global_average_pooling2d_1',
    preprocessing: 'mobilenet-v1',
    supportsPyTorchExport: true,
    sourceUrl: 'https://tfhub.dev/google/imagenet/mobilenet_v1_050_224/classification/1',
    licenseUrl: 'https://www.tensorflow.org/hub/terms',
  },
  {
    id: 'efficientnet_b0_224',
    name: 'EfficientNet-B0',
    family: 'EfficientNet',
    summary: 'A different ImageNet-pretrained architecture for comparison.',
    architecture: 'MBConv blocks, squeeze-and-excitation, and compound scaling balance network depth, width, and image resolution.',
    strengths: 'Offers a useful contrast with MobileNet and produces a 1,280-value feature vector.',
    tradeoff: 'Its bundled weights are larger and inference can take longer, especially without WebGL.',
    inputSize: 224,
    embeddingSize: 1280,
    assetSize: '16.3 MB',
    assetSizeBytes: 16345543,
    assetPath: 'efficientnet_b0_224',
    assetVersion: '1',
    preprocessing: 'efficientnet-b0',
    supportsPyTorchExport: true,
    sourceUrl: 'https://keras.io/api/applications/efficientnet/',
    licenseUrl: 'https://github.com/keras-team/keras-applications/blob/master/LICENSE',
  },
  {
    id: 'nasnet_mobile_224',
    name: 'NASNetMobile',
    family: 'NASNet',
    summary: 'A compact image model whose cell structure was found using neural architecture search.',
    architecture: 'Repeated normal and reduction cells combine separable convolutions and skip connections.',
    strengths: 'Its 1,056-value feature vector and search-designed cells give a different comparison from hand-designed CNNs.',
    tradeoff: 'The repeated cell graph can be less intuitive to inspect and slower than MobileNet on some devices.',
    inputSize: 224,
    embeddingSize: 1056,
    assetSize: '17.7 MB',
    assetSizeBytes: 17681051,
    assetPath: 'nasnet_mobile_224',
    assetVersion: '2',
    preprocessing: 'nasnet-mobile',
    supportsPyTorchExport: true,
    sourceUrl: 'https://keras.io/api/applications/nasnet/',
    licenseUrl: 'https://github.com/keras-team/keras-applications/blob/master/LICENSE',
  },
  {
    id: 'resnet50_224',
    name: 'ResNet50',
    family: 'Residual network',
    summary: 'A deeper convolutional network that uses residual shortcuts to train effectively.',
    architecture: 'Bottleneck residual blocks use 1×1, 3×3, and 1×1 convolutions with identity or projection shortcuts.',
    strengths: 'Its 2,048-value feature vector and residual connections make depth and skip connections easy to compare.',
    tradeoff: 'At about 95 MB, its weights and compute requirements are much larger than the mobile-oriented models.',
    inputSize: 224,
    embeddingSize: 2048,
    assetSize: '94.5 MB',
    assetSizeBytes: 94478989,
    assetPath: 'resnet50_224',
    assetVersion: '1',
    preprocessing: 'resnet50-caffe',
    supportsPyTorchExport: true,
    sourceUrl: 'https://keras.io/api/applications/resnet/',
    licenseUrl: 'https://github.com/keras-team/keras-applications/blob/master/LICENSE',
  },
]

export function isFeatureExtractorId(value: unknown): value is FeatureExtractorId {
  return MODEL_HUB_ENTRIES.some((entry) => entry.id === value)
}

export function isTrainingRunFeatureExtractorId(
  value: unknown,
): value is FeatureExtractorId {
  return value === 'mobilenet_v1_025_224' || isFeatureExtractorId(value)
}

export function getModelHubEntry(id: FeatureExtractorId): ModelHubEntry {
  const entry = MODEL_HUB_ENTRIES.find((model) => model.id === id)
  if (!entry) {
    throw new Error(`The feature extractor "${id}" is not available in this version.`)
  }
  return entry
}

export function getFeatureExtractorLabel(id?: FeatureExtractorId): string {
  if (!id) return 'MobileNet V1 · α=0.25'
  return MODEL_HUB_ENTRIES.find((entry) => entry.id === id)?.name ?? 'MobileNet V1 · α=0.25'
}
