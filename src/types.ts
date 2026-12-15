export type StepId = 'collect' | 'train' | 'check' | 'try'

export type ClassShape = 'circle' | 'square' | 'triangle' | 'diamond' | 'hexagon'

export interface ClassDef {
  id: string
  name: string
  color: string
  shape: ClassShape
}

export type SampleSplit = 'train' | 'val' | 'test'

export interface SampleImage {
  id: string
  filename: string
  classId: string
  split: SampleSplit
  dataUrl: string
  /** 16-char hex average hash (64-bit) for duplicate detection & cache key */
  hash: string
  isDuplicateHint?: boolean
  embeddingCached?: boolean
  license?: string
  sourceUrl?: string
}

export const MAX_IMAGES_PER_CLASS = 100
export const MAX_IMAGES_PER_PROJECT = 500

export interface DatasetManifestEntry {
  id: string
  name: string
  description: string
  classes: Array<{
    id: string
    name: string
    images: Array<{
      filename: string
      url: string
      license: string
      sourceUrl: string
    }>
  }>
}

export type LearningRateOption = 0.0001 | 0.001 | 0.01 | 0.1
export type BatchSizeOption = 4 | 8 | 16 | 32
export type AnimSpeed = 'slow' | 'normal' | 'fast'
export type FeatureExtractorId =
  | 'mobilenet_v1_025_224'
  | 'mobilenet_v1_050_224'
  | 'efficientnet_b0_224'
  | 'nasnet_mobile_224'
  | 'resnet50_224'

export interface Hyperparams {
  learningRate: LearningRateOption
  epochs: number
  batchSize: BatchSizeOption
  animSpeed: AnimSpeed
}

export interface EpochMetric {
  epoch: number
  trainLoss: number
  valLoss: number
  trainAcc: number
  valAcc: number
}

export interface TrainingRun {
  id: string
  completedAt: number
  datasetTitle: string
  classNames: string[]
  params: Hyperparams
  metrics: EpochMetric[]
  stoppedEarly: boolean
  featureExtractor?: FeatureExtractorId
}

export type ChallengeId = 'background-bias' | 'class-imbalance' | 'too-many-epochs'

/** sampleId -> { classId: probability } */
export type ProbabilityMap = Record<string, Record<string, number>>

export const CLASS_PALETTE: ReadonlyArray<{ color: string; shape: ClassShape }> = [
  { color: '#2459A6', shape: 'circle' },
  { color: '#B8543F', shape: 'square' },
  { color: '#34734A', shape: 'triangle' },
  { color: '#2459A6', shape: 'diamond' },
  { color: '#B8543F', shape: 'hexagon' },
]
