import type {
  ChallengeId,
  AnimSpeed,
  ClassDef,
  ClassShape,
  EpochMetric,
  FeatureExtractorId,
  Hyperparams,
  SampleImage,
  SampleSplit,
  TrainingRun,
} from './types'
import { MAX_IMAGES_PER_CLASS, MAX_IMAGES_PER_PROJECT } from './types'
import {
  DEFAULT_FEATURE_EXTRACTOR_ID,
  isFeatureExtractorId,
  isTrainingRunFeatureExtractorId,
} from './modelHub'

export interface ProjectTransferData {
  format: 'image-recognition-lab-project'
  version: 1
  exportedAt: number
  datasetTitle: string
  classes: ClassDef[]
  samples: SampleImage[]
  trainPercent: number
  featureExtractor: FeatureExtractorId
  params: Hyperparams
  runHistory: TrainingRun[]
  completedChallenges: ChallengeId[]
}

const CHALLENGE_IDS = [
  'background-bias',
  'class-imbalance',
  'too-many-epochs',
] as const satisfies readonly ChallengeId[]
const LEARNING_RATES = [0.0001, 0.001, 0.01, 0.1] as const
const BATCH_SIZES = [4, 8, 16, 32] as const
const CLASS_SHAPES = ['circle', 'square', 'triangle', 'diamond', 'hexagon'] as const satisfies readonly ClassShape[]
const SAMPLE_SPLITS = ['train', 'val', 'test'] as const satisfies readonly SampleSplit[]
const ANIMATION_SPEEDS = ['slow', 'normal', 'fast'] as const satisfies readonly AnimSpeed[]
const IMAGE_DATA_URL = /^data:image\/(?:jpeg|png|webp);base64,[A-Za-z0-9+/]+={0,2}$/
const HASH = /^[a-f\d]{16}$/i
const COLOR = /^#[a-f\d]{6}$/i

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isString(value: unknown, maxLength: number): value is string {
  return typeof value === 'string' && value.length > 0 && value.length <= maxLength
}

function isChoice<T extends string>(value: unknown, options: readonly T[]): value is T {
  return typeof value === 'string' && options.some((option) => option === value)
}

function isNumberChoice(value: unknown, options: readonly number[]): value is number {
  return typeof value === 'number' && options.some((option) => option === value)
}

function isHyperparams(value: unknown): value is Hyperparams {
  if (!isRecord(value)) return false
  return (
    isNumberChoice(value.learningRate, LEARNING_RATES) &&
    Number.isInteger(value.epochs) &&
    Number(value.epochs) >= 5 &&
    Number(value.epochs) <= 100 &&
    Number(value.epochs) % 5 === 0 &&
    isNumberChoice(value.batchSize, BATCH_SIZES) &&
    isChoice(value.animSpeed, ANIMATION_SPEEDS)
  )
}

function isMetric(value: unknown): value is EpochMetric {
  if (!isRecord(value)) return false
  return (
    Number.isInteger(value.epoch) &&
    Number(value.epoch) >= 1 &&
    Number(value.epoch) <= 100 &&
    typeof value.trainLoss === 'number' &&
    Number.isFinite(value.trainLoss) &&
    value.trainLoss >= 0 &&
    typeof value.valLoss === 'number' &&
    Number.isFinite(value.valLoss) &&
    value.valLoss >= 0 &&
    typeof value.trainAcc === 'number' &&
    Number.isFinite(value.trainAcc) &&
    value.trainAcc >= 0 &&
    value.trainAcc <= 100 &&
    typeof value.valAcc === 'number' &&
    Number.isFinite(value.valAcc) &&
    value.valAcc >= 0 &&
    value.valAcc <= 100
  )
}

function readClasses(value: unknown): ClassDef[] | null {
  if (!Array.isArray(value) || value.length < 2 || value.length > 5) return null
  const classes: ClassDef[] = []
  for (const item of value) {
    if (
      !isRecord(item) ||
      !isString(item.id, 100) ||
      !isString(item.name, 24) ||
      typeof item.color !== 'string' ||
      !COLOR.test(item.color) ||
      !isChoice(item.shape, CLASS_SHAPES)
    ) {
      return null
    }
    classes.push({
      id: item.id,
      name: item.name,
      color: item.color,
      shape: item.shape,
    })
  }
  const ids = new Set(classes.map((item) => item.id))
  const names = new Set(classes.map((item) => item.name.trim().toLocaleLowerCase()))
  return ids.size === classes.length && names.size === classes.length ? classes : null
}

function readSamples(value: unknown, classes: ClassDef[]): SampleImage[] | null {
  if (!Array.isArray(value) || value.length > MAX_IMAGES_PER_PROJECT) return null
  const classIds = new Set(classes.map((item) => item.id))
  const sampleIds = new Set<string>()
  const counts = new Map<string, number>()
  const samples: SampleImage[] = []

  for (const item of value) {
    if (
      !isRecord(item) ||
      !isString(item.id, 200) ||
      !isString(item.filename, 255) ||
      typeof item.classId !== 'string' ||
      !classIds.has(item.classId) ||
      !isChoice(item.split, SAMPLE_SPLITS) ||
      typeof item.dataUrl !== 'string' ||
      !IMAGE_DATA_URL.test(item.dataUrl) ||
      typeof item.hash !== 'string' ||
      !HASH.test(item.hash)
    ) {
      return null
    }
    if (sampleIds.has(item.id)) return null
    sampleIds.add(item.id)
    const count = (counts.get(item.classId) ?? 0) + 1
    if (count > MAX_IMAGES_PER_CLASS) return null
    counts.set(item.classId, count)
    samples.push({
      id: item.id,
      filename: item.filename,
      classId: item.classId,
      split: item.split,
      dataUrl: item.dataUrl,
      hash: item.hash,
      isDuplicateHint: typeof item.isDuplicateHint === 'boolean' ? item.isDuplicateHint : undefined,
      license: typeof item.license === 'string' ? item.license : undefined,
      sourceUrl: typeof item.sourceUrl === 'string' ? item.sourceUrl : undefined,
    })
  }
  return samples
}

function readRunHistory(value: unknown): TrainingRun[] | null {
  if (!Array.isArray(value) || value.length > 10) return null
  const runs: TrainingRun[] = []
  for (const item of value) {
    let featureExtractor: FeatureExtractorId | undefined
    if (isRecord(item) && item.featureExtractor !== undefined) {
      if (!isTrainingRunFeatureExtractorId(item.featureExtractor)) return null
      featureExtractor = item.featureExtractor
    }
    if (
      !isRecord(item) ||
      !isString(item.id, 100) ||
      typeof item.completedAt !== 'number' ||
      !Number.isFinite(item.completedAt) ||
      !isString(item.datasetTitle, 120) ||
      !Array.isArray(item.classNames) ||
      item.classNames.length < 2 ||
      item.classNames.length > 5 ||
      !item.classNames.every((name) => isString(name, 24)) ||
      !isHyperparams(item.params) ||
      !Array.isArray(item.metrics) ||
      item.metrics.length < 1 ||
      item.metrics.length > 100 ||
      !item.metrics.every(isMetric) ||
      typeof item.stoppedEarly !== 'boolean'
    ) {
      return null
    }
    runs.push({
      id: item.id,
      completedAt: item.completedAt,
      datasetTitle: item.datasetTitle,
      classNames: item.classNames,
      params: item.params,
      metrics: item.metrics,
      stoppedEarly: item.stoppedEarly,
      featureExtractor,
    })
  }
  return runs
}

export function parseProjectTransfer(text: string): ProjectTransferData {
  let value: unknown
  try {
    value = JSON.parse(text)
  } catch {
    throw new Error('This file is not valid project JSON.')
  }
  if (!isRecord(value) || value.format !== 'image-recognition-lab-project' || value.version !== 1) {
    throw new Error('This file is not a supported Image Classification Lab project export.')
  }

  const classes = readClasses(value.classes)
  if (!classes) throw new Error('The project must contain 2 to 5 valid, uniquely named classes.')
  const samples = readSamples(value.samples, classes)
  if (!samples) {
    throw new Error(
      `The project contains invalid images or exceeds the ${MAX_IMAGES_PER_CLASS}-image-per-class limit.`,
    )
  }
  if (
    !isString(value.datasetTitle, 120) ||
    typeof value.trainPercent !== 'number' ||
    value.trainPercent < 60 ||
    value.trainPercent > 90 ||
    value.trainPercent % 5 !== 0 ||
    !isHyperparams(value.params)
  ) {
    throw new Error('The project settings are invalid or unsupported.')
  }
  const featureExtractor =
    value.featureExtractor === undefined
      ? DEFAULT_FEATURE_EXTRACTOR_ID
      : isFeatureExtractorId(value.featureExtractor)
        ? value.featureExtractor
        : null
  if (!featureExtractor) {
    throw new Error('The project selects an unsupported feature extractor.')
  }
  const runHistory = readRunHistory(value.runHistory)
  if (!runHistory) throw new Error('The project contains invalid training history.')
  if (
    !Array.isArray(value.completedChallenges) ||
    !value.completedChallenges.every((id) => isChoice(id, CHALLENGE_IDS))
  ) {
    throw new Error('The project contains invalid challenge progress.')
  }
  if (new Set(value.completedChallenges).size !== value.completedChallenges.length) {
    throw new Error('The project contains duplicate challenge progress entries.')
  }

  return {
    format: 'image-recognition-lab-project',
    version: 1,
    exportedAt: typeof value.exportedAt === 'number' ? value.exportedAt : Date.now(),
    datasetTitle: value.datasetTitle,
    classes,
    samples,
    trainPercent: value.trainPercent,
    featureExtractor,
    params: value.params,
    runHistory,
    completedChallenges: value.completedChallenges,
  }
}
