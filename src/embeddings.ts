import * as tf from '@tensorflow/tfjs'
import {
  deleteCachedModelAssets,
  getCachedEmbeddingKeys,
  putCachedEmbedding,
} from './storage'
import type { FeatureExtractorId, SampleImage } from './types'
import { loadModelAssets, type ModelDownloadProgress } from './modelAssets'
import {
  DEFAULT_FEATURE_EXTRACTOR_ID,
  getModelHubEntry,
} from './modelHub'

export const FEATURE_EXTRACTOR_ID = DEFAULT_FEATURE_EXTRACTOR_ID
const modelPromises = new Map<FeatureExtractorId, Promise<tf.LayersModel>>()

export function embeddingCacheKey(
  sample: Pick<SampleImage, 'id' | 'hash'>,
  featureExtractorId: FeatureExtractorId = DEFAULT_FEATURE_EXTRACTOR_ID,
): string {
  return `${featureExtractorId}:${sample.id}:${sample.hash}`
}

export async function ensureMlBackend(): Promise<string> {
  try {
    const ok = await tf.setBackend('webgl')
    await tf.ready()
    if (ok && tf.getBackend() === 'webgl') {
      return 'webgl'
    }
  } catch {
    // fall through to cpu
  }
  await tf.setBackend('cpu')
  await tf.ready()
  return tf.getBackend()
}

async function getFeatureExtractor(
  featureExtractorId: FeatureExtractorId = DEFAULT_FEATURE_EXTRACTOR_ID,
  onDownloadProgress?: ModelDownloadProgress,
): Promise<tf.LayersModel> {
  const existing = modelPromises.get(featureExtractorId)
  if (existing) return existing

  const entry = getModelHubEntry(featureExtractorId)
  const modelPromise = (async () => {
    const assets = await loadModelAssets(featureExtractorId, onDownloadProgress)
    const baseModel = await tf.loadLayersModel(
      tf.io.fromMemory({
        modelTopology: assets.modelTopology,
        weightSpecs: assets.weightSpecs,
        weightData: assets.weightData,
      }),
    )
    if (!entry.embeddingLayerName) return baseModel

    const output = baseModel.getLayer(entry.embeddingLayerName).output
    if (Array.isArray(output)) {
      baseModel.dispose()
      throw new Error(`${entry.name} returned multiple embedding outputs unexpectedly.`)
    }
    return tf.model({ inputs: baseModel.inputs, outputs: output })
  })().catch((error: unknown) => {
    modelPromises.delete(featureExtractorId)
    throw error
  })

  modelPromises.set(featureExtractorId, modelPromise)
  return modelPromise
}

function inferImage(
  model: tf.LayersModel,
  source: HTMLImageElement | HTMLCanvasElement,
  featureExtractorId: FeatureExtractorId,
): tf.Tensor {
  const entry = getModelHubEntry(featureExtractorId)
  return tf.tidy(() => {
    const pixels = tf.browser.fromPixels(source)
    const resized = tf.image.resizeBilinear(pixels, [entry.inputSize, entry.inputSize], true)
    const rgb = resized.toFloat()
    let input: tf.Tensor4D

    if (entry.preprocessing === 'mobilenet-v1') {
      input = rgb.div(127.5).sub(1).expandDims(0)
    } else if (entry.preprocessing === 'nasnet-mobile') {
      input = rgb.div(127.5).sub(1).expandDims(0)
    } else if (entry.preprocessing === 'resnet50-caffe') {
      const bgr = tf.reverse(rgb, [2])
      input = bgr.sub([103.939, 116.779, 123.68]).expandDims(0)
    } else {
      const mean = tf.tensor1d([0.485, 0.456, 0.406]).reshape([1, 1, 3])
      const variance = tf.tensor1d([0.229, 0.224, 0.225]).reshape([1, 1, 3])
      input = rgb.div(255).sub(mean).div(tf.sqrt(variance)).expandDims(0)
    }

    const output = model.predict(input)
    if (Array.isArray(output)) {
      throw new Error(`${entry.name} returned multiple embedding outputs unexpectedly.`)
    }
    return output
  })
}

function loadImgElement(dataUrl: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.onload = () => resolve(img)
    img.onerror = () => reject(new Error('Failed to decode image for embedding'))
    img.src = dataUrl
  })
}

export async function loadEmbeddingModel(
  featureExtractorId: FeatureExtractorId = DEFAULT_FEATURE_EXTRACTOR_ID,
  onDownloadProgress?: ModelDownloadProgress,
): Promise<tf.LayersModel> {
  await ensureMlBackend()
  return getFeatureExtractor(featureExtractorId, onDownloadProgress)
}

export async function removeCachedEmbeddingModel(
  featureExtractorId: FeatureExtractorId,
): Promise<void> {
  const modelPromise = modelPromises.get(featureExtractorId)
  await deleteCachedModelAssets(featureExtractorId)
  modelPromises.delete(featureExtractorId)
  if (modelPromise) {
    const model = await modelPromise
    model.dispose()
  }
}

export async function computeEmbeddingFromImage(
  source: HTMLImageElement | HTMLCanvasElement,
  model?: tf.LayersModel,
  featureExtractorId: FeatureExtractorId = DEFAULT_FEATURE_EXTRACTOR_ID,
): Promise<Float32Array> {
  let activeModel = model
  if (!activeModel) {
    await ensureMlBackend()
    activeModel = await getFeatureExtractor(featureExtractorId)
  }
  const tensor = inferImage(activeModel, source, featureExtractorId)
  try {
    return Float32Array.from(await tensor.data())
  } finally {
    tensor.dispose()
  }
}

export async function computeEmbeddingFromDataUrl(
  dataUrl: string,
  featureExtractorId: FeatureExtractorId = DEFAULT_FEATURE_EXTRACTOR_ID,
): Promise<Float32Array> {
  const img = await loadImgElement(dataUrl)
  return computeEmbeddingFromImage(img, undefined, featureExtractorId)
}

export async function markCachedFlags(
  samples: SampleImage[],
  featureExtractorId: FeatureExtractorId = DEFAULT_FEATURE_EXTRACTOR_ID,
): Promise<SampleImage[]> {
  const keys = samples.map((sample) => embeddingCacheKey(sample, featureExtractorId))
  const cached = await getCachedEmbeddingKeys(keys)
  return samples.map((s) => ({
    ...s,
    embeddingCached: cached.has(embeddingCacheKey(s, featureExtractorId)),
  }))
}

export async function computeMissingEmbeddings(
  samples: SampleImage[],
  featureExtractorId: FeatureExtractorId,
  onProgress: (done: number, total: number) => void,
  shouldStop: () => boolean = () => false,
  onModelDownloadProgress?: ModelDownloadProgress,
): Promise<{ samples: SampleImage[]; backend: string; computed: number }> {
  const keys = samples.map((sample) => embeddingCacheKey(sample, featureExtractorId))
  const cached = await getCachedEmbeddingKeys(keys)
  const missing = samples.filter(
    (sample) => !cached.has(embeddingCacheKey(sample, featureExtractorId)),
  )

  if (missing.length === 0) {
    onProgress(samples.length, samples.length)
    return {
      samples: samples.map((s) => ({ ...s, embeddingCached: true })),
      backend: tf.getBackend() || 'webgl',
      computed: 0,
    }
  }

  await ensureMlBackend()
  const model = await getFeatureExtractor(featureExtractorId, onModelDownloadProgress)
  const backend = tf.getBackend()
  let done = samples.length - missing.length
  let computed = 0
  onProgress(done, samples.length)

  for (const s of missing) {
    if (shouldStop()) break
    const img = await loadImgElement(s.dataUrl)
    const tensor = inferImage(model, img, featureExtractorId)
    let data: Float32Array
    try {
      data = Float32Array.from(await tensor.data())
    } finally {
      tensor.dispose()
    }
    const key = embeddingCacheKey(s, featureExtractorId)
    await putCachedEmbedding(key, Array.from(data))
    cached.add(key)
    done++
    computed++
    onProgress(done, samples.length)
    if (done % 4 === 0) {
      await tf.nextFrame()
    }
  }

  return {
    samples: samples.map((s) => ({
      ...s,
      embeddingCached: cached.has(embeddingCacheKey(s, featureExtractorId)),
    })),
    backend,
    computed,
  }
}
