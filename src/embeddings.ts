import * as tf from '@tensorflow/tfjs'
import { getCachedEmbeddingKeys, putCachedEmbedding } from './storage'
import { publicAssetUrl } from './publicAssets'
import type { SampleImage } from './types'

export const FEATURE_EXTRACTOR_ID = 'mobilenet_v1_050_224' as const
const MODEL_URL = publicAssetUrl('mobilenet_v1_050_224/model.json')
const EMBEDDING_LAYER_NAME = 'global_average_pooling2d_1'
const IMAGE_SIZE = 224
let modelPromise: Promise<tf.LayersModel> | null = null

export function embeddingCacheKey(sample: Pick<SampleImage, 'id' | 'hash'>): string {
  return `${FEATURE_EXTRACTOR_ID}:${sample.id}:${sample.hash}`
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

async function getFeatureExtractor(): Promise<tf.LayersModel> {
  if (!modelPromise) {
    modelPromise = (async () => {
      const baseModel = await tf.loadLayersModel(MODEL_URL)
      const output = baseModel.getLayer(EMBEDDING_LAYER_NAME).output
      if (Array.isArray(output)) {
        baseModel.dispose()
        throw new Error('MobileNet returned multiple embedding outputs unexpectedly.')
      }
      return tf.model({ inputs: baseModel.inputs, outputs: output })
    })().catch((error: unknown) => {
      modelPromise = null
      throw error
    })
  }
  return modelPromise
}

function loadImgElement(dataUrl: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.onload = () => resolve(img)
    img.onerror = () => reject(new Error('Failed to decode image for embedding'))
    img.src = dataUrl
  })
}

function inferImage(model: tf.LayersModel, source: HTMLImageElement | HTMLCanvasElement): tf.Tensor {
  return tf.tidy(() => {
    const pixels = tf.browser.fromPixels(source)
    const resized = tf.image.resizeBilinear(pixels, [IMAGE_SIZE, IMAGE_SIZE], true)
    const normalized = resized.toFloat().div(127.5).sub(1).expandDims(0)
    const output = model.predict(normalized)
    if (Array.isArray(output)) {
      throw new Error('MobileNet returned multiple embedding outputs unexpectedly.')
    }
    return output
  })
}

export async function loadEmbeddingModel(): Promise<tf.LayersModel> {
  return getFeatureExtractor()
}

export async function computeEmbeddingFromImage(
  source: HTMLImageElement | HTMLCanvasElement,
  model?: tf.LayersModel,
): Promise<Float32Array> {
  let activeModel = model
  if (!activeModel) {
    await ensureMlBackend()
    activeModel = await getFeatureExtractor()
  }
  const tensor = inferImage(activeModel, source)
  try {
    return Float32Array.from(await tensor.data())
  } finally {
    tensor.dispose()
  }
}

export async function computeEmbeddingFromDataUrl(dataUrl: string): Promise<Float32Array> {
  const img = await loadImgElement(dataUrl)
  return computeEmbeddingFromImage(img)
}

export async function markCachedFlags(samples: SampleImage[]): Promise<SampleImage[]> {
  const keys = samples.map(embeddingCacheKey)
  const cached = await getCachedEmbeddingKeys(keys)
  return samples.map((s) => ({
    ...s,
    embeddingCached: cached.has(embeddingCacheKey(s)),
  }))
}

export async function computeMissingEmbeddings(
  samples: SampleImage[],
  onProgress: (done: number, total: number) => void,
  shouldStop: () => boolean = () => false,
): Promise<{ samples: SampleImage[]; backend: string; computed: number }> {
  const keys = samples.map(embeddingCacheKey)
  const cached = await getCachedEmbeddingKeys(keys)
  const missing = samples.filter((s) => !cached.has(embeddingCacheKey(s)))

  if (missing.length === 0) {
    onProgress(samples.length, samples.length)
    return {
      samples: samples.map((s) => ({ ...s, embeddingCached: true })),
      backend: tf.getBackend() || 'webgl',
      computed: 0,
    }
  }

  await ensureMlBackend()
  const model = await getFeatureExtractor()
  const backend = tf.getBackend()
  let done = samples.length - missing.length
  let computed = 0
  onProgress(done, samples.length)

  for (const s of missing) {
    if (shouldStop()) break
    const img = await loadImgElement(s.dataUrl)
    const tensor = inferImage(model, img)
    let data: Float32Array
    try {
      data = Float32Array.from(await tensor.data())
    } finally {
      tensor.dispose()
    }
    const key = embeddingCacheKey(s)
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
      embeddingCached: cached.has(embeddingCacheKey(s)),
    })),
    backend,
    computed,
  }
}
