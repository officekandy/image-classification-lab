import * as tf from '@tensorflow/tfjs'
import { computeEmbeddingFromImage, loadEmbeddingModel } from './embeddings'

export type BackendChoice = 'auto' | 'webgl' | 'cpu'

export interface EpochRecord {
  epoch: number
  loss: number
  accuracy: number
}

export interface BenchmarkProgress {
  stage: 'backend' | 'loading' | 'embedding' | 'training' | 'done'
  completed: number
  total: number
  backend: string
  fallbackReason?: string
}

export interface BenchmarkResult {
  backend: string
  fallbackReason?: string
  modelLoadMs: number
  embeddingMs: number
  trainingMs: number
  embeddingDim: number
  imageCount: number
  epochs: number
  finalLoss: number
  finalAccuracy: number
  numTensorsAfter: number
  epochHistory: EpochRecord[]
}

const IMAGE_SIZE = 224
const IMAGES_PER_CLASS = 50
const NUM_CLASSES = 2
const TOTAL_EPOCHS = 20
const BATCH_SIZE = 16
const LEARNING_RATE = 0.001

function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a |= 0
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/**
 * Generates 100 synthetic 224x224 RGB images (50 per class) on an offscreen canvas.
 * Class 0: coral circles on light warm paper.
 * Class 1: teal rotated squares on cool slate paper.
 */
export function drawSyntheticSample(
  canvas: HTMLCanvasElement,
  classIndex: 0 | 1,
  sampleIndex: number,
): void {
  canvas.width = IMAGE_SIZE
  canvas.height = IMAGE_SIZE
  const ctx = canvas.getContext('2d')
  if (!ctx) {
    throw new Error('Could not obtain 2D canvas context')
  }

  const rand = mulberry32(1000 + classIndex * 500 + sampleIndex)

  ctx.fillStyle = classIndex === 0 ? '#f7f1ee' : '#ecf3f5'
  ctx.fillRect(0, 0, IMAGE_SIZE, IMAGE_SIZE)

  // Subtle background texture strokes so embeddings see realistic variation
  ctx.strokeStyle = classIndex === 0 ? 'rgba(209, 73, 91, 0.14)' : 'rgba(0, 121, 140, 0.14)'
  ctx.lineWidth = 2
  for (let i = 0; i < 6; i++) {
    ctx.beginPath()
    ctx.moveTo(rand() * IMAGE_SIZE, rand() * IMAGE_SIZE)
    ctx.lineTo(rand() * IMAGE_SIZE, rand() * IMAGE_SIZE)
    ctx.stroke()
  }

  const cx = 64 + rand() * 96
  const cy = 64 + rand() * 96
  const size = 28 + rand() * 28

  ctx.save()
  ctx.translate(cx, cy)

  if (classIndex === 0) {
    ctx.fillStyle = '#d1495b'
    ctx.beginPath()
    ctx.arc(0, 0, size, 0, Math.PI * 2)
    ctx.fill()
  } else {
    ctx.rotate((rand() - 0.5) * 0.9)
    ctx.fillStyle = '#00798c'
    ctx.fillRect(-size, -size, size * 2, size * 2)
  }

  ctx.restore()
}

async function initBackend(choice: BackendChoice): Promise<{ backend: string; fallbackReason?: string }> {
  if (choice === 'cpu') {
    await tf.setBackend('cpu')
    await tf.ready()
    return { backend: tf.getBackend() }
  }

  try {
    const ok = await tf.setBackend('webgl')
    await tf.ready()
    if (!ok || tf.getBackend() !== 'webgl') {
      throw new Error('WebGL backend could not be initialized')
    }
    return { backend: 'webgl' }
  } catch (err) {
    if (choice === 'webgl') {
      throw err
    }
    await tf.setBackend('cpu')
    await tf.ready()
    const reason = err instanceof Error ? err.message : 'WebGL unavailable'
    return { backend: tf.getBackend(), fallbackReason: reason }
  }
}

export async function runFeasibilityBenchmark(
  backendChoice: BackendChoice,
  onProgress: (progress: BenchmarkProgress) => void,
  onEpoch: (record: EpochRecord) => void,
): Promise<BenchmarkResult> {
  onProgress({ stage: 'backend', completed: 0, total: 1, backend: 'initializing' })
  const { backend, fallbackReason } = await initBackend(backendChoice)

  const loadStart = performance.now()
  onProgress({ stage: 'loading', completed: 0, total: 1, backend, fallbackReason })
  const net = await loadEmbeddingModel()
  const modelLoadMs = performance.now() - loadStart

  const totalImages = IMAGES_PER_CLASS * NUM_CLASSES
  const canvas = document.createElement('canvas')
  const embeddingVectors: Float32Array[] = []
  const labelIndices: number[] = []
  let embeddingDim = 0

  const embedStart = performance.now()
  for (let c = 0; c < NUM_CLASSES; c++) {
    for (let i = 0; i < IMAGES_PER_CLASS; i++) {
      drawSyntheticSample(canvas, c as 0 | 1, i)
      const data = await computeEmbeddingFromImage(canvas, net)
      if (embeddingDim === 0) {
        embeddingDim = data.length
      }
      embeddingVectors.push(new Float32Array(data))
      labelIndices.push(c)

      const done = c * IMAGES_PER_CLASS + i + 1
      if (done % 5 === 0 || done === totalImages) {
        onProgress({
          stage: 'embedding',
          completed: done,
          total: totalImages,
          backend,
          fallbackReason,
        })
        await tf.nextFrame()
      }
    }
  }
  const embeddingMs = performance.now() - embedStart

  // Stack embeddings into a single 2D tensor [100, embeddingDim]
  const flatEmbeddings = new Float32Array(totalImages * embeddingDim)
  for (let i = 0; i < totalImages; i++) {
    flatEmbeddings.set(embeddingVectors[i], i * embeddingDim)
  }

  const xs = tf.tensor2d(flatEmbeddings, [totalImages, embeddingDim])
  const ys = tf.tidy(() => tf.oneHot(tf.tensor1d(labelIndices, 'int32'), NUM_CLASSES))

  const head = tf.sequential({
    layers: [
      tf.layers.dense({
        inputShape: [embeddingDim],
        units: 32,
        activation: 'relu',
      }),
      tf.layers.dense({
        units: NUM_CLASSES,
        activation: 'softmax',
      }),
    ],
  })

  head.compile({
    optimizer: tf.train.adam(LEARNING_RATE),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  })

  const epochHistory: EpochRecord[] = []
  const trainStart = performance.now()

  await head.fit(xs, ys, {
    epochs: TOTAL_EPOCHS,
    batchSize: BATCH_SIZE,
    shuffle: true,
    callbacks: {
      onEpochEnd: (epoch, logs) => {
        const loss = typeof logs?.loss === 'number' ? logs.loss : 0
        const accuracy = typeof logs?.acc === 'number' ? logs.acc : typeof logs?.accuracy === 'number' ? logs.accuracy : 0
        const rec: EpochRecord = { epoch: epoch + 1, loss, accuracy }
        epochHistory.push(rec)
        onEpoch(rec)
        onProgress({
          stage: 'training',
          completed: epoch + 1,
          total: TOTAL_EPOCHS,
          backend,
          fallbackReason,
        })
      },
    },
  })

  const trainingMs = performance.now() - trainStart

  xs.dispose()
  ys.dispose()
  head.dispose()

  const last = epochHistory[epochHistory.length - 1]
  onProgress({ stage: 'done', completed: TOTAL_EPOCHS, total: TOTAL_EPOCHS, backend, fallbackReason })

  return {
    backend,
    fallbackReason,
    modelLoadMs,
    embeddingMs,
    trainingMs,
    embeddingDim,
    imageCount: totalImages,
    epochs: TOTAL_EPOCHS,
    finalLoss: last?.loss ?? 0,
    finalAccuracy: last?.accuracy ?? 0,
    numTensorsAfter: tf.memory().numTensors,
    epochHistory,
  }
}
