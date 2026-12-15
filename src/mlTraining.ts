import * as tf from '@tensorflow/tfjs'
import { ensureMlBackend, embeddingCacheKey } from './embeddings'
import { getCachedEmbeddings } from './storage'
import type {
  ClassDef,
  EpochMetric,
  FeatureExtractorId,
  Hyperparams,
  ProbabilityMap,
  SampleImage,
} from './types'
import { DEFAULT_FEATURE_EXTRACTOR_ID } from './modelHub'

interface TrainingCallbacks {
  shouldStop: () => boolean
  onModelCreated: (model: tf.LayersModel) => void
  onEpoch: (metric: EpochMetric, probabilities: ProbabilityMap) => void | Promise<void>
}

interface TrainingRow {
  sample: SampleImage
  embedding: number[]
  targetIndex: number
}

function stackRows(rows: TrainingRow[], width: number): Float32Array {
  const values = new Float32Array(rows.length * width)
  rows.forEach((row, index) => {
    values.set(row.embedding, index * width)
  })
  return values
}

function summarizeSet(rows: TrainingRow[], predictions: Float32Array, classCount: number): {
  loss: number
  accuracy: number
} {
  let loss = 0
  let correct = 0

  rows.forEach((row, rowIndex) => {
    const offset = rowIndex * classCount
    let predictedIndex = 0
    let highestProbability = -1
    for (let classIndex = 0; classIndex < classCount; classIndex++) {
      const probability = predictions[offset + classIndex]
      if (probability > highestProbability) {
        highestProbability = probability
        predictedIndex = classIndex
      }
    }
    loss -= Math.log(Math.max(1e-7, predictions[offset + row.targetIndex]))
    if (predictedIndex === row.targetIndex) correct++
  })

  return {
    loss: loss / rows.length,
    accuracy: (correct / rows.length) * 100,
  }
}

export async function trainClassifier(
  samples: SampleImage[],
  classes: ClassDef[],
  params: Hyperparams,
  callbacks: TrainingCallbacks,
  featureExtractorId: FeatureExtractorId = DEFAULT_FEATURE_EXTRACTOR_ID,
): Promise<tf.LayersModel> {
  await ensureMlBackend()

  const classIndexes = new Map(classes.map((cls, index) => [cls.id, index]))
  const trainSamples = samples.filter((sample) => sample.split === 'train')
  const validationSamples = samples.filter((sample) => sample.split === 'val')

  if (classes.length < 2) {
    throw new Error('Add at least two classes before training.')
  }
  if (trainSamples.length === 0) {
    throw new Error('There are no training images. Add images or change the split.')
  }
  if (validationSamples.length === 0) {
    throw new Error('There are no validation images. Add more images or change the split.')
  }

  for (const cls of classes) {
    if (!trainSamples.some((sample) => sample.classId === cls.id)) {
      throw new Error(`The ${cls.name} class needs at least one training image.`)
    }
  }

  const rowsFor = (selectedSamples: SampleImage[], embeddings: Map<string, number[]>): TrainingRow[] =>
    selectedSamples.map((sample) => {
      const targetIndex = classIndexes.get(sample.classId)
      const embedding = embeddings.get(embeddingCacheKey(sample, featureExtractorId))
      if (targetIndex === undefined) {
        throw new Error(`Image "${sample.filename}" belongs to an unknown class.`)
      }
      if (!embedding || embedding.length === 0) {
        throw new Error(`The embedding for "${sample.filename}" is missing. Prepare the images and try again.`)
      }
      return { sample, embedding, targetIndex }
    })

  const selectedSamples = [...trainSamples, ...validationSamples]
  const embeddings = await getCachedEmbeddings(
    selectedSamples.map((sample) => embeddingCacheKey(sample, featureExtractorId)),
  )
  const trainRows = rowsFor(trainSamples, embeddings)
  const validationRows = rowsFor(validationSamples, embeddings)
  const width = trainRows[0].embedding.length

  for (const row of [...trainRows, ...validationRows]) {
    if (row.embedding.length !== width || row.embedding.some((value) => !Number.isFinite(value))) {
      throw new Error('Cached image embeddings are inconsistent. Re-cache the image embeddings and try again.')
    }
  }

  const trainXs = tf.tensor2d(stackRows(trainRows, width), [trainRows.length, width])
  const trainLabels = new Float32Array(trainRows.length * classes.length)
  trainRows.forEach((row, index) => {
    trainLabels[index * classes.length + row.targetIndex] = 1
  })
  const trainYs = tf.tensor2d(trainLabels, [trainRows.length, classes.length])
  const validationXs = tf.tensor2d(stackRows(validationRows, width), [validationRows.length, width])
  const validationLabels = new Float32Array(validationRows.length * classes.length)
  validationRows.forEach((row, index) => {
    validationLabels[index * classes.length + row.targetIndex] = 1
  })
  const validationYs = tf.tensor2d(validationLabels, [validationRows.length, classes.length])
  const allRows = [...trainRows, ...validationRows]
  const allXs = tf.tensor2d(stackRows(allRows, width), [allRows.length, width])

  const model = tf.sequential({
    layers: [
      tf.layers.dense({ inputShape: [width], units: 32, activation: 'relu' }),
      tf.layers.dense({ units: classes.length, activation: 'softmax' }),
    ],
  })

  try {
    callbacks.onModelCreated(model)
    model.compile({
      optimizer: tf.train.adam(params.learningRate),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy'],
    })
    await model.fit(trainXs, trainYs, {
      epochs: params.epochs,
      batchSize: params.batchSize,
      shuffle: true,
      validationData: [validationXs, validationYs],
      callbacks: {
        onEpochEnd: async (epoch) => {
          if (callbacks.shouldStop()) {
            model.stopTraining = true
            return
          }

          const output = model.predict(allXs)
          if (Array.isArray(output)) {
            output.forEach((tensor) => tensor.dispose())
            throw new Error('The classifier returned multiple outputs unexpectedly.')
          }
          let predictionValues: Float32Array
          try {
            predictionValues = Float32Array.from(await output.data())
          } finally {
            output.dispose()
          }

          const probabilities: ProbabilityMap = {}
          allRows.forEach((row, rowIndex) => {
            const rowOffset = rowIndex * classes.length
            const rowProbabilities: Record<string, number> = {}
            classes.forEach((cls, classIndex) => {
              rowProbabilities[cls.id] = predictionValues[rowOffset + classIndex]
            })
            probabilities[row.sample.id] = rowProbabilities
          })
          const trainStats = summarizeSet(
            trainRows,
            predictionValues.slice(0, trainRows.length * classes.length),
            classes.length,
          )
          const validationStats = summarizeSet(
            validationRows,
            predictionValues.slice(trainRows.length * classes.length),
            classes.length,
          )

          await callbacks.onEpoch(
            {
              epoch: epoch + 1,
              trainLoss: Number(trainStats.loss.toFixed(3)),
              valLoss: Number(validationStats.loss.toFixed(3)),
              trainAcc: Number(trainStats.accuracy.toFixed(1)),
              valAcc: Number(validationStats.accuracy.toFixed(1)),
            },
            probabilities,
          )

          if (callbacks.shouldStop()) {
            model.stopTraining = true
          }
        },
      },
    })
    return model
  } catch (error) {
    model.dispose()
    throw error
  } finally {
    trainXs.dispose()
    trainYs.dispose()
    validationXs.dispose()
    validationYs.dispose()
    allXs.dispose()
  }
}

export async function evaluateClassifier(
  model: tf.LayersModel,
  samples: SampleImage[],
  classes: ClassDef[],
  featureExtractorId: FeatureExtractorId = DEFAULT_FEATURE_EXTRACTOR_ID,
): Promise<ProbabilityMap> {
  const testSamples = samples.filter((sample) => sample.split === 'test')
  if (testSamples.length === 0) {
    throw new Error('There are no held-out test images to evaluate.')
  }

  const embeddings = await getCachedEmbeddings(
    testSamples.map((sample) => embeddingCacheKey(sample, featureExtractorId)),
  )
  const testRows = testSamples.map((sample) => {
    const targetIndex = classes.findIndex((cls) => cls.id === sample.classId)
    const embedding = embeddings.get(embeddingCacheKey(sample, featureExtractorId))
    if (targetIndex < 0) {
      throw new Error(`Image "${sample.filename}" belongs to an unknown class.`)
    }
    if (!embedding || embedding.length === 0) {
      throw new Error(`The embedding for "${sample.filename}" is missing. Prepare the images and try again.`)
    }
    return { sample, embedding }
  })

  const width = testRows[0].embedding.length
  for (const row of testRows) {
    if (row.embedding.length !== width || row.embedding.some((value) => !Number.isFinite(value))) {
      throw new Error('Cached test embeddings are inconsistent. Re-cache the image embeddings and try again.')
    }
  }

  const features = new Float32Array(testRows.length * width)
  testRows.forEach((row, index) => features.set(row.embedding, index * width))
  const testXs = tf.tensor2d(features, [testRows.length, width])
  try {
    const output = model.predict(testXs)
    if (Array.isArray(output)) {
      output.forEach((tensor) => tensor.dispose())
      throw new Error('The classifier returned multiple outputs unexpectedly.')
    }

    let predictionValues: Float32Array
    try {
      predictionValues = Float32Array.from(await output.data())
    } finally {
      output.dispose()
    }

    const probabilities: ProbabilityMap = {}
    testRows.forEach((row, rowIndex) => {
      const offset = rowIndex * classes.length
      const rowProbabilities: Record<string, number> = {}
      classes.forEach((cls, classIndex) => {
        rowProbabilities[cls.id] = predictionValues[offset + classIndex]
      })
      probabilities[row.sample.id] = rowProbabilities
    })
    return probabilities
  } finally {
    testXs.dispose()
  }
}

export async function predictEmbedding(
  model: tf.LayersModel,
  embedding: Float32Array,
  classes: ClassDef[],
): Promise<Record<string, number>> {
  if (classes.length < 2) {
    throw new Error('The trained model needs at least two classes to predict.')
  }
  if (embedding.length === 0 || !Array.from(embedding).every(Number.isFinite)) {
    throw new Error('The image embedding is empty or invalid.')
  }

  const features = tf.tensor2d(embedding, [1, embedding.length])
  try {
    const output = model.predict(features)
    if (Array.isArray(output)) {
      output.forEach((tensor) => tensor.dispose())
      throw new Error('The classifier returned multiple outputs unexpectedly.')
    }

    let scores: Float32Array
    try {
      scores = Float32Array.from(await output.data())
    } finally {
      output.dispose()
    }
    if (scores.length !== classes.length) {
      throw new Error('The trained model output does not match the current classes.')
    }

    return Object.fromEntries(classes.map((cls, index) => [cls.id, scores[index]]))
  } finally {
    features.dispose()
  }
}
