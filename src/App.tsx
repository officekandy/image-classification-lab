import { useEffect, useRef, useState } from 'react'
import type { LayersModel } from '@tensorflow/tfjs'
import { CheckScreen } from './components/CheckScreen'
import { CollectScreen } from './components/CollectScreen'
import { TrainScreen } from './components/TrainScreen'
import { TryScreen } from './components/TryScreen'
import { LearningNotes } from './components/LearningNotes'
import { publicAssetUrl } from './publicAssets'
import {
  computeEmbeddingFromDataUrl,
  computeMissingEmbeddings,
  loadEmbeddingModel,
  markCachedFlags,
  removeCachedEmbeddingModel,
} from './embeddings'
import {
  DEFAULT_FEATURE_EXTRACTOR_ID,
  getModelHubEntry,
  isFeatureExtractorId,
  MODEL_HUB_ENTRIES,
} from './modelHub'
import type { ModelAssetStatus } from './modelAssets'
import { flagDuplicates, processImageSource } from './imageUtils'
import {
  applySeededSplit,
  createInitialProbabilities,
  fetchDatasetManifest,
  loadStarterDatasetFromHub,
} from './sampleData'
import { evaluateClassifier, predictEmbedding, trainClassifier } from './mlTraining'
import { parseProjectTransfer, type ProjectTransferData } from './projectTransfer'
import {
  getCachedModelAssetIds,
  loadProjectState,
  saveProjectState,
  type PersistedProject,
} from './storage'
import { createPyTorchCheckpoint } from './torchExport'
import {
  CLASS_PALETTE,
  type ChallengeId,
  type ClassDef,
  type DatasetManifestEntry,
  type EpochMetric,
  type Hyperparams,
  type ProbabilityMap,
  type SampleImage,
  type SampleSplit,
  type StepId,
  type TrainingRun,
  MAX_IMAGES_PER_CLASS,
} from './types'

const STEPS: Array<{ id: StepId; label: string }> = [
  { id: 'collect', label: '1. Collect' },
  { id: 'train', label: '2. Train' },
  { id: 'check', label: '3. Check' },
  { id: 'try', label: '4. Try' },
]

const DEFAULT_PARAMS: Hyperparams = {
  learningRate: 0.001,
  epochs: 20,
  batchSize: 16,
  animSpeed: 'normal',
}

function applyClassPalette(classes: ClassDef[]): ClassDef[] {
  return classes.map((cls, index) => ({
    ...cls,
    ...CLASS_PALETTE[index % CLASS_PALETTE.length],
  }))
}

export default function App() {
  const [step, setStep] = useState<StepId>('collect')
  const [showIemaLogo, setShowIemaLogo] = useState(true)
  const [showLearningLibrary, setShowLearningLibrary] = useState(false)
  const [datasetTitle, setDatasetTitle] = useState('Loading...')
  const [manifest, setManifest] = useState<DatasetManifestEntry[]>([])
  const [classes, setClasses] = useState<ClassDef[]>([])
  const [trainPercent, setTrainPercent] = useState(80)
  const [featureExtractor, setFeatureExtractor] = useState(DEFAULT_FEATURE_EXTRACTOR_ID)
  const [modelAssetStates, setModelAssetStates] = useState<
    Partial<Record<typeof DEFAULT_FEATURE_EXTRACTOR_ID, ModelAssetStatus>>
  >({})
  const [samples, setSamples] = useState<SampleImage[]>([])
  const [isLoadingData, setIsLoadingData] = useState(true)
  const [dataError, setDataError] = useState<string | null>(null)
  const [embeddingProgress, setEmbeddingProgress] = useState<{ done: number; total: number } | null>(null)

  const [params, setParams] = useState<Hyperparams>(DEFAULT_PARAMS)
  const [runHistory, setRunHistory] = useState<TrainingRun[]>([])
  const [completedChallenges, setCompletedChallenges] = useState<ChallengeId[]>([])
  const [probabilities, setProbabilities] = useState<ProbabilityMap>({})
  const [metrics, setMetrics] = useState<EpochMetric[]>([])
  const [testProbabilities, setTestProbabilities] = useState<ProbabilityMap | null>(null)
  const [isTestEvaluating, setIsTestEvaluating] = useState(false)
  const [testEvaluationError, setTestEvaluationError] = useState<string | null>(null)
  const [stage, setStage] = useState<'idle' | 'preparing' | 'training' | 'done'>('idle')
  const [isExportingModel, setIsExportingModel] = useState(false)
  const [prepProgress, setPrepProgress] = useState(0)
  const [currentEpoch, setCurrentEpoch] = useState(0)

  const runActiveRef = useRef(false)
  const trainingRunIdRef = useRef(0)
  const evaluationRunIdRef = useRef(0)
  const activeModelRef = useRef<LayersModel | null>(null)
  const trainedModelRef = useRef<LayersModel | null>(null)

  const persistProject = async (
    overrides: Partial<Omit<PersistedProject, 'id' | 'updatedAt'>> = {},
  ) => {
    await saveProjectState({
      datasetTitle,
      classes,
      samples,
      trainPercent,
      featureExtractor,
      params,
      runHistory,
      completedChallenges,
      ...overrides,
    })
  }

  useEffect(() => {
    return () => {
      runActiveRef.current = false
      trainingRunIdRef.current++
      evaluationRunIdRef.current++
      if (activeModelRef.current) activeModelRef.current.stopTraining = true
      trainedModelRef.current?.dispose()
    }
  }, [])

  const resetTrainingState = (nextSamples: SampleImage[], nextClasses: ClassDef[]) => {
    runActiveRef.current = false
    trainingRunIdRef.current++
    evaluationRunIdRef.current++
    if (activeModelRef.current) activeModelRef.current.stopTraining = true
    activeModelRef.current = null
    trainedModelRef.current?.dispose()
    trainedModelRef.current = null
    setStage('idle')
    setPrepProgress(0)
    setCurrentEpoch(0)
    setMetrics([])
    setTestProbabilities(null)
    setTestEvaluationError(null)
    setIsTestEvaluating(false)
    setProbabilities(createInitialProbabilities(nextSamples, nextClasses))
  }

  const commitDataset = async (
    nextTitle: string,
    nextClasses: ClassDef[],
    nextSamples: SampleImage[],
    nextTrainPct: number,
  ) => {
    const paletteClasses = applyClassPalette(nextClasses)
    const withDups = flagDuplicates(nextSamples)
    const withCache = await markCachedFlags(withDups, featureExtractor)
    setDatasetTitle(nextTitle)
    setClasses(paletteClasses)
    setSamples(withCache)
    setTrainPercent(nextTrainPct)
    resetTrainingState(withCache, paletteClasses)
    await persistProject({
      datasetTitle: nextTitle,
      classes: paletteClasses,
      samples: withCache,
      trainPercent: nextTrainPct,
      featureExtractor,
    })
  }

  useEffect(() => {
    let active = true
    getCachedModelAssetIds()
      .then((cachedAssets) => {
        if (!active) return
        const states: Partial<Record<typeof DEFAULT_FEATURE_EXTRACTOR_ID, ModelAssetStatus>> = {}
        for (const asset of cachedAssets) {
          const entry = MODEL_HUB_ENTRIES.find((model) => model.id === asset.id)
          if (entry && entry.assetVersion === asset.version) {
            states[asset.id] = {
              state: 'ready',
              loadedBytes: entry.assetSizeBytes,
              totalBytes: entry.assetSizeBytes,
            }
          }
        }
        setModelAssetStates((previous) => ({ ...states, ...previous }))
      })
      .catch((err: unknown) => {
        if (active) {
          setDataError(err instanceof Error ? err.message : 'Failed to read cached model weights')
        }
      })
    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    let active = true
    async function init() {
      setIsLoadingData(true)
      setDataError(null)
      try {
        const hub = await fetchDatasetManifest()
        if (!active) return
        setManifest(hub)

        const saved = await loadProjectState()
        if (!active) return

        if (saved && saved.classes.length >= 2) {
          const paletteClasses = applyClassPalette(saved.classes)
          const savedFeatureExtractor = isFeatureExtractorId(saved.featureExtractor)
            ? saved.featureExtractor
            : DEFAULT_FEATURE_EXTRACTOR_ID
          const withCache = await markCachedFlags(saved.samples, savedFeatureExtractor)
          if (!active) return
          setDatasetTitle(saved.datasetTitle)
          setClasses(paletteClasses)
          setSamples(withCache)
          setTrainPercent(saved.trainPercent)
          setFeatureExtractor(savedFeatureExtractor)
          setParams(saved.params ?? DEFAULT_PARAMS)
          setRunHistory(saved.runHistory ?? [])
          setCompletedChallenges(saved.completedChallenges ?? [])
          setProbabilities(createInitialProbabilities(withCache, paletteClasses))
        } else if (hub.length > 0) {
          const loaded = await loadStarterDatasetFromHub(hub[0], 80)
          if (!active) return
          await commitDataset(hub[0].name, loaded.classes, loaded.samples, 80)
        }
      } catch (err) {
        if (active) {
          setDataError(err instanceof Error ? err.message : 'Failed to initialize dataset')
        }
      } finally {
        if (active) setIsLoadingData(false)
      }
    }
    init()
    return () => {
      active = false
    }
  }, [])

  const handleSelectHubDataset = async (entry: DatasetManifestEntry) => {
    setIsLoadingData(true)
    setDataError(null)
    try {
      const loaded = await loadStarterDatasetFromHub(entry, trainPercent)
      await commitDataset(entry.name, loaded.classes, loaded.samples, trainPercent)
    } catch (err) {
      setDataError(err instanceof Error ? err.message : 'Failed to load dataset')
    } finally {
      setIsLoadingData(false)
    }
  }

  const handleStartBlankDataset = async () => {
    const blankClasses: ClassDef[] = [
      { id: 'class-1', name: 'Class 1', color: CLASS_PALETTE[0].color, shape: CLASS_PALETTE[0].shape },
      { id: 'class-2', name: 'Class 2', color: CLASS_PALETTE[1].color, shape: CLASS_PALETTE[1].shape },
    ]
    await commitDataset('Custom dataset', blankClasses, [], trainPercent)
  }

  const handleUploadFolderDataset = async (files: FileList) => {
    setIsLoadingData(true)
    setDataError(null)
    try {
      const imageFiles = Array.from(files).filter((f) => f.type.startsWith('image/'))
      const groups = new Map<string, File[]>()
      for (const file of imageFiles) {
        const parts = (file.webkitRelativePath || file.name).split('/').filter(Boolean)
        const folderName = parts.length >= 2 ? parts[parts.length - 2] : 'Uploaded'
        const list = groups.get(folderName) ?? []
        if (list.length < MAX_IMAGES_PER_CLASS) {
          list.push(file)
        }
        groups.set(folderName, list)
      }

      const entries = Array.from(groups.entries()).slice(0, 5)
      if (entries.length < 2) {
        setDataError('Please select a parent folder containing 2 to 5 class subfolders with images.')
        return
      }

      const nextClasses: ClassDef[] = entries.map(([name], idx) => ({
        id: `custom-${idx + 1}-${Date.now()}`,
        name: name.slice(0, 24),
        color: CLASS_PALETTE[idx % CLASS_PALETTE.length].color,
        shape: CLASS_PALETTE[idx % CLASS_PALETTE.length].shape,
      }))

      const rawSamples: SampleImage[] = []
      for (let cIdx = 0; cIdx < entries.length; cIdx++) {
        const [, clsFiles] = entries[cIdx]
        const clsId = nextClasses[cIdx].id
        for (let i = 0; i < clsFiles.length; i++) {
          const f = clsFiles[i]
          const { dataUrl, hash } = await processImageSource(f)
          rawSamples.push({
            id: `${clsId}-${i}-${Date.now()}`,
            filename: f.name,
            classId: clsId,
            split: 'train',
            dataUrl,
            hash,
          })
        }
      }

      const splitSamples = applySeededSplit(rawSamples, trainPercent)
      const rootFolder = imageFiles[0]?.webkitRelativePath?.split('/')[0] || 'Uploaded dataset'
      await commitDataset(rootFolder, nextClasses, splitSamples, trainPercent)
    } catch (err) {
      setDataError(err instanceof Error ? err.message : 'Failed to process uploaded folder')
    } finally {
      setIsLoadingData(false)
    }
  }

  const handleUploadClassImages = async (classId: string, files: FileList) => {
    setIsLoadingData(true)
    setDataError(null)
    try {
      const existingInClass = samples.filter((s) => s.classId === classId).length
      const remaining = Math.max(0, MAX_IMAGES_PER_CLASS - existingInClass)
      const imageFiles = Array.from(files)
        .filter((f) => f.type.startsWith('image/'))
        .slice(0, remaining)

      const added: SampleImage[] = []
      for (let i = 0; i < imageFiles.length; i++) {
        const f = imageFiles[i]
        const { dataUrl, hash } = await processImageSource(f)
        added.push({
          id: `${classId}-up-${Date.now()}-${i}`,
          filename: f.name,
          classId,
          split: 'train',
          dataUrl,
          hash,
        })
      }

      const merged = applySeededSplit([...samples, ...added], trainPercent)
      await commitDataset(datasetTitle, classes, merged, trainPercent)
    } catch (err) {
      setDataError(err instanceof Error ? err.message : 'Failed to upload images')
    } finally {
      setIsLoadingData(false)
    }
  }

  const handleAddClass = async (name: string) => {
    if (classes.length >= 5) return
    const usedColors = new Set(classes.map((c) => c.color))
    const paletteItem = CLASS_PALETTE.find((p) => !usedColors.has(p.color)) ?? CLASS_PALETTE[classes.length % 5]
    const nextClasses: ClassDef[] = [
      ...classes,
      {
        id: `cls-${Date.now()}`,
        name,
        color: paletteItem.color,
        shape: paletteItem.shape,
      },
    ]
    await commitDataset(datasetTitle, nextClasses, samples, trainPercent)
  }

  const handleRenameClass = async (classId: string, name: string) => {
    const nextClasses = classes.map((c) => (c.id === classId ? { ...c, name } : c))
    await commitDataset(datasetTitle, nextClasses, samples, trainPercent)
  }

  const handleRemoveClass = async (classId: string) => {
    if (classes.length <= 2) return
    const nextClasses = classes.filter((c) => c.id !== classId)
    const nextSamples = samples.filter((s) => s.classId !== classId)
    await commitDataset(datasetTitle, nextClasses, nextSamples, trainPercent)
  }

  const handleDeleteSample = async (sampleId: string) => {
    const nextSamples = samples.filter((s) => s.id !== sampleId)
    await commitDataset(datasetTitle, classes, nextSamples, trainPercent)
  }

  const handleTrainPercentChange = async (pct: number) => {
    const next = applySeededSplit(samples, pct)
    await commitDataset(datasetTitle, classes, next, pct)
  }

  const handleMoveSample = async (sampleId: string, targetClassId: string, targetSplit?: SampleSplit) => {
    const next = samples.map((s) => {
      if (s.id !== sampleId) return s
      return {
        ...s,
        classId: targetClassId,
        split: targetSplit ?? s.split,
      }
    })
    await commitDataset(datasetTitle, classes, next, trainPercent)
  }

  const handleComputeEmbeddings = async () => {
    setDataError(null)
    setEmbeddingProgress({ done: 0, total: samples.length })
    try {
      const res = await computeMissingEmbeddings(
        samples,
        featureExtractor,
        (done, total) => setEmbeddingProgress({ done, total }),
      )
      setSamples(res.samples)
      await persistProject({ samples: res.samples })
    } catch (err) {
      setDataError(err instanceof Error ? err.message : 'Failed to compute embeddings')
    } finally {
      setEmbeddingProgress(null)
    }
  }

  const handleStartTraining = async () => {
    const runId = ++trainingRunIdRef.current
    evaluationRunIdRef.current++
    runActiveRef.current = true
    setStage('preparing')
    setPrepProgress(0)
    setCurrentEpoch(0)
    setMetrics([])
    setTestProbabilities(null)
    setTestEvaluationError(null)
    setIsTestEvaluating(false)
    setProbabilities(createInitialProbabilities(samples, classes))
    setDataError(null)
    trainedModelRef.current?.dispose()
    trainedModelRef.current = null

    const stepDelay =
      params.animSpeed === 'slow' ? 380 : params.animSpeed === 'fast' ? 95 : 210

    let completedEpochs = 0
    let runMetrics: EpochMetric[] = []
    let candidateModel: LayersModel | null = null
    try {
      const selectedModelEntry = getModelHubEntry(featureExtractor)
      try {
        await loadEmbeddingModel(featureExtractor, (loadedBytes, totalBytes) => {
          if (runId !== trainingRunIdRef.current) return
          setModelAssetStates((previous) => ({
            ...previous,
            [featureExtractor]: {
              state: 'downloading',
              loadedBytes,
              totalBytes,
            },
          }))
        })
      } catch (err) {
        setModelAssetStates((previous) => ({
          ...previous,
          [featureExtractor]: {
            state: 'error',
            loadedBytes: 0,
            totalBytes: selectedModelEntry.assetSizeBytes,
            error: err instanceof Error ? err.message : 'Failed to load model weights',
          },
        }))
        throw err
      }
      setModelAssetStates((previous) => ({
        ...previous,
        [featureExtractor]: {
          state: 'ready',
          loadedBytes: selectedModelEntry.assetSizeBytes,
          totalBytes: selectedModelEntry.assetSizeBytes,
        },
      }))
      if (!runActiveRef.current || runId !== trainingRunIdRef.current) {
        if (runId === trainingRunIdRef.current) setStage(completedEpochs > 0 ? 'done' : 'idle')
        return
      }

      const prepared = await computeMissingEmbeddings(
        samples,
        featureExtractor,
        (done, total) => {
          if (runId !== trainingRunIdRef.current) return
          setPrepProgress(total === 0 ? 100 : Math.round((done / total) * 100))
        },
        () => !runActiveRef.current || runId !== trainingRunIdRef.current,
      )
      if (!runActiveRef.current || runId !== trainingRunIdRef.current) {
        if (runId === trainingRunIdRef.current) setStage(completedEpochs > 0 ? 'done' : 'idle')
        return
      }

      setSamples(prepared.samples)
      await persistProject({ samples: prepared.samples })
      if (!runActiveRef.current || runId !== trainingRunIdRef.current) {
        if (runId === trainingRunIdRef.current) setStage(completedEpochs > 0 ? 'done' : 'idle')
        return
      }

      setStage('training')
      candidateModel = await trainClassifier(prepared.samples, classes, params, {
        shouldStop: () => !runActiveRef.current || runId !== trainingRunIdRef.current,
        onModelCreated: (nextModel) => {
          activeModelRef.current = nextModel
        },
        onEpoch: async (metric, nextProbabilities) => {
          if (!runActiveRef.current || runId !== trainingRunIdRef.current) return
          completedEpochs = metric.epoch
          runMetrics = [...runMetrics, metric]
          setCurrentEpoch(metric.epoch)
          setProbabilities(nextProbabilities)
          setMetrics((prev) => [...prev, metric])
          await new Promise<void>((resolve) => window.setTimeout(resolve, stepDelay))
        },
      }, featureExtractor)

      if (runId !== trainingRunIdRef.current) {
        candidateModel.dispose()
        candidateModel = null
        return
      }
      if (completedEpochs > 0) {
        const run: TrainingRun = {
          id: `run-${Date.now()}`,
          completedAt: Date.now(),
          datasetTitle,
          classNames: classes.map((cls) => cls.name),
          params,
          metrics: runMetrics,
          stoppedEarly: completedEpochs < params.epochs,
          featureExtractor,
        }
        const nextRunHistory = [run, ...runHistory].slice(0, 10)
        await persistProject({ samples: prepared.samples, runHistory: nextRunHistory })
        if (runId !== trainingRunIdRef.current) {
          candidateModel.dispose()
          candidateModel = null
          return
        }
        setRunHistory(nextRunHistory)
        trainedModelRef.current = candidateModel
        candidateModel = null
      } else {
        candidateModel.dispose()
        candidateModel = null
      }
      runActiveRef.current = false
      activeModelRef.current = null
      setStage(completedEpochs > 0 ? 'done' : 'idle')
    } catch (err) {
      candidateModel?.dispose()
      if (runId === trainingRunIdRef.current) {
        runActiveRef.current = false
        activeModelRef.current = null
        setCurrentEpoch(0)
        setMetrics([])
        setProbabilities(createInitialProbabilities(samples, classes))
        setStage('idle')
        setDataError(err instanceof Error ? err.message : 'Training failed')
      }
    } finally {
      if (runId === trainingRunIdRef.current && !runActiveRef.current) {
        activeModelRef.current = null
      }
    }
  }

  const handleStopTraining = () => {
    runActiveRef.current = false
    if (activeModelRef.current) activeModelRef.current.stopTraining = true
  }

  const handleResetTraining = () => {
    resetTrainingState(samples, classes)
  }

  const handleEvaluateTestSet = async () => {
    const model = trainedModelRef.current
    if (!model) {
      setTestEvaluationError('Train a model before evaluating the test set.')
      return
    }

    const evaluationId = ++evaluationRunIdRef.current
    const isCurrentEvaluation = () =>
      evaluationId === evaluationRunIdRef.current && trainedModelRef.current === model
    setIsTestEvaluating(true)
    setTestEvaluationError(null)
    setTestProbabilities(null)

    try {
      const testSamples = samples.filter((sample) => sample.split === 'test')
      const prepared = await computeMissingEmbeddings(
        testSamples,
        featureExtractor,
        () => {},
        () => !isCurrentEvaluation(),
      )
      if (!isCurrentEvaluation()) return

      const preparedById = new Map(prepared.samples.map((sample) => [sample.id, sample]))
      const updatedSamples = samples.map((sample) => preparedById.get(sample.id) ?? sample)
      setSamples(updatedSamples)
      await persistProject({ samples: updatedSamples })
      if (!isCurrentEvaluation()) return

      const result = await evaluateClassifier(model, updatedSamples, classes, featureExtractor)
      if (isCurrentEvaluation()) setTestProbabilities(result)
    } catch (err) {
      if (isCurrentEvaluation()) {
        setTestEvaluationError(err instanceof Error ? err.message : 'Test-set evaluation failed')
      }
    } finally {
      if (evaluationId === evaluationRunIdRef.current) setIsTestEvaluating(false)
    }
  }

  const handleTryPrediction = async (dataUrl: string): Promise<Record<string, number>> => {
    const model = trainedModelRef.current
    if (!model) {
      throw new Error('Train a model before making predictions.')
    }

    const embedding = await computeEmbeddingFromDataUrl(dataUrl, featureExtractor)
    if (trainedModelRef.current !== model) {
      throw new Error('The model changed while preparing this image. Try the prediction again.')
    }
    return predictEmbedding(model, embedding, classes)
  }

  const handleParamsChange = async (nextParams: Hyperparams) => {
    setParams(nextParams)
    try {
      await persistProject({ params: nextParams })
    } catch (err) {
      setDataError(err instanceof Error ? err.message : 'Failed to save training settings')
    }

  }

  const handleFeatureExtractorChange = async (nextFeatureExtractor: typeof featureExtractor) => {
    if (nextFeatureExtractor === featureExtractor) return
    resetTrainingState(samples, classes)
    setFeatureExtractor(nextFeatureExtractor)
    try {
      const withCache = await markCachedFlags(samples, nextFeatureExtractor)
      setSamples(withCache)
      await persistProject({
        featureExtractor: nextFeatureExtractor,
        samples: withCache,
      })
    } catch (err) {
      setDataError(err instanceof Error ? err.message : 'Failed to save model selection')
    }
  }

  const handleDownloadModel = async (id: typeof featureExtractor) => {
    const entry = getModelHubEntry(id)
    setModelAssetStates((previous) => ({
      ...previous,
      [id]: {
        state: 'downloading',
        loadedBytes: 0,
        totalBytes: entry.assetSizeBytes,
      },
    }))
    try {
      await loadEmbeddingModel(id, (loadedBytes, totalBytes) => {
        setModelAssetStates((previous) => ({
          ...previous,
          [id]: { state: 'downloading', loadedBytes, totalBytes },
        }))
      })
      setModelAssetStates((previous) => ({
        ...previous,
        [id]: {
          state: 'ready',
          loadedBytes: entry.assetSizeBytes,
          totalBytes: entry.assetSizeBytes,
        },
      }))
    } catch (err) {
      setModelAssetStates((previous) => ({
        ...previous,
        [id]: {
          state: 'error',
          loadedBytes: 0,
          totalBytes: entry.assetSizeBytes,
          error: err instanceof Error ? err.message : 'Failed to download model weights',
        },
      }))
    }
  }

  const handleRemoveModel = async (id: typeof featureExtractor) => {
    setModelAssetStates((previous) => ({
      ...previous,
      [id]: {
        state: 'removing',
        loadedBytes: previous[id]?.loadedBytes ?? 0,
        totalBytes: previous[id]?.totalBytes ?? 0,
      },
    }))
    try {
      await removeCachedEmbeddingModel(id)
      setModelAssetStates((previous) => ({
        ...previous,
        [id]: {
          state: 'not-downloaded',
          loadedBytes: 0,
          totalBytes: getModelHubEntry(id).assetSizeBytes,
        },
      }))
    } catch (err) {
      setModelAssetStates((previous) => ({
        ...previous,
        [id]: {
          state: 'error',
          loadedBytes: 0,
          totalBytes: getModelHubEntry(id).assetSizeBytes,
          error: err instanceof Error ? err.message : 'Failed to remove cached model weights',
        },
      }))
    }
  }

  const handleCompleteChallenge = async (challengeId: ChallengeId) => {
    if (completedChallenges.includes(challengeId)) return
    const nextChallenges = [...completedChallenges, challengeId]
    setCompletedChallenges(nextChallenges)
    try {
      await persistProject({ completedChallenges: nextChallenges })
    } catch (err) {
      setDataError(err instanceof Error ? err.message : 'Failed to save challenge progress')
    }
  }

  const handleExportProject = () => {
    setDataError(null)
    try {
      const transfer: ProjectTransferData = {
        format: 'image-recognition-lab-project',
        version: 1,
        exportedAt: Date.now(),
        datasetTitle,
        classes,
        samples,
        trainPercent,
        featureExtractor,
        params,
        runHistory,
        completedChallenges,
      }
      const blob = new Blob([JSON.stringify(transfer)], { type: 'application/json' })
      const url = URL.createObjectURL(blob)
      const link = document.createElement('a')
      const safeName = datasetTitle.replace(/[^a-z0-9-_]+/gi, '-').replace(/^-|-$/g, '') || 'image-lab'
      link.href = url
      link.download = `${safeName}.image-lab.json`
      document.body.append(link)
      link.click()
      link.remove()
      window.setTimeout(() => URL.revokeObjectURL(url), 1000)
    } catch (err) {
      setDataError(err instanceof Error ? err.message : 'Failed to export project')
    }
  }

  const handleExportTrainedModel = async () => {
    if (isExportingModel) return
    const model = trainedModelRef.current
    if (!model || !hasTrained) {
      setDataError('Train a model before exporting its PyTorch checkpoint.')
      return
    }
    if (!getModelHubEntry(featureExtractor).supportsPyTorchExport) {
      setDataError('PyTorch checkpoint export is not yet validated for this feature extractor.')
      return
    }

    setDataError(null)
    setIsExportingModel(true)
    try {
      const checkpoint = await createPyTorchCheckpoint(model, classes, featureExtractor)
      const url = URL.createObjectURL(checkpoint)
      const link = document.createElement('a')
      const safeName = datasetTitle.replace(/[^a-z0-9-_]+/gi, '-').replace(/^-|-$/g, '') || 'image-lab'
      link.href = url
      link.download = `${safeName}.pt`
      document.body.append(link)
      link.click()
      link.remove()
      window.setTimeout(() => URL.revokeObjectURL(url), 1000)
    } catch (err) {
      setDataError(err instanceof Error ? err.message : 'Failed to export PyTorch checkpoint')
    } finally {
      setIsExportingModel(false)
    }
  }

  const handleImportProject = async (file: File) => {
    setIsLoadingData(true)
    setDataError(null)
    try {
      if (file.size > 100 * 1024 * 1024) {
        throw new Error('Project files must be smaller than 100 MB.')
      }
      const imported = parseProjectTransfer(await file.text())
      const verifiedSamples: SampleImage[] = []
      for (const sample of imported.samples) {
        const processed = await processImageSource(sample.dataUrl)
        verifiedSamples.push({ ...sample, ...processed })
      }
      const importedSamples = await markCachedFlags(
        flagDuplicates(verifiedSamples),
        imported.featureExtractor,
      )
      const paletteClasses = applyClassPalette(imported.classes)
      setDatasetTitle(imported.datasetTitle)
      setClasses(paletteClasses)
      setSamples(importedSamples)
      setTrainPercent(imported.trainPercent)
      setFeatureExtractor(imported.featureExtractor)
      setParams(imported.params)
      setRunHistory(imported.runHistory)
      setCompletedChallenges(imported.completedChallenges)
      resetTrainingState(importedSamples, paletteClasses)
      await saveProjectState({
        datasetTitle: imported.datasetTitle,
        classes: paletteClasses,
        samples: importedSamples,
        trainPercent: imported.trainPercent,
        featureExtractor: imported.featureExtractor,
        params: imported.params,
        runHistory: imported.runHistory,
        completedChallenges: imported.completedChallenges,
      })
      setStep('collect')
    } catch (err) {
      setDataError(err instanceof Error ? err.message : 'Failed to import project')
    } finally {
      setIsLoadingData(false)
    }
  }

  const hasTrained = stage === 'done' && metrics.length > 0 && trainedModelRef.current !== null

  return (
    <div className="app-shell">
      <header className="top-nav">
        <div className="brand">
          <span className="brand-title">Image classification lab</span>
          {showIemaLogo ? (
            <img
              src={publicAssetUrl('IEMA Logo trademarked.jpg')}
              alt="IEMA logo"
              className="company-logo"
              onError={() => setShowIemaLogo(false)}
            />
          ) : (
            <span className="company-wordmark">IEMA</span>
          )}
        </div>
      </header>

      <div className="app-layout">
        <aside className="workbench-sidebar">
          <p className="sidebar-label">Workbench</p>
          <nav className="step-nav" aria-label="Lab steps">
            {STEPS.map((s) => {
              const isCurrent = !showLearningLibrary && step === s.id
              return (
                <button
                  key={s.id}
                  type="button"
                  aria-current={isCurrent ? 'step' : undefined}
                  className={isCurrent ? 'step-pill active' : 'step-pill'}
                  onClick={() => {
                    setStep(s.id)
                    setShowLearningLibrary(false)
                  }}
                >
                  {s.label}
                </button>
              )
            })}
          </nav>
          <div className="sidebar-separator" />
          <button
            type="button"
            className={showLearningLibrary ? 'step-pill active' : 'step-pill'}
            aria-current={showLearningLibrary ? 'page' : undefined}
            onClick={() => setShowLearningLibrary(true)}
          >
            Learning library
          </button>
        </aside>

        <main className="main-content">
          {dataError && (
            <div className="notice warn" role="alert" style={{ marginBottom: 14 }}>
              {dataError}
            </div>
          )}

          {showLearningLibrary ? (
            <LearningNotes />
          ) : (
            <>
              {step === 'collect' && (
                <CollectScreen
                  datasetTitle={datasetTitle}
                  manifest={manifest}
                  classes={classes}
                  samples={samples}
                  trainPercent={trainPercent}
                  isLoadingData={isLoadingData}
                  embeddingProgress={embeddingProgress}
                  onSelectHubDataset={handleSelectHubDataset}
                  onStartBlankDataset={handleStartBlankDataset}
                  onUploadFolderDataset={handleUploadFolderDataset}
                  onUploadClassImages={handleUploadClassImages}
                  onAddClass={handleAddClass}
                  onRenameClass={handleRenameClass}
                  onRemoveClass={handleRemoveClass}
                  onDeleteSample={handleDeleteSample}
                  onTrainPercentChange={handleTrainPercentChange}
                  onMoveSample={handleMoveSample}
                  onComputeEmbeddings={handleComputeEmbeddings}
                  onExportProject={handleExportProject}
                  onImportProject={handleImportProject}
                  onProceed={() => setStep('train')}
                />
              )}

              {step === 'train' && (
                <TrainScreen
                  classes={classes}
                  samples={samples}
                  featureExtractor={featureExtractor}
                  onFeatureExtractorChange={handleFeatureExtractorChange}
                  modelAssetStates={modelAssetStates}
                  onDownloadModel={handleDownloadModel}
                  onRemoveModel={handleRemoveModel}
                  isExportingModel={isExportingModel}
                  params={params}
                  onParamsChange={handleParamsChange}
                  probabilities={probabilities}
                  metrics={metrics}
                  stage={stage}
                  prepProgress={prepProgress}
                  currentEpoch={currentEpoch}
                  runHistory={runHistory}
                  completedChallenges={completedChallenges}
                  hasTrained={hasTrained}
                  canExportModel={getModelHubEntry(featureExtractor).supportsPyTorchExport}
                  onExportModel={handleExportTrainedModel}
                  settingsNudge={(() => {
                    const previousRun = runHistory.find(
                      (run) =>
                        run.datasetTitle === datasetTitle &&
                        run.featureExtractor === featureExtractor,
                    )
                    if (!previousRun) return false
                    const changedSettings = [
                      params.learningRate !== previousRun.params.learningRate,
                      params.epochs !== previousRun.params.epochs,
                      params.batchSize !== previousRun.params.batchSize,
                    ].filter(Boolean).length
                    return changedSettings >= 2
                  })()}
                  onStart={handleStartTraining}
                  onStop={handleStopTraining}
                  onReset={handleResetTraining}
                  onGoToCheck={() => setStep('check')}
                  onGoToCollect={() => setStep('collect')}
                  onGoToTry={() => setStep('try')}
                  onCompleteChallenge={handleCompleteChallenge}
                />
              )}

              {step === 'check' && (
                <CheckScreen
                  classes={classes}
                  samples={samples}
                  probabilities={testProbabilities ?? {}}
                  hasTrained={hasTrained}
                  isEvaluated={testProbabilities !== null}
                  isEvaluating={isTestEvaluating}
                  evaluationError={testEvaluationError}
                  onEvaluate={handleEvaluateTestSet}
                  onBackToTrain={() => setStep('train')}
                  onGoToTry={() => setStep('try')}
                />
              )}

              {step === 'try' && (
                <TryScreen
                  classes={classes}
                  hasTrained={hasTrained}
                  onPredict={handleTryPrediction}
                  onBackToTrain={() => setStep('train')}
                />
              )}
            </>
          )}
        </main>
      </div>
    </div>
  )
}
