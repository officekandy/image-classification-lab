import { useMemo, useState } from 'react'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type {
  AnimSpeed,
  BatchSizeOption,
  ChallengeId,
  ClassDef,
  EpochMetric,
  FeatureExtractorId,
  Hyperparams,
  LearningRateOption,
  ProbabilityMap,
  SampleImage,
  TrainingRun,
} from '../types'
import { getFeatureExtractorLabel } from '../modelHub'
import type { ModelAssetStatus } from '../modelAssets'
import { ModelHub } from './ModelHub'
import { SortingMap } from './SortingMap'

const LR_OPTIONS: LearningRateOption[] = [0.0001, 0.001, 0.01, 0.1]
const BATCH_OPTIONS: BatchSizeOption[] = [4, 8, 16, 32]

const CHALLENGES: Array<{
  id: ChallengeId
  title: string
  task: string
  completion: string
  destination: 'collect' | 'try' | 'train'
}> = [
  {
    id: 'background-bias',
    title: 'Background bias',
    task: 'Collect examples where the same kind of object appears in different settings. Check whether mistakes follow the object or its background.',
    completion: 'Mark complete after comparing examples with different backgrounds.',
    destination: 'collect',
  },
  {
    id: 'class-imbalance',
    title: 'Class imbalance',
    task: 'Make one class have at least twice as many images as another. Notice the warning, then inspect which class the model tends to predict.',
    completion: 'Mark complete after checking the class counts and model mistakes.',
    destination: 'collect',
  },
  {
    id: 'too-many-epochs',
    title: 'Too many epochs',
    task: 'Try 80 or more epochs. Compare training and validation curves for signs that training keeps improving while validation stalls or worsens.',
    completion: 'Mark complete after reading both curves.',
    destination: 'train',
  },
]

function LearningTip({ id, label, text }: { id: string; label: string; text: string }) {
  return (
    <span className="learning-tip">
      <button
        type="button"
        className="learning-tip-trigger"
        aria-label={`Learn about ${label}`}
        aria-describedby={id}
      >
        ?
      </button>
      <span className="learning-tip-text" id={id} role="tooltip">
        {text}
      </span>
    </span>
  )
}
function lrEffect(lr: LearningRateOption): string {
  switch (lr) {
    case 0.0001:
      return 'Very small steps: steady progress, may need more epochs.'
    case 0.001:
      return 'Balanced default: smooth convergence for most datasets.'
    case 0.01:
      return 'Larger steps: learns quickly, can wobble near the end.'
    case 0.1:
      return 'Aggressive steps: often overshoots and bounces between zones.'
  }
}

function epochsEffect(epochs: number): string {
  if (epochs < 15) return 'Short run: quick check, may stop before classes separate.'
  if (epochs <= 40) return 'Moderate run: enough time for clear patterns to settle.'
  return 'Long run: watch validation loss in case the model overfits.'
}

function batchEffect(batchSize: BatchSizeOption): string {
  switch (batchSize) {
    case 4:
      return 'Frequent noisy updates: explores more, slower per epoch.'
    case 8:
      return 'Small batches: lively updates with moderate noise.'
    case 16:
      return 'Balanced default: steady updates and fast epochs.'
    case 32:
      return 'Large batches: very smooth updates, fewer steps per epoch.'
  }
}

function getTrainingRunFeatureExtractorId(run: TrainingRun): FeatureExtractorId {
  return run.featureExtractor ?? 'mobilenet_v1_025_224'
}

interface TrainScreenProps {
  classes: ClassDef[]
  samples: SampleImage[]
  featureExtractor: FeatureExtractorId
  onFeatureExtractorChange: (id: FeatureExtractorId) => void
  modelAssetStates: Partial<Record<FeatureExtractorId, ModelAssetStatus>>
  onDownloadModel: (id: FeatureExtractorId) => void
  onRemoveModel: (id: FeatureExtractorId) => void
  params: Hyperparams
  onParamsChange: (next: Hyperparams) => void
  probabilities: ProbabilityMap
  metrics: EpochMetric[]
  stage: 'idle' | 'preparing' | 'training' | 'done'
  prepProgress: number
  currentEpoch: number
  runHistory: TrainingRun[]
  completedChallenges: ChallengeId[]
  hasTrained: boolean
  canExportModel: boolean
  onExportModel: () => void
  isExportingModel: boolean
  settingsNudge: boolean
  onStart: () => void
  onStop: () => void
  onReset: () => void
  onGoToCheck: () => void
  onGoToCollect: () => void
  onGoToTry: () => void
  onCompleteChallenge: (id: ChallengeId) => void
}

export function TrainScreen({
  classes,
  samples,
  featureExtractor,
  onFeatureExtractorChange,
  modelAssetStates,
  onDownloadModel,
  onRemoveModel,
  params,
  onParamsChange,
  probabilities,
  metrics,
  stage,
  prepProgress,
  currentEpoch,
  runHistory,
  completedChallenges,
  hasTrained,
  canExportModel,
  onExportModel,
  isExportingModel,
  settingsNudge,
  onStart,
  onStop,
  onReset,
  onGoToCheck,
  onGoToCollect,
  onGoToTry,
  onCompleteChallenge,
}: TrainScreenProps) {
  const [firstRunId, setFirstRunId] = useState('')
  const [secondRunId, setSecondRunId] = useState('')
  const isRunning = stage === 'preparing' || stage === 'training'
  const lrIndex = LR_OPTIONS.indexOf(params.learningRate)
  const batchIndex = BATCH_OPTIONS.indexOf(params.batchSize)

  const epochPct = Math.round((currentEpoch / params.epochs) * 100)
  const firstRun = runHistory.find((run) => run.id === firstRunId) ?? runHistory[0]
  const availableSecondRuns = runHistory.filter((run) => run.id !== firstRun?.id)
  const secondRun =
    availableSecondRuns.find((run) => run.id === secondRunId) ?? availableSecondRuns[0]
  const comparisonMetrics = useMemo(() => {
    const epochCount = Math.max(firstRun?.metrics.length ?? 0, secondRun?.metrics.length ?? 0)
    return Array.from({ length: epochCount }, (_, index) => ({
      epoch: index + 1,
      firstValAcc: firstRun?.metrics[index]?.valAcc,
      secondValAcc: secondRun?.metrics[index]?.valAcc,
      firstValLoss: firstRun?.metrics[index]?.valLoss,
      secondValLoss: secondRun?.metrics[index]?.valLoss,
    }))
  }, [firstRun, secondRun])

  const goToChallenge = (destination: 'collect' | 'try' | 'train') => {
    if (destination === 'collect') onGoToCollect()
    if (destination === 'try') onGoToTry()
  }

  return (
    <div className="screen-stack">
      <div className="screen-bar">
        <div>
          <h1>Train and watch the sorting map</h1>
          <p className="subtitle">
            Adjust learning settings, start training, and watch how confidence moves each image.
          </p>
        </div>

        <div className="bar-actions">
          {hasTrained && canExportModel && !isRunning && (
            <button
              type="button"
              className="secondary-btn"
              disabled={isExportingModel}
              onClick={onExportModel}
            >
              {isExportingModel ? 'Preparing PyTorch checkpoint…' : 'Export PyTorch (.pt)'}
            </button>
          )}
          {metrics.length > 0 && !isRunning && (
            <button type="button" className="secondary-btn" onClick={onGoToCheck}>
              Check on test set
            </button>
          )}
          {!isRunning ? (
            <button
              type="button"
              className="primary-btn"
              disabled={isExportingModel}
              onClick={onStart}
            >
              {metrics.length > 0 ? 'Train again' : 'Start training'}
            </button>
          ) : (
            <button type="button" className="danger-btn" onClick={onStop}>
              Stop training
            </button>
          )}
        </div>
      </div>

      {settingsNudge && !isRunning && (
        <div className="notice info" role="note">
          Several settings differ from your last run. Change one at a time to see what caused the results to move.
        </div>
      )}

      <ModelHub
        selectedId={featureExtractor}
        disabled={isRunning || isExportingModel}
        assetStates={modelAssetStates}
        onSelect={onFeatureExtractorChange}
        onDownload={onDownloadModel}
        onRemove={onRemoveModel}
      />

      <div className="train-main-grid">
        <SortingMap
          classes={classes}
          samples={samples}
          probabilities={probabilities}
          epoch={currentEpoch}
          totalEpochs={params.epochs}
          isTraining={isRunning}
        />

        <aside className="panel train-controls-panel" aria-label="Training settings and progress">
          <h2>Training settings</h2>

          <div className="slider-group">
            <div className="slider-head">
              <label htmlFor="lr-slider">Learning rate</label>
              <strong>{params.learningRate}</strong>
              <LearningTip
                id="learning-rate-tip"
                label="learning rate"
                text="This controls how big each learning step is. Large steps can learn quickly but may overshoot."
              />
            </div>
            <input
              id="lr-slider"
              type="range"
              min={0}
              max={LR_OPTIONS.length - 1}
              step={1}
              value={lrIndex >= 0 ? lrIndex : 1}
              disabled={isRunning || isExportingModel}
              onChange={(e) =>
                onParamsChange({
                  ...params,
                  learningRate: LR_OPTIONS[Number(e.target.value)],
                })
              }
            />
            <div className="slider-effect">{lrEffect(params.learningRate)}</div>
          </div>

          <div className="slider-group">
            <div className="slider-head">
              <label htmlFor="epochs-slider">Epochs</label>
              <strong>{params.epochs}</strong>
              <LearningTip
                id="epochs-tip"
                label="epochs"
                text="One epoch is one pass through the training images. More passes can help, but too many can make the model memorize."
              />
            </div>
            <input
              id="epochs-slider"
              type="range"
              min={5}
              max={100}
              step={5}
              value={params.epochs}
              disabled={isRunning || isExportingModel}
              onChange={(e) =>
                onParamsChange({
                  ...params,
                  epochs: Number(e.target.value),
                })
              }
            />
            <div className="slider-effect">{epochsEffect(params.epochs)}</div>
          </div>

          <div className="slider-group">
            <div className="slider-head">
              <label htmlFor="batch-slider">Batch size</label>
              <strong>{params.batchSize}</strong>
              <LearningTip
                id="batch-size-tip"
                label="batch size"
                text="This is how many training images the model looks at before updating its weights."
              />
            </div>
            <input
              id="batch-slider"
              type="range"
              min={0}
              max={BATCH_OPTIONS.length - 1}
              step={1}
              value={batchIndex >= 0 ? batchIndex : 2}
              disabled={isRunning || isExportingModel}
              onChange={(e) =>
                onParamsChange({
                  ...params,
                  batchSize: BATCH_OPTIONS[Number(e.target.value)],
                })
              }
            />
            <div className="slider-effect">{batchEffect(params.batchSize)}</div>
          </div>

          <div className="slider-group">
            <div className="slider-head">
              <label htmlFor="speed-select">Animation speed</label>
              <LearningTip
                id="animation-speed-tip"
                label="animation speed"
                text="This changes how long the app pauses between epoch updates. It does not change how the model learns."
              />
            </div>
            <select
              id="speed-select"
              value={params.animSpeed}
              disabled={isRunning || isExportingModel}
              onChange={(e) =>
                onParamsChange({
                  ...params,
                  animSpeed: e.target.value as AnimSpeed,
                })
              }
            >
              <option value="slow">Slow (watch every epoch)</option>
              <option value="normal">Normal</option>
              <option value="fast">Fast</option>
            </select>
            <div className="slider-effect">Slows down epoch playback so movements are easy to follow.</div>
          </div>

          <div className="progress-box" role="status" aria-live="polite">
            <div className="progress-stage-row">
              <span>1. Preparing images</span>
              <span>{stage === 'idle' ? 'Waiting' : stage === 'preparing' ? `${prepProgress}%` : 'Done'}</span>
            </div>
            <div className="progress-track">
              <div
                className="progress-fill"
                style={{ width: `${stage === 'idle' ? 0 : stage === 'preparing' ? prepProgress : 100}%` }}
              />
            </div>

            <div className="progress-stage-row" style={{ marginTop: 10 }}>
              <span>2. Training epochs</span>
              <span>{currentEpoch} / {params.epochs}</span>
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${epochPct}%` }} />
            </div>
          </div>

          <div className="controls-footer">
            <button
              type="button"
              className="secondary-btn"
              disabled={isRunning || isExportingModel || (currentEpoch === 0 && metrics.length === 0)}
              onClick={onReset}
            >
              Reset
            </button>
          </div>
        </aside>
      </div>

      <section className="curves-grid" aria-label="Training curves">
        <div className="panel chart-panel">
          <h2>Loss over epochs</h2>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height={200}>
              <LineChart data={metrics}>
                <CartesianGrid strokeDasharray="3 3" stroke="#d8e1e5" />
                <XAxis dataKey="epoch" tick={{ fontSize: 12 }} />
                <YAxis tick={{ fontSize: 12 }} domain={[0, 'auto']} />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="trainLoss" name="Train loss" stroke="#1F5AE0" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="valLoss" name="Validation loss" stroke="#D1495B" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel chart-panel">
          <h2>Accuracy over epochs (%)</h2>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height={200}>
              <LineChart data={metrics}>
                <CartesianGrid strokeDasharray="3 3" stroke="#d8e1e5" />
                <XAxis dataKey="epoch" tick={{ fontSize: 12 }} />
                <YAxis tick={{ fontSize: 12 }} domain={[0, 100]} />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="trainAcc" name="Train accuracy" stroke="#1F5AE0" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="valAcc" name="Validation accuracy" stroke="#00798C" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      <section className="panel run-compare-panel" aria-label="Compare past training runs">
        <div>
          <h2>Compare past runs</h2>
          <p className="hint-text">Compare validation accuracy and loss to see what changed between settings.</p>
        </div>
        {runHistory.length < 2 ? (
          <p className="empty-compare">
            Complete at least two training runs to compare their validation curves.
          </p>
        ) : (
          <>
            <div className="compare-selectors">
              <label>
                First run
                <select
                  value={firstRun?.id ?? ''}
                  onChange={(event) => setFirstRunId(event.target.value)}
                >
                  {runHistory.map((run) => (
                    <option key={run.id} value={run.id}>
                      {run.datasetTitle} · {new Date(run.completedAt).toLocaleString()}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Second run
                <select
                  value={secondRun?.id ?? ''}
                  onChange={(event) => setSecondRunId(event.target.value)}
                >
                  {availableSecondRuns.map((run) => (
                    <option key={run.id} value={run.id}>
                      {run.datasetTitle} · {new Date(run.completedAt).toLocaleString()}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <div className="compare-run-summary">
              {[firstRun, secondRun].map((run) => {
                if (!run) return null
                const lastMetric = run.metrics[run.metrics.length - 1]
                return (
                  <div key={run.id}>
                    <strong>{run.datasetTitle}</strong>
                    <span className="compare-run-model">{getFeatureExtractorLabel(run.featureExtractor)}</span>
                    <span>
                      {run.params.epochs} epochs · learning rate {run.params.learningRate} · batch {run.params.batchSize}
                    </span>
                    <span>
                      Final validation accuracy: {lastMetric?.valAcc.toFixed(1) ?? '—'}%
                      {run.stoppedEarly ? ' · stopped early' : ''}
                    </span>
                  </div>
                )
              })}
            </div>
            {firstRun &&
              secondRun &&
              getTrainingRunFeatureExtractorId(firstRun) !==
                getTrainingRunFeatureExtractorId(secondRun) && (
                <div className="notice info" role="note">
                  These runs use different feature extractors, so the model change also affects the comparison.
                </div>
              )}
            <div className="curves-grid">
              <div className="chart-box">
                <ResponsiveContainer width="100%" height={200}>
                  <LineChart data={comparisonMetrics}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#d8e1e5" />
                    <XAxis dataKey="epoch" tick={{ fontSize: 12 }} />
                    <YAxis tick={{ fontSize: 12 }} domain={[0, 100]} />
                    <Tooltip />
                    <Legend />
                    <Line type="monotone" dataKey="firstValAcc" name="First run" stroke="#1F5AE0" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="secondValAcc" name="Second run" stroke="#D1495B" strokeWidth={2} strokeDasharray="6 4" dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <div className="chart-box">
                <ResponsiveContainer width="100%" height={200}>
                  <LineChart data={comparisonMetrics}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#d8e1e5" />
                    <XAxis dataKey="epoch" tick={{ fontSize: 12 }} />
                    <YAxis tick={{ fontSize: 12 }} domain={[0, 'auto']} />
                    <Tooltip />
                    <Legend />
                    <Line type="monotone" dataKey="firstValLoss" name="First run" stroke="#1F5AE0" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="secondValLoss" name="Second run" stroke="#D1495B" strokeWidth={2} strokeDasharray="6 4" dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </>
        )}
      </section>

      <section className="panel challenges-panel" aria-label="Learning challenges">
        <div>
          <h2>Learning challenges</h2>
          <p className="hint-text">Try a challenge, look for evidence in the lab, then mark it complete.</p>
        </div>
        <div className="challenge-grid">
          {CHALLENGES.map((challenge) => {
            const isComplete = completedChallenges.includes(challenge.id)
            return (
              <article key={challenge.id} className={isComplete ? 'challenge-card complete' : 'challenge-card'}>
                <h3>{challenge.title}</h3>
                <p>{challenge.task}</p>
                <p className="challenge-completion">{challenge.completion}</p>
                <div className="challenge-actions">
                  {challenge.destination !== 'train' && (
                    <button
                      type="button"
                      className="secondary-btn"
                      onClick={() => goToChallenge(challenge.destination)}
                    >
                      {challenge.destination === 'collect' ? 'Go to Collect' : 'Go to Try'}
                    </button>
                  )}
                  <button
                    type="button"
                    className={isComplete ? 'text-btn' : 'primary-btn'}
                    disabled={isComplete}
                    onClick={() => onCompleteChallenge(challenge.id)}
                  >
                    {isComplete ? 'Completed' : 'Mark complete'}
                  </button>
                </div>
              </article>
            )
          })}
        </div>
      </section>
    </div>
  )
}
