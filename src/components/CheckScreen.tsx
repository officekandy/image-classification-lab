import { useMemo, useState } from 'react'
import type { ClassDef, ProbabilityMap, SampleImage } from '../types'
import { ClassBadge, ShapeGlyph } from './ClassBadge'

interface CheckScreenProps {
  classes: ClassDef[]
  samples: SampleImage[]
  probabilities: ProbabilityMap
  hasTrained: boolean
  isEvaluated: boolean
  isEvaluating: boolean
  evaluationError: string | null
  onEvaluate: () => void
  onBackToTrain: () => void
  onGoToTry: () => void
}

interface EvaluatedItem {
  sample: SampleImage
  predictedClassId: string
  probs: Record<string, number>
  isCorrect: boolean
}

export function CheckScreen({
  classes,
  samples,
  probabilities,
  hasTrained,
  isEvaluated,
  isEvaluating,
  evaluationError,
  onEvaluate,
  onBackToTrain,
  onGoToTry,
}: CheckScreenProps) {
  const [predictionGuess, setPredictionGuess] = useState<string>('')
  const [revealed, setRevealed] = useState(false)
  const [selectedCell, setSelectedCell] = useState<{ actualId: string; predictedId: string } | null>(null)

  const testSamples = useMemo(() => samples.filter((s) => s.split === 'test'), [samples])
  const classMap = useMemo(() => new Map(classes.map((c) => [c.id, c])), [classes])

  const evaluated: EvaluatedItem[] = useMemo(() => {
    return testSamples.map((s) => {
      const probs = probabilities[s.id] ?? {}
      const sorted = Object.entries(probs).sort((a, b) => b[1] - a[1])
      const predictedClassId = sorted[0]?.[0] ?? s.classId
      return {
        sample: s,
        predictedClassId,
        probs,
        isCorrect: predictedClassId === s.classId,
      }
    })
  }, [testSamples, probabilities])

  const correctCount = evaluated.filter((e) => e.isCorrect).length
  const accuracyPct = evaluated.length > 0 ? (correctCount / evaluated.length) * 100 : 0
  const wrongItems = evaluated.filter((e) => !e.isCorrect)

  const cellItems = useMemo(() => {
    if (!selectedCell) return []
    return evaluated.filter(
      (e) => e.sample.classId === selectedCell.actualId && e.predictedClassId === selectedCell.predictedId,
    )
  }, [evaluated, selectedCell])

  if (!hasTrained) {
    return (
      <div className="screen-stack">
        <div className="screen-bar">
          <div>
            <h1>Check on held-out test images</h1>
            <p className="subtitle">Train a model first before evaluating on your held-out test set.</p>
          </div>
          <button type="button" className="primary-btn" onClick={onBackToTrain}>
            Go to Train
          </button>
        </div>
        <div className="panel empty-panel">
          <p>
            You have <strong>{testSamples.length}</strong> test images held out from training. Run at least one training session on the Train screen to evaluate them.
          </p>
        </div>
      </div>
    )
  }

  if (!isEvaluated) {
    return (
      <div className="screen-stack">
        <div className="screen-bar">
          <div>
            <h1>Check on held-out test images</h1>
            <p className="subtitle">
              Evaluate the trained model on {testSamples.length} images that were kept out of training.
            </p>
          </div>
          <button type="button" className="primary-btn" disabled={isEvaluating} onClick={onEvaluate}>
            {isEvaluating ? 'Evaluating test images...' : 'Evaluate on test set'}
          </button>
        </div>
        {evaluationError && (
          <div className="notice warn" role="alert">
            {evaluationError}
          </div>
        )}
        {isEvaluating && (
          <div className="notice info" role="status">
            Preparing held-out embeddings and measuring the model's predictions...
          </div>
        )}
        {!evaluationError && !isEvaluating && (
          <div className="panel empty-panel">
            <p>
              Test images have not been used to fit the model. Evaluate now to reveal how it performs on unseen examples.
            </p>
          </div>
        )}
      </div>
    )
  }

  return (
    <div className="screen-stack">
      <div className="screen-bar">
        <div>
          <h1>Check on held-out test images</h1>
          <p className="subtitle">
            These {testSamples.length} images never entered training. Click any confusion matrix cell to inspect its images.
          </p>
        </div>
        <button type="button" className="primary-btn" onClick={onGoToTry}>
          Try on new image
        </button>
      </div>

      {!revealed ? (
        <section className="panel predict-panel" aria-label="Predict before you test">
          <h2>Predict before you test</h2>
          <p className="hint-text">
            Before seeing the score, how accurate do you think this model will be on the {testSamples.length} unseen test images?
          </p>
          <div className="predict-options">
            {['Under 60%', '60% – 80%', '80% – 95%', 'Over 95%'].map((opt) => (
              <button
                key={opt}
                type="button"
                className={predictionGuess === opt ? 'chip active' : 'chip'}
                onClick={() => setPredictionGuess(opt)}
              >
                {opt}
              </button>
            ))}
          </div>
          <div style={{ marginTop: 14 }}>
            <button
              type="button"
              className="primary-btn"
              disabled={!predictionGuess}
              onClick={() => setRevealed(true)}
            >
              Reveal test results
            </button>
          </div>
        </section>
      ) : (
        <>
          <div className="check-summary-row">
            <div className="panel summary-stat">
              <div className="hint-text">Test accuracy</div>
              <div className="big-stat">{accuracyPct.toFixed(1)}%</div>
              <div className="hint-text">
                {correctCount} of {evaluated.length} correct · Your prediction: {predictionGuess}
              </div>
            </div>
            <div className="panel summary-stat">
              <div className="hint-text">Wrong predictions</div>
              <div className="big-stat">{wrongItems.length}</div>
              <div className="hint-text">
                Inspect mistakes below to see which classes the model confuses.
              </div>
            </div>
          </div>

          <div className="check-main-grid">
            <section className="panel" aria-label="Confusion matrix">
              <h2>Confusion matrix</h2>
              <p className="hint-text">Rows = actual class. Columns = predicted class. Click a cell to view images.</p>
              <div className="matrix-scroll">
                <table className="confusion-table">
                  <thead>
                    <tr>
                      <th>Actual \ Predicted</th>
                      {classes.map((predCls) => (
                        <th key={predCls.id}>
                          <ClassBadge cls={predCls} />
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {classes.map((actualCls) => (
                      <tr key={actualCls.id}>
                        <th>
                          <ClassBadge cls={actualCls} />
                        </th>
                        {classes.map((predCls) => {
                          const count = evaluated.filter(
                            (e) => e.sample.classId === actualCls.id && e.predictedClassId === predCls.id,
                          ).length
                          const isDiag = actualCls.id === predCls.id
                          const isSelected =
                            selectedCell?.actualId === actualCls.id && selectedCell?.predictedId === predCls.id
                          return (
                            <td key={predCls.id}>
                              <button
                                type="button"
                                className={`matrix-cell${isDiag ? ' diag' : count > 0 ? ' error-cell' : ''}${isSelected ? ' selected' : ''}`}
                                disabled={count === 0}
                                onClick={() => setSelectedCell({ actualId: actualCls.id, predictedId: predCls.id })}
                              >
                                {count}
                              </button>
                            </td>
                          )
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {selectedCell && (
                <div className="cell-drawer">
                  <div className="cell-drawer-head">
                    <strong>
                      Actual {classMap.get(selectedCell.actualId)?.name} → Predicted{' '}
                      {classMap.get(selectedCell.predictedId)?.name} ({cellItems.length})
                    </strong>
                    <button type="button" className="text-btn" onClick={() => setSelectedCell(null)}>
                      Close
                    </button>
                  </div>
                  <div className="cell-thumb-row">
                    {cellItems.map((item) => (
                      <div key={item.sample.id} className="cell-thumb-card">
                        <img src={item.sample.dataUrl} alt={item.sample.filename} />
                        <span>{item.sample.filename}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </section>

            <section className="panel" aria-label="Wrong predictions gallery">
              <h2>Wrong predictions ({wrongItems.length})</h2>
              {wrongItems.length === 0 ? (
                <p className="hint-text">No mistakes on this test set.</p>
              ) : (
                <div className="wrong-gallery">
                  {wrongItems.map((item) => {
                    const actual = classMap.get(item.sample.classId)
                    const predicted = classMap.get(item.predictedClassId)
                    return (
                      <article key={item.sample.id} className="wrong-card">
                        <img src={item.sample.dataUrl} alt={item.sample.filename} />
                        <div className="wrong-card-body">
                          <div className="wrong-card-title">{item.sample.filename}</div>
                          <div className="wrong-card-labels">
                            <span>Actual: {actual?.name}</span>
                            <span>Picked: {predicted?.name}</span>
                          </div>
                          <div className="mini-bars">
                            {classes.map((cls) => {
                              const p = item.probs[cls.id] ?? 0
                              return (
                                <div key={cls.id} className="mini-bar-row">
                                  <ShapeGlyph shape={cls.shape} color={cls.color} size={10} />
                                  <span className="mini-bar-name">{cls.name}</span>
                                  <div className="mini-bar-track">
                                    <div
                                      className="mini-bar-fill"
                                      style={{ width: `${Math.round(p * 100)}%`, backgroundColor: cls.color }}
                                    />
                                  </div>
                                  <span className="mini-bar-pct">{(p * 100).toFixed(0)}%</span>
                                </div>
                              )
                            })}
                          </div>
                        </div>
                      </article>
                    )
                  })}
                </div>
              )}
            </section>
          </div>
        </>
      )}
    </div>
  )
}
