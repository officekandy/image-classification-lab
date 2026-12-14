import { useMemo, useState } from 'react'
import type { ClassDef, ProbabilityMap, SampleImage } from '../types'
import { ClassBadge, ShapeGlyph } from './ClassBadge'

interface SortingMapProps {
  classes: ClassDef[]
  samples: SampleImage[]
  probabilities: ProbabilityMap
  epoch: number
  totalEpochs: number
  isTraining: boolean
}

interface Anchor {
  x: number
  y: number
}

function getZoneAnchors(count: number): Anchor[] {
  if (count === 2) {
    return [
      { x: 0.2, y: 0.5 },
      { x: 0.8, y: 0.5 },
    ]
  }
  if (count === 3) {
    return [
      { x: 0.2, y: 0.24 },
      { x: 0.8, y: 0.24 },
      { x: 0.5, y: 0.8 },
    ]
  }
  if (count === 4) {
    return [
      { x: 0.2, y: 0.22 },
      { x: 0.8, y: 0.22 },
      { x: 0.8, y: 0.78 },
      { x: 0.2, y: 0.78 },
    ]
  }
  return Array.from({ length: count }, (_, i) => {
    const angle = -Math.PI / 2 + (i * Math.PI * 2) / count
    return {
      x: 0.5 + 0.34 * Math.cos(angle),
      y: 0.5 + 0.33 * Math.sin(angle),
    }
  })
}

function hashOffset(id: string): { dx: number; dy: number } {
  let h = 2166136261
  for (let i = 0; i < id.length; i++) {
    h ^= id.charCodeAt(i)
    h = Math.imul(h, 16777619)
  }
  const a = ((h & 0xffff) / 0xffff - 0.5) * 0.065
  const b = (((h >>> 16) & 0xffff) / 0xffff - 0.5) * 0.065
  return { dx: a, dy: b }
}

export function SortingMap({
  classes,
  samples,
  probabilities,
  epoch,
  totalEpochs,
  isTraining,
}: SortingMapProps) {
  const [selectedId, setSelectedId] = useState<string | null>(null)

  const visibleSamples = useMemo(
    () => samples.filter((s) => s.split === 'train' || s.split === 'val'),
    [samples],
  )

  const anchors = useMemo(() => getZoneAnchors(classes.length), [classes.length])
  const classMap = useMemo(() => new Map(classes.map((c) => [c.id, c])), [classes])

  const selectedSample = visibleSamples.find((s) => s.id === selectedId) ?? null
  const selectedProbs = selectedSample ? probabilities[selectedSample.id] : undefined

  return (
    <section className="panel sorting-map-panel" aria-label="Sorting map">
      <div className="sorting-map-header">
        <div>
          <h2>Sorting map</h2>
          <p className="hint-text">
            Shows model confidence (not the internal embedding space). Confused images stay between zones.
          </p>
        </div>
        <div className="map-status-pill">
          {epoch === 0
            ? 'Before training — mixed in middle'
            : isTraining
              ? <>Epoch <span className="mono-value">{epoch} / {totalEpochs}</span></>
              : <>After epoch <span className="mono-value">{epoch}</span></>}
        </div>
      </div>

      <div className="sorting-map-stage">
        {/* Class zones */}
        {classes.map((cls, idx) => {
          const anchor = anchors[idx]
          return (
            <div
              key={cls.id}
              className="map-zone"
              style={{
                left: `${anchor.x * 100}%`,
                top: `${anchor.y * 100}%`,
                borderColor: cls.color,
              }}
            >
              <ClassBadge cls={cls} />
            </div>
          )
        })}

        {/* Train & validation thumbnails positioned by weighted average of class probabilities */}
        {visibleSamples.map((s) => {
          const probs = probabilities[s.id]
          let wx = 0.5
          let wy = 0.5
          let topClassId = classes[0]?.id
          let topProb = -1

          if (probs) {
            wx = 0
            wy = 0
            classes.forEach((cls, idx) => {
              const p = probs[cls.id] ?? 0
              wx += anchors[idx].x * p
              wy += anchors[idx].y * p
              if (p > topProb) {
                topProb = p
                topClassId = cls.id
              }
            })
          }

          const { dx, dy } = hashOffset(s.id)
          const clampedX = Math.min(0.94, Math.max(0.06, wx + dx))
          const clampedY = Math.min(0.92, Math.max(0.08, wy + dy))
          const trueClass = classMap.get(s.classId)
          const isSelected = selectedId === s.id
          const isMismatch = epoch > 0 && topClassId !== s.classId

          return (
            <button
              key={s.id}
              type="button"
              onClick={() => setSelectedId(isSelected ? null : s.id)}
              className={`map-thumb${isSelected ? ' selected' : ''}${isMismatch ? ' mismatch' : ''}`}
              style={{
                left: `${clampedX * 100}%`,
                top: `${clampedY * 100}%`,
                borderColor: trueClass?.color ?? '#17252B',
              }}
              title={`${s.filename} (${trueClass?.name ?? ''}, ${s.split})`}
              aria-label={`Inspect ${s.filename} from ${trueClass?.name ?? 'class'}`}
            >
              <img src={s.dataUrl} alt="" />
              {s.split === 'val' && <span className="val-dot" title="Validation sample" />}
            </button>
          )
        })}

        {selectedSample && selectedProbs && (
          <aside className="map-inspector" aria-label="Selected thumbnail confidence">
            <div className="map-inspector-head">
              <img src={selectedSample.dataUrl} alt={selectedSample.filename} />
              <div>
                <strong>{selectedSample.filename}</strong>
                <div className="hint-text">
                  True label: {classMap.get(selectedSample.classId)?.name} ·{' '}
                  {selectedSample.split === 'val' ? 'Validation' : 'Train'}
                </div>
              </div>
              <button
                type="button"
                className="text-btn"
                onClick={() => setSelectedId(null)}
                aria-label="Close inspector"
              >
                Close
              </button>
            </div>

            <div className="inspector-bars">
              {classes.map((cls) => {
                const p = selectedProbs[cls.id] ?? 0
                return (
                  <div key={cls.id} className="inspector-bar-row">
                    <span className="inspector-label">
                      <ShapeGlyph shape={cls.shape} color={cls.color} size={11} />
                      <span>{cls.name}</span>
                    </span>
                    <div className="inspector-track">
                      <div
                        className="inspector-fill"
                        style={{ width: `${Math.round(p * 100)}%`, backgroundColor: cls.color }}
                      />
                    </div>
                    <span className="inspector-pct">{(p * 100).toFixed(0)}%</span>
                  </div>
                )
              })}
            </div>
          </aside>
        )}
      </div>

      <div className="map-legend">
        <span>Click any thumbnail to inspect its class probabilities.</span>
        <span>
          Showing {visibleSamples.length} train + validation thumbnails (test images appear only in Check).
        </span>
      </div>
    </section>
  )
}
