import { useRef, useState, type ChangeEvent, type DragEvent } from 'react'
import type {
  ClassDef,
  DatasetManifestEntry,
  SampleImage,
  SampleSplit,
} from '../types'
import { MAX_IMAGES_PER_CLASS } from '../types'
import { ClassBadge } from './ClassBadge'

interface CollectScreenProps {
  datasetTitle: string
  manifest: DatasetManifestEntry[]
  classes: ClassDef[]
  samples: SampleImage[]
  trainPercent: number
  isLoadingData: boolean
  embeddingProgress: { done: number; total: number } | null
  onSelectHubDataset: (entry: DatasetManifestEntry) => void
  onStartBlankDataset: () => void
  onUploadFolderDataset: (files: FileList) => void
  onUploadClassImages: (classId: string, files: FileList) => void
  onAddClass: (name: string) => void
  onRenameClass: (classId: string, name: string) => void
  onRemoveClass: (classId: string) => void
  onDeleteSample: (sampleId: string) => void
  onTrainPercentChange: (pct: number) => void
  onMoveSample: (sampleId: string, targetClassId: string, targetSplit?: SampleSplit) => void
  onComputeEmbeddings: () => void
  onExportProject: () => void
  onImportProject: (file: File) => void
  onProceed: () => void
}

export function CollectScreen({
  datasetTitle,
  manifest,
  classes,
  samples,
  trainPercent,
  isLoadingData,
  embeddingProgress,
  onSelectHubDataset,
  onStartBlankDataset,
  onUploadFolderDataset,
  onUploadClassImages,
  onAddClass,
  onRenameClass,
  onRemoveClass,
  onDeleteSample,
  onTrainPercentChange,
  onMoveSample,
  onComputeEmbeddings,
  onExportProject,
  onImportProject,
  onProceed,
}: CollectScreenProps) {
  const [hubOpen, setHubOpen] = useState(false)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [draggedId, setDraggedId] = useState<string | null>(null)
  const [dropTarget, setDropTarget] = useState<string | null>(null)
  const [splitFilter, setSplitFilter] = useState<'all' | 'train_val' | 'test'>('all')
  const [newClassName, setNewClassName] = useState('')
  const [editingClassId, setEditingClassId] = useState<string | null>(null)
  const [editingName, setEditingName] = useState('')
  const folderInputRef = useRef<HTMLInputElement>(null)
  const projectInputRef = useRef<HTMLInputElement>(null)

  const countsByClass = classes.map((c) => ({
    cls: c,
    total: samples.filter((s) => s.classId === c.id).length,
    trainVal: samples.filter((s) => s.classId === c.id && s.split !== 'test').length,
    test: samples.filter((s) => s.classId === c.id && s.split === 'test').length,
  }))

  const nonEmptyCounts = countsByClass.map((c) => c.total).filter((n) => n > 0)
  const minCount = nonEmptyCounts.length > 0 ? Math.min(...nonEmptyCounts) : 0
  const maxCount = nonEmptyCounts.length > 0 ? Math.max(...nonEmptyCounts) : 0
  const hasImbalance = minCount > 0 && maxCount / minCount >= 1.35
  const duplicateCount = samples.filter((s) => s.isDuplicateHint).length
  const cachedCount = samples.filter((s) => s.embeddingCached).length
  const uncachedCount = samples.length - cachedCount

  const selectedSample = samples.find((s) => s.id === selectedId) ?? null
  const canProceed = samples.length >= 4 && classes.every((c) => samples.some((s) => s.classId === c.id))

  const handleDragStart = (e: DragEvent, sampleId: string) => {
    setDraggedId(sampleId)
    e.dataTransfer.setData('text/plain', sampleId)
    e.dataTransfer.effectAllowed = 'move'
  }

  const handleDropOnClass = (e: DragEvent, classId: string, split?: SampleSplit) => {
    e.preventDefault()
    const id = e.dataTransfer.getData('text/plain') || draggedId
    if (id) {
      onMoveSample(id, classId, split)
    }
    setDraggedId(null)
    setDropTarget(null)
  }

  const handleFolderPick = (e: ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      onUploadFolderDataset(e.target.files)
      e.target.value = ''
    }
  }

  const handleProjectPick = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.currentTarget.files?.[0]
    e.currentTarget.value = ''
    if (file) onImportProject(file)
  }

  const handleAddClassSubmit = () => {
    const trimmed = newClassName.trim()
    if (!trimmed || classes.length >= 5) return
    onAddClass(trimmed)
    setNewClassName('')
  }

  return (
    <div className="screen-stack">
      <div className="screen-bar">
        <div>
          <h1>Collect and sort your dataset</h1>
          <p className="subtitle">
            Current dataset: <strong>{datasetTitle}</strong> ({samples.length} images across {classes.length} classes).
          </p>
        </div>
        <div className="bar-actions">
          <button
            type="button"
            className="secondary-btn"
            onClick={() => setHubOpen((prev) => !prev)}
          >
            {hubOpen ? 'Close Data Hub' : 'Data Hub'}
          </button>
          <input
            ref={folderInputRef}
            type="file"
            webkitdirectory=""
            multiple
            accept="image/*"
            onChange={handleFolderPick}
            hidden
          />
          <button
            type="button"
            className="primary-btn"
            disabled={!canProceed || isLoadingData}
            onClick={onProceed}
          >
            Train model
          </button>
        </div>
      </div>

      <section className="dataset-guide panel" aria-labelledby="dataset-guide-title">
        <div className="dataset-guide-copy">
          <p className="notes-kicker">Bring your own images</p>
          <h2 id="dataset-guide-title">Prepare a class folder</h2>
          <ol>
            <li>Make one parent folder, with one subfolder for each class.</li>
            <li>Add up to 100 image files to each class folder (2–5 classes).</li>
            <li>Select the parent folder below; each subfolder name becomes a class.</li>
          </ol>
          <p className="hint-text">
            Example: <code>my-images/apples/</code> and <code>my-images/bananas/</code>.
            Use varied views and backgrounds. Folder upload replaces the current dataset.
          </p>
        </div>
        <button
          type="button"
          className="secondary-btn"
          onClick={() => folderInputRef.current?.click()}
          disabled={isLoadingData}
          title="Select a parent folder containing one subfolder per class (2 to 5 classes)"
        >
          Choose parent folder
        </button>
      </section>

      {hubOpen && (
        <section className="panel data-hub-panel" aria-label="Data Hub">
          <div className="hub-header">
            <div>
              <h2>Data Hub — standard starter datasets</h2>
              <p className="hint-text">
                Openly licensed photo datasets bundled locally (no internet needed). Loading replaces the current workspace.
              </p>
            </div>
            <button
              type="button"
              className="secondary-btn"
              disabled={isLoadingData}
              onClick={() => {
                onStartBlankDataset()
                setHubOpen(false)
              }}
            >
              Start empty custom dataset
            </button>
          </div>

          <div className="hub-grid">
            {manifest.map((entry) => {
              const totalImgs = entry.classes.reduce((acc, c) => acc + c.images.length, 0)
              return (
                <article key={entry.id} className="hub-card">
                  <div className="hub-card-top">
                    <strong>{entry.name}</strong>
                    <span className="hint-text">{totalImgs} photos</span>
                  </div>
                  <p className="hint-text">{entry.description}</p>
                  <div className="hub-class-list">
                    {entry.classes.map((c) => (
                      <span key={c.id} className="hub-class-pill">
                        {c.name} ({c.images.length})
                      </span>
                    ))}
                  </div>
                  <button
                    type="button"
                    className="primary-btn"
                    style={{ marginTop: 'auto' }}
                    disabled={isLoadingData}
                    onClick={() => {
                      onSelectHubDataset(entry)
                      setHubOpen(false)
                    }}
                  >
                    Load {entry.name}
                  </button>
                </article>
              )
            })}
          </div>
        </section>
      )}

      {isLoadingData && (
        <div className="notice info" role="status">
          Processing images and updating IndexedDB storage...
        </div>
      )}

      <section className="toolbar-panel split-toolbar" aria-label="Train and test split">
        <div className="split-control">
          <label htmlFor="split-slider">
            Train / Test split: <strong>{trainPercent}% / {100 - trainPercent}%</strong>
          </label>
          <input
            id="split-slider"
            type="range"
            min={60}
            max={90}
            step={5}
            value={trainPercent}
            onChange={(e) => onTrainPercentChange(Number(e.target.value))}
          />
          <span className="hint-text">
            Validation comes from Train. Test never enters training.
          </span>
        </div>
      </section>

      <details className="collection-tools panel">
        <summary>
          <strong>More dataset tools</strong>
          <span className="hint-text">Embedding cache, image filters, project import and export</span>
        </summary>
        <div className="collection-tools-content">
          <div className="cache-control">
            <span className="hint-text">
              {embeddingProgress
                ? `Caching embeddings: ${embeddingProgress.done} / ${embeddingProgress.total}`
                : uncachedCount === 0 && samples.length > 0
                  ? `All ${cachedCount} embeddings cached locally`
                  : `${cachedCount} / ${samples.length} embeddings cached`}
            </span>
            <button
              type="button"
              className="secondary-btn"
              disabled={samples.length === 0 || uncachedCount === 0 || embeddingProgress !== null}
              onClick={onComputeEmbeddings}
            >
              {embeddingProgress ? 'Caching...' : 'Cache embeddings'}
            </button>
          </div>

          <div className="filter-group" role="group" aria-label="Filter by split">
            <button
              type="button"
              className={splitFilter === 'all' ? 'chip active' : 'chip'}
              onClick={() => setSplitFilter('all')}
            >
              All ({samples.length})
            </button>
            <button
              type="button"
              className={splitFilter === 'train_val' ? 'chip active' : 'chip'}
              onClick={() => setSplitFilter('train_val')}
            >
              Train + Val ({samples.filter((s) => s.split !== 'test').length})
            </button>
            <button
              type="button"
              className={splitFilter === 'test' ? 'chip active' : 'chip'}
              onClick={() => setSplitFilter('test')}
            >
              Test ({samples.filter((s) => s.split === 'test').length})
            </button>
          </div>
          <div className="project-transfer-row">
            <div>
              <strong>Project file</strong>
              <span className="hint-text">
                Includes images and learning progress; imported projects need to be trained again.
              </span>
            </div>
            <div className="project-transfer-actions">
              <button
                type="button"
                className="secondary-btn"
                onClick={onExportProject}
                disabled={isLoadingData}
              >
              Export project
              </button>
              <button
                type="button"
                className="secondary-btn"
                onClick={() => projectInputRef.current?.click()}
                disabled={isLoadingData}
              >
              Import project
              </button>
              <input
                ref={projectInputRef}
                type="file"
                accept=".json,application/json"
                onChange={handleProjectPick}
                hidden
              />
            </div>
          </div>
        </div>
      </details>

      <section className="class-bar" aria-label="Manage classes">
        <span className="hint-text">Classes ({classes.length} of 2–5):</span>
        {classes.length < 5 && (
          <div className="add-class-form">
            <input
              type="text"
              placeholder="New class name"
              value={newClassName}
              maxLength={24}
              onChange={(e) => setNewClassName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') handleAddClassSubmit()
              }}
              aria-label="New class name"
            />
            <button
              type="button"
              className="secondary-btn"
              disabled={!newClassName.trim()}
              onClick={handleAddClassSubmit}
            >
              Add class
            </button>
          </div>
        )}
      </section>

      {(hasImbalance || duplicateCount > 0 || !canProceed) && (
        <div className="warnings-row" role="status">
          {!canProceed && (
            <div className="notice warn">
              Each class needs at least 1 image (and at least 4 images total) before training.
            </div>
          )}
          {hasImbalance && (
            <div className="notice warn">
              Class imbalance: largest class has {maxCount} images, smallest has {minCount}. The model may favour the larger class.
            </div>
          )}
          {duplicateCount > 0 && (
            <div className="notice warn">
              Possible duplicates: {duplicateCount} near-identical images flagged (perceptual hash match).
            </div>
          )}
        </div>
      )}

      {selectedSample && (
        <section className="move-drawer" aria-label="Selected image actions">
          <div className="move-drawer-info">
            <img src={selectedSample.dataUrl} alt={selectedSample.filename} className="drawer-thumb" />
            <div>
              <strong>{selectedSample.filename}</strong>
              <div className="hint-text">
                Split: {selectedSample.split === 'test' ? 'Test (held out)' : selectedSample.split === 'val' ? 'Validation' : 'Train'}
                {' · '}
                {selectedSample.embeddingCached ? 'Embedding cached' : 'Not yet embedded'}
                {selectedSample.license ? ` · ${selectedSample.license}` : ''}
              </div>
            </div>
          </div>

          <div className="move-drawer-actions">
            <span className="hint-text">Move to:</span>
            {classes.map((c) => (
              <button
                key={c.id}
                type="button"
                className={selectedSample.classId === c.id ? 'chip active' : 'chip'}
                onClick={() => onMoveSample(selectedSample.id, c.id)}
              >
                <ClassBadge cls={c} />
              </button>
            ))}
            <span className="divider-v" aria-hidden="true" />
            <button
              type="button"
              className={selectedSample.split !== 'test' ? 'chip active' : 'chip'}
              onClick={() => onMoveSample(selectedSample.id, selectedSample.classId, 'train')}
            >
              Train
            </button>
            <button
              type="button"
              className={selectedSample.split === 'test' ? 'chip active' : 'chip'}
              onClick={() => onMoveSample(selectedSample.id, selectedSample.classId, 'test')}
            >
              Test
            </button>
            <button
              type="button"
              className="text-btn"
              style={{ color: 'var(--danger)' }}
              onClick={() => {
                onDeleteSample(selectedSample.id)
                setSelectedId(null)
              }}
            >
              Remove
            </button>
            <button type="button" className="text-btn" onClick={() => setSelectedId(null)}>
              Close
            </button>
          </div>
        </section>
      )}

      <div className="trays-grid">
        {countsByClass.map(({ cls, total, trainVal, test }) => {
          const classSamples = samples.filter((s) => {
            if (s.classId !== cls.id) return false
            if (splitFilter === 'train_val') return s.split !== 'test'
            if (splitFilter === 'test') return s.split === 'test'
            return true
          })

          const isOver = dropTarget === cls.id

          return (
            <section
              key={cls.id}
              className={isOver ? 'class-tray drop-active' : 'class-tray'}
              style={{ borderTopColor: cls.color }}
              onDragOver={(e) => {
                e.preventDefault()
                setDropTarget(cls.id)
              }}
              onDragLeave={() => setDropTarget(null)}
              onDrop={(e) => handleDropOnClass(e, cls.id)}
              aria-label={`${cls.name} tray`}
            >
              <header className="tray-header">
                <div className="tray-title-group">
                  {editingClassId === cls.id ? (
                    <input
                      type="text"
                      value={editingName}
                      maxLength={24}
                      autoFocus
                      onChange={(e) => setEditingName(e.target.value)}
                      onBlur={() => {
                        if (editingName.trim()) onRenameClass(cls.id, editingName.trim())
                        setEditingClassId(null)
                      }}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') {
                          if (editingName.trim()) onRenameClass(cls.id, editingName.trim())
                          setEditingClassId(null)
                        }
                      }}
                    />
                  ) : (
                    <button
                      type="button"
                      className="rename-btn"
                      title="Click to rename class"
                      onClick={() => {
                        setEditingClassId(cls.id)
                        setEditingName(cls.name)
                      }}
                    >
                      <ClassBadge cls={cls} count={total} />
                    </button>
                  )}
                  <span className="hint-text">
                    {trainVal} train/val · {test} test
                  </span>
                </div>

                <div className="tray-actions">
                  <label
                    className="chip upload-chip"
                    title={`Upload up to ${MAX_IMAGES_PER_CLASS} images into this class`}
                  >
                    + Add images
                    <input
                      type="file"
                      multiple
                      accept="image/*"
                      disabled={total >= MAX_IMAGES_PER_CLASS || isLoadingData}
                      onChange={(e) => {
                        if (e.target.files && e.target.files.length > 0) {
                          onUploadClassImages(cls.id, e.target.files)
                          e.target.value = ''
                        }
                      }}
                      hidden
                    />
                  </label>
                  {classes.length > 2 && (
                    <button
                      type="button"
                      className="text-btn"
                      onClick={() => onRemoveClass(cls.id)}
                      title={`Remove ${cls.name}`}
                    >
                      Remove
                    </button>
                  )}
                </div>
              </header>

              {classSamples.length === 0 ? (
                <div className="empty-tray">
                  No images in this class yet. Use <strong>+ Add images</strong> or drag images here.
                </div>
              ) : (
                <div className="thumb-grid">
                  {classSamples.map((s) => {
                    const isSelected = selectedId === s.id
                    return (
                      <button
                        key={s.id}
                        type="button"
                        draggable
                        onDragStart={(e) => handleDragStart(e, s.id)}
                        onDragEnd={() => {
                          setDraggedId(null)
                          setDropTarget(null)
                        }}
                        onClick={() => setSelectedId(isSelected ? null : s.id)}
                        className={isSelected ? 'thumb-tile selected' : 'thumb-tile'}
                        title={`${s.filename} (${s.split}) — click or drag to move`}
                      >
                        <img src={s.dataUrl} alt={s.filename} />
                        <span className={s.split === 'test' ? 'split-tag test' : 'split-tag'}>
                          {s.split === 'test' ? 'Test' : s.split === 'val' ? 'Val' : 'Train'}
                        </span>
                        {s.isDuplicateHint && <span className="dup-tag">Dup?</span>}
                      </button>
                    )
                  })}
                </div>
              )}

              <div
                className={dropTarget === `${cls.id}-test` ? 'test-drop-strip drop-active' : 'test-drop-strip'}
                onDragOver={(e) => {
                  e.preventDefault()
                  e.stopPropagation()
                  setDropTarget(`${cls.id}-test`)
                }}
                onDragLeave={() => setDropTarget(null)}
                onDrop={(e) => {
                  e.stopPropagation()
                  handleDropOnClass(e, cls.id, 'test')
                }}
              >
                Drop here to assign to {cls.name} Test set
              </div>
            </section>
          )
        })}
      </div>
    </div>
  )
}
