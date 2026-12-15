import type { FeatureExtractorId } from '../types'
import { MODEL_HUB_ENTRIES } from '../modelHub'
import type { ModelAssetStatus } from '../modelAssets'

interface ModelHubProps {
  selectedId: FeatureExtractorId
  disabled: boolean
  assetStates: Partial<Record<FeatureExtractorId, ModelAssetStatus>>
  onSelect: (id: FeatureExtractorId) => void
  onDownload: (id: FeatureExtractorId) => void
  onRemove: (id: FeatureExtractorId) => void
}

function formatBytes(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export function ModelHub({
  selectedId,
  disabled,
  assetStates,
  onSelect,
  onDownload,
  onRemove,
}: ModelHubProps) {
  return (
    <section className="panel model-hub-panel" aria-labelledby="model-hub-title">
      <div className="model-hub-heading">
        <div>
          <h2 id="model-hub-title">Model hub</h2>
          <p className="hint-text">
            Choose a pretrained feature extractor. The same classifier head is trained on each model&apos;s features.
          </p>
        </div>
        <span className="model-hub-offline">Weights are cached on this device</span>
      </div>

      <div className="model-hub-options">
        {MODEL_HUB_ENTRIES.map((entry) => {
          const status = assetStates[entry.id] ?? {
            state: 'not-downloaded' as const,
            loadedBytes: 0,
            totalBytes: entry.assetSizeBytes,
          }
          const busy = status.state === 'downloading' || status.state === 'removing'
          return (
          <article
            key={entry.id}
            className={`model-hub-option${selectedId === entry.id ? ' selected' : ''}`}
          >
            <div className="model-hub-card-content">
              <div className="model-hub-card-title">
                <input
                  id={`model-${entry.id}`}
                  type="radio"
                  name="feature-extractor"
                  value={entry.id}
                  checked={selectedId === entry.id}
                  disabled={disabled}
                  onChange={() => onSelect(entry.id)}
                />
                <label htmlFor={`model-${entry.id}`}>
                  <strong>{entry.name}</strong>
                </label>
                <span>{entry.assetSize}</span>
              </div>
              <p className="model-hub-summary">{entry.summary}</p>
              <span className="model-hub-detail">
                <strong>Architecture</strong> {entry.architecture}
              </span>
              <span className="model-hub-detail">
                <strong>Feature vector</strong> {entry.embeddingSize} values · {entry.inputSize}×{entry.inputSize} input
              </span>
              <span className="model-hub-detail">
                <strong>Strength</strong> {entry.strengths}
              </span>
              <span className="model-hub-detail">
                <strong>Trade-off</strong> {entry.tradeoff}
              </span>
              <span className="model-hub-sources">
                <a href={entry.sourceUrl} target="_blank" rel="noreferrer">
                  Model details
                </a>
                <a href={entry.licenseUrl} target="_blank" rel="noreferrer">
                  License
                </a>
              </span>
              <div className="model-asset-actions">
                {status.state === 'ready' ? (
                  <>
                    <span className="model-asset-ready" role="status">Ready offline</span>
                    <button
                      type="button"
                      className="secondary-btn"
                      disabled={disabled}
                      onClick={() => onRemove(entry.id)}
                    >
                      Remove cached weights
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    className="secondary-btn"
                    disabled={disabled || busy}
                    onClick={() => onDownload(entry.id)}
                  >
                    {status.state === 'downloading'
                      ? 'Downloading…'
                      : status.state === 'removing'
                        ? 'Removing…'
                        : 'Download weights'}
                  </button>
                )}
              </div>
              {status.state === 'downloading' && (
                <div className="model-asset-progress">
                  <progress
                    max={status.totalBytes || entry.assetSizeBytes || 1}
                    value={status.loadedBytes}
                    aria-label={`Downloading ${entry.name} weights`}
                  />
                  <span>
                    {formatBytes(status.loadedBytes)}
                    {status.totalBytes > 0 ? ` / ${formatBytes(status.totalBytes)}` : ''}
                  </span>
                </div>
              )}
              {status.state === 'error' && (
                <p className="model-asset-error" role="alert">
                  {status.error ?? 'Could not cache these model weights.'}
                </p>
              )}
            </div>
          </article>
          )
        })}
      </div>
      <p className="model-hub-export-note">
        PyTorch checkpoint export is available for MobileNet V1, NASNetMobile and ResNet50. EfficientNet-B0 is not yet supported.
      </p>
    </section>
  )
}
