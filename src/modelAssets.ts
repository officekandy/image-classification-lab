import type { CachedModelAssets } from './storage'
import {
  getCachedModelAssets,
  putCachedModelAssets,
} from './storage'
import type { FeatureExtractorId } from './types'
import { getModelHubEntry } from './modelHub'
import { publicAssetUrl } from './publicAssets'

interface ModelManifest {
  modelTopology: Record<string, unknown>
  weightsManifest: Array<{
    paths: string[]
    weights: CachedModelAssets['weightSpecs']
  }>
}

export type ModelDownloadProgress = (loadedBytes: number, totalBytes: number) => void

export interface ModelAssetStatus {
  state: 'not-downloaded' | 'downloading' | 'ready' | 'removing' | 'error'
  loadedBytes: number
  totalBytes: number
  error?: string
}

async function readResponse(
  url: string,
  loadedBefore: number,
  totalBytes: number,
  onProgress?: ModelDownloadProgress,
): Promise<ArrayBuffer> {
  const response = await fetch(url)
  if (!response.ok) {
    throw new Error(`Could not download model file (${response.status}): ${url}`)
  }

  if (!response.body) {
    const data = await response.arrayBuffer()
    onProgress?.(loadedBefore + data.byteLength, Math.max(totalBytes, loadedBefore + data.byteLength))
    return data
  }

  const reader = response.body.getReader()
  const chunks: Uint8Array[] = []
  let bytesRead = 0
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    if (value) {
      chunks.push(value)
      bytesRead += value.byteLength
      onProgress?.(loadedBefore + bytesRead, Math.max(totalBytes, loadedBefore + bytesRead))
    }
  }

  const bytes = new Uint8Array(bytesRead)
  let offset = 0
  for (const chunk of chunks) {
    bytes.set(chunk, offset)
    offset += chunk.byteLength
  }
  return bytes.buffer
}

export async function loadModelAssets(
  id: FeatureExtractorId,
  onProgress?: ModelDownloadProgress,
): Promise<CachedModelAssets> {
  const entry = getModelHubEntry(id)
  const cached = await getCachedModelAssets(id, entry.assetVersion)
  if (cached) {
    onProgress?.(cached.weightData.byteLength, cached.weightData.byteLength)
    return cached
  }

  const rootUrl = publicAssetUrl(entry.assetPath)
  const manifestBuffer = await readResponse(`${rootUrl}/model.json`, 0, entry.assetSizeBytes, onProgress)
  const manifest = JSON.parse(new TextDecoder().decode(manifestBuffer)) as ModelManifest
  if (!manifest.modelTopology || !Array.isArray(manifest.weightsManifest)) {
    throw new Error(`The ${entry.name} model manifest is invalid`)
  }

  const weights = manifest.weightsManifest.flatMap((group) => group.weights)
  const weightBuffers: ArrayBuffer[] = []
  let downloadedBytes = manifestBuffer.byteLength
  for (const group of manifest.weightsManifest) {
    for (const path of group.paths) {
      if (!path || path.split(/[\\/]/).some((part) => part === '..')) {
        throw new Error(`The ${entry.name} model manifest contains an invalid weight path`)
      }
      const buffer = await readResponse(
        `${rootUrl}/${path}`,
        downloadedBytes,
        entry.assetSizeBytes,
        onProgress,
      )
      weightBuffers.push(buffer)
      downloadedBytes += buffer.byteLength
    }
  }

  const weightData = new Uint8Array(weightBuffers.reduce((size, buffer) => size + buffer.byteLength, 0))
  let offset = 0
  for (const buffer of weightBuffers) {
    weightData.set(new Uint8Array(buffer), offset)
    offset += buffer.byteLength
  }

  const assets: CachedModelAssets = {
    id,
    version: entry.assetVersion,
    modelTopology: manifest.modelTopology,
    weightSpecs: weights,
    weightData: weightData.buffer,
    downloadedAt: Date.now(),
  }
  await putCachedModelAssets(assets)
  onProgress?.(downloadedBytes, Math.max(entry.assetSizeBytes, downloadedBytes))
  return assets
}
