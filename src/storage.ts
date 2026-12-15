import type {
  ChallengeId,
  ClassDef,
  FeatureExtractorId,
  Hyperparams,
  SampleImage,
  TrainingRun,
} from './types'

const DB_NAME = 'image-lab-db'
const DB_VERSION = 2
const PROJECT_STORE = 'project'
const EMBEDDINGS_STORE = 'embeddings'
const MODEL_ASSETS_STORE = 'model-assets'

export interface CachedModelAssets {
  id: FeatureExtractorId
  version: string
  modelTopology: Record<string, unknown>
  weightSpecs: Array<{
    name: string
    shape: number[]
    dtype: 'float32' | 'int32' | 'bool' | 'string' | 'complex64'
    group?: 'model' | 'optimizer'
    quantization?: {
      scale?: number
      min?: number
      dtype: 'uint16' | 'uint8' | 'float16'
    }
  }>
  weightData: ArrayBuffer
  downloadedAt: number
}

export interface PersistedProject {
  id: 'current'
  datasetTitle: string
  classes: ClassDef[]
  samples: SampleImage[]
  trainPercent: number
  featureExtractor?: FeatureExtractorId
  params?: Hyperparams
  runHistory?: TrainingRun[]
  completedChallenges?: ChallengeId[]
  updatedAt: number
}

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION)
    req.onupgradeneeded = () => {
      const db = req.result
      if (!db.objectStoreNames.contains(PROJECT_STORE)) {
        db.createObjectStore(PROJECT_STORE, { keyPath: 'id' })
      }
      if (!db.objectStoreNames.contains(EMBEDDINGS_STORE)) {
        db.createObjectStore(EMBEDDINGS_STORE, { keyPath: 'key' })
      }
      if (!db.objectStoreNames.contains(MODEL_ASSETS_STORE)) {
        db.createObjectStore(MODEL_ASSETS_STORE, { keyPath: 'id' })
      }
    }
    req.onsuccess = () => resolve(req.result)
    req.onerror = () => reject(req.error ?? new Error('Failed to open IndexedDB'))
  })
}

export async function loadProjectState(): Promise<PersistedProject | null> {
  const db = await openDb()
  return new Promise((resolve, reject) => {
    const tx = db.transaction(PROJECT_STORE, 'readonly')
    const store = tx.objectStore(PROJECT_STORE)
    const req = store.get('current')
    req.onsuccess = () => resolve((req.result as PersistedProject | undefined) ?? null)
    req.onerror = () => reject(req.error ?? new Error('Failed to read project'))
  })
}

export async function saveProjectState(project: Omit<PersistedProject, 'id' | 'updatedAt'>): Promise<void> {
  const db = await openDb()
  return new Promise((resolve, reject) => {
    const tx = db.transaction(PROJECT_STORE, 'readwrite')
    const store = tx.objectStore(PROJECT_STORE)
    const record: PersistedProject = {
      id: 'current',
      ...project,
      updatedAt: Date.now(),
    }
    store.put(record)
    tx.oncomplete = () => resolve()
    tx.onerror = () => reject(tx.error ?? new Error('Failed to save project'))
  })
}

export async function getCachedModelAssets(
  id: FeatureExtractorId,
  version: string,
): Promise<CachedModelAssets | null> {
  const db = await openDb()
  return new Promise((resolve, reject) => {
    const tx = db.transaction(MODEL_ASSETS_STORE, 'readonly')
    const req = tx.objectStore(MODEL_ASSETS_STORE).get(id)
    req.onsuccess = () => {
      const record = req.result as CachedModelAssets | undefined
      resolve(record?.version === version ? record : null)
    }
    req.onerror = () => reject(req.error ?? new Error('Failed to read cached model weights'))
    tx.onerror = () => reject(tx.error ?? new Error('Failed to read cached model weights'))
  })
}

export async function getCachedModelAssetIds(): Promise<Array<Pick<CachedModelAssets, 'id' | 'version'>>> {
  const db = await openDb()
  return new Promise((resolve, reject) => {
    const tx = db.transaction(MODEL_ASSETS_STORE, 'readonly')
    const req = tx.objectStore(MODEL_ASSETS_STORE).getAll()
    req.onsuccess = () => {
      const records = req.result as CachedModelAssets[]
      resolve(records.map(({ id, version }) => ({ id, version })))
    }
    req.onerror = () => reject(req.error ?? new Error('Failed to list cached model weights'))
    tx.onerror = () => reject(tx.error ?? new Error('Failed to list cached model weights'))
  })
}

export async function putCachedModelAssets(assets: CachedModelAssets): Promise<void> {
  const db = await openDb()
  return new Promise((resolve, reject) => {
    const tx = db.transaction(MODEL_ASSETS_STORE, 'readwrite')
    tx.objectStore(MODEL_ASSETS_STORE).put(assets)
    tx.oncomplete = () => resolve()
    tx.onerror = () => reject(tx.error ?? new Error('Failed to cache model weights'))
    tx.onabort = () => reject(tx.error ?? new Error('Could not cache model weights; storage may be full'))
  })
}

export async function deleteCachedModelAssets(id: FeatureExtractorId): Promise<void> {
  const db = await openDb()
  return new Promise((resolve, reject) => {
    const tx = db.transaction(MODEL_ASSETS_STORE, 'readwrite')
    tx.objectStore(MODEL_ASSETS_STORE).delete(id)
    tx.oncomplete = () => resolve()
    tx.onerror = () => reject(tx.error ?? new Error('Failed to remove cached model weights'))
  })
}

export async function getCachedEmbeddingKeys(keys: string[]): Promise<Set<string>> {
  if (keys.length === 0) return new Set()
  const db = await openDb()
  return new Promise((resolve, reject) => {
    const tx = db.transaction(EMBEDDINGS_STORE, 'readonly')
    const store = tx.objectStore(EMBEDDINGS_STORE)
    const found = new Set<string>()
    let remaining = keys.length
    for (const k of keys) {
      const req = store.getKey(k)
      req.onsuccess = () => {
        if (req.result !== undefined) {
          found.add(k)
        }
        remaining--
        if (remaining === 0) resolve(found)
      }
      req.onerror = () => {
        reject(req.error ?? new Error('Failed to query cached embeddings'))
      }
    }
    tx.onerror = () => reject(tx.error ?? new Error('Failed to query embeddings'))
  })
}

export async function getCachedEmbeddings(keys: string[]): Promise<Map<string, number[]>> {
  if (keys.length === 0) return new Map()
  const db = await openDb()
  return new Promise((resolve, reject) => {
    const tx = db.transaction(EMBEDDINGS_STORE, 'readonly')
    const store = tx.objectStore(EMBEDDINGS_STORE)
    const found = new Map<string, number[]>()
    let remaining = keys.length
    for (const key of keys) {
      const req = store.get(key)
      req.onsuccess = () => {
        const record = req.result as { key: string; vector: number[] } | undefined
        if (record) {
          found.set(key, record.vector)
        }
        remaining--
        if (remaining === 0) resolve(found)
      }
      req.onerror = () => reject(req.error ?? new Error('Failed to read cached embedding'))
    }
    tx.onerror = () => reject(tx.error ?? new Error('Failed to query embeddings'))
  })
}

export async function putCachedEmbedding(key: string, vector: number[]): Promise<void> {
  const db = await openDb()
  return new Promise((resolve, reject) => {
    const tx = db.transaction(EMBEDDINGS_STORE, 'readwrite')
    const store = tx.objectStore(EMBEDDINGS_STORE)
    store.put({ key, vector })
    tx.oncomplete = () => resolve()
    tx.onerror = () => reject(tx.error ?? new Error('Failed to store embedding'))
  })
}
