import type { ChallengeId, ClassDef, Hyperparams, SampleImage, TrainingRun } from './types'

const DB_NAME = 'image-lab-db'
const DB_VERSION = 1
const PROJECT_STORE = 'project'
const EMBEDDINGS_STORE = 'embeddings'

export interface PersistedProject {
  id: 'current'
  datasetTitle: string
  classes: ClassDef[]
  samples: SampleImage[]
  trainPercent: number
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
