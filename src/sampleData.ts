import { flagDuplicates, processImageSource } from './imageUtils'
import { publicAssetUrl } from './publicAssets'
import {
  CLASS_PALETTE,
  type ClassDef,
  type DatasetManifestEntry,
  type ProbabilityMap,
  type SampleImage,
  type SampleSplit,
} from './types'

function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a |= 0
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export async function fetchDatasetManifest(): Promise<DatasetManifestEntry[]> {
  const res = await fetch(publicAssetUrl('datasets/manifest.json'))
  if (!res.ok) {
    throw new Error(`Could not load dataset hub manifest (${res.status})`)
  }
  return (await res.json()) as DatasetManifestEntry[]
}

export async function loadStarterDatasetFromHub(
  entry: DatasetManifestEntry,
  trainPercent: number,
): Promise<{ classes: ClassDef[]; samples: SampleImage[] }> {
  const classes: ClassDef[] = entry.classes.slice(0, 5).map((c, idx) => ({
    id: c.id,
    name: c.name,
    color: CLASS_PALETTE[idx % CLASS_PALETTE.length].color,
    shape: CLASS_PALETTE[idx % CLASS_PALETTE.length].shape,
  }))

  const rawSamples: SampleImage[] = []
  for (const cls of entry.classes.slice(0, 5)) {
    for (let i = 0; i < cls.images.length; i++) {
      const imgInfo = cls.images[i]
      const { dataUrl, hash } = await processImageSource(publicAssetUrl(imgInfo.url))
      rawSamples.push({
        id: `${entry.id}-${cls.id}-${i + 1}`,
        filename: imgInfo.filename,
        classId: cls.id,
        split: 'train',
        dataUrl,
        hash,
        license: imgInfo.license,
        sourceUrl: imgInfo.sourceUrl,
      })
    }
  }

  const withSplit = applySeededSplit(rawSamples, trainPercent)
  return {
    classes,
    samples: flagDuplicates(withSplit),
  }
}

/**
 * Deterministic fixed-seed split:
 * - test gets (100 - trainPercent)% per class
 * - validation gets 20% of the training portion per class
 * - test images never enter training
 */
export function applySeededSplit(samples: SampleImage[], trainPercent: number): SampleImage[] {
  const byClass = new Map<string, SampleImage[]>()
  for (const s of samples) {
    const list = byClass.get(s.classId) ?? []
    list.push(s)
    byClass.set(s.classId, list)
  }

  const splitById = new Map<string, SampleSplit>()
  for (const [classId, list] of byClass.entries()) {
    const rand = mulberry32(9001 + classId.length * 73)
    const shuffled = [...list].sort((a, b) => {
      const ha = (a.id.charCodeAt(0) * 31 + rand() * 1000) % 100
      const hb = (b.id.charCodeAt(0) * 31 + rand() * 1000) % 100
      return ha - hb
    })

    const n = shuffled.length
    const testCount = n <= 1 ? 0 : Math.max(1, Math.round((n * (100 - trainPercent)) / 100))
    const trainTotal = Math.max(1, n - testCount)
    const valCount = trainTotal <= 1 ? 0 : Math.max(1, Math.round(trainTotal * 0.2))

    shuffled.forEach((item, idx) => {
      if (idx < testCount) {
        splitById.set(item.id, 'test')
      } else if (idx < testCount + valCount) {
        splitById.set(item.id, 'val')
      } else {
        splitById.set(item.id, 'train')
      }
    })
  }

  return samples.map((s) => ({
    ...s,
    split: splitById.get(s.id) ?? 'train',
  }))
}

export function createInitialProbabilities(
  samples: SampleImage[],
  classes: ClassDef[],
): ProbabilityMap {
  const map: ProbabilityMap = {}
  if (classes.length === 0) return map
  const base = 1 / classes.length
  samples.forEach((s, idx) => {
    const rand = mulberry32(1234 + idx * 19)
    const probs: Record<string, number> = {}
    let sum = 0
    for (const c of classes) {
      const v = Math.max(0.05, base + (rand() - 0.5) * 0.08)
      probs[c.id] = v
      sum += v
    }
    for (const c of classes) {
      probs[c.id] /= sum
    }
    map[s.id] = probs
  })
  return map
}

