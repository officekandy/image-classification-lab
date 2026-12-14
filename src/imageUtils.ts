import type { SampleImage } from './types'

const TARGET_SIZE = 224

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.onload = () => resolve(img)
    img.onerror = () => reject(new Error(`Failed to load image: ${src.slice(0, 64)}`))
    img.src = src
  })
}

function computeAverageHash(ctx: CanvasRenderingContext2D): string {
  const small = document.createElement('canvas')
  small.width = 8
  small.height = 8
  const sCtx = small.getContext('2d')
  if (!sCtx) return '0000000000000000'
  sCtx.drawImage(ctx.canvas, 0, 0, 8, 8)
  const pixels = sCtx.getImageData(0, 0, 8, 8).data
  const grays: number[] = []
  let sum = 0
  for (let i = 0; i < pixels.length; i += 4) {
    const g = 0.299 * pixels[i] + 0.587 * pixels[i + 1] + 0.114 * pixels[i + 2]
    grays.push(g)
    sum += g
  }
  const avg = sum / grays.length
  let hex = ''
  for (let nibble = 0; nibble < 16; nibble++) {
    let val = 0
    for (let bit = 0; bit < 4; bit++) {
      if (grays[nibble * 4 + bit] >= avg) {
        val |= 1 << (3 - bit)
      }
    }
    hex += val.toString(16)
  }
  return hex
}

/**
 * Loads an image URL or File, center-crops to 224x224 JPEG data URL,
 * and computes its 64-bit perceptual average hash.
 */
export async function processImageSource(
  source: string | File,
): Promise<{ dataUrl: string; hash: string }> {
  const objectUrl = typeof source === 'string' ? source : URL.createObjectURL(source)
  try {
    const img = await loadImage(objectUrl)
    const canvas = document.createElement('canvas')
    canvas.width = TARGET_SIZE
    canvas.height = TARGET_SIZE
    const ctx = canvas.getContext('2d')
    if (!ctx) throw new Error('Could not obtain 2D canvas context')

    // Center-crop cover
    const sw = img.naturalWidth || TARGET_SIZE
    const sh = img.naturalHeight || TARGET_SIZE
    const side = Math.min(sw, sh)
    const sx = (sw - side) / 2
    const sy = (sh - side) / 2
    ctx.drawImage(img, sx, sy, side, side, 0, 0, TARGET_SIZE, TARGET_SIZE)

    const hash = computeAverageHash(ctx)
    const dataUrl = canvas.toDataURL('image/jpeg', 0.85)
    return { dataUrl, hash }
  } finally {
    if (typeof source !== 'string') {
      URL.revokeObjectURL(objectUrl)
    }
  }
}

export function hammingDistanceHex(a: string, b: string): number {
  if (a.length !== b.length) return 64
  let dist = 0
  for (let i = 0; i < a.length; i++) {
    let x = parseInt(a[i], 16) ^ parseInt(b[i], 16)
    while (x > 0) {
      dist += x & 1
      x >>= 1
    }
  }
  return dist
}

/** Marks samples that are near-duplicates (Hamming distance <= 4 on 64-bit hash). */
export function flagDuplicates(samples: SampleImage[]): SampleImage[] {
  const dupIds = new Set<string>()
  for (let i = 0; i < samples.length; i++) {
    for (let j = i + 1; j < samples.length; j++) {
      if (hammingDistanceHex(samples[i].hash, samples[j].hash) <= 4) {
        dupIds.add(samples[i].id)
        dupIds.add(samples[j].id)
      }
    }
  }
  return samples.map((s) => ({
    ...s,
    isDuplicateHint: dupIds.has(s.id),
  }))
}
