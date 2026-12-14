import type { LayersModel, Tensor } from '@tensorflow/tfjs'
import { loadEmbeddingModel } from './embeddings'
import type { ClassDef } from './types'

interface TorchTensor {
  name: string
  shape: number[]
  values: Float32Array
}

const textEncoder = new TextEncoder()
const CRC_TABLE = (() => {
  const table = new Uint32Array(256)
  for (let index = 0; index < table.length; index++) {
    let value = index
    for (let bit = 0; bit < 8; bit++) {
      value = (value & 1) !== 0 ? 0xedb88320 ^ (value >>> 1) : value >>> 1
    }
    table[index] = value >>> 0
  }
  return table
})()

function concatenate(parts: Uint8Array[]): Uint8Array {
  const result = new Uint8Array(parts.reduce((total, part) => total + part.length, 0))
  let offset = 0
  for (const part of parts) {
    result.set(part, offset)
    offset += part.length
  }
  return result
}

function uint16(value: number): Uint8Array {
  const bytes = new Uint8Array(2)
  new DataView(bytes.buffer).setUint16(0, value, true)
  return bytes
}

function uint32(value: number): Uint8Array {
  const bytes = new Uint8Array(4)
  new DataView(bytes.buffer).setUint32(0, value >>> 0, true)
  return bytes
}

function crc32(data: Uint8Array): number {
  let crc = 0xffffffff
  for (const byte of data) {
    crc = CRC_TABLE[(crc ^ byte) & 0xff] ^ (crc >>> 8)
  }
  return (crc ^ 0xffffffff) >>> 0
}

function makeZip(entries: Array<{ name: string; data: Uint8Array }>): Uint8Array {
  const localRecords: Uint8Array[] = []
  const centralRecords: Uint8Array[] = []
  let offset = 0

  for (const item of entries) {
    const name = textEncoder.encode(item.name)
    const crc = crc32(item.data)
    const localHeader = concatenate([
      uint32(0x04034b50),
      uint16(20),
      uint16(0x0800),
      uint16(0),
      uint16(0),
      uint16(0x0021),
      uint32(crc),
      uint32(item.data.length),
      uint32(item.data.length),
      uint16(name.length),
      uint16(0),
      name,
    ])
    localRecords.push(localHeader, item.data)

    centralRecords.push(
      concatenate([
        uint32(0x02014b50),
        uint16(20),
        uint16(20),
        uint16(0x0800),
        uint16(0),
        uint16(0),
        uint16(0x0021),
        uint32(crc),
        uint32(item.data.length),
        uint32(item.data.length),
        uint16(name.length),
        uint16(0),
        uint16(0),
        uint16(0),
        uint16(0),
        uint32(0),
        uint32(offset),
        name,
      ]),
    )
    offset += localHeader.length + item.data.length
  }

  const centralDirectory = concatenate(centralRecords)
  const endRecord = concatenate([
    uint32(0x06054b50),
    uint16(0),
    uint16(0),
    uint16(entries.length),
    uint16(entries.length),
    uint32(centralDirectory.length),
    uint32(offset),
    uint16(0),
  ])
  return concatenate([...localRecords, centralDirectory, endRecord])
}

function pickleInt(value: number): Uint8Array {
  if (value >= 0 && value <= 0xff) {
    return concatenate([new Uint8Array([0x4b]), new Uint8Array([value])])
  }
  if (value >= 0 && value <= 0xffff) {
    return concatenate([new Uint8Array([0x4d]), uint16(value)])
  }
  return concatenate([new Uint8Array([0x4a]), uint32(value)])
}

function pickleString(value: string): Uint8Array {
  const encoded = textEncoder.encode(value)
  return concatenate([new Uint8Array([0x58]), uint32(encoded.length), encoded])
}

function pickleGlobal(moduleName: string, name: string): Uint8Array {
  return concatenate([
    new Uint8Array([0x63]),
    textEncoder.encode(`${moduleName}\n${name}\n`),
  ])
}

function pickleTuple(parts: Uint8Array[]): Uint8Array {
  if (parts.length === 0) return new Uint8Array([0x29])
  return concatenate([new Uint8Array([0x28]), ...parts, new Uint8Array([0x74])])
}

function pickleOrderedDict(entries: Array<[string, Uint8Array]>): Uint8Array {
  const parts: Uint8Array[] = [
    pickleGlobal('collections', 'OrderedDict'),
    new Uint8Array([0x29, 0x52]),
  ]
  if (entries.length > 0) {
    parts.push(new Uint8Array([0x28]))
    for (const [key, value] of entries) {
      parts.push(pickleString(key), value)
    }
    parts.push(new Uint8Array([0x75]))
  }
  return concatenate(parts)
}

function tensorBytes(values: Float32Array): Uint8Array {
  const bytes = new Uint8Array(values.length * 4)
  const view = new DataView(bytes.buffer)
  for (let index = 0; index < values.length; index++) {
    view.setFloat32(index * 4, values[index], true)
  }
  return bytes
}

function stridesFor(shape: number[]): number[] {
  const strides = new Array<number>(shape.length)
  let stride = 1
  for (let index = shape.length - 1; index >= 0; index--) {
    strides[index] = stride
    stride *= shape[index]
  }
  return strides
}

function pickleTensor(tensor: TorchTensor, storageKey: string): Uint8Array {
  const storageSize = tensor.values.length
  const storageId = concatenate([
    new Uint8Array([0x28]),
    pickleString('storage'),
    pickleGlobal('torch', 'FloatStorage'),
    pickleString(storageKey),
    pickleString('cpu'),
    pickleInt(storageSize),
    new Uint8Array([0x74, 0x51]),
  ])
  const shape = pickleTuple(tensor.shape.map(pickleInt))
  const strides = pickleTuple(stridesFor(tensor.shape).map(pickleInt))

  return concatenate([
    pickleGlobal('torch._utils', '_rebuild_tensor_v2'),
    new Uint8Array([0x28]),
    storageId,
    pickleInt(0),
    shape,
    strides,
    new Uint8Array([0x89, 0x7d]),
    pickleOrderedDict([]),
    new Uint8Array([0x74, 0x52]),
  ])
}

function transposeTensor(
  tensor: Tensor,
  values: Float32Array,
  permutation: number[],
  outputShape: number[],
): TorchTensor {
  const inputShape = tensor.shape
  const inputStrides = stridesFor(inputShape)
  const outputValues = new Float32Array(values.length)
  const outputStrides = stridesFor(outputShape)

  for (let outputIndex = 0; outputIndex < outputValues.length; outputIndex++) {
    let remaining = outputIndex
    let inputIndex = 0
    for (let axis = 0; axis < outputShape.length; axis++) {
      const coordinate = Math.floor(remaining / outputStrides[axis])
      remaining %= outputStrides[axis]
      inputIndex += coordinate * inputStrides[permutation[axis]]
    }
    outputValues[outputIndex] = values[inputIndex]
  }

  return { name: '', shape: outputShape, values: outputValues }
}

async function tensorValues(tensor: Tensor): Promise<Float32Array> {
  const data = await tensor.data()
  return Float32Array.from(data)
}

async function exportBackbone(model: LayersModel): Promise<TorchTensor[]> {
  const result: TorchTensor[] = []
  for (const layer of model.layers) {
    const layerType = layer.getClassName()
    if (layerType === 'Conv2D') {
      const weights = layer.getWeights()
      if (weights.length !== 1) throw new Error(`Unexpected weights for ${layer.name}.`)
      const kernel = weights[0]
      const values = await tensorValues(kernel)
      const [height, width, inputChannels, outputChannels] = kernel.shape
      const tensor = transposeTensor(
        kernel,
        values,
        [3, 2, 0, 1],
        [outputChannels, inputChannels, height, width],
      )
      tensor.name = `backbone.convs.${layer.name}.weight`
      result.push(tensor)
    } else if (layerType === 'DepthwiseConv2D') {
      const weights = layer.getWeights()
      if (weights.length !== 1) throw new Error(`Unexpected weights for ${layer.name}.`)
      const kernel = weights[0]
      const values = await tensorValues(kernel)
      const [height, width, inputChannels, multiplier] = kernel.shape
      const tensor = transposeTensor(
        kernel,
        values,
        [2, 3, 0, 1],
        [inputChannels, multiplier, height, width],
      )
      tensor.shape = [inputChannels * multiplier, 1, height, width]
      tensor.name = `backbone.depthwise_convs.${layer.name}.weight`
      result.push(tensor)
    } else if (layerType === 'BatchNormalization') {
      const weights = layer.getWeights()
      if (weights.length !== 4) throw new Error(`Unexpected weights for ${layer.name}.`)
      const suffixes = ['weight', 'bias', 'running_mean', 'running_var']
      for (let index = 0; index < weights.length; index++) {
        result.push({
          name: `backbone.norms.${layer.name}.${suffixes[index]}`,
          shape: weights[index].shape,
          values: await tensorValues(weights[index]),
        })
      }
    }
  }
  return result
}

async function exportClassifier(model: LayersModel, classes: ClassDef[]): Promise<TorchTensor[]> {
  const denseLayers = model.layers.filter((layer) => layer.getClassName() === 'Dense')
  if (denseLayers.length !== 2) {
    throw new Error('The trained classifier does not have the expected two dense layers.')
  }
  const result: TorchTensor[] = []
  const names = ['fc1', 'fc2']
  for (let layerIndex = 0; layerIndex < denseLayers.length; layerIndex++) {
    const weights = denseLayers[layerIndex].getWeights()
    if (weights.length !== 2) {
      throw new Error('The trained classifier weights are incomplete.')
    }
    const kernel = weights[0]
    const [inputSize, outputSize] = kernel.shape
    const transposedKernel = transposeTensor(
      kernel,
      await tensorValues(kernel),
      [1, 0],
      [outputSize, inputSize],
    )
    transposedKernel.name = `classifier.${names[layerIndex]}.weight`
    result.push(transposedKernel)
    result.push({
      name: `classifier.${names[layerIndex]}.bias`,
      shape: weights[1].shape,
      values: await tensorValues(weights[1]),
    })
  }

  if (denseLayers[0].getWeights()[0].shape[0] !== 512 ||
      denseLayers[0].getWeights()[0].shape[1] !== 32 ||
      denseLayers[1].getWeights()[0].shape[1] !== classes.length) {
    throw new Error('The trained classifier shape does not match the MobileNet v1 alpha 0.5 backbone.')
  }
  return result
}

function serializeCheckpoint(
  tensors: TorchTensor[],
  classNames: string[],
): Uint8Array {
  const storages: Array<{ key: string; data: Uint8Array }> = []
  const stateEntries: Array<[string, Uint8Array]> = []
  tensors.forEach((tensor, index) => {
    const key = String(index)
    stateEntries.push([tensor.name, pickleTensor(tensor, key)])
    storages.push({ key, data: tensorBytes(tensor.values) })
  })

  const metadataEntries: Array<[string, Uint8Array]> = [
    ['format', pickleString('image-classification-lab-pytorch')],
    ['version', pickleInt(1)],
    ['architecture', pickleString('mobilenet_v1_050_224_dense32')],
    ['feature_extractor', pickleString('mobilenet_v1_050_224')],
    ['class_names', concatenate([
      new Uint8Array([0x5d, 0x28]),
      ...classNames.map(pickleString),
      new Uint8Array([0x65]),
    ])],
    ['image_size', pickleInt(224)],
    ['normalization', pickleString('RGB pixels / 127.5 - 1')],
    ['model_state_dict', pickleOrderedDict(stateEntries)],
  ]
  const dataPickle = concatenate([
    new Uint8Array([0x80, 0x02, 0x7d, 0x28]),
    ...metadataEntries.flatMap(([key, value]) => [pickleString(key), value]),
    new Uint8Array([0x75, 0x2e]),
  ])

  const prefix = 'image_classification_lab/'
  return makeZip([
    { name: `${prefix}data.pkl`, data: dataPickle },
    { name: `${prefix}byteorder`, data: textEncoder.encode('little') },
    ...storages.map(({ key, data }) => ({ name: `${prefix}data/${key}`, data })),
    { name: `${prefix}version`, data: textEncoder.encode('3\n') },
    {
      name: `${prefix}.data/serialization_id`,
      data: textEncoder.encode('0000000000000000000000000000000000000000'),
    },
  ])
}

export async function createPyTorchCheckpoint(
  trainedHead: LayersModel,
  classes: ClassDef[],
): Promise<Blob> {
  if (classes.length < 2 || classes.length > 5) {
    throw new Error('The trained model must have between 2 and 5 classes.')
  }
  const backbone = await loadEmbeddingModel()
  const tensors = [
    ...(await exportBackbone(backbone)),
    ...(await exportClassifier(trainedHead, classes)),
  ]
  if (tensors.length === 0) throw new Error('No trained model weights were available to export.')

  const archive = serializeCheckpoint(tensors, classes.map((cls) => cls.name))
  const blobBuffer = new ArrayBuffer(archive.byteLength)
  new Uint8Array(blobBuffer).set(archive)
  return new Blob([blobBuffer], { type: 'application/vnd.pytorch.pytorch' })
}
