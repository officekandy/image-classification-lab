import { useEffect, useRef, useState, type ChangeEvent } from 'react'
import { processImageSource } from '../imageUtils'
import type { ClassDef } from '../types'
import { ClassBadge } from './ClassBadge'

interface TryScreenProps {
  classes: ClassDef[]
  hasTrained: boolean
  onPredict: (dataUrl: string) => Promise<Record<string, number>>
  onBackToTrain: () => void
}

interface TryPrediction {
  previewUrl: string
  sourceLabel: string
  scores: Array<{ cls: ClassDef; prob: number }>
}

function getCameraErrorMessage(error: unknown): string {
  if (error instanceof DOMException && error.name === 'NotAllowedError') {
    return 'Camera access was denied. Allow camera access in your browser settings, then try again.'
  }
  if (error instanceof DOMException && error.name === 'NotFoundError') {
    return 'No camera was found. You can still upload an image to try the model.'
  }
  return error instanceof Error ? error.message : 'Could not start the webcam.'
}

export function TryScreen({ classes, hasTrained, onPredict, onBackToTrain }: TryScreenProps) {
  const fileInputRef = useRef<HTMLInputElement>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  const cameraRequestIdRef = useRef(0)
  const [prediction, setPrediction] = useState<TryPrediction | null>(null)
  const [cameraStream, setCameraStream] = useState<MediaStream | null>(null)
  const [cameraError, setCameraError] = useState<string | null>(null)
  const [inputError, setInputError] = useState<string | null>(null)
  const [isPredicting, setIsPredicting] = useState(false)
  const [isStartingCamera, setIsStartingCamera] = useState(false)

  useEffect(() => {
    if (!cameraStream || !videoRef.current) return
    const stream = cameraStream
    const requestId = cameraRequestIdRef.current
    const video = videoRef.current
    video.srcObject = stream
    video.play().catch((error: unknown) => {
      if (requestId === cameraRequestIdRef.current) {
        setCameraError(getCameraErrorMessage(error))
      }
    })
    return () => {
      stream.getTracks().forEach((track) => track.stop())
    }
  }, [cameraStream])

  useEffect(() => () => {
    cameraRequestIdRef.current++
  }, [])

  const runPrediction = async (
    sourceLabel: string,
    prepareImage: () => Promise<string>,
  ) => {
    setIsPredicting(true)
    setInputError(null)
    setCameraError(null)
    setPrediction(null)
    try {
      const previewUrl = await prepareImage()
      const probabilities = await onPredict(previewUrl)
      const scores = classes
        .map((cls) => {
          const prob = probabilities[cls.id]
          if (!Number.isFinite(prob) || prob < 0) {
            throw new Error(`The model did not return a valid score for ${cls.name}.`)
          }
          return { cls, prob }
        })
        .sort((a, b) => b.prob - a.prob)
      setPrediction({ previewUrl, sourceLabel, scores })
    } catch (error) {
      setInputError(error instanceof Error ? error.message : 'Could not predict this image.')
    } finally {
      setIsPredicting(false)
    }
  }

  const handleUpload = (event: ChangeEvent<HTMLInputElement>) => {
    const input = event.currentTarget
    const file = input.files?.[0]
    input.value = ''
    if (!file) return
    handleStopWebcam()
    void runPrediction(file.name, async () => {
      const { dataUrl } = await processImageSource(file)
      return dataUrl
    })
  }

  const handleStartWebcam = async () => {
    const requestId = ++cameraRequestIdRef.current
    setCameraError(null)
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError('This browser does not support webcam access. You can upload an image instead.')
      return
    }
    setIsStartingCamera(true)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: true,
        audio: false,
      })
      if (requestId !== cameraRequestIdRef.current) {
        stream.getTracks().forEach((track) => track.stop())
        return
      }
      setCameraStream(stream)
    } catch (error) {
      if (requestId === cameraRequestIdRef.current) {
        setCameraError(getCameraErrorMessage(error))
      }
    } finally {
      if (requestId === cameraRequestIdRef.current) setIsStartingCamera(false)
    }
  }

  const handleStopWebcam = () => {
    cameraRequestIdRef.current++
    setIsStartingCamera(false)
    setCameraStream(null)
  }

  const handleFreezeFrame = () => {
    const video = videoRef.current
    if (!video || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
      setCameraError('The webcam is not ready yet. Wait for the preview, then try again.')
      return
    }
    if (video.videoWidth === 0 || video.videoHeight === 0) {
      setCameraError('The webcam has not supplied a frame yet. Wait for the preview, then try again.')
      return
    }

    const canvas = document.createElement('canvas')
    canvas.width = 224
    canvas.height = 224
    const context = canvas.getContext('2d')
    if (!context) {
      setCameraError('Could not capture a frame from the webcam.')
      return
    }

    const side = Math.min(video.videoWidth, video.videoHeight)
    const sx = (video.videoWidth - side) / 2
    const sy = (video.videoHeight - side) / 2
    context.drawImage(video, sx, sy, side, side, 0, 0, canvas.width, canvas.height)
    const dataUrl = canvas.toDataURL('image/jpeg', 0.9)
    cameraRequestIdRef.current++
    setCameraError(null)
    setIsStartingCamera(false)
    setCameraStream(null)
    void runPrediction('Frozen webcam frame (never saved)', async () => dataUrl)
  }

  const top = prediction?.scores[0]

  return (
    <div className="screen-stack">
      <div className="screen-bar">
        <div>
          <h1>Try it on a new image</h1>
          <p className="subtitle">
            Upload an image or freeze one webcam frame to see what your model predicts.
          </p>
        </div>
        {!hasTrained && (
          <button type="button" className="primary-btn" onClick={onBackToTrain}>
            Run training first
          </button>
        )}
      </div>

      <div className="notice info" role="note">
        <strong>Important:</strong> The model always picks one of its {classes.length} classes — even if you show it something completely unrelated. High confidence does not mean correct.
      </div>

      {!hasTrained && (
        <div className="notice warn" role="status">
          Train a model before uploading an image or starting the webcam.
        </div>
      )}

      {inputError && (
        <div className="notice warn" role="alert">
          {inputError}
        </div>
      )}
      {cameraError && (
        <div className="notice warn" role="alert">
          {cameraError}
        </div>
      )}

      <div className="try-layout">
        <section className="panel try-input-panel" aria-label="Test image input">
          <h2>1. Choose an input</h2>
          <div className="try-actions">
            <button
              type="button"
              className="primary-btn"
              disabled={!hasTrained || isPredicting}
              onClick={() => fileInputRef.current?.click()}
            >
              Upload an image
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              onChange={handleUpload}
              disabled={!hasTrained || isPredicting}
              hidden
            />
            {!cameraStream && (
              <button
                type="button"
                className="secondary-btn"
                disabled={!hasTrained || isPredicting || isStartingCamera}
                onClick={handleStartWebcam}
              >
                {isStartingCamera ? 'Waiting for camera...' : 'Start webcam'}
              </button>
            )}
          </div>

          {cameraStream && (
            <div className="camera-preview">
              <video ref={videoRef} autoPlay muted playsInline aria-label="Live webcam preview" />
              <div className="try-actions">
                <button type="button" className="primary-btn" disabled={isPredicting} onClick={handleFreezeFrame}>
                  Freeze one frame
                </button>
                <button type="button" className="secondary-btn" onClick={handleStopWebcam}>
                  Stop webcam
                </button>
              </div>
            </div>
          )}

          <p className="hint-text">
            Webcam frames are used only for a single prediction and are never added to your dataset or saved.
          </p>
          {isPredicting && (
            <p className="hint-text" role="status" aria-live="polite">
              Preparing image and running prediction...
            </p>
          )}

          {prediction && (
            <div className="try-preview-box">
              <img src={prediction.previewUrl} alt={prediction.sourceLabel} />
              <div className="hint-text">{prediction.sourceLabel}</div>
            </div>
          )}
        </section>

        <section className="panel try-output-panel" aria-label="Prediction confidence">
          <h2>2. Model confidence</h2>
          {prediction && top ? (
            <>
              <div className="top-prediction">
                <span>Top pick:</span>
                <ClassBadge cls={top.cls} />
                <strong>{(top.prob * 100).toFixed(1)}%</strong>
              </div>

              <div className="prob-bars">
                {prediction.scores.map(({ cls, prob }) => (
                  <div key={cls.id} className="prob-row">
                    <div className="prob-row-label">
                      <ClassBadge cls={cls} />
                      <span>{(prob * 100).toFixed(1)}%</span>
                    </div>
                    <div className="prob-track">
                      <div
                        className="prob-fill"
                        style={{ width: `${Math.round(prob * 100)}%`, backgroundColor: cls.color }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </>
          ) : (
            <p className="hint-text">Upload an image or freeze a frame to inspect real model predictions.</p>
          )}
        </section>
      </div>
    </div>
  )
}
