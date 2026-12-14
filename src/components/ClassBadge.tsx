import type { ClassDef, ClassShape } from '../types'

export function ShapeGlyph({
  shape,
  color,
  size = 14,
}: {
  shape: ClassShape
  color: string
  size?: number
}) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 16 16"
      aria-hidden="true"
      style={{ flexShrink: 0, display: 'inline-block', verticalAlign: 'middle' }}
    >
      {shape === 'circle' && <circle cx="8" cy="8" r="6" fill={color} />}
      {shape === 'square' && <rect x="2.5" y="2.5" width="11" height="11" rx="1.5" fill={color} />}
      {shape === 'triangle' && <polygon points="8,2 14.5,13.5 1.5,13.5" fill={color} />}
      {shape === 'diamond' && <polygon points="8,1.5 14.5,8 8,14.5 1.5,8" fill={color} />}
      {shape === 'hexagon' && <polygon points="8,1.5 13.8,4.8 13.8,11.2 8,14.5 2.2,11.2 2.2,4.8" fill={color} />}
    </svg>
  )
}

export function ClassBadge({
  cls,
  count,
}: {
  cls: ClassDef
  count?: number
}) {
  return (
    <span className="class-badge">
      <ShapeGlyph shape={cls.shape} color={cls.color} size={13} />
      <span>{cls.name}</span>
      {typeof count === 'number' && <span className="class-badge-count">{count}</span>}
    </span>
  )
}
