import { useMemo, useState } from 'react'
import { ArrowRight, GitCommit, ZoomIn, ZoomOut } from 'lucide-react'
import type { SampleHistory, TrainingResult, TreeNode } from './types'

interface TreeDiagramPanelProps {
  result: TrainingResult
  round: number
  onRoundChange: (round: number) => void
  selectedSample: string
  sampleHistory: SampleHistory[]
}

interface PositionedNode {
  node: TreeNode
  x: number
  y: number
  depth: number
}

function layoutTree(nodes: TreeNode[]): { positioned: PositionedNode[]; width: number; height: number } {
  if (!nodes.length) return { positioned: [], width: 400, height: 200 }
  const byId = new Map<number, TreeNode>(nodes.map((n) => [n.id, n]))
  const depthMap = new Map<number, number>()
  const assignDepth = (id: number, d: number) => {
    depthMap.set(id, d)
    const n = byId.get(id)
    if (!n || n.is_leaf) return
    if (n.left !== null) assignDepth(n.left, d + 1)
    if (n.right !== null) assignDepth(n.right, d + 1)
  }
  assignDepth(0, 0)

  let leafCounter = 0
  const xMap = new Map<number, number>()
  const assignX = (id: number): number => {
    const n = byId.get(id)
    if (!n) return 0
    if (n.is_leaf || n.left === null || n.right === null) {
      const x = leafCounter++
      xMap.set(id, x)
      return x
    }
    const lx = assignX(n.left)
    const rx = assignX(n.right)
    const cx = (lx + rx) / 2
    xMap.set(id, cx)
    return cx
  }
  assignX(0)

  const maxDepth = Math.max(0, ...depthMap.values())
  const xGap = 152
  const yGap = 104
  const padX = 88
  const padY = 52
  const positioned: PositionedNode[] = nodes
    .filter((n) => xMap.has(n.id))
    .map((n) => ({
      node: n,
      x: padX + (xMap.get(n.id) ?? 0) * xGap,
      y: padY + (depthMap.get(n.id) ?? 0) * yGap,
      depth: depthMap.get(n.id) ?? 0,
    }))

  const width = Math.max(460, padX * 2 + Math.max(0, leafCounter - 1) * xGap)
  const height = Math.max(240, padY * 2 + maxDepth * yGap + 40)
  return { positioned, width, height }
}

export default function TreeDiagramPanel({
  result,
  round,
  onRoundChange,
  selectedSample,
  sampleHistory,
}: TreeDiagramPanelProps) {
  const [classTreeIdx, setClassTreeIdx] = useState(0)
  const [zoom, setZoom] = useState(1.15)
  const [activeNodeId, setActiveNodeId] = useState<number | null>(null)

  const treeMeta = result.trees[Math.max(0, round - 1)] ?? result.trees[0]
  const classTrees = treeMeta?.class_trees ?? []
  const safeClassIdx = Math.min(classTreeIdx, Math.max(0, classTrees.length - 1))
  const activeClassTree = classTrees[safeClassIdx]

  const sampleEntry = sampleHistory.find((s) => s.sample_id === selectedSample) ?? sampleHistory[0]
  const stagePoint = sampleEntry?.history[Math.max(0, round - 1)]
  const pathSet = useMemo(() => new Set(stagePoint?.path_nodes ?? []), [stagePoint])

  const { positioned, width, height } = useMemo(
    () => layoutTree(activeClassTree?.nodes ?? []),
    [activeClassTree]
  )
  const posMap = useMemo(() => new Map(positioned.map((p) => [p.node.id, p])), [positioned])
  const selectedNode = activeNodeId !== null ? posMap.get(activeNodeId)?.node ?? null : null

  return (
    <div className="module-stack">
      {stagePoint && (
        <section className="panel stage-equation-card">
          <div className="eyebrow">EXACT ADDITIVE UPDATE · ROW {sampleEntry?.sample_id} · ROUND {round}</div>
          <div className="equation-flow">
            <div>
              <small>Previous score Fₘ₋₁(x)</small>
              <strong>{(stagePoint.prev_score ?? 0).toFixed(4)}</strong>
            </div>
            <span className="eq-op">+</span>
            <div>
              <small>Learning rate η</small>
              <strong className="warn-text">{result.summary.learning_rate.toFixed(3)}</strong>
            </div>
            <span className="eq-op">×</span>
            <div>
              <small>Tree output hₘ(x)</small>
              <strong style={{ color: '#51d1d0' }}>{(stagePoint.raw_tree_output ?? 0).toFixed(4)}</strong>
            </div>
            <ArrowRight size={15} className="eq-arrow" />
            <div className="eq-update">
              <small>Scaled update η·hₘ(x)</small>
              <strong className={(stagePoint.scaled_update ?? 0) >= 0 ? 'good-text' : 'positive-text'}>
                {(stagePoint.scaled_update ?? 0) >= 0 ? '+' : ''}{(stagePoint.scaled_update ?? 0).toFixed(4)}
              </strong>
            </div>
            <ArrowRight size={15} className="eq-arrow" />
            <div className="eq-final">
              <small>New score Fₘ(x)</small>
              <strong>{(stagePoint.new_score ?? 0).toFixed(4)}</strong>
            </div>
          </div>
          <p className="equation-note">
            {result.summary.task === 'classification'
              ? 'Classification trees update the raw log-odds / margin score before the sigmoid/softmax link converts it to probabilities.'
              : result.summary.loss === 'squared_error'
                ? 'For squared-error regression, raw residuals yᵢ − Fₘ₋₁(xᵢ) are exact negative gradients.'
                : `For ${result.summary.loss?.replace('_', ' ')} loss, trees fit pseudo-residuals (negative gradients of the chosen loss).`}
          </p>
        </section>
      )}

      <section className="panel explorer-card separated-card">
        <div className="panel-title-row">
          <div>
            <h3>Interactive decision tree · Round {round}</h3>
            <p>
              {activeClassTree
                ? `Target: ${activeClassTree.class_label} · Depth ${activeClassTree.depth} · ${activeClassTree.leaves} leaves · orange path traces Row ${sampleEntry?.sample_id ?? '—'}`
                : 'Tree node structure is available for rounds 1–120.'}
            </p>
          </div>
          <div className="tree-toolbar">
            {classTrees.length > 1 && (
              <select className="inline-select" value={safeClassIdx} onChange={(e) => setClassTreeIdx(Number(e.target.value))}>
                {classTrees.map((ct, idx) => (
                  <option key={ct.class_label} value={idx}>Class: {ct.class_label}</option>
                ))}
              </select>
            )}
            <button className="icon-button" onClick={() => setZoom((z) => Math.max(0.55, Number((z - 0.15).toFixed(2))))} title="Zoom out"><ZoomOut size={14} /></button>
            <button className="icon-button" onClick={() => setZoom((z) => Math.min(1.8, Number((z + 0.15).toFixed(2))))} title="Zoom in"><ZoomIn size={14} /></button>
            <span className="round-pill">{Math.round(zoom * 100)}%</span>
          </div>
        </div>

        <div className="tree-svg-scroll">
          {activeClassTree ? (
            <svg
              width={width * zoom}
              height={height * zoom}
              viewBox={`0 0 ${width} ${height}`}
              className="tree-svg"
            >
              {/* Edges */}
              {positioned.map(({ node, x, y }) => {
                if (node.is_leaf) return null
                return (
                  <g key={`edges-${node.id}`}>
                    {[
                      { childId: node.left, label: '≤ Yes' },
                      { childId: node.right, label: '> No' },
                    ].map(({ childId, label }) => {
                      if (childId === null) return null
                      const child = posMap.get(childId)
                      if (!child) return null
                      const onPath = pathSet.has(node.id) && pathSet.has(childId)
                      return (
                        <g key={`edge-${node.id}-${childId}`}>
                          <path
                            d={`M ${x} ${y + 24} C ${x} ${(y + child.y) / 2}, ${child.x} ${(y + child.y) / 2}, ${child.x} ${child.y - 24}`}
                            fill="none"
                            stroke={onPath ? '#ffad42' : '#2f4042'}
                            strokeWidth={onPath ? 3 : 1.5}
                            strokeDasharray={onPath ? undefined : '0'}
                          />
                          <text
                            x={(x + child.x) / 2}
                            y={(y + child.y) / 2 - 4}
                            textAnchor="middle"
                            fontSize={8.5}
                            fill={onPath ? '#ffd384' : '#718380'}
                            fontFamily="DM Mono, monospace"
                          >
                            {label}
                          </text>
                        </g>
                      )
                    })}
                  </g>
                )
              })}

              {/* Nodes */}
              {positioned.map(({ node, x, y }) => {
                const onPath = pathSet.has(node.id)
                const isSelected = activeNodeId === node.id
                const w = 136
                const h = 50
                return (
                  <g
                    key={`node-${node.id}`}
                    transform={`translate(${x - w / 2}, ${y - h / 2})`}
                    onClick={() => setActiveNodeId(node.id)}
                    style={{ cursor: 'pointer' }}
                  >
                    <rect
                      width={w}
                      height={h}
                      rx={7}
                      fill={node.is_leaf ? (onPath ? '#352212' : '#18141c') : (onPath ? '#1e2c22' : '#111a1c')}
                      stroke={isSelected ? '#65e781' : onPath ? '#ffad42' : node.is_leaf ? '#8d3a60' : '#35494a'}
                      strokeWidth={isSelected || onPath ? 2.2 : 1.2}
                    />
                    {node.is_leaf ? (
                      <>
                        <text x={w / 2} y={18} textAnchor="middle" fontSize={9.5} fontWeight={600} fill={onPath ? '#ffd384' : '#ff8fb8'} fontFamily="Space Grotesk, sans-serif">
                          LEAF h = {node.value >= 0 ? '+' : ''}{node.value.toFixed(3)}
                        </text>
                        <text x={w / 2} y={32} textAnchor="middle" fontSize={8} fill="#95a7a4" fontFamily="DM Mono, monospace">
                          η·h = {(result.summary.learning_rate * node.value).toFixed(4)}
                        </text>
                        <text x={w / 2} y={43} textAnchor="middle" fontSize={7.5} fill="#718380" fontFamily="DM Mono, monospace">
                          n = {node.n_samples}
                        </text>
                      </>
                    ) : (
                      <>
                        <text x={w / 2} y={17} textAnchor="middle" fontSize={9} fontWeight={600} fill="#edf3f0" fontFamily="Space Grotesk, sans-serif">
                          {(node.feature ?? '').slice(0, 18)}
                        </text>
                        <text x={w / 2} y={31} textAnchor="middle" fontSize={8.5} fill={onPath ? '#ffcf7a' : '#65e781'} fontFamily="DM Mono, monospace">
                          ≤ {node.threshold?.toFixed(3)}
                        </text>
                        <text x={w / 2} y={43} textAnchor="middle" fontSize={7.5} fill="#7e918e" fontFamily="DM Mono, monospace">
                          n={node.n_samples} · imp={node.impurity.toFixed(3)}
                        </text>
                      </>
                    )}
                  </g>
                )
              })}
            </svg>
          ) : (
            <div className="empty-chart">Tree node internals are exported for the first 120 rounds. Move the round slider below 120 to inspect this tree.</div>
          )}
        </div>

        {selectedNode && (
          <div className="node-detail-strip">
            <GitCommit size={14} />
            <span>
              <b>Node #{selectedNode.id}</b> · {selectedNode.is_leaf ? 'Leaf node' : `Split on ${selectedNode.feature} ≤ ${selectedNode.threshold}`} · Samples: <b>{selectedNode.n_samples}</b> · Impurity: <b>{selectedNode.impurity}</b> · Raw value: <b>{selectedNode.value}</b>
            </span>
          </div>
        )}

        <div className="tree-timeline">
          <span>Click any boosting round to load its weak learner (early vs. middle vs. late trees)</span>
          <div>
            {result.trees.map((t) => (
              <button
                key={t.round}
                className={t.round === round ? 'current' : ''}
                title={`Round ${t.round}: depth ${t.depth}, ${t.leaves} leaves`}
                onClick={() => { onRoundChange(t.round); setActiveNodeId(null) }}
              />
            ))}
          </div>
        </div>
      </section>
    </div>
  )
}
