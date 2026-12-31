export type Task = 'classification' | 'regression'
export type ImputationMethod = 'mean' | 'median' | 'mode'

export interface DatasetInfo {
  id: string
  name: string
  task: Task
  target: string
  description?: string
}

export interface DatasetInput {
  rows: Record<string, unknown>[]
  target: string
  task: Task
  imputation: Record<string, ImputationMethod>
}

export interface ModelParameters {
  n_estimators: number
  learning_rate: number
  max_depth: number
  min_samples_split: number
  min_samples_leaf: number
  subsample: number
  max_features: string
  loss: string
  criterion: 'friedman_mse' | 'squared_error'
  ccp_alpha: number
  early_stopping: boolean
  validation_fraction: number
  n_iter_no_change: number
  random_state: number
}

export interface ModelSummary {
  model_type: string
  task: Task
  dataset: string
  target: string
  n_estimators: number
  requested_estimators?: number
  best_round?: number
  early_stopped?: boolean
  learning_rate: number
  max_depth: number
  min_samples_split?: number
  min_samples_leaf?: number
  subsample: number
  max_features?: string
  loss?: string
  criterion?: string
  ccp_alpha?: number
  random_state?: number
  score: number
  score_label: string
  final_loss: number
  loss_label: string
  training_time: number
  train_rows: number
  validation_rows: number
  feature_names: string[]
  numeric_features?: string[]
  classes: (string | number)[]
  sklearn_version?: string
}

export interface RoundMetric {
  round: number
  train_loss: number
  valid_loss: number
  train_score: number
  valid_score: number
  train_mae?: number
  valid_mae?: number
  train_rmse?: number
  valid_rmse?: number
}

export interface TreeNode {
  id: number
  is_leaf: boolean
  feature: string | null
  threshold: number | null
  n_samples: number
  impurity: number
  value: number
  left: number | null
  right: number | null
}

export interface ClassTree {
  class_index: number
  class_label: string
  depth: number
  leaves: number
  nodes: TreeNode[]
}

export interface TreeMetadata {
  round: number
  depth: number
  leaves: number
  split_features: string[]
  weight: number
  class_trees?: ClassTree[]
}

export interface LocalEffect {
  feature: string
  value: unknown
  effect: number
}

export interface ModelSample {
  sample_id: string
  features: Record<string, unknown>
  actual: string | number
  prediction: string | number
  confidence: number | null
  residual: number
  abs_error: number
  correct: boolean | null
  base_value?: number
  local_effects: LocalEffect[]
  probabilities?: Record<string, number> | null
}

export interface SampleHistoryPoint {
  round: number
  prediction: string | number
  residual: number
  abs_error: number
  prev_score?: number
  raw_tree_output?: number
  scaled_update?: number
  new_score?: number
  path_nodes?: number[]
  probabilities?: number[] | null
}

export interface SampleHistory {
  sample_id: string
  history: SampleHistoryPoint[]
}

export interface DecisionBoundary {
  dataset: string
  x_feature: string
  y_feature: string
  x_values: number[]
  y_values: number[]
  surface: (string | number)[][]
  surface_history: { round: number; surface: (string | number)[][] }[]
  points: {
    sample_id: string
    x: number
    y: number
    actual: string | number
    prediction: string | number
  }[]
  classes: (string | number)[]
  task: Task
}

export interface AttributionPoint {
  sample_id: string
  shap: number
  value: number | string
}

export interface GlobalAttribution {
  feature: string
  mean_abs: number
  points: AttributionPoint[]
}

export interface PdpIceData {
  feature: string
  grid: number[]
  pdp: number[]
  ice: number[][]
  sample_ids: string[]
}

export interface LearningCurveData {
  sizes: number[]
  train_scores: number[]
  valid_scores: number[]
  metric_label: string
}

export interface BinaryThresholdData {
  y_true: number[]
  probs: number[]
  pos_label: string
  neg_label: string
}

export interface RegressionEvaluation {
  task: 'regression'
  metrics: {
    mae: number
    mse: number
    rmse: number
    r2: number
    median_ae: number
    residual_mean: number
    residual_std: number
  }
  residual_histogram: { counts: number[]; edges: number[] }
  actual_vs_predicted: { actual: number; predicted: number; residual: number }[]
  learning_curve?: LearningCurveData | null
}

export interface ClassificationEvaluation {
  task: 'classification'
  metrics: {
    accuracy: number
    precision_macro: number
    recall_macro: number
    f1_macro: number
    log_loss: number
    roc_auc: number | null
    pr_auc: number | null
  }
  classes: string[]
  per_class: { label: string; precision: number; recall: number; f1: number; support: number }[]
  confusion_matrix: number[][]
  confusion_matrix_normalized: number[][]
  roc_curves: { label: string; auc: number; fpr: number[]; tpr: number[] }[]
  pr_curves: { label: string; ap: number; recall: number[]; precision: number[] }[]
  calibration_curves: { label: string; prob_pred: number[]; prob_true: number[]; counts: number[] }[]
  learning_curve?: LearningCurveData | null
  binary_threshold_data?: BinaryThresholdData | null
}

export type EvaluationSuite = RegressionEvaluation | ClassificationEvaluation

export interface DatasetFeatureStat {
  name: string
  dtype: 'numeric' | 'categorical'
  missing: number
  unique: number
  min?: number | null
  max?: number | null
  mean?: number | null
  median?: number | null
  std?: number | null
  histogram?: { counts: number[]; edges: number[] }
  top_values?: { label: string; count: number }[]
}

export interface DatasetProfile {
  rows: number
  features: DatasetFeatureStat[]
  target_distribution:
    | { type: 'categorical'; labels: string[]; counts: number[] }
    | { type: 'numeric'; counts: number[]; edges: number[] }
  correlation: { features: string[]; values: number[][] } | null
}

export interface TrainingResult {
  model_id: string
  summary: ModelSummary
  rounds: RoundMetric[]
  trees: TreeMetadata[]
  feature_importance: { feature: string; importance: number }[]
  split_importance: { feature: string; count: number }[]
  permutation_importance: { feature: string; importance: number; std: number }[]
  global_attributions: GlobalAttribution[]
  pdp_ice: PdpIceData | null
  samples: ModelSample[]
  sample_history: SampleHistory[]
  boundary: DecisionBoundary | null
  evaluation: EvaluationSuite
  dataset_profile: DatasetProfile
  selected_sample: ModelSample | null
  base_value: number
}

export interface ExploreResult {
  mode: '1d' | '2d' | '3d'
  x_feature: string
  y_feature?: string
  z_feature?: string
  reference_rule: string
  grid_size?: number
  task: Task
  classes: (string | number)[]
  class_index: number
  x_grid: number[]
  y_grid?: number[]
  prediction_curve?: number[]
  stage_curve?: number[]
  pdp_ice?: PdpIceData
  z_surface?: number[][]
  region_grid?: number[][] | null
  points: {
    sample_id: string[]
    x: number[]
    y?: number[]
    z?: number[]
    actual: (string | number)[]
    predicted: (string | number)[]
    residual: number[]
    abs_error?: number[]
    prob?: number[] | null
  }
}

export interface ExperimentResult {
  experiment: 'one_factor' | 'lr_estimators' | 'depth_leaf' | 'seeds'
  factor?: string
  score_label: string
  loss_label: string
  x_label?: string
  y_label?: string
  x_values?: number[]
  y_values?: number[]
  scores?: number[][]
  losses?: number[][]
  points?: { value: number; score: number; loss: number; time: number }[]
  results?: { seed: number; score: number; loss: number; time: number }[]
  mean_score?: number
  std_score?: number
}

export interface CompareModelEntry {
  name: string
  available: boolean
  version: string | null
  strategy: string
  score: number | null
  loss: number | null
  extra_metric_label: string | null
  extra_metric: number | null
  training_time: number | null
  note?: string | null
}

export interface CompareResult {
  task: Task
  dataset: string
  score_label: string
  loss_label: string
  train_rows: number
  validation_rows: number
  random_state: number
  models: CompareModelEntry[]
}
