"""CSV columns shared by the audit (writer) and the statistics (reader)."""
import math

ID = ['model', 'module', 'layer', 'projection', 'expert']
RATIOS = ['joint_over_sum', 'sum_underestimate_percent', 'joint_over_charged', 'sequential_over_joint',
          'comp_over_joint', 'comp_extra_percent', 'stored_over_comp']
COSTS = ['sum_cost', 'sum_cost_cholesky_prices', 'charged_cost', 'joint_cost', 'sequential_cost',
         'comp_cost', 'stored_cost']
MATRIX_FIELDS = [*ID, 'rows', 'columns', 'budget', *COSTS, 'stored_over_budget', *RATIOS,
                 'rounding_only_cost', 'cast_aligned_only_cost', 'stored_cost_undamped', 'cutoff_sum',
                 'budget_closed_form', 'kept_entries', 'changed_entries', 'bf16_only_changed_entries',
                 'distinct_masks', 'kept_violations_pre', 'kept_violations_stored', 'mask_source',
                 'replay_mismatched_entries', 'replay_max_abs_difference', 'replay_masks_match',
                 'mask_sha256', 'base_dtype', 'stored_dtype', 'calibration_tokens', 'inverse_residual',
                 'joint_max_free_gradient', 'joint_crosscheck_relative_error', 'flags', 'numerical_status']
ROW_FIELDS = [*ID, 'row', 'columns', 'kept', *COSTS, *RATIOS, 'numerical_status']
TILE_FIELDS = [*ID, 'start', 'stop', 'kept_entries', 'budget', 'charged_cost', 'comp_isolated_cost',
               'comp_increment', 'stored_isolated_cost', 'stored_increment']
UNAVAILABLE, UNDEFINED, INFINITE = 'unavailable', 'undefined', 'inf'


def encode(record):
    """Exact float text. Missing, 0/0 and x/0 stay visibly different from each other."""
    def text(name, v):
        if v is None:
            return 'none' if name == 'expert' else UNAVAILABLE
        if isinstance(v, float) and math.isnan(v):
            return UNDEFINED
        if isinstance(v, float) and math.isinf(v):
            return INFINITE if v > 0 else '-inf'
        return v
    return {k: text(k, v) for k, v in record.items()}


def number(text):
    """CSV text to float; None when unavailable or undefined."""
    return None if text in (UNAVAILABLE, UNDEFINED, 'none', '') else float(text)
