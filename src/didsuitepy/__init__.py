"""Same-language estimator orchestration; no R or Stata runtime calls."""
from .assignments import AssignmentSet, assignment_set
from .suite import didsuite, SuiteResult

__version__ = "0.2.0"
__all__ = ["didsuite", "SuiteResult", "AssignmentSet", "assignment_set"]
