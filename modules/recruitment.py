"""FCR recruitment characteristic from RecruitmentCurve.m and the project paper."""
import numpy as np
from modules.subject_parameters import get_subject_parameters

def recruitment_curve(stimulation, subject_id=1):
    p = get_subject_parameters(subject_id)
    u = np.clip(np.asarray(stimulation, dtype=float), 0.0, 1.0)
    s = p['uc'] * np.tanh(p['uh'] * (u - p['xc'])) + p['yc']
    s = np.maximum(s, 0.0)
    # Subject 16 includes the threshold-dependent paralyzed-subject parameter change in RecruitmentCurve.m.
    if int(subject_id) == 16:
        s = np.where(u > 0.62, 0.5 * np.tanh(1.0 * (u - 0.1)) + 0.1,
                     np.where(u > 0.60, 0.5 * np.tanh(1.0 * (u - 0.0)), s))
    return np.clip(s, 0.0, 1.0)
