"""Subject-specific FCR recruitment parameters transcribed from SubjectParam.m."""
SUBJECTS = {
 1: (0.462, 6.700, 0.297, 0.025), 2: (0.453, 6.964, 0.297, 0.134),
 3: (0.319, 3.362, 0.479, 0.239), 4: (0.582, 7.041, 0.517, 0.220),
 5: (0.729, 4.310, 0.304, 0.018), 6: (0.430, 4.370, 0.550, 0.330),
 7: (0.470, 4.450, 0.300, 0.200), 8: (0.290, 4.600, 0.470, 0.275),
 9: (0.275, 3.500, 0.450, 0.235), 10: (0.590, 3.300, 0.190, 0.075),
 11: (0.700, 6.000, 0.100, 0.100), 12: (0.700, 3.000, 0.100, 0.100),
 13: (0.500, 3.000, 0.300, 0.300), 14: (0.500, 12.000, 0.600, 0.300),
 15: (0.500, 12.000, 0.550, 0.000), 16: (0.330, 4.370, 0.650, 0.230),
}
SUBJECT_LABELS = {**{i: f'Subject S{i}' for i in range(1, 11)}, **{i: f'Additional Subject AS{i-10}' for i in range(11, 16)}, 16: 'Subject S16 (Paralyzed model)'}
DEFAULTS = {"dead_time_s": 0.050, "Tr": 0.020, "Tf": 0.200, "frequency_hz": 20.0, "pulse_width_ms": 0.2, "dt": 0.001}

def get_subject_parameters(subject_id: int):
    if int(subject_id) not in SUBJECTS:
        raise ValueError('Subject ID must be between 1 and 16.')
    uc, uh, xc, yc = SUBJECTS[int(subject_id)]
    return {"uc": uc, "uh": uh, "xc": xc, "yc": yc, **DEFAULTS}
