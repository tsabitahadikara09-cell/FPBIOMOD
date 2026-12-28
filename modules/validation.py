"""Compare simulated wrist angle with the supplied MATLAB-generated CSV reference."""
from pathlib import Path
import numpy as np
import pandas as pd

def load_reference_csv(path, profile=None):
    df=pd.read_csv(path)
    required={'Time','Stim','Deg6'}
    if not required.issubset(df.columns): raise ValueError(f'CSV must contain columns: {sorted(required)}')
    return {"time":df['Time'].to_numpy(float),"stim":df['Stim'].to_numpy(float),"angle":df['Deg6'].to_numpy(float),
            "profile":profile or Path(path).stem,"dataframe":df}

def compare_with_reference(simulation, reference):
    t=np.asarray(simulation['time'],float); y=np.asarray(simulation['angle'],float)
    tr=np.asarray(reference['time'],float); yr=np.asarray(reference['angle'],float)
    y_interp=np.interp(tr,t,y)
    err=y_interp-yr
    return {"time":tr,"reference_angle":yr,"simulated_angle":y_interp,"error":err,
            "mae":float(np.mean(np.abs(err))),"rmse":float(np.sqrt(np.mean(err**2))),
            "max_abs_error":float(np.max(np.abs(err))),"reference_peak":float(np.max(yr)),
            "simulated_peak":float(np.max(y_interp)),"final_reference":float(yr[-1]),"final_simulated":float(y_interp[-1])}

def response_metrics(time, angle, stim):
    t=np.asarray(time); y=np.asarray(angle); u=np.asarray(stim)
    peak=float(np.max(y)); final=float(y[-1]); active=np.where(u>0.01)[0]
    start=float(t[active[0]]) if len(active) else 0.0
    threshold=0.9*peak if peak>0 else 0.0
    idx=np.where((t>=start)&(y>=threshold))[0] if peak>0 else []
    rise=float(t[idx[0]]-start) if len(idx) else float('nan')
    return {"peak_angle":peak,"final_angle":final,"rise_time":rise,"stimulation_start":start,
            "max_activation":float(np.max(np.asarray(angle)*0+0)) if False else None}
