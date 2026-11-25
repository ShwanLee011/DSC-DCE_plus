from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from datetime import datetime
import pandas as pd

ea = EventAccumulator(r'D:\My_Master_Project\runs\HE2.5_lol2_20261028_153841', size_guidance={'scalars': 0})
ea.Reload()
records = [{'Step': int(e.step), 'Value': float(e.value)} for e in ea.Scalars('Loss/Total')]
df = pd.DataFrame(records).sort_values('Step')
df.to_csv(r'D:\My_Master_Project\total_loss_75ep.csv', index=False)
print(f'Exported {len(df)} rows, step {df.Step.min()}~{df.Step.max()}')