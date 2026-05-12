import pandas as pd
import numpy as np
from scipy.stats import norm
from statsmodels.stats.power import TTestIndPower
import math

def calculate_statistical_power(row, alpha=0.05):
    """
    Computes power based on observed A12 and dataset-specific N.
    """
    comparison = str(row['Comparison'])
    a12 = row['A12']
    
    if "Public" in comparison:
        n = 1000
    elif "Industry" in comparison:
        n = 100
    else:
        return np.nan
        
    a12_capped = max(0.001, min(0.999, a12))
    d = math.sqrt(2) * norm.ppf(a12_capped)
    
    analysis = TTestIndPower()
    power = analysis.power(effect_size=abs(d), nobs1=n * 0.955, alpha=alpha, ratio=1.0)
    return power

df = pd.read_csv('All_Stats_with_BH.csv')

# Apply the power calculation
df['Power'] = df.apply(calculate_statistical_power, axis=1)

df.to_csv('results_with_power.csv', index=False)

print("Power calculation complete. File saved as 'results_with_power.csv'.")