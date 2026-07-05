# -*- coding: utf-8 -*-
"""
Created on Thu Jun 18 16:09:17 2026

@author: merle
"""
#load 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
from scipy.stats import linregress
from scipy.stats import pearsonr, spearmanr
import statsmodels.api as sm

#load monthly sea level anomalies (all years) in cm
cana_msla = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\cana_msla2.nc")
ilha_msla = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\ilha_msla2.nc")
ponte_msla = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\ponte_msla2.nc")
cana_sa = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\cana_sa2.nc")
ilha_sa = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\ilha_sa2.nc")
ponte_sa = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\ponte_sa2.nc")

#load ENSO climate indices
nino = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Raw_data\Climate_indices\nina34.anom.nc")

#%%########################
# In this file the correlation between ENSO&SAM and SLA is explored
#-time series of ENSO & SAM indices and of SLAs are made
#-analysis on ENSO index 
#-analysis on SAM index 
#- seasonal analysis for both ENSO & SAM 
###########################

#%% load the SAM data
def psl_to_xarray(filepath, var_name="value"):
    with open(filepath, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    # Skip first line (start/end year)
    i = 1

    times = []
    values = []

    while i < len(lines):
        parts = lines[i].split()

        # Missing value line reached
        if len(parts) == 1:
            missing = float(parts[0])
            break

        year = int(parts[0])

        for month, val in enumerate(parts[1:], start=1):
            times.append(pd.Timestamp(year=year, month=month, day=1))
            values.append(float(val))

        i += 1

    values = np.array(values, dtype=np.float32)
    values[values == missing] = np.nan

    ds = xr.Dataset(
        {
            var_name: ("time", values)
        },
        coords={
            "time": times
        }
    )

    return ds

path = 'C:/Users/merle/Coding_python/Projects/UFRJ_2026/Data/Raw_data/Climate_indices/SAM.txt'
sam = psl_to_xarray(path)
print(sam)

#check 
year = np.random.choice(np.unique(sam.time.dt.year))
print(sam.sel(time=str(year)))
#%% convert the sla time series so it matches ENSO index time series 

# Create monthly timestamps
def to_timeseries(da):
    obs = da.stack(obs=("year", "month"))

    time = pd.to_datetime({
        "year": obs["year"].values,
        "month": obs["month"].values,
        "day": 15
    })

    ts = (
        obs
        .assign_coords(time=("obs", time))
        .swap_dims({"obs": "time"})
        .drop_vars(["year", "month"])
        .sortby("time")
    )

    return ts

cana_ts = to_timeseries(cana_msla["sea_level"])
ilha_ts = to_timeseries(ilha_msla["sea_level"])
ponte_ts = to_timeseries(ponte_msla["sea_level"])

#time is now starting at first of the month instead of 15th (like nino)
cana_ts = cana_ts.resample(time="MS").mean()
ilha_ts = ilha_ts.resample(time="MS").mean()
ponte_ts = ponte_ts.resample(time="MS").mean()

#check shape
print(cana_ts.to_dataframe().head())

print(cana_ts.isnull().sum().item())
print(ilha_ts.isnull().sum().item())
print(ponte_ts.isnull().sum().item())

#%% check the mean anomalies sea level of each station after coversion

plt.figure(figsize=(12, 5))

cana_ts.plot(label="Cananeia")
ilha_ts.plot(label="Ilha Fiscal")
ponte_ts.plot(label="Ponte")

plt.axhline(0, linestyle="--", linewidth=0.8)
plt.ylabel("Sea Level Anomaly")
plt.xlabel("Time")
plt.title("Monthly Sea Level Anomalies")
plt.legend()
plt.tight_layout()
plt.show()

#%% ################################
#        ENSO index analysis       #
#####################################
#%% plot ENSO index time series for relevant period 
nino_1991_2004 = nino.sel(time=slice("1991-01-01", "2004-12-31"))
print(nino_1991_2004.to_dataframe().head())

def plot_nino_timeseries(ds):
    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(ds.time, ds.value)

    ax.axhline(0, color="k", linestyle="--", linewidth=0.8)

    ax.set_xlabel("Time")
    ax.set_ylabel("Niño 3.4 anomaly (°C)")
    ax.set_title("Niño 3.4 Index (1991–2004)")
    ax.grid(True)

    return fig, ax

fig, ax = plot_nino_timeseries(nino_1991_2004)
plt.show()

#%% check linearity sla and nino
#try for each station 
a = ponte_ts
b = nino_1991_2004["value"]

# align

a_aligned, b_aligned = xr.align(a, b, join="inner")

df = pd.DataFrame({
    "a": a_aligned.values,
    "b": b_aligned.values
}).dropna()

x = df["a"].astype(float).to_numpy()
y = df["b"].astype(float).to_numpy()

plt.scatter(x, y, alpha=0.6)
plt.xlabel("Cana")
plt.ylabel("Nino")
plt.title("Scatter plot (cleaned)")
plt.show()

#test 2
slope, intercept, r_value, p_value, std_err = linregress(df["a"], df["b"])

print("R:", r_value)
print("R^2:", r_value**2)
print("p-value:", p_value)
#R: 0.021208668876908757
#R^2: 0.0004498076355303582
#p-value: 0.789437568983175


#%% correlation between SLA (x3) and ENSO 
print(len(cana_ts))
print(len(nino_1991_2004.time)) #both 168 (14 years x 12 months)

corr_cana_nino = xr.corr(
    cana_ts,
    nino_1991_2004["value"],
    dim="time"
    )
print(corr_cana_nino) # 0.02120867

corr_ilha_nino = xr.corr(
    ilha_ts,
    nino_1991_2004["value"],
    dim="time"
    )
print(corr_ilha_nino) #-0.06713913

corr_ponte_nino = xr.corr(
    ponte_ts,
    nino_1991_2004["value"],
    dim="time"
    )
print(corr_ponte_nino)  #-0.00900817


#%% dual -axis plot (change station name manually)

def plot_sla_enso(sla, nino, station_name="Cananeia"):

    fig, ax1 = plt.subplots(figsize=(12, 4))

    # Sea level
    ax1.plot(
        sla.time,
        sla,
        label="Sea-level anomaly",
        linewidth=1.5
    )

    ax1.set_ylabel("Sea-level anomaly (cm)")
    ax1.set_xlabel("Time")

    # ENSO axis
    ax2 = ax1.twinx()

    ax2.plot(
        nino.time,
        nino.value,
        linestyle="--",
        linewidth=1.5,
        label="Niño 3.4"
    )

    ax2.set_ylabel("Niño 3.4 (°C)")

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper right"
    )

    plt.title(f"{station_name}: Sea level anomalies and ENSO")
    plt.tight_layout()

    return fig

plot_sla_enso(
    cana_ts,
    nino_1991_2004,
    "Cananeia"
)
plt.show()

plot_sla_enso(
    ilha_ts,
    nino_1991_2004,
    "Ilha Fiscal"
)
plt.show()

plot_sla_enso(
    ponte_ts,
    nino_1991_2004,
    "Ponta da Madeira"
)
plt.show()

#%% compute time series where ENSO is lagged
lags = np.arange(0, 13)
corrs = []

for lag in lags:

    r = xr.corr(
        cana_ts,
        nino_1991_2004["value"].shift(time=lag),
        dim="time"
    )

    corrs.append(float(r))
    
lag = 5

enso_lagged = nino_1991_2004["value"].shift(time=lag)

fig, ax1 = plt.subplots(figsize=(12,4))

ax1.plot(cana_ts.time, cana_ts, label="Sea level")

ax2 = ax1.twinx()
ax2.plot(
    enso_lagged.time,
    enso_lagged,
    "--",
    label=f"Niño 3.4 (lag {lag} months)"
)

plt.show()

#%% find best fit for time lag
# which time lag has the best fit with SLA of each station?
#compute manually for each station (change)

lags = np.arange(13)
corrs = []

for lag in lags:

    r = xr.corr(
        ponte_ts,
        nino_1991_2004["value"].shift(time=lag),
        dim="time"
    )

    corrs.append(float(r))

best_lag = lags[np.argmax(np.abs(corrs))]
best_r = corrs[np.argmax(np.abs(corrs))]

print(best_lag, best_r)

#%% scatter plot shows no correlation for all stations 
plt.figure(figsize=(5,5))

plt.scatter(
    nino_1991_2004["value"],
    ponte_ts
)

plt.xlabel("Niño 3.4")
plt.ylabel("Sea-level anomaly (cm)")
plt.show()

#%% #######################################
#    ANALYSIS ON SOUTHERN ANNULAR MODE    #
###########################################

#%% plot SAM  index time series for relevant period 
sam_1991_2004 = sam.sel(time=slice("1991-01-01", "2004-12-31"))
print(nino_1991_2004.to_dataframe().head())

def plot_sam_timeseries(ds):
    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(ds.time, ds.value)

    ax.axhline(0, color="k", linestyle="--", linewidth=0.8)

    ax.set_xlabel("Time")
    ax.set_ylabel("SAM Index (standardized)")
    ax.set_title("Southern Annular mode (SAM) Index (1991–2004)")
    ax.grid(True)

    return fig, ax

fig, ax = plot_sam_timeseries(sam_1991_2004)
plt.show()
#%% linearity check 

a = cana_ts
b = sam_1991_2004["value"]

# align

a_aligned, b_aligned = xr.align(a, b, join="inner")

df = pd.DataFrame({
    "a": a_aligned.values,
    "b": b_aligned.values
}).dropna()

x = df["a"].astype(float).to_numpy()
y = df["b"].astype(float).to_numpy()

plt.scatter(x, y, alpha=0.6)
plt.xlabel("Cana")
plt.ylabel("SAM")
plt.title("Scatter plot (cleaned)")
plt.show()

#test 2
slope, intercept, r_value, p_value, std_err = linregress(df["a"], df["b"])

print("R:", r_value)
print("R^2:", r_value**2)
print("p-value:", p_value)
#R: 0.004572138565071906
#R^2: 2.0904451058217786e-05
#p-value: 0.9540973614106529

#%% correlation between SLA (x3) and SAM 
print(len(cana_ts))
print(len(sam_1991_2004.time)) #both 168 (14 years x 12 months)

corr_cana_sam = xr.corr(
    cana_ts,
    sam_1991_2004["value"],
    dim="time"
    )
print(corr_cana_sam)  #0.0428901

corr_ilha_sam = xr.corr(
    ilha_ts,
    sam_1991_2004["value"],
    dim="time"
    )
print(corr_ilha_sam) #0.03862746

corr_ponte_sam = xr.corr(
    ponte_ts,
    sam_1991_2004["value"],
    dim="time"
    )
print(corr_ponte_sam) #0.00457214

#%% ####################
#   SEASONAL ANALYSIS #
########################
#same code as in psmsl_seasonal
def seasonal_anomalies_per_year(da):
    """
    Compute seasonal sea-level anomalies per year.

    Input:
        da : xarray DataArray
             Monthly sea level in mm

    Output:
        dict of seasonal anomaly DataArrays in meters

    Each seasonal anomaly =
        seasonal mean (for that season & year)
        minus
        annual mean (Dec–Nov) for that year.
    """

    # Convert mm -> m
    da = da / 1000.0

    # Define season-year
    # December belongs to next year
    time_index = da['time'].to_index()

    season_year = np.array([
        t.year + 1 if t.month == 12 else t.year
        for t in time_index
    ])

    da = da.assign_coords(
        season_year=('time', season_year)
    )
    # Annual mean (Dec-Nov)
    annual = (
        da.groupby('season_year')
        .mean('time')
        .rename({'season_year': 'year'})
    )

    # Seasonal anomalies
    seasons = {
        'DJF': [12, 1, 2],
        'MAM': [3, 4, 5],
        'JJA': [6, 7, 8],
        'SON': [9, 10, 11]
    }

    out = {}

    for s, months in seasons.items():

        sel = da.sel(
            time=da['time.month'].isin(months)
        )

        smean = (
            sel.groupby('season_year')
            .mean('time')
            .rename({'season_year': 'year'})
        )

        out[s] = smean - annual

    return out  
   
nino_sa = seasonal_anomalies_per_year(
    nino_1991_2004["value"]
)

sam_sa = seasonal_anomalies_per_year(sam_1991_2004["value"])
sam_ds = xr.Dataset(sam_sa)
sam_ds = sam_ds.sel(year=slice(1991, 2004))

nino_ds = xr.Dataset(nino_sa)
nino_ds = nino_ds.sel(year=slice(1991, 2004))

#%%
seasons = ["DJF", "MAM", "JJA", "SON"]

sla_values = []
enso_values = []
sam_values = []
station_names = []
season_list = []
year_list = []

stations = {
    "cana": cana_sa,
    "ilha": ilha_sa,
    "ponte": ponte_sa
}

for station_name, ds in stations.items():

    for season in seasons:

        sla = ds[season].values
        enso = nino_ds[season].values
        sam = sam_ds[season].values

        sla_values.extend(sla)
        enso_values.extend(enso)
        sam_values.extend(sam)

        station_names.extend([station_name] * len(sla))
        season_list.extend([season] * len(sla))
        year_list.extend(ds["year"].values)
        
df = pd.DataFrame({
    "station": station_names,
    "season": season_list,
    "year": year_list,
    "SLA": sla_values,
    "ENSO": enso_values,
    "SAM": sam_values
}).dropna()

print(df.head())
print("N =", len(df))

#%% regression over all 

pearsonr(df["SLA"], df["ENSO"])
pearsonr(df["SLA"], df["SAM"])
#PearsonRResult(statistic=0.028684894183013985, pvalue=0.7170931097458803)

#station specific correlation

for station in df["station"].unique():

    sub = df[df["station"] == station]

    r, p = pearsonr(sub["SLA"], sub["ENSO"])
    rho, p2 = spearmanr(sub["SLA"], sub["ENSO"])

    print(station, r, rho)

#cana 0.027991951205730364 -0.12673908900323994
#ilha -0.08215885223193117 -0.17430912902611012
#ponte -0.10662774970646026 -0.0007242371687453844

#season specific 
for season in seasons:

    sub = df[df["season"] == season]

    r, _ = pearsonr(sub["SLA"], sub["ENSO"])
    print(season, r)
#DJF -0.18876732696539247
#MAM -0.02223180073426065
#JJA -0.24253353659449156
#SON 0.11056584342052714

#multiple regression

X = df[["ENSO", "SAM"]]
X = sm.add_constant(X)

y = df["SLA"]

model = sm.OLS(y, X).fit()

print(model.summary())
