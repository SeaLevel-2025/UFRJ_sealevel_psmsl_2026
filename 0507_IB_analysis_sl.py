# -*- coding: utf-8 -*-
"""
Created on Thu Jun 25 19:20:22 2026

@author: merle
"""
#load packages 
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt 
import pandas as pd

#%%
# in this file the following analysis are done:
# -computation of Inverse Barometer effect for three stations
# - time series plot per station of SLA & IB effect 
# - statistics SLA and IB effect 
#%%
#load data (mean monthly sea level pressure from ERA5)
path1 = 'C:/Users/merle/Coding_python/Projects/UFRJ_2026/Data/Raw_data/ERA5/slp_cananeia.nc' #pressure at cananeia
path2 = 'C:/Users/merle/Coding_python/Projects/UFRJ_2026/Data/Raw_data/ERA5/slp_ilha2.nc' #pressure at ilha fiscal
path3 = 'C:/Users/merle/Coding_python/Projects/UFRJ_2026/Data/Raw_data/ERA5/slp_ponta.nc' # pressure at ponta da madeira
path4 = 'C:/Users/merle/Coding_python/Projects/UFRJ_2026/Data/Raw_data/ERA5/slp_global.nc'  #global pressure field
path5 = 'C:/Users/merle/Coding_python/Projects/UFRJ_2026/Data/Raw_data/ERA5/ERA5_lsm.nc' #land-sea mask 

ds_9104 = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\19912004_ds.nc") #msl data all stations 


slp_cana = xr.open_dataset(path1) 
slp_ilha = xr.open_dataset(path2) 
slp_ponta = xr.open_dataset(path3) 
ds_global = xr.open_dataset(path4)
mask = xr.open_dataset(path5)

cana_msla = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\cana_msla2.nc")
ilha_msla = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\ilha_msla2.nc")
ponte_msla = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\ponte_msla2.nc")
#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
#### Computation of INVERSE BAROMETER effect ####
#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

#take the mean over the lat and lon to get one value per month per station
mslp_cana = slp_cana.msl.mean(dim=("latitude", "longitude"))
mslp_ilha = slp_ilha.msl.mean(dim=("latitude", "longitude"))
mslp_ponta = slp_ponta.msl.mean(dim=("latitude", "longitude"))

# Global ERA5 pressure field
press = ds_global["msl"]    

ocean_mask = mask["lsm"].isel(valid_time=0) < 0.5

press = ds_global["msl"].where(ocean_mask)

# Cos(latitude) weights
weights = xr.DataArray(
    np.cos(np.deg2rad(press.latitude)),
    coords={"latitude": press.latitude},
    dims=["latitude"],
)
# compute global ocean mean sea level pressure for each month
global_mean_psl = press.weighted(weights).mean(
    dim=("latitude", "longitude")
)

#check if datasets match
print(mslp_cana.valid_time)
print(global_mean_psl.valid_time)

#%% computation of pressure anomalies at stations and IB effect 
# Constants
rho = 1025.0    # in kg/m3
g = 9.81        # in m/s2

#pressure at station against global pressure for that month
p_anom_cana = mslp_cana - global_mean_psl
p_anom_ilha = mslp_ilha - global_mean_psl
p_anom_ponte = mslp_ponta - global_mean_psl

# inverse barometer effect 
IB_cana = -p_anom_cana / (rho * g)
IB_ilha = -p_anom_ilha / (rho * g)
IB_ponte = -p_anom_ponte / (rho * g)

#made this because I need this shape for Ib reduction (see end of this file)
IB_cana_cm_2 = IB_cana * 100 
IB_ilha_cm_2 = IB_ilha * 100
IB_ponte_cm_2 = IB_ponte * 100

#check (I missed one year for Ilha, but this is now fixed)
for name, da in zip(
    ["Cananéia", "Ilha Fiscal", "Ponta da Madeira"],
    [IB_cana, IB_ilha, IB_ponte]
):
    print(f"\n{name}")
    print("Start:", da.valid_time.values[0])
    print("End:  ", da.valid_time.values[-1])
    print("N months:", da.sizes["valid_time"])
    
    
#%% compute monthly anomalies of IB
#IB is already pressure anomaly compared to global mean pressure
#IB anomaly will be temporal anomaly of IB in that month vs. whole year

def monthly_IB_anomalies(ib):
    """
    Compute monthly inverse barometer anomalies.

    Each monthly anomaly =
        monthly IB value
        minus
        annual mean IB for that year.

    Input
    -----
    ib : xarray.DataArray
         Monthly IB values (meters)
         Dimension: valid_time

    Returns
    -------
    xarray.DataArray
        Monthly IB anomalies (meters)
        Dimensions: (month, year)
    """

    # Convert to year/month dimensions
    ib = (
        ib.assign_coords(
            year=ib.valid_time.dt.year,
            month=ib.valid_time.dt.month
        )
        .set_index(valid_time=["year", "month"])
        .unstack("valid_time")
    )

    # Annual mean IB
    annual_mean = ib.mean(dim="month")

    # Monthly anomalies
    ib_anom = ib - annual_mean

    return ib_anom

IB_cana_anom = monthly_IB_anomalies(IB_cana) * 100
IB_ilha_anom = monthly_IB_anomalies(IB_ilha) * 100
IB_ponte_anom = monthly_IB_anomalies(IB_ponte) * 100


#%% make IB data into the same shape as SLA data 

def ib_to_month_year_grid(ib):
    ib2 = ib.assign_coords(
        year=("valid_time", ib.valid_time.dt.year.data),
        month=("valid_time", ib.valid_time.dt.month.data)
    )

    ib2 = ib2.set_index(valid_time=["month", "year"]).unstack("valid_time")
    ib2 = ib2.transpose("month", "year")

    return ib2

IB_cana_cm = ib_to_month_year_grid(IB_cana) * 100
IB_ilha_cm = ib_to_month_year_grid(IB_ilha) * 100
IB_ponte_cm = ib_to_month_year_grid(IB_ponte) * 100

sla = ponte_msla["sea_level"].transpose("month", "year")

#  checks 
for name, ib in zip(
    ["CANA", "ILHA", "PONTE"],
    [IB_cana_cm, IB_ilha_cm, IB_ponte_cm]
):
    print(f"\n{name}")
    print("shape match:", sla.shape == ib.shape)
    print("month match:", np.all(sla["month"].values == ib["month"].values))
    print("year match:", np.all(sla["year"].values == ib["year"].values))
    
#%% check time values of both data sets
print("SLA")
print(sla)
print("Years:", sla.year.values)
print("Months:", sla.month.values)
print("Shape:", sla.shape)

print("IB")
print(IB_ponte_cm)
print("Years:", IB_ponte_cm.year.values)
print("Months:", IB_ponte_cm.month.values)
print("Shape:", IB_ponte_cm.shape)
#%%
# Create a figure with 3 subplots stacked vertically, sharing the same X-axis (time)
fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(10, 8), sharex=True)

# Plot Station 1: Cana
IB_cana.plot(ax=axes[0], color="tab:blue", linewidth=1.5)
axes[0].set_title("Inverse Barometer Effect - Cana")
axes[0].set_ylabel("IB Correction (m)")
axes[0].grid(True, linestyle="--", alpha=0.5)

# Plot Station 2: Ilha
IB_ilha.plot(ax=axes[1], color="tab:orange", linewidth=1.5)
axes[1].set_title("Inverse Barometer Effect - Ilha")
axes[1].set_ylabel("IB Correction (m)")
axes[1].grid(True, linestyle="--", alpha=0.5)

# Plot Station 3: Ponte
# Note: Using your variable name 'IB_ponte' here
IB_ponte.plot(ax=axes[2], color="tab:green", linewidth=1.5)
axes[2].set_title("Inverse Barometer Effect - Ponte")
axes[2].set_ylabel("IB Correction (m)")
axes[2].set_xlabel("Time")
axes[2].grid(True, linestyle="--", alpha=0.5)

# Clean up layout and display
plt.tight_layout()
plt.show()

#%%  plot IB effect and SLA together per station

#check values
print(cana_msla.sea_level.min().values) #-18 cm
print(cana_msla.sea_level.max().values) #14 cm


def plot_timeseries(ib, sla, station_name,
                    ib_color='tab:red',
                    sla_color='k'):

    # Flatten into a continuous monthly series
    ib_series = ib.transpose("year", "month").values.flatten()
    sla_series = sla["sea_level"].transpose("year", "month").values.flatten()

    # Create monthly dates
    dates = pd.date_range("1991-01-01", periods=len(ib_series), freq="MS")

    plt.figure(figsize=(12,5))

    plt.plot(
        dates,
        sla_series,
        color=sla_color,
        linewidth=1.8,
        label="Sea-level anomaly"
    )

    plt.plot(
        dates,
        ib_series,
        color=ib_color,
        linewidth=1.8,
        label="Inverse Barometer effect"
    )

    plt.xlabel("Year")
    plt.ylabel("Sea level (cm)")
    plt.title(station_name)
    plt.grid(alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.show()
    
plot_timeseries(IB_cana_cm, cana_msla, "Cananéia")
plot_timeseries(IB_ilha_cm, ilha_msla, "Ilha Fiscal")
plot_timeseries(IB_ponte_cm, ponte_msla, "Ponta da Madeira")

#%% plot IB effect and SLA together as subplots per station


def plot_ib_vs_sla(cana_sla, ilha_sla, ponte_sla,
                   cana_ib, ilha_ib, ponte_ib):

    fig, axes = plt.subplots(
        3, 1,
        figsize=(10, 12),
        sharex=True,
        sharey=True
    )

    labels = ['(A)', '(B)', '(C)']
    station_names = [
        'Cananéia',
        'Ilha Fiscal',
        'Ponta da Madeira'
    ]

    sla_all = [cana_sla, ilha_sla, ponte_sla]
    ib_all  = [cana_ib, ilha_ib, ponte_ib]

    for i, (ax, sla, ib) in enumerate(zip(axes, sla_all, ib_all)):

        # Flatten to continuous monthly series
        sla_series = (
            sla["sea_level"]
            .transpose("year", "month")
            .values
            .flatten()
        )

        ib_series = (
            ib.transpose("year", "month")
            .values
            .flatten()
        )

        # Monthly dates
        dates = pd.date_range(
            "1991-01-01",
            periods=len(sla_series),
            freq="MS"
        )

        # Sea level anomaly
        ax.plot(
            dates,
            sla_series,
            color='black',
            linewidth=1.3,
            label='Sea-level anomalies'
        )

        # IB
        ax.plot(
            dates,
            ib_series,
            color='tab:blue',
            linewidth=2,
            label='IB anomalies'
        )

        # Zero line
        ax.axhline(
            0,
            color='k',
            linestyle='--',
            alpha=0.5
        )

        # Titles
        ax.set_title(
            f'{labels[i]} {station_names[i]}',
            fontsize=18
        )

        # Labels
        ax.set_ylabel(
            'Sea level (cm)',
            fontsize=14
        )

        # Tick size
        ax.tick_params(
            axis='both',
            labelsize=13
        )

        # Grid
        ax.grid(
            True,
            linestyle='--',
            alpha=0.4
        )

        # Legend
        ax.legend(
            fontsize=12,
            loc='upper right'
        )

    axes[-1].set_xlabel(
        'Year',
        fontsize=14
    )

    plt.tight_layout()
    plt.show()
    
plot_ib_vs_sla(
    cana_msla,
    ilha_msla,
    ponte_msla,
    IB_cana_anom,
    IB_ilha_anom,
    IB_ponte_anom
)

#%% climatology per station (IB vs. SLA)
#this is made with IB anomalies (IB_cana_anom) (see difference with IB_cana_cm)
def plot_monthly_climatology(ib, sla, station_name,
                             panel_label='(A)',
                             ib_color='tab:blue',
                             sla_color='black'):

    # Monthly climatology (average over all years)
    ib_clim = ib.mean(dim='year')
    sla_clim = sla["sea_level"].mean(dim='year')

    months = np.arange(1, 13)

    fig, ax = plt.subplots(figsize=(6, 6))

    # SLA
    ax.plot(
        months,
        sla_clim,
        color=sla_color,
        linewidth=2,
        marker='o',
        markersize=6,
        label='SLA'
    )

    # IB
    ax.plot(
        months,
        ib_clim,
        color=ib_color,
        linewidth=2,
        marker='s',
        markersize=6,
        label='IB effect (time lag)'
    )

    # Zero line
    ax.axhline(
        0,
        color='k',
        linestyle='--',
        alpha=0.5
    )

    # Title
    ax.set_title(
        f'{panel_label} {station_name}',
        fontsize=18
    )

    # Labels
    ax.set_xlabel(
        'Month',
        fontsize=14
    )

    ax.set_ylabel(
        'Sea level (cm)',
        fontsize=14
    )

    # Ticks
    ax.set_xticks(months)
    ax.tick_params(
        axis='both',
        labelsize=13
    )

    # Grid
    ax.grid(
        True,
        linestyle='--',
        alpha=0.4
    )

    # Legend
    ax.legend(
        fontsize=12,
        loc='upper right'
    )

    plt.tight_layout()
    plt.show()
    
plot_monthly_climatology(
    IB_cana_anom,
    cana_msla,
    "Cananéia",
    "(A)"
)

plot_monthly_climatology(
    IB_ilha_anom,
    ilha_msla,
    "Ilha Fiscal",
    "(B)"
)

plot_monthly_climatology(
    IB_ponte_anom,
    ponte_msla,
    "Ponta da Madeira",
    "(C)"
)

#%% correlation between SLA and IB anom
# scatterplots -> non linear 
# correlation statistics -> non significant 
# both monthly and seasonal 
# check correlation with best fitting time lag 


#%%
a = ilha_msla["sea_level"]
b = IB_ilha_anom #already data array of msl

# Align coordinates
a_aligned, b_aligned = xr.align(a, b, join="inner")

# Flatten to 1D
df = pd.DataFrame({
    "SLA": a_aligned.values.ravel(),
    "IB": b_aligned.values.ravel()
}).dropna()

# Scatter plot
plt.figure(figsize=(6,6))
plt.scatter(df["SLA"], df["IB"], alpha=0.6)

plt.xlabel("Sea-level anomaly (cm)")
plt.ylabel("IB anomaly (cm)")
plt.title("Ponta da Madeira")
plt.grid(alpha=0.3)
plt.show()

# Linear regression
from scipy.stats import linregress

slope, intercept, r_value, p_value, std_err = linregress(
    df["SLA"], df["IB"]
)

print(f"R     = {r_value:.3f}")
print(f"R²    = {r_value**2:.3f}")
print(f"p     = {p_value:.4f}")
print(f"Slope = {slope:.3f}")
#%%
sla1 = cana_msla["sea_level"].transpose("month", "year")
sla2 = ilha_msla["sea_level"].transpose("month", "year")
sla3 = ponte_msla["sea_level"].transpose("month", "year")


lags = range(-6, 7)

for lag in lags:
    r = xr.corr(
        sla3,
        IB_ponte_cm.shift(month=lag),
        dim=("month", "year")
    )
    print(f"Lag {lag:+d}: r = {float(r):.3f}")
    
    
for lag in lags:
    r = xr.corr(
        sla2,
        IB_ilha_cm.shift(month=lag),
        dim=("month", "year")
    )
    print(f"Lag {lag:+d}: r = {float(r):.3f}")
    

for lag in lags:
    r = xr.corr(
        sla1,
        IB_cana_cm.shift(month=lag),
        dim=("month", "year")
    )
    print(f"Lag {lag:+d}: r = {float(r):.3f}")



#%%
lag_cana = 3
lag_ilha = 3
lag_ponte = 2

IB_cana_shift = IB_cana.shift(valid_time=lag_cana) * 100
IB_ilha_shift = IB_ilha.shift(valid_time=lag_ilha) * 100
IB_ponte_shift = IB_ponte.shift(valid_time=lag_ponte) * 100

# -------------------------------
# Convert to (month, year)
# -------------------------------
def to_month_year(ib):
    return (
        ib.assign_coords(
            year=("valid_time", ib.valid_time.dt.year.data),
            month=("valid_time", ib.valid_time.dt.month.data)
        )
        .set_index(valid_time=["month", "year"])
        .unstack("valid_time")
        .transpose("month", "year")
    )

IB_cana_lag1 = to_month_year(IB_cana_shift)
IB_ilha_lag1 = to_month_year(IB_ilha_shift)
IB_ponte_lag1 = to_month_year(IB_ponte_shift)

IB_cana_lag1.to_netcdf(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\IB_cana_lag.nc", format='NETCDF4')
IB_ilha_lag1.to_netcdf(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\IB_ilha_lag.nc", format='NETCDF4')
IB_ponte_lag1.to_netcdf(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\IB_ponte_lag.nc", format='NETCDF4')

print(f"Cananéia lag: {lag_cana} months")
print(f"Ilha Fiscal lag: {lag_ilha} months")
print(f"Ponta da Madeira lag: {lag_ponte} months")
plot_ib_vs_sla(
    cana_msla,
    ilha_msla,
    ponte_msla,
    IB_cana_lag1,
    IB_ilha_lag1,
    IB_ponte_lag1
)

IB_cana_lag_anom = monthly_IB_anomalies(IB_cana_shift)
IB_ilha_lag_anom = monthly_IB_anomalies(IB_ilha_shift)
IB_ponte_lag_anom = monthly_IB_anomalies(IB_ponte_shift)


plot_monthly_climatology(
    IB_cana_lag_anom,
    cana_msla,
    "Cananéia",
    "(A)"
)

plot_monthly_climatology(
    IB_ilha_lag_anom,
    ilha_msla,
    "Ilha Fiscal ",
    "(B)"
)

plot_monthly_climatology(
    IB_ponte_lag_anom,
    ponte_msla,
    "Ponta da Madeira",
    "(C)"
)
#%% plot msl (no anomalies), remove IB effect, plot again

# mean sea level data 1991 - 2004 (mm to cm)
cana_raw = ds_9104["sea_level"].sel(station="Cananeia").to_pandas() / 10
ilha_raw = ds_9104["sea_level"].sel(station="Ilha").to_pandas() / 10
ponte_raw = ds_9104["sea_level"].sel(station="Ponte").to_pandas() / 10

def remove_ib(raw_sl, ib_da):
    """
    Remove the inverse barometer (IB) effect from a sea-level time series.

    Parameters
    ----------
    raw_sl : pandas.Series
        Observed sea level (cm) indexed by datetime.
    ib_da : xarray.DataArray
        IB time series (cm) with coordinate 'valid_time'.

    Returns
    -------
    corrected : pandas.Series
        Sea level with IB removed (cm).
    raw_overlap : pandas.Series
        Original sea level over the overlapping period.
    ib_overlap : pandas.Series
        IB series over the overlapping period.
    """
    # Convert IB to pandas
    ib = ib_da.to_series()

    # Move timestamps from the 1st to the 15th of each month
    ib.index = ib.index.map(lambda d: d.replace(day=15))

    # Keep only overlapping dates
    raw_overlap, ib_overlap = raw_sl.align(ib, join="inner")

    # Remove IB
    corrected = raw_overlap - ib_overlap

    return corrected, raw_overlap, ib_overlap


cana_corr, cana_raw_cm, cana_ib = remove_ib(cana_raw, IB_cana_cm_2)
ilha_corr, ilha_raw_cm, ilha_ib = remove_ib(ilha_raw, IB_ilha_cm_2)
ponte_corr, ponte_raw_cm, ponte_ib = remove_ib(ponte_raw, IB_ponte_cm_2)

#%% compute anomalies for corrected values, to compare with non-corrected anomalies 

def monthly_anomalies_per_year(series):
    """
    Compute monthly sea-level anomalies per year (Dec-Nov year).

    Each anomaly =
        monthly mean (for that month & year)
        minus
        annual mean (Dec-Nov) for that year.

    Parameters
    ----------
    series : pandas.Series
        Monthly sea level (already in cm) with a DatetimeIndex.

    Returns
    -------
    pandas.DataFrame
        Monthly anomalies (cm) with:
            rows = month (1-12)
            columns = year
    """

    df = series.to_frame(name="sea_level")

    # December belongs to the following year
    df["year"] = df.index.year
    df.loc[df.index.month == 12, "year"] += 1

    df["month"] = df.index.month

    # Monthly means
    monthly = (
        df.groupby(["month", "year"])["sea_level"]
        .mean()
        .unstack("year")
    )

    # Annual means (Dec-Nov)
    annual = (
        df.groupby("year")["sea_level"]
        .mean()
    )

    # Subtract annual mean from each month
    anomalies = monthly.subtract(annual, axis=1)

    return anomalies

cana_corr_anom = monthly_anomalies_per_year(cana_corr)
ilha_corr_anom = monthly_anomalies_per_year(ilha_corr)
ponte_corr_anom = monthly_anomalies_per_year(ponte_corr)

#%%
# Plot
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

# ---------------- Cananeia ----------------
axes[0].plot(cana_corr.index, cana_corr, color="tab:blue")
axes[0].set_ylabel("Sea level (cm)", fontsize=14)
axes[0].set_title("(A) Cananeia ", fontsize=18)
axes[0].grid(True, linestyle="--", alpha=0.4)

# ---------------- Ilha Fiscal ----------------
axes[1].plot(ilha_corr.index, ilha_corr, color="tab:orange")
axes[1].set_ylabel("Sea level (cm)", fontsize=14)
axes[1].set_title("(B) Ilha Fiscal ", fontsize=18)
axes[1].grid(True, linestyle="--", alpha=0.4)

# ---------------- Ponte ----------------
axes[2].plot(ponte_corr.index, ponte_corr, color="tab:green")
axes[2].set_ylabel("Sea level (cm)", fontsize=14)
axes[2].set_title("(C) Ponta da Madeira ", fontsize=18)
axes[2].set_xlabel("Time", fontsize=14)
axes[2].grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.show()


#%% variance before and after reduction (this is wrong; standard deviation, not variance explained)

for name, orig, corr in zip(
    ["Cananeia", "Ilha Fiscal", "Ponta da Madeira"],
    [cana_raw, ilha_raw, ponte_raw],
    [cana_corr, ilha_corr, ponte_corr],
):
    reduction = (1 - corr.std() / orig.std()) * 100

    print(f"{name}")
    print(f"  Std before: {orig.std():.2f} cm")
    print(f"  Std after : {corr.std():.2f} cm")
    print(f"  Reduction : {reduction:.2f}%\n")
# reduction of variance after removing IB: -6.8% cana, -2.4% ilha, -1.7% ponta


#%%
import numpy as np
import pandas as pd

def harmonic_r2(series):
    """
    Fit annual + semiannual harmonics to a monthly sea-level series.

    Parameters
    ----------
    series : pandas.Series
        Monthly sea level indexed by datetime.

    Returns
    -------
    r2 : float
        Fraction of variance explained.
    fitted : pandas.Series
        Harmonic reconstruction.
    """

    y = series.dropna()

    # decimal month
    t = np.arange(len(y))/12.0

    X = np.column_stack([
        np.ones(len(t)),
        np.sin(2*np.pi*t),
        np.cos(2*np.pi*t),
        np.sin(4*np.pi*t),
        np.cos(4*np.pi*t)
    ])

    beta = np.linalg.lstsq(X, y.values, rcond=None)[0]

    fitted = X @ beta

    ss_res = np.sum((y.values - fitted)**2)
    ss_tot = np.sum((y.values - np.mean(y.values))**2)

    r2 = 1 - ss_res/ss_tot

    fitted = pd.Series(fitted, index=y.index)

    return r2, fitted


stations = [
    ("Cananeia", cana_raw_cm, cana_corr),
    ("Ilha Fiscal", ilha_raw_cm, ilha_corr),
    ("Ponta da Madeira", ponte_raw_cm, ponte_corr)
]

for name, raw, corr in stations:

    r2_before, fit_before = harmonic_r2(raw)
    r2_after, fit_after = harmonic_r2(corr)

    print(f"\n{name}")

    print(f"R² before IB removal : {100*r2_before:.1f}%")
    print(f"R² after IB removal  : {100*r2_after:.1f}%")
    print(f"Difference           : {(r2_after-r2_before)*100:.1f}%")
    
    
#%% correlations between all pairs before and after IB correction

from scipy.stats import pearsonr

# Flatten all datasets
cana_1 = cana_corr_anom.loc[:, 1992:2004]
ilha_1 = ilha_corr_anom.loc[:, 1992:2004]
ponte_1 = ponte_corr_anom.loc[:, 1992:2004]

cana_1d = cana_1.values.ravel()
ilha_1d = ilha_1.values.ravel()
ponte_1d = ponte_1.values.ravel()

cana = cana_msla["sea_level"].values.ravel()
ilha = ilha_msla["sea_level"].values.ravel()
ponte = ponte_msla["sea_level"].values.ravel()



def station_correlation(x, y):

    df = pd.DataFrame({
        "x": x,
        "y": y
    }).dropna()

    r, p = pearsonr(df["x"], df["y"])

    return df, r, p

pairs = {
    "Cana - Ilha": (cana, ilha, cana_1d, ilha_1d),
    "Cana - Ponte": (cana, ponte, cana_1d, ponte_1d),
    "Ilha - Ponte": (ilha, ponte, ilha_1d, ponte_1d),
}

results = []

for name, (raw1, raw2, corr1, corr2) in pairs.items():

    df_raw, r_raw, p_raw = station_correlation(raw1, raw2)

    df_corr, r_corr, p_corr = station_correlation(corr1, corr2)

    results.append([
        name,
        r_raw,
        r_corr,
        r_corr-r_raw,
        p_raw,
        p_corr
    ])

results = pd.DataFrame(
    results,
    columns=[
        "Pair",
        "R before",
        "R after",
        "Difference",
        "p before",
        "p after"
    ]
)

print(results.round(3))

df_raw, r_raw, p_raw = station_correlation(cana, ilha)
print(len(df_raw)) #161 values left for analysis after dropping nan

# scatterplots before and after correction

fig, axes = plt.subplots(3,2, figsize=(10,14))

for row, (name, (raw1, raw2, corr1, corr2)) in enumerate(pairs.items()):

    df_raw, r_raw, p_raw = station_correlation(raw1, raw2)
    df_corr, r_corr, p_corr = station_correlation(corr1, corr2)

    # before
    axes[row,0].scatter(df_raw["x"], df_raw["y"], alpha=0.6)
    axes[row,0].set_title(f"{name}\nBefore IB (R={r_raw:.2f})")
    axes[row,0].grid(alpha=0.3)

    # after
    axes[row,1].scatter(df_corr["x"], df_corr["y"], alpha=0.6)
    axes[row,1].set_title(f"{name}\nAfter IB (R={r_corr:.2f})")
    axes[row,1].grid(alpha=0.3)

plt.tight_layout()
plt.show()