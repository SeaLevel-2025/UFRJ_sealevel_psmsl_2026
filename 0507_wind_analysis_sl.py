# -*- coding: utf-8 -*-
"""
Created on Sat Jul  4 13:31:26 2026

@author: merle
"""
#import packages
import numpy as np
import matplotlib.pyplot as plt 
import xarray as xr
import pandas as pd
#################
#in this file:
# - monthly anomalies for tau u and tau v are computed
# - wind magnitude and anomalies are computed
# - seasonal anomalies 
# - correlation between monthly SLA ~ monthly u, v, mag anomalies 
# - correlation between seasonal SLA ~ seasonal u, v, mag anomalies 

#import data (all in m s-1)
tauu_c = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Raw_data\ERA5\cana_u.nc")
tauv_c = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Raw_data\ERA5\cana_v.nc")
tauu_i = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Raw_data\ERA5\ilha_u.nc")
tauv_i = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Raw_data\ERA5\ilha_v.nc")
tauu_p = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Raw_data\ERA5\ponta_u.nc")
tauv_p = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Raw_data\ERA5\ponta_v.nc")

#seasonal sea level anomalies data in meters 
cana_ssla = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\cana_sa2.nc")
ilha_ssla = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\ilha_sa2.nc")
ponte_ssla = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\ponte_sa2.nc")

#take the mean over the lat and lon to get one value per month per station
tauu_c = tauu_c.u10.mean(dim=("latitude", "longitude"))
tauv_c = tauv_c.v10.mean(dim=("latitude", "longitude"))

tauu_i = tauu_i.u10.mean(dim=("latitude", "longitude"))
tauv_i = tauv_i.v10.mean(dim=("latitude", "longitude"))

tauu_p = tauu_p.u10.mean(dim=("latitude", "longitude"))
tauv_p = tauv_p.v10.mean(dim=("latitude", "longitude"))

#compute wind magnitude from u and v
tau_mag_c = np.sqrt(tauu_c**2 + tauv_c**2)
tau_mag_c.name = "tau_mag"

tau_mag_i = np.sqrt(tauu_i**2 + tauv_i**2)
tau_mag_i.name = "tau_mag"

tau_mag_p = np.sqrt(tauu_p**2 + tauv_p**2)
tau_mag_p.name = "tau_mag"

#%% compute monthly anomalies of each station (u and v)

def monthly_anomalies_dec_to_nov(da):
  
    time_index = da['valid_time'].to_index()
    annual_year = np.where(time_index.month == 12, time_index.year + 1, time_index.year)
    da = da.assign_coords(annual_year=('valid_time', annual_year))

    # compute annual mean for each annual_year 
    annual_mean = da.groupby('annual_year').mean(dim='valid_time')

    anomalies = da.groupby('annual_year') - annual_mean

    return anomalies

# Apply to tauu and tauv
tauu_c_anom = monthly_anomalies_dec_to_nov(tauu_c)
tauv_c_anom = monthly_anomalies_dec_to_nov(tauv_c)

tauu_i_anom = monthly_anomalies_dec_to_nov(tauu_i)
tauv_i_anom = monthly_anomalies_dec_to_nov(tauv_i)

tauu_p_anom = monthly_anomalies_dec_to_nov(tauu_p)
tauv_p_anom = monthly_anomalies_dec_to_nov(tauv_p)

tau_mag_c_anom = monthly_anomalies_dec_to_nov(tau_mag_c)
tau_mag_i_anom = monthly_anomalies_dec_to_nov(tau_mag_i)
tau_mag_p_anom = monthly_anomalies_dec_to_nov(tau_mag_p)


#%% compute seasonal anomalies of each station (u and v)


def seasonal_anomalies_per_year(da):
    """
    Compute seasonal anomalies relative to the Dec–Nov annual mean.

    Input
    -----
    da : xarray.DataArray
        Monthly variable (e.g. u10 or v10) in m/s

    Output
    ------
    dict of seasonal anomaly DataArrays
    """

    # December belongs to the following year
    time_index = da.valid_time.to_index()

    season_year = np.where(
        time_index.month == 12,
        time_index.year + 1,
        time_index.year
    )

    da = da.assign_coords(
        season_year=("valid_time", season_year)
    )

    # Annual mean (Dec–Nov)
    annual = (
        da.groupby("season_year")
          .mean("valid_time")
          .rename({"season_year": "year"})
    )

    seasons = {
        "DJF": [12, 1, 2],
        "MAM": [3, 4, 5],
        "JJA": [6, 7, 8],
        "SON": [9, 10, 11],
    }

    out = {}

    for season, months in seasons.items():

        seasonal_mean = (
            da.where(da.valid_time.dt.month.isin(months), drop=True)
              .groupby("season_year")
              .mean("valid_time")
              .rename({"season_year": "year"})
        )

        out[season] = seasonal_mean - annual

    return out

tauu_c_seas = seasonal_anomalies_per_year(tauu_c)
tauv_c_seas = seasonal_anomalies_per_year(tauv_c)

tauu_i_seas = seasonal_anomalies_per_year(tauu_i)
tauv_i_seas = seasonal_anomalies_per_year(tauv_i)

tauu_p_seas = seasonal_anomalies_per_year(tauu_p)
tauv_p_seas = seasonal_anomalies_per_year(tauv_p)

#for magnitude
tau_mag_c_seas = seasonal_anomalies_per_year(tau_mag_c)
tau_mag_i_seas = seasonal_anomalies_per_year(tau_mag_i)
tau_mag_p_seas = seasonal_anomalies_per_year(tau_mag_p)

#%% analysis 1. scatterplot between sea level anomalies and wind magnitude for each station
import matplotlib.pyplot as plt

season_colors = {
    "DJF": "tab:blue",
    "MAM": "tab:green",
    "JJA": "tab:red",
    "SON": "tab:orange",
}

fig, axes = plt.subplots(1, 3, figsize=(15,5), sharey=True)

stations = [
    ("Cananéia", cana_ssla, tau_mag_c_seas),
    ("Ilha Fiscal", ilha_ssla, tau_mag_i_seas),
    ("Ponta da Madeira", ponte_ssla, tau_mag_p_seas),
]

for ax, (title, ssla, wind) in zip(axes, stations):

    for season in ["DJF","MAM","JJA","SON"]:

        sl = ssla[season]
        w = wind[season]

        # keep only common years
        years = np.intersect1d(sl.year.values, w.year.values)

        sl = sl.sel(year=years)
        w = w.sel(year=years)

        ax.scatter(
            w.values,
            sl.values,
            color=season_colors[season],
            s=60,
            alpha=0.8,
            label=season
        )

    ax.set_title(title)
    ax.set_xlabel("Wind magnitude anomaly")

axes[0].set_ylabel("Sea-level anomaly (m)")
axes[-1].legend(title="Season")

plt.tight_layout()
plt.show()

#%%
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

season_colors = {
    "DJF": "tab:blue",
    "MAM": "tab:green",
    "JJA": "tab:red",
    "SON": "tab:orange",
}

fig, axes = plt.subplots(1, 3, figsize=(15,5), sharey=True)

#change the input at stations to study u ,v, or magnitude 
stations = [
    ("(A) Cananéia", cana_ssla, tauv_c_seas),
    ("(B) Ilha Fiscal", ilha_ssla, tauv_i_seas),
    ("(C) Ponta da Madeira", ponte_ssla, tauv_p_seas),
]

for ax, (title, ssla, wind) in zip(axes, stations):

    x_all = []
    y_all = []

    print(f"\n{title}")

    for season in ["DJF", "MAM", "JJA", "SON"]:

        sl = ssla[season] * 100
        w = wind[season] 

        # Match years
        years = np.intersect1d(sl.year.values, w.year.values)

        sl = sl.sel(year=years)
        w = w.sel(year=years)

        x = w.values
        y = sl.values

        # Remove NaNs
        mask = np.isfinite(x) & np.isfinite(y)
        
        x = x[mask]
        y = y[mask]

        # Scatter points
        ax.scatter(
            x,
            y,
            color=season_colors[season],
            s=60,
            alpha=0.8,
            label=season
        )

        # Save for overall regression
        x_all.extend(x)
        y_all.extend(y)

        # Seasonal correlation
        r, p = pearsonr(x, y)
        print(f"{season}: r = {r:.2f}, p = {p:.3f}")

    x_all = np.array(x_all)
    y_all = np.array(y_all)

    # Regression line
    coef = np.polyfit(x_all, y_all, 1)
    xx = np.linspace(x_all.min(), x_all.max(), 100)
    yy = coef[0] * xx + coef[1]

    ax.plot(xx, yy, color="black", lw=2)

    # Overall correlation
    r_all, p_all = pearsonr(x_all, y_all)

    ax.text(
        0.05,
        0.95,
        f"r = {r_all:.2f}\np = {p_all:.3f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox=dict(facecolor="white", alpha=0.8)
    )

    ax.set_title(title, fontsize = 18)
    ax.set_xlabel("Meriodional wind stress anomaly (τv) (m/s)", fontsize = 14)

axes[0].set_ylabel("Sea-level anomaly (cm)", fontsize = 14)
axes[-1].legend(title="Season")

plt.tight_layout()
plt.show()

print(f"Overall: r = {r_all:.2f}, p = {p_all:.3f}")

