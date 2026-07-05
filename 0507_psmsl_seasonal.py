# -*- coding: utf-8 -*-
"""
Created on Thu May 14 12:34:18 2026

@author: merle
"""
# importing packages 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
import matplotlib.cm as cm

# ds_9104 is a dataset of three stations monthly data for 1991 to 2004 (already interpolated for cananeia)
ds_9104 = xr.open_dataset(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\19912004_ds.nc")

#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# Seasonal cycle of monthly mean sea level data 
# Three stations: Cananéia, Ilha Fiscal, Ponta da Madeira
# - visualization of raw data 
# - computing sea level anomalies - monthly and seasonal 
# - averaging monthly sea level anomalies over (12 points per station)

# After these variables are computed, the following analysis will be done:
# - comparison between stations; monthly sea-level anomaly time series (boxplots)
# - time series of phase and seasonal range at each station
#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# -----------------------------------
# LOAD PSMSL FILE
# -----------------------------------

def read_psmsl_file(filepath,
                     station_name,
                     rlr_offset=None):

    # -----------------------------------
    # READ FILE
    # -----------------------------------

    df = pd.read_csv(
        filepath,
        sep=';',
        header=None,
        names=[
            'time_value',
            'sea_level',
            'flag1',
            'flag2'
        ]
    )

    # remove whitespace
    df = df.applymap(
        lambda x: x.strip() if isinstance(x, str) else x
    )

    # numeric conversion
    df['time_value'] = pd.to_numeric(df['time_value'])
    df['sea_level'] = pd.to_numeric(df['sea_level'])

    # replace PSMSL missing values
    df['sea_level'] = df['sea_level'].replace(
        -99999,
        np.nan
    )

    # -----------------------------------
    # DETECT DATA TYPE
    # -----------------------------------

    has_decimal = (
        df['time_value'] % 1 != 0
    ).any()

    # -----------------------------------
    # MONTHLY DATA
    # -----------------------------------

    if has_decimal:

        df['data_type'] = 'monthly'

        year = np.floor(
            df['time_value']
        ).astype(int)

        fraction = (
            df['time_value'] - year
        )

        month = (
            fraction * 12 + 1
        ).astype(int)

        month = np.clip(month, 1, 12)

        df['date'] = pd.to_datetime({
            'year': year,
            'month': month,
            'day': 15
        })

    # -----------------------------------
    # ANNUAL DATA
    # -----------------------------------

    else:

        df['data_type'] = 'annual'

        year = df['time_value'].astype(int)

        # place annual mean at mid-year
        df['date'] = pd.to_datetime({
            'year': year,
            'month': 7,
            'day': 1
        })

    # -----------------------------------
    # SET INDEX
    # -----------------------------------

    df = df.set_index('date')

    df['station'] = station_name

    # -----------------------------------
    # APPLY RLR OFFSET
    # -----------------------------------

    if rlr_offset is not None:

        rlr_offset_mm = rlr_offset * 1000

        df['sea_level_rlr'] = (
            df['sea_level'] +
            rlr_offset_mm
        )

    return df

path1 = 'C:/Users/merle/Coding_python/Projects/UFRJ_2026/Data/Raw_data/PSMSL/cananeia_msl.txt'
path2 = 'C:/Users/merle/Coding_python/Projects/UFRJ_2026/Data/Raw_data/PSMSL/ilha_fiscal_msl.txt'
path3 = 'C:/Users/merle/Coding_python/Projects/UFRJ_2026/Data/Raw_data/PSMSL/madeira_msl.txt'
path4 = 'C:/Users/merle/Coding_python/Projects/UFRJ_2026/Data/Raw_data/PSMSL/cananeia_asl.txt'
path5 = 'C:/Users/merle/Coding_python/Projects/UFRJ_2026/Data/Raw_data/PSMSL/ilha_fiscal_asl.txt'
path6 = 'C:/Users/merle/Coding_python/Projects/UFRJ_2026/Data/Raw_data/PSMSL/madeira_asl.txt'

# for annual data, there is a column where for all stations over 80% says N (instead of Y), meaning:
#Y indicates that either one monthly value is missing from the average
# or that the total number of missing days in the year was at least 30.
# If over two monthly values are missing, no annual mean is calculated.
# for monthly data: the third column means how many daily values were missing to compute that monthly mean. 
#%%  raw data in mm
cana_raw = read_psmsl_file(path1, station_name='Cananeia', rlr_offset=5.245)
ilha_raw = read_psmsl_file(path2,station_name = 'Ilha Fiscal', rlr_offset=4.676)
ponte_raw = read_psmsl_file(path3, station_name = 'Ponte da Madeira', rlr_offset=3.663)
cana_yr = read_psmsl_file(path4, station_name = 'Cananeia', rlr_offset=5.245)
ilha_yr = read_psmsl_file(path5, station_name = 'Ilha Fiscal', rlr_offset=4.676)
ponte_yr = read_psmsl_file(path6, station_name = 'Ponte da Madeira', rlr_offset=3.663)
 
# RLR in meters -> add this value to all msl values to refer to RLR
rlr_can = 5.245 
rlr_ilh =  4.676
rlr_mad = 3.663

#save new datasets -> do this after any adjustments to dataset
# cana_raw.to_csv(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\cana_raw.csv", index=True)
# ilha_raw.to_csv(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\ilha_raw.csv", index=True)
# ponte_raw.to_csv(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\ponte_raw.csv", index=True)
# cana_yr.to_csv(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\cana_yr.csv", index=True)
# ilha_yr.to_csv(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\ilha_yr.csv", index=True)
# ponte_yr.to_csv(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\ponte_yr.csv", index=True)


#%% -------------------
#INITIAL PLOTTING 
# ---------------------

combined = pd.concat([
    cana_raw['sea_level_rlr'].rename('Cananeia'),
    ilha_raw['sea_level_rlr'].rename('Ilha Fiscal'),
    ponte_raw['sea_level_rlr'].rename('Ponte')
], axis=1)

overlap = combined.dropna()

fig, ax = plt.subplots(figsize=(14,5))

ax.plot(cana_raw.index, cana_raw['sea_level_rlr'], label='Cananeia')
ax.plot(ilha_raw.index, ilha_raw['sea_level_rlr'], label='Ilha Fiscal')
ax.plot(ponte_raw.index, ponte_raw['sea_level_rlr'], label='Ponta da Madeira')

ax.set_ylabel('Sea level (mm)')
ax.set_title('Monthly Mean Sea Level')
ax.legend()
plt.show()
# -------------------------------------------

fig, ax = plt.subplots(figsize=(14,5))
ax.plot(overlap.index,
        overlap['Cananeia'],
        label='Cananeia')

ax.plot(overlap.index,
        overlap['Ilha Fiscal'],
        label='Ilha Fiscal')

ax.plot(overlap.index,
        overlap['Ponte'],
        label='Ponte da Madeira')

ax.set_ylabel('Sea level (mm)')
ax.set_title('Monthly Mean Sea Level (Overlap Period)')
ax.legend()

#%% plot monthly mean sea level 1991 - 2004 in seperate subplots

# convert mm -> cm
cananeia = overlap["Cananeia"] / 10
ilha = overlap["Ilha Fiscal"] / 10
ponte = overlap["Ponte"] / 10

fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

# ---------------- Cananeia ----------------
axes[0].plot(overlap.index, cananeia, color="tab:blue")
axes[0].set_ylabel("Sea level (cm)", fontsize=14)
axes[0].set_title("(A) Cananeia", fontsize=18)
axes[0].grid(True, linestyle='--', alpha=0.4)

# ---------------- Ilha Fiscal ----------------
axes[1].plot(overlap.index, ilha, color="tab:orange")
axes[1].set_ylabel("Sea level (cm)", fontsize=14)
axes[1].set_title("(B) Ilha Fiscal", fontsize=18)
axes[1].grid(True, linestyle='--', alpha=0.4)

# ---------------- Ponte ----------------
axes[2].plot(overlap.index, ponte, color="tab:green")
axes[2].set_ylabel("Sea level (cm)", fontsize=14)
axes[2].set_title("(C) Ponta da Madeira", fontsize=18)
axes[2].set_xlabel("Time", fontsize=14)
axes[2].grid(True, linestyle='--', alpha=0.4)

plt.tight_layout()
plt.show()

#%% inspect gaps of time series of all three stations

# for 1991-07-15  -  2004-12-15 -> ponte de madeira & ilha fiscal: no NaNs
# cananeia: 2 NaNs (1995 & 2002) -> interpolation

# Select period
subset = combined.loc["1991-07-15":"2004-12-15"] #slice  to this period!
#subset = combined.loc["1991-01-01":"2004-12-01"]
# -------------------------------------
# Count NaNs per station
# -------------------------------------
print("NaNs per station:\n")
print(subset.isna().sum())

# -------------------------------------
# Total number of rows containing NaNs
# -------------------------------------
print("\nRows containing at least one NaN:")
print(subset.isna().any(axis=1).sum())

# -------------------------------------
# Print exact dates with NaNs
# -------------------------------------
print("\nDates with NaNs:\n")

nan_rows = subset[subset.isna().any(axis=1)]

print(nan_rows)

#%% interpolation of cananeia and creating xarray dataset 
# -------------------------------------------------
# Select common time period
# -------------------------------------------------
start = "1991-07-15"
end   = "2004-12-15"

cana_sub = cana_raw.loc[start:end].copy()
ilha_sub = ilha_raw.loc[start:end].copy()
ponte_sub = ponte_raw.loc[start:end].copy()

# -------------------------------------------------
# Interpolate Cananeia gaps
# (only the two short gaps)
# -------------------------------------------------
cana_sub['sea_level_rlr'] = cana_sub['sea_level_rlr'].interpolate(
    method='time',
    limit=2,
    limit_area='inside'
)

# -------------------------------------------------
# Combine into one dataframe
# -------------------------------------------------
combined = pd.concat([
    cana_sub['sea_level_rlr'].rename('Cananeia'),
    ilha_sub['sea_level_rlr'].rename('Ilha'),
    ponte_sub['sea_level_rlr'].rename('Ponte')
], axis=1)

combined.index.name = 'time'

# -------------------------------------------------
# Convert to xarray Dataset
# -------------------------------------------------
ds_9104 = xr.Dataset(
    {
        "sea_level": (
            ["time", "station"],
            combined.values
        )
    },
    coords={
        "time": combined.index,
        "station": combined.columns
    }
)

# -------------------------------------------------
# Inspect
# -------------------------------------------------
print(ds_9104)

#save dataset
#ds_9104.to_netcdf(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\19912004_ds.nc", format='NETCDF4')
#%% create variables 
# annual mean sea level 
#these are not used seperately, computed again in each function

cana_asl = ds_9104['sea_level'].sel(station='Cananeia') \
                          .groupby('time.year') \
                          .mean(dim='time').round().astype(int)
                          
ponte_asl = ds_9104['sea_level'].sel(station='Ponte') \
                          .groupby('time.year') \
                          .mean(dim='time').round().astype(int)
                          
ilha_asl = ds_9104['sea_level'].sel(station='Ilha') \
                          .groupby('time.year') \
                          .mean(dim='time').round().astype(int)
#%%                       
# -----------------------------------------
# Monthly anomalies relative to annual mean
# -----------------------------------------
def monthly_anomalies_per_year(da):
    """
    Compute monthly sea-level anomalies per year.

    Each monthly anomaly =
        monthly mean (for that month & year)
        minus
        annual mean (Dec–Nov) for that year.

    Input:
        da : xarray DataArray
             Monthly sea level in mm

    Returns:
        anomalies in cm
    """

    # -----------------------------------------
    # December counts toward next year
    # -----------------------------------------
    time_index = da['time'].to_index()

    season_year = np.array([
        t.year + 1 if t.month == 12 else t.year
        for t in time_index
    ])

    da = da.assign_coords(
        season_year=('time', season_year)
    )

    # -----------------------------------------
    # Monthly means
    # -----------------------------------------
    month_list = np.arange(1, 13)

    monthly_means = []

    for m in month_list:

        sel = da.sel(
            time=da['time.month'] == m
        )

        mmean = (
            sel.groupby('season_year')
            .mean('time')
            .rename({'season_year': 'year'})
        )

        mmean = mmean.expand_dims(
            dim={'month': [m]}
        )

        monthly_means.append(mmean)

    monthly = xr.concat(
        monthly_means,
        dim='month'
    )

    # -----------------------------------------
    # Annual mean (Dec-Nov)
    # -----------------------------------------
    annual = (
        da.groupby('season_year')
        .mean('time')
        .rename({'season_year': 'year'})
    )

    # -----------------------------------------
    # Monthly anomalies
    # -----------------------------------------
    anom = monthly - annual

    # -----------------------------------------
    # Convert mm -> cm
    # -----------------------------------------
    anomalies = anom / 10.0

    return anomalies

#compute monthly anomalies (in cm)
#so for each year in 1991-2004 -> 12 values (one for each month)
cana = ds_9104['sea_level'].sel(station='Cananeia')
cana_msla = monthly_anomalies_per_year(cana)
ilha = ds_9104['sea_level'].sel(station='Ilha')
ilha_msla = monthly_anomalies_per_year(ilha)
ponte = ds_9104['sea_level'].sel(station='Ponte')
ponte_msla = monthly_anomalies_per_year(ponte)

#slice so that: 1991 - 2004
cana_msla = cana_msla.sel(year=slice(1991, 2004))
ilha_msla = ilha_msla.sel(year=slice(1991, 2004))
ponte_msla = ponte_msla.sel(year=slice(1991, 2004))

#check because they kept having Nan values (now updated the full ds_9104 file (22-06)
cana.time[cana.isnull()]
ilha.time[ilha.isnull()]
ponte.time[ponte.isnull()] 

#save this to use in other files 
# cana_msla.to_netcdf(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\cana_msla2.nc", format='NETCDF4')
# ilha_msla.to_netcdf(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\ilha_msla2.nc", format='NETCDF4')
# ponte_msla.to_netcdf(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\ponte_msla2.nc", format='NETCDF4')

#compute mean monthly anomalies (in cm)
#so 12 values in total (mean over 1991-2004)
cana_mmsla = cana_msla.mean(dim='year')
ilha_mmsla = ilha_msla.mean(dim='year')
ponte_mmsla = ponte_msla.mean(dim='year')

#compute the seasonal range by taking max - min from cana_mmsla etc (change manually)
# Maximum and minimum values
max_sla = ponte_mmsla.max()
min_sla = ponte_mmsla.min()
# Corresponding months
max_month = ponte_mmsla.idxmax()
min_month = ponte_mmsla.idxmin()

# Seasonal range
seasonal_range = max_sla - min_sla

print(f"Maximum: {max_sla:.2f} cm in month {max_month}")
print(f"Minimum: {min_sla:.2f} cm in month {min_month}")
print(f"Seasonal range: {seasonal_range:.2f} cm")
#%%
# ---------------------------------------------------
# Seasonal anomalies relative to annual mean
# ---------------------------------------------------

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

# compute seasonal anomalies 
cana1 = ds_9104['sea_level'].sel(station='Cananeia')
cana_sa = seasonal_anomalies_per_year(cana1)             
ilha1 = ds_9104['sea_level'].sel(station='Ilha')
ilha_sa = seasonal_anomalies_per_year(ilha1)       
ponte1 = ds_9104['sea_level'].sel(station='Ponte')
ponte_sa = seasonal_anomalies_per_year(ponte1)    
   

#create xarray datasets
cana_ds = xr.Dataset(cana_sa)
ilha_ds = xr.Dataset(ilha_sa)
ponte_ds = xr.Dataset(ponte_sa)
#slice
cana_ds = cana_ds.sel(year=slice(1991, 2004))
ilha_ds = ilha_ds.sel(year=slice(1991, 2004))
ponte_ds = ponte_ds.sel(year=slice(1991, 2004))

#save datasets
# cana_ds.to_netcdf(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\cana_sa2.nc", format='NETCDF4')
# ilha_ds.to_netcdf(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\ilha_sa2.nc", format='NETCDF4')
# ponte_ds.to_netcdf(r"C:\Users\merle\Coding_python\Projects\UFRJ_2026\Data\Outputs\ponte_sa2.nc", format='NETCDF4')


#%% plotting mean monthly anomalies for all three stations

#cananeia
fig, ax = plt.subplots(figsize=(8,4))

ax.plot(
    cana_mmsla['month'],
    cana_mmsla,
    marker='o'
)

ax.axhline(0, color='k', linestyle='--')

ax.set_xlabel('Month')
ax.set_ylabel('Sea-level anomaly (cm)')
ax.set_title('Mean Seasonal Cycle - Cananeia')

plt.show()    
# -------------------------------------------------
#ilha fiscal 
fig, ax = plt.subplots(figsize=(8,4))

ax.plot(
    ilha_mmsla['month'],
    ilha_mmsla,
    marker='o'
)

ax.axhline(0, color='k', linestyle='--')

ax.set_xlabel('Month')
ax.set_ylabel('Sea-level anomaly (cm)')
ax.set_title('Mean Seasonal Cycle - Ilha Fiscal')

plt.show()    

#-----------------------------------------------------
# ponte da madeira
fig, ax = plt.subplots(figsize=(8,4))

ax.plot(
    ponte_mmsla['month'],
    ponte_mmsla,
    marker='o'
)

ax.axhline(0, color='k', linestyle='--')

ax.set_xlabel('Month')
ax.set_ylabel('Sea-level anomaly (cm)')
ax.set_title('Mean Seasonal Cycle - Ponta da Madeira')

plt.show()          

#%% plotting monthly anomalies per year (to see interannual variability)

# plot 
def plot_seasonal_cycles(*dataarrays):

    fig, axes = plt.subplots(
        len(dataarrays),
        1,
        figsize=(10, 4 * len(dataarrays)),
        sharex=True,
        sharey=True
    )

    # if only one station
    if len(dataarrays) == 1:
        axes = [axes]

    for ax, da in zip(axes, dataarrays):

        station = da.station.values.item()

        years = da.year.values

        colors = cm.viridis(np.linspace(0, 1, len(years)))

        # plot each year
        for color, year in zip(colors, years):

            yearly = da.sel(year=year)

            ax.plot(
                da.month,
                yearly,
                color=color,
                linewidth=1,
                alpha=0.5
            )

        # climatological mean
        clim = da.mean(dim='year')

        ax.plot(
            da.month,
            clim,
            color='black',
            linewidth=3,
            marker='o',
            label='Mean climatology'
        )

        ax.axhline(0, color='k', linestyle='--')

        ax.set_title(station)
        ax.set_ylabel('Sea-level anomaly')

        ax.set_xticks(range(1, 13))

    axes[-1].set_xlabel('Month')

    plt.tight_layout()
    plt.show()
    
# plotting     
plot_seasonal_cycles(cana_msla, ilha_msla, ponte_msla)

#%%
#standard for next plots -> subtitles: fontsize=18, axis titles fontsiz=14

def plot_monthly_boxplots(*dataarrays, ylabel='Sea-level anomaly (cm)'):
    """
    Create monthly boxplots for one or more stations.

    Parameters
    ----------
    *dataarrays : xarray.DataArray
        Monthly SLA data with dimensions ('year', 'month')
    ylabel : str
        Label for y-axis
    """

    fig, axes = plt.subplots(
        len(dataarrays),
        1,
        figsize=(10, 4 * len(dataarrays)),
        sharex=True,
        sharey=True
    )

    # If only one station
    if len(dataarrays) == 1:
        axes = [axes]

    # Panel labels
    labels = ['(A)', '(B)', '(C)']

    # Full station names
    station_names = {
        'Cana': 'Cananéia',
        'Ilha': 'Ilha Fiscal',
        'Ponte': 'Ponta da Madeira'
    }

    for i, (ax, da) in enumerate(zip(axes, dataarrays)):

        station_code = da.station.values.item()
        station = station_names.get(station_code, station_code)

        # Collect monthly data for boxplots
        monthly_data = [
            da.sel(month=m).values.flatten()
            for m in range(1, 13)
        ]

        # Remove NaNs
        monthly_data = [
            data[~np.isnan(data)]
            for data in monthly_data
        ]

        # Boxplot
        bp = ax.boxplot(
            monthly_data,
            positions=range(1, 13),
            widths=0.6,
            patch_artist=True,
            showmeans=True,
            meanline=False
        )

        # Style boxes
        for box in bp['boxes']:
            box.set(
                facecolor='lightgray',
                edgecolor='dimgray',
                alpha=0.8
            )

        # Whiskers
        for whisker in bp['whiskers']:
            whisker.set(color='dimgray')

        # Caps
        for cap in bp['caps']:
            cap.set(color='dimgray')

        # Median (blue line)
        for median in bp['medians']:
            median.set(
                color='blue',
                linewidth=2
            )

        # Outliers
        for flier in bp['fliers']:
            flier.set(
                marker='o',
                markerfacecolor='white',
                markeredgecolor='black',
                alpha=0.8
            )

        # Climatological monthly mean
        clim = da.mean(dim='year')

        ax.plot(
            range(1, 13),
            clim,
            color='black',
            linewidth=2,
            marker='o',
            label='Monthly mean SLA'
        )

        # Zero anomaly line
        ax.axhline(
            0,
            color='k',
            linestyle='--',
            alpha=0.5
        )

        # Titles
        ax.set_title(
            f'{labels[i]} {station}',
            fontsize=18,
                  )

        # Y-axis label
        ax.set_ylabel(
            ylabel,
            fontsize=14,
        )

        # Ticks
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(range(1, 13))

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

    # X-axis label
    axes[-1].set_xlabel(
        'Month',
        fontsize=14,
            )

    plt.tight_layout()
    plt.show()


plot_monthly_boxplots(
    cana_msla,
    ilha_msla,
    ponte_msla
)