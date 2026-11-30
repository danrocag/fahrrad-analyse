"""Fetch hourly DWD weather for the counter sites with wetterdienst.

For every site and dataset the nearest DWD station with data in the period is used,
so temperature and wind may come from different stations.
"""

import polars as pl
from wetterdienst.provider.dwd.observation import DwdObservationRequest

# DWD hourly datasets and the parameters each one contains (wetterdienst 0.200.0)
DATASETS = {
    "temperature_air": ["temperature_air_2m", "humidity_relative"],
    "precipitation": ["precipitation_amount", "precipitation_index", "precipitation_form"],
    "wind": ["wind_speed_mean", "wind_direction_mean"],
    "sun": ["sunshine_duration"],
    "weather_phenomena": ["weather"],
}


def fetch_weather(
    counts: pl.DataFrame,
    sites: pl.DataFrame,
    local_tz: str = "Europe/Berlin",
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Hourly DWD weather for every (counter_site_id, datetime) in `counts`.

    Args:
        counts: Has the columns counter_site_id and datetime. A datetime without a time zone
            is read as local time in `local_tz`.
        sites: Has the columns counter_site_id, latitude and longitude.
        local_tz: Time zone of a naive `datetime` column.

    Returns:
        The unique (counter_site_id, datetime) rows of `counts` with one column per weather
        parameter, and a table of which station each site and dataset used, with its distance.
    """
    keys = counts.select("counter_site_id", "datetime").unique()
    if keys.schema["datetime"].time_zone is None:
        # At the end of DST, both 02:00 hours map to the first one
        keys = keys.with_columns(
            pl.col("datetime").dt.replace_time_zone(local_tz, ambiguous="earliest", non_existent="null")
        )
    keys = keys.with_columns(timestamp=pl.col("datetime").dt.convert_time_zone("UTC"))
    start, end = keys["timestamp"].min(), keys["timestamp"].max()

    coords = (
        sites.select("counter_site_id", "latitude", "longitude")
        .unique("counter_site_id")
        .filter(pl.col("counter_site_id").is_in(keys["counter_site_id"].unique().implode()))
    )
    id_dtype = keys.schema["counter_site_id"]

    values, stations = [], []
    for dataset in DATASETS:
        request = DwdObservationRequest(
            parameters=[("hourly", dataset)],
            start=start,
            end=end,
            # skip_empty: if the nearest station has no data, move on to the next one
            options={"shape": "long", "skip_empty": True},
        )
        for site_id, lat, lon in coords.iter_rows():
            result = request.filter_by_rank((lat, lon), rank=1).values().all()
            if result.df.is_empty():
                print(f"No {dataset} data for site {site_id}")
                continue
            station = result.df_stations.row(0, named=True)
            stations.append({
                "counter_site_id": site_id,
                "dataset": dataset,
                "station_id": station["station_id"],
                "station_name": station["name"],
                "distance_km": station["distance"],
            })
            values.append(
                result.df.select(
                    pl.lit(site_id, dtype=id_dtype).alias("counter_site_id"),
                    "timestamp",
                    "parameter",
                    "value",
                )
            )

    weather = pl.concat(values).pivot(
        on="parameter", index=["counter_site_id", "timestamp"], values="value"
    )
    result = keys.join(weather, on=["counter_site_id", "timestamp"], how="left").drop("timestamp")
    return result.sort("counter_site_id", "datetime"), pl.DataFrame(stations)
