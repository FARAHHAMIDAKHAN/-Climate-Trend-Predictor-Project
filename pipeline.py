import os
import io
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


DATA_DIR = os.path.dirname(__file__)
OUTPUTS_DIR = os.path.join(DATA_DIR, "outputs")
EDA_DIR = os.path.join(OUTPUTS_DIR, "eda")


def ensure_dirs() -> None:
	for d in (OUTPUTS_DIR, EDA_DIR):
		os.makedirs(d, exist_ok=True)


def download_file(url: str, filename: str) -> str:
	import requests
	path = os.path.join(DATA_DIR, filename)
	r = requests.get(url, timeout=60)
	r.raise_for_status()
	with open(path, "wb") as f:
		f.write(r.content)
	return path


def collect_raw() -> Tuple[str, str, str]:
	co2_url = "https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.csv"
	temp_url = "https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv"
	sea_url = "https://datahub.io/core/sea-level-rise/r/0.csv"
	co2_path = download_file(co2_url, "co2_monthly.csv")
	temp_path = download_file(temp_url, "global_temperature.csv")
	sea_path = download_file(sea_url, "sea_level.csv")
	return co2_path, temp_path, sea_path


def clean_co2(path: str) -> pd.DataFrame:
	df = pd.read_csv(path, comment="#")
	df = df[["year", "month", "decimal date", "average"]]
	df.columns = ["Year", "Month", "DecimalDate", "CO2_ppm"]
	df = df[df["CO2_ppm"] > 0]
	co2_yearly = df.groupby("Year")["CO2_ppm"].mean().reset_index()
	co2_yearly.to_csv(os.path.join(DATA_DIR, "cleaned_co2.csv"), index=False)
	return co2_yearly


def clean_temp(path: str) -> pd.DataFrame:
	df = pd.read_csv(path, skiprows=1)
	df = df[["Year", "J-D"]]
	df.columns = ["Year", "Temp_Anomaly_C"]
	df = df.dropna().reset_index(drop=True)
	df.to_csv(os.path.join(DATA_DIR, "cleaned_temperature.csv"), index=False)
	return df


def clean_sea(path: str) -> pd.DataFrame:
	df = pd.read_csv(path)
	if "Time" in df.columns:
		df["Time"] = pd.to_datetime(df["Time"], format="%Y-%b")
		df["Year"] = df["Time"].dt.year
	else:
		if "Year" not in df.columns:
			raise ValueError("Sea level dataset must contain 'Time' or 'Year'")
	sea_col = None
	for c in ["GMSL (smoothed)", "GMSL (monthly)", "SeaLevel_mm", "Sea_Level_mm", "SeaLevel"]:
		if c in df.columns:
			sea_col = c
			break
	if sea_col is None:
		raise ValueError("Sea level column not found")
	df["SeaLevel_mm"] = pd.to_numeric(df[sea_col], errors="coerce")
	sea_yearly = df.groupby("Year")["SeaLevel_mm"].mean().reset_index()
	sea_yearly.to_csv(os.path.join(DATA_DIR, "cleaned_sea_level.csv"), index=False)
	return sea_yearly


def plot_eda(co2: pd.DataFrame, temp: pd.DataFrame, sea: pd.DataFrame) -> None:
	plt.style.use("seaborn-v0_8")
	# CO2
	fig, ax = plt.subplots(figsize=(8, 4.5))
	ax.plot(co2["Year"], co2["CO2_ppm"], marker="o")
	ax.set_title("Atmospheric CO2 (ppm) Over Time")
	ax.set_xlabel("Year"); ax.set_ylabel("CO2 (ppm)")
	ax.grid(True, alpha=0.3)
	fig.tight_layout(); fig.savefig(os.path.join(EDA_DIR, "co2_trend.png"), dpi=160); plt.close(fig)
	# Temp
	fig, ax = plt.subplots(figsize=(8, 4.5))
	ax.plot(temp["Year"], temp["Temp_Anomaly_C"], color="red", marker="o")
	ax.set_title("Global Temperature Anomaly (°C) Over Time")
	ax.set_xlabel("Year"); ax.set_ylabel("Temperature Anomaly (°C)")
	ax.grid(True, alpha=0.3)
	fig.tight_layout(); fig.savefig(os.path.join(EDA_DIR, "temp_trend.png"), dpi=160); plt.close(fig)
	# Sea
	fig, ax = plt.subplots(figsize=(8, 4.5))
	ax.plot(sea["Year"], sea["SeaLevel_mm"], color="green", marker="o")
	ax.set_title("Global Sea Level Rise (mm) Over Time")
	ax.set_xlabel("Year"); ax.set_ylabel("Sea Level (mm)")
	ax.grid(True, alpha=0.3)
	fig.tight_layout(); fig.savefig(os.path.join(EDA_DIR, "sea_trend.png"), dpi=160); plt.close(fig)


def train_and_predict(df: pd.DataFrame, feature_col: str, target_col: str, future_years: int = 25):
	X = df[[feature_col]].values
	y = df[target_col].values
	model = LinearRegression().fit(X, y)
	y_pred = model.predict(X)
	r2 = r2_score(y, y_pred)
	rmse = float(np.sqrt(mean_squared_error(y, y_pred)))
	last_year = int(df[feature_col].max())
	future_X = np.arange(last_year + 1, last_year + 1 + future_years).reshape(-1, 1)
	future_pred = model.predict(future_X)
	train_preds = pd.DataFrame({feature_col: df[feature_col], f"{target_col}_actual": y, f"{target_col}_pred": y_pred})
	future_preds = pd.DataFrame({feature_col: future_X.flatten(), f"{target_col}_pred": future_pred})
	return model, r2, rmse, train_preds, future_preds


def main() -> None:
	ensure_dirs()
	co2_path, temp_path, sea_path = collect_raw()
	co2 = clean_co2(co2_path)
	temp = clean_temp(temp_path)
	sea = clean_sea(sea_path)
	plot_eda(co2, temp, sea)

	_, r2_co2, rmse_co2, train_co2, future_co2 = train_and_predict(co2, "Year", "CO2_ppm")
	_, r2_temp, rmse_temp, train_temp, future_temp = train_and_predict(temp, "Year", "Temp_Anomaly_C")
	_, r2_sea, rmse_sea, train_sea, future_sea = train_and_predict(sea, "Year", "SeaLevel_mm")

	# Save predictions
	train_co2.to_csv(os.path.join(DATA_DIR, "train_predictions_co2.csv"), index=False)
	future_co2.to_csv(os.path.join(DATA_DIR, "future_predictions_co2.csv"), index=False)
	train_temp.to_csv(os.path.join(DATA_DIR, "train_predictions_temp.csv"), index=False)
	future_temp.to_csv(os.path.join(DATA_DIR, "future_predictions_temp.csv"), index=False)
	train_sea.to_csv(os.path.join(DATA_DIR, "train_predictions_sea.csv"), index=False)
	future_sea.to_csv(os.path.join(DATA_DIR, "future_predictions_sea.csv"), index=False)

	combined_future = future_co2.merge(future_temp, on="Year").merge(future_sea, on="Year")
	combined_future.columns = ["Year", "CO2_ppm_pred", "Temp_Anomaly_C_pred", "SeaLevel_mm_pred"]
	combined_future.to_csv(os.path.join(DATA_DIR, "future_predictions_combined.csv"), index=False)

	print("Models trained. Metrics:")
	print(f"CO2: R2={r2_co2:.4f}, RMSE={rmse_co2:.4f}")
	print(f"Temp: R2={r2_temp:.4f}, RMSE={rmse_temp:.4f}")
	print(f"Sea : R2={r2_sea:.4f}, RMSE={rmse_sea:.4f}")
	print(f"Saved cleaned data, EDA plots to {EDA_DIR}, predictions and combined CSV to project root.")


if __name__ == "__main__":
	main()


