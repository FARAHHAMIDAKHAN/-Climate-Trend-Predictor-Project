import os
from typing import Optional

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _is_colab() -> bool:
	try:
		import google.colab  # type: ignore
		return True
	except Exception:
		return False


def load_predictions(csv_path: str) -> pd.DataFrame:
	"""Load future predictions with required columns.

	Expected columns: Year, CO2_ppm_pred, Temp_Anomaly_C_pred, SeaLevel_mm_pred
	"""
	df = pd.read_csv(csv_path)
	required_cols = {"Year", "CO2_ppm_pred", "Temp_Anomaly_C_pred", "SeaLevel_mm_pred"}
	missing = required_cols - set(df.columns)
	if missing:
		raise ValueError(f"Missing columns in {csv_path}: {sorted(missing)}")
	return df


def load_actuals(csv_path: Optional[str]) -> Optional[pd.DataFrame]:
	"""Optionally load historical actuals. Returns None if path is None or not found.

	Supported flexible columns:
	- Year
	- CO2 or CO2_ppm
	- Temp_Anomaly or Temp_Anomaly_C
	- SeaLevel or SeaLevel_mm
	"""
	if not csv_path or not os.path.exists(csv_path):
		return None
	df = pd.read_csv(csv_path)
	if "Year" not in df.columns:
		raise ValueError("Actuals file must contain a 'Year' column")

	# Normalize column names
	col_map = {}
	if "CO2" in df.columns:
		col_map["CO2"] = "CO2"
	elif "CO2_ppm" in df.columns:
		col_map["CO2_ppm"] = "CO2"

	if "Temp_Anomaly" in df.columns:
		col_map["Temp_Anomaly"] = "Temp_Anomaly_C"
	elif "Temp_Anomaly_C" in df.columns:
		col_map["Temp_Anomaly_C"] = "Temp_Anomaly_C"

	if "SeaLevel" in df.columns:
		col_map["SeaLevel"] = "SeaLevel_mm"
	elif "SeaLevel_mm" in df.columns:
		col_map["SeaLevel_mm"] = "SeaLevel_mm"

	return df.rename(columns=col_map)


def ensure_output_dir(path: str) -> None:
	if not os.path.exists(path):
		os.makedirs(path, exist_ok=True)


def plot_matplotlib(pred: pd.DataFrame, actuals: Optional[pd.DataFrame], out_dir: str) -> None:
	"""Create Matplotlib static plots and save PNGs."""
	plt.style.use("seaborn-v0_8")
	mpl.rcParams['font.family'] = 'DejaVu Sans'

	# CO2
	fig, ax = plt.subplots(figsize=(8, 4.5))
	if actuals is not None and "CO2" in actuals.columns:
		ax.plot(actuals["Year"], actuals["CO2"], label="Historical CO2", color="#1f77b4")
	ax.plot(pred["Year"], pred["CO2_ppm_pred"], "--", label="Predicted CO2", color="#d62728")
	ax.set_title("CO2 Levels: Historical vs Predicted")
	ax.set_xlabel("Year")
	ax.set_ylabel("CO2 (ppm)")
	ax.grid(True, alpha=0.3)
	ax.legend()
	fig.tight_layout()
	fig.savefig(os.path.join(out_dir, "co2_matplotlib.png"), dpi=200)
	plt.close(fig)

	# Temperature anomaly
	fig, ax = plt.subplots(figsize=(8, 4.5))
	if actuals is not None and "Temp_Anomaly_C" in actuals.columns:
		ax.plot(actuals["Year"], actuals["Temp_Anomaly_C"], label="Historical Temp Anomaly", color="#2ca02c")
	ax.plot(pred["Year"], pred["Temp_Anomaly_C_pred"], "--", label="Predicted Temp Anomaly", color="#ff7f0e")
	ax.set_title("Global Temperature Anomaly: Historical vs Predicted")
	ax.set_xlabel("Year")
	ax.set_ylabel("Temperature Anomaly (°C)")
	ax.grid(True, alpha=0.3)
	ax.legend()
	fig.tight_layout()
	fig.savefig(os.path.join(out_dir, "temp_matplotlib.png"), dpi=200)
	plt.close(fig)

	# Sea level
	fig, ax = plt.subplots(figsize=(8, 4.5))
	if actuals is not None and "SeaLevel_mm" in actuals.columns:
		ax.plot(actuals["Year"], actuals["SeaLevel_mm"], label="Historical Sea Level", color="#17becf")
	ax.plot(pred["Year"], pred["SeaLevel_mm_pred"], "--", label="Predicted Sea Level", color="#9467bd")
	ax.set_title("Global Mean Sea Level: Historical vs Predicted")
	ax.set_xlabel("Year")
	ax.set_ylabel("Sea Level (mm)")
	ax.grid(True, alpha=0.3)
	ax.legend()
	fig.tight_layout()
	fig.savefig(os.path.join(out_dir, "sealevel_matplotlib.png"), dpi=200)
	plt.close(fig)


def plot_plotly(pred: pd.DataFrame, actuals: Optional[pd.DataFrame], out_dir: str) -> None:
	"""Create Plotly interactive plots and save standalone HTML files."""
	# CO2
	fig = make_subplots(rows=1, cols=1)
	if actuals is not None and "CO2" in actuals.columns:
		fig.add_trace(go.Scatter(x=actuals["Year"], y=actuals["CO2"], name="Historical CO2", mode="lines", line=dict(color="#1f77b4")))
	fig.add_trace(go.Scatter(x=pred["Year"], y=pred["CO2_ppm_pred"], name="Predicted CO2", mode="lines", line=dict(color="#d62728", dash="dash")))
	fig.update_layout(title="CO2 Levels: Historical vs Predicted", xaxis_title="Year", yaxis_title="CO2 (ppm)", template="plotly_white")
	fig.write_html(os.path.join(out_dir, "co2_plotly.html"), include_plotlyjs="cdn", full_html=True)

	# Temperature anomaly
	fig = make_subplots(rows=1, cols=1)
	if actuals is not None and "Temp_Anomaly_C" in actuals.columns:
		fig.add_trace(go.Scatter(x=actuals["Year"], y=actuals["Temp_Anomaly_C"], name="Historical Temp Anomaly", mode="lines", line=dict(color="#2ca02c")))
	fig.add_trace(go.Scatter(x=pred["Year"], y=pred["Temp_Anomaly_C_pred"], name="Predicted Temp Anomaly", mode="lines", line=dict(color="#ff7f0e", dash="dash")))
	fig.update_layout(title="Global Temperature Anomaly: Historical vs Predicted", xaxis_title="Year", yaxis_title="Temperature Anomaly (°C)", template="plotly_white")
	fig.write_html(os.path.join(out_dir, "temp_plotly.html"), include_plotlyjs="cdn", full_html=True)

	# Sea level
	fig = make_subplots(rows=1, cols=1)
	if actuals is not None and "SeaLevel_mm" in actuals.columns:
		fig.add_trace(go.Scatter(x=actuals["Year"], y=actuals["SeaLevel_mm"], name="Historical Sea Level", mode="lines", line=dict(color="#17becf")))
	fig.add_trace(go.Scatter(x=pred["Year"], y=pred["SeaLevel_mm_pred"], name="Predicted Sea Level", mode="lines", line=dict(color="#9467bd", dash="dash")))
	fig.update_layout(title="Global Mean Sea Level: Historical vs Predicted", xaxis_title="Year", yaxis_title="Sea Level (mm)", template="plotly_white")
	fig.write_html(os.path.join(out_dir, "sealevel_plotly.html"), include_plotlyjs="cdn", full_html=True)


def main():
	# Inputs (adjust paths as needed)
	pred_path = os.path.join(os.path.dirname(__file__), "future_predictions_combined.csv")
	actuals_path = None  # e.g., os.path.join(os.path.dirname(__file__), "historical_actuals.csv")
	out_dir = os.path.join(os.path.dirname(__file__), "outputs")

	ensure_output_dir(out_dir)

	# If predictions CSV is missing, try to generate it via pipeline; else prompt upload in Colab
	if not os.path.exists(pred_path):
		try:
			from pipeline import main as pipeline_main  # type: ignore
			print("future_predictions_combined.csv not found. Running pipeline to generate it...")
			pipeline_main()
		except Exception as e:
			print(f"Pipeline generation failed or not available: {e}")

	# Colab fallback: if file still not found, prompt upload
	if not os.path.exists(pred_path) and _is_colab():
		try:
			from google.colab import files  # type: ignore
			print("future_predictions_combined.csv not found. Please upload it.")
uploaded = files.upload()
			if "future_predictions_combined.csv" in uploaded:
				pred_path = "future_predictions_combined.csv"
			else:
				# Take first uploaded CSV if named differently
				cand = [k for k in uploaded.keys() if k.lower().endswith('.csv')]
				if cand:
					pred_path = cand[0]
		except Exception as e:
			print(f"Upload failed or not in Colab: {e}")

	# Optional: allow uploading actuals in Colab if desired
	if _is_colab() and actuals_path is None:
		pass  # user can set actuals_path manually or upload and set the filename

	pred = load_predictions(pred_path)
	actuals = load_actuals(actuals_path)

	plot_matplotlib(pred, actuals, out_dir)
	plot_plotly(pred, actuals, out_dir)

	print(f"Saved Matplotlib PNGs and Plotly HTML to: {out_dir}")


if __name__ == "__main__":
	main()


