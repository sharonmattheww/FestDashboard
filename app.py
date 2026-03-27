import json
import re
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd
import plotly.express as px
import streamlit as st
from textblob import TextBlob


st.set_page_config(
	page_title="GATEWAYS-2025 Fest Analytics",
	page_icon="📊",
	layout="wide",
)


INDIA_GEOJSON_URLS = [
	"https://raw.githubusercontent.com/emerald-geomaps/india-states/master/india-states.json",
	"https://raw.githubusercontent.com/geohacker/india/master/state/india_telengana.geojson",
	"https://raw.githubusercontent.com/Anujarya300/bubble_maps/main/data/india_states.geojson",
]


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
	df = pd.read_csv(path)
	df.columns = [c.strip() for c in df.columns]

	text_cols = [
		"Student Name",
		"College",
		"State",
		"Place",
		"Event Name",
		"Event Type",
		"Feedback on Fest",
	]
	for col in text_cols:
		if col in df.columns:
			df[col] = df[col].astype(str).str.strip()

	if "Amount Paid" in df.columns:
		df["Amount Paid"] = pd.to_numeric(df["Amount Paid"], errors="coerce").fillna(0)
	if "Rating" in df.columns:
		df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")

	state_map = {
		"Delhi": "NCT of Delhi",
		"Orissa": "Odisha",
		"Uttaranchal": "Uttarakhand",
		"Jammu & Kashmir": "Jammu and Kashmir",
		"Pondicherry": "Puducherry",
		"Andaman and Nicobar": "Andaman & Nicobar Island",
		"Dadra and Nagar Haveli": "Dadra and Nagar Haveli and Daman and Diu",
		"Daman and Diu": "Dadra and Nagar Haveli and Daman and Diu",
	}
	if "State" in df.columns:
		df["State Map"] = df["State"].replace(state_map)
	else:
		df["State Map"] = ""

	return df


def get_sentiment(feedback: str) -> str:
	polarity = TextBlob(str(feedback)).sentiment.polarity
	if polarity > 0.1:
		return "Positive"
	if polarity < -0.1:
		return "Negative"
	return "Neutral"


def top_feedback_terms(series: pd.Series, top_n: int = 12) -> pd.DataFrame:
	stop_words = {
		"and",
		"the",
		"to",
		"of",
		"in",
		"a",
		"on",
		"for",
		"very",
		"with",
		"is",
		"was",
		"an",
		"event",
		"session",
		"slight",
	}
	all_words = []
	for text in series.dropna().astype(str):
		words = [w.lower() for w in re.findall(r"[a-zA-Z]+", text)]
		all_words.extend([w for w in words if len(w) > 2 and w not in stop_words])

	counts = Counter(all_words).most_common(top_n)
	return pd.DataFrame(counts, columns=["Word", "Frequency"])


def normalize_state_name(value: str) -> str:
	return re.sub(r"[^a-z]", "", str(value).lower())


@st.cache_data
def load_india_geojson() -> dict:
	last_error = None
	for url in INDIA_GEOJSON_URLS:
		try:
			request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
			with urlopen(request, timeout=15) as response:
				return json.load(response)
		except Exception as exc:
			last_error = exc
	if last_error is not None:
		raise RuntimeError(last_error)
	raise RuntimeError("No India GeoJSON URL configured.")


def find_state_property_key(india_geojson: dict) -> str:
	features = india_geojson.get("features", [])
	if not features:
		return "st_nm"
	props = features[0].get("properties", {})
	for key in ["st_nm", "ST_NM", "name", "NAME_1", "STATE", "State_Name", "state"]:
		if key in props:
			return key
	return "st_nm"


def resolve_dataset_path() -> Path:
	candidates = [
		Path("fest_dataset.csv"),
		Path("C5-FestDataset - fest_dataset.csv"),
	]
	for candidate in candidates:
		if candidate.exists():
			return candidate
	raise FileNotFoundError("Dataset not found. Add fest_dataset.csv in this folder.")


def validate_required_columns(df: pd.DataFrame) -> list[str]:
	required = [
		"Student Name",
		"College",
		"State",
		"Event Name",
		"Event Type",
		"Feedback on Fest",
		"Rating",
		"Amount Paid",
	]
	return [col for col in required if col not in df.columns]


def main() -> None:
	st.title("GATEWAYS-2025 Participation Intelligence Dashboard")
	st.caption("Data-driven insights for the core organizing team: participation trends, state-wise footprint, and feedback quality.")

	try:
		data_path = resolve_dataset_path()
		df = load_data(str(data_path))
	except FileNotFoundError as exc:
		st.error(str(exc))
		return

	if df.empty:
		st.error("Dataset is empty. Please check the CSV file.")
		return

	missing_cols = validate_required_columns(df)
	if missing_cols:
		st.error(f"Missing required columns: {', '.join(missing_cols)}")
		return

	st.sidebar.header("Filter Panel")

	state_options = sorted(df["State"].dropna().unique().tolist()) if "State" in df.columns else []
	college_options = sorted(df["College"].dropna().unique().tolist()) if "College" in df.columns else []
	event_type_options = sorted(df["Event Type"].dropna().unique().tolist()) if "Event Type" in df.columns else []

	selected_states = st.sidebar.multiselect("State", state_options, default=state_options)
	selected_colleges = st.sidebar.multiselect("College", college_options, default=college_options)
	selected_event_types = st.sidebar.multiselect("Event Type", event_type_options, default=event_type_options)

	filtered = df.copy()
	if selected_states:
		filtered = filtered[filtered["State"].isin(selected_states)]
	if selected_colleges:
		filtered = filtered[filtered["College"].isin(selected_colleges)]
	if selected_event_types:
		filtered = filtered[filtered["Event Type"].isin(selected_event_types)]

	if filtered.empty:
		st.warning("No records after applying filters. Please broaden your filter selection.")
		return

	filtered = filtered.copy()
	filtered["Sentiment"] = filtered["Feedback on Fest"].apply(get_sentiment)

	total_participants = int(filtered.shape[0])
	unique_colleges = int(filtered["College"].nunique()) if "College" in filtered.columns else 0
	total_revenue = float(filtered["Amount Paid"].sum()) if "Amount Paid" in filtered.columns else 0.0
	avg_rating = float(filtered["Rating"].mean()) if "Rating" in filtered.columns else 0.0

	general_tab, geo_tab, feedback_tab = st.tabs(
		["General Stats", "Geographic Analysis", "Feedback Insights"]
	)

	with general_tab:
		st.subheader("Dashboard Overview")
		st.caption("Track participation scale, overall revenue, and quality of experience at a glance.")
		c1, c2, c3, c4 = st.columns(4)
		with c1:
			st.metric("Total Participants", total_participants)
		with c2:
			st.metric("Total Revenue (INR)", f"{total_revenue:,.0f}")
		with c3:
			st.metric("Average Rating", f"{avg_rating:.2f}/5")
		with c4:
			st.metric("Participating Colleges", unique_colleges)

		left, right = st.columns(2)
		with left:
			event_counts = (
				filtered.groupby("Event Name", as_index=False)
				.size()
				.rename(columns={"size": "Participants"})
				.sort_values("Participants", ascending=False)
			)
			fig_event = px.bar(
				event_counts,
				x="Event Name",
				y="Participants",
				color="Participants",
				color_continuous_scale="oranges",
				title="Participants by Event",
			)
			fig_event.update_layout(coloraxis_showscale=False, xaxis_title="Event Name", yaxis_title="Participants")
			st.plotly_chart(fig_event, use_container_width=True)
			st.caption("Insight: Use this to identify high-demand events for scheduling and capacity planning.")

		with right:
			college_counts = (
				filtered.groupby("College", as_index=False)
				.size()
				.rename(columns={"size": "Participants"})
				.sort_values("Participants", ascending=False)
				.head(10)
			)
			fig_college = px.bar(
				college_counts,
				x="Participants",
				y="College",
				orientation="h",
				color="Participants",
				color_continuous_scale="sunset",
				title="Top 10 Colleges by Participation",
			)
			fig_college.update_layout(coloraxis_showscale=False, xaxis_title="Participants", yaxis_title="College")
			st.plotly_chart(fig_college, use_container_width=True)
			st.caption("Insight: Prioritize targeted outreach for colleges with declining or low participation.")

	with geo_tab:
		st.subheader("India Statewise Participation")
		st.caption("Visualize where participants are coming from to optimize regional promotion strategy.")

		state_counts = (
			filtered.groupby(["State", "State Map"], as_index=False)
			.size()
			.rename(columns={"size": "Participants"})
		)

		try:
			india_geojson = load_india_geojson()
			state_key = find_state_property_key(india_geojson)
			state_lookup = pd.DataFrame(
				[
					feature.get("properties", {}).get(state_key, "")
					for feature in india_geojson.get("features", [])
				],
				columns=["Geo State"],
			)
			state_lookup = state_lookup[state_lookup["Geo State"].astype(str).str.len() > 0].drop_duplicates()
			state_lookup["State Norm"] = state_lookup["Geo State"].apply(normalize_state_name)

			state_counts["State Norm"] = state_counts["State Map"].apply(normalize_state_name)
			map_df = state_lookup.merge(state_counts, on="State Norm", how="left")
			map_df["Participants"] = map_df["Participants"].fillna(0).astype(int)
			map_df["State"] = map_df["State"].fillna(map_df["Geo State"])

			fig_map = px.choropleth(
				map_df,
				geojson=india_geojson,
				featureidkey=f"properties.{state_key}",
				locations="Geo State",
				color="Participants",
				color_continuous_scale="YlOrRd",
				hover_name="State",
				hover_data={"Participants": True, "Geo State": False},
				title="Statewise Participant Distribution in India",
			)
			fig_map.update_geos(fitbounds="locations", visible=False)
			fig_map.update_layout(
				height=780,
				margin={"r": 0, "t": 50, "l": 0, "b": 0},
			)
			st.plotly_chart(fig_map, use_container_width=True)

			top_states = state_counts.sort_values("Participants", ascending=False).head(5)
			st.dataframe(top_states[["State", "Participants"]], use_container_width=True, hide_index=True)
		except Exception as exc:
			st.warning(f"India map could not be loaded right now: {exc}")

	with feedback_tab:
		st.subheader("Feedback Quality Insights")
		st.caption("Combine sentiment trends and ratings to detect which events need immediate improvements.")

		f1, f2 = st.columns(2)
		with f1:
			sentiment_counts = (
				filtered.groupby("Sentiment", as_index=False)
				.size()
				.rename(columns={"size": "Count"})
				.sort_values("Count", ascending=False)
			)
			fig_sentiment = px.pie(
				sentiment_counts,
				names="Sentiment",
				values="Count",
				title="Sentiment Distribution",
				color="Sentiment",
				color_discrete_map={"Positive": "#2A9D8F", "Neutral": "#E9C46A", "Negative": "#E76F51"},
			)
			st.plotly_chart(fig_sentiment, use_container_width=True)

		with f2:
			event_ratings = (
				filtered.groupby("Event Name", as_index=False)["Rating"]
				.mean()
				.rename(columns={"Rating": "Average Rating"})
				.sort_values("Average Rating", ascending=False)
			)
			fig_event_rating = px.bar(
				event_ratings,
				x="Event Name",
				y="Average Rating",
				color="Average Rating",
				color_continuous_scale="Blues",
				title="Average Rating per Event",
			)
			fig_event_rating.update_layout(coloraxis_showscale=False, yaxis_range=[0, 5])
			st.plotly_chart(fig_event_rating, use_container_width=True)

		words_df = top_feedback_terms(filtered["Feedback on Fest"], top_n=10)
		if not words_df.empty:
			fig_words = px.bar(
				words_df,
				x="Frequency",
				y="Word",
				orientation="h",
				color="Frequency",
				color_continuous_scale="Teal",
				title="Most Frequent Feedback Terms",
			)
			fig_words.update_layout(coloraxis_showscale=False)
			st.plotly_chart(fig_words, use_container_width=True)

		event_sentiment = (
			filtered.groupby("Event Name", as_index=False)
			.agg(
				Average_Rating=("Rating", "mean"),
				Negative_Count=("Sentiment", lambda s: (s == "Negative").sum()),
				Total_Feedback=("Sentiment", "count"),
			)
		)
		event_sentiment["Negative_Ratio"] = event_sentiment["Negative_Count"] / event_sentiment["Total_Feedback"]

		coding_rating = event_sentiment.loc[event_sentiment["Event Name"] == "Coding Challenge", "Average_Rating"]
		expo_neg = event_sentiment.loc[event_sentiment["Event Name"] == "Project Expo", "Negative_Ratio"]
		if not coding_rating.empty and not expo_neg.empty:
			if coding_rating.iloc[0] >= avg_rating and expo_neg.iloc[0] >= 0.25:
				st.warning(
					"Actionable Insight: Coding Challenge is performing above average, while Project Expo has a relatively higher share of negative feedback. Prioritize process improvements for Project Expo."
				)

		at_risk_events = event_sentiment[
			(event_sentiment["Average_Rating"] < avg_rating) & (event_sentiment["Negative_Ratio"] >= 0.25)
		]
		if not at_risk_events.empty:
			worst_event = at_risk_events.sort_values(["Negative_Ratio", "Average_Rating"], ascending=[False, True]).iloc[0]
			st.warning(
				f"Actionable Insight: {worst_event['Event Name']} needs attention with average rating {worst_event['Average_Rating']:.2f} and {(worst_event['Negative_Ratio'] * 100):.1f}% negative feedback."
			)

	st.subheader("Filtered Records")
	st.dataframe(
		filtered[
			[
				"Student Name",
				"College",
				"State",
				"Event Name",
				"Event Type",
				"Amount Paid",
				"Rating",
				"Feedback on Fest",
			]
		],
		use_container_width=True,
		hide_index=True,
	)


if __name__ == "__main__":
	main()
